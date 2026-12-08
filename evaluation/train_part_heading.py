"""Train a signed pelvis azimuth readout on features already computed for body parts."""

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from heading import BINS, STEP, body_parts, model_input
from pelvis_solver import calibration, load_model, observe
from score import matrices


def original_graph(path):
    model = onnx.load_from_string(base64.b64decode(path.read_bytes()))
    # Refitting an installed model starts from the same frozen part extractor.
    for field in (model.graph.node, model.graph.initializer, model.graph.output):
        kept = [item for item in field if not item.name.startswith("body_azimuth_")]
        del field[:]
        field.extend(kept)
    return model


def pooled_tensor(model):
    return next(
        node.input[0]
        for node in model.graph.node
        if node.op_type == "Gemm" and node.input[1] == "evidence.0.weight"
    )


def extract(args):
    if not list(args.head_scenes.glob("*/truth.json")):
        raise ValueError("No independent head-turn scenes found")
    args.features.mkdir(parents=True, exist_ok=False)
    model = original_graph(args.parts)
    name = pooled_tensor(model)
    model.graph.output.append(
        helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 192])
    )
    extractor = cv2.dnn.readNetFromONNX(
        np.frombuffer(model.SerializeToString(), np.uint8)
    )
    detail = load_model("detail")
    cv2.setNumThreads(1)
    manifest = json.loads((args.crops / "manifest.json").read_text())
    seeds = {r["seed"] for r in manifest}

    def save(group, filename, images, labels):
        features, reflected = [], []
        for image in images:
            for destination, crop in (
                (features, image),
                (reflected, image[:, :, ::-1]),
            ):
                extractor.setInput(model_input(crop[:3])[None])
                destination.append(extractor.forward(name).ravel())
        output = args.features / group
        output.mkdir(parents=True, exist_ok=True)
        np.savez(
            output / filename, x=np.stack(features), m=np.stack(reflected), y=labels
        )

    for row in manifest:
        i = row["index"]
        with np.load(args.crops / f"{i}.npz") as data:
            save(
                "validation" if i % 15 == 0 else "train",
                f"{i}.npz",
                data["x"],
                data["y"][:, 0],
            )
    for i, truth_file in enumerate(sorted(args.head_scenes.glob("*/truth.json"))):
        truth = json.loads(truth_file.read_text())
        if (
            truth["case"] != "training"
            or not truth.get("head_yaw_amplitude_deg")
            or truth["seed"] in seeds
        ):
            raise ValueError(
                f"Expected an independent head-turn training scene in {truth_file}"
            )
        seeds.add(truth["seed"])
        _, k = calibration(truth["intrinsics"])
        pos, _ = matrices(truth["frames"])
        crops, labels = [], []
        paths = sorted((truth_file.parent / "images").glob("*.png"))
        for path, f, p in zip(paths, truth["frames"], pos, strict=True):
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != f["png_sha256"]:
                raise ValueError(f"Image does not match rendered labels: {path}")
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            pose = observe(image, k, detail, "detail")
            if pose is not None:
                crops.append(body_parts(image, k, *pose[:2])[0])
                labels.append(np.arctan2(p[0], -p[1]))
        save(
            "validation" if i % 5 == 0 else "train",
            truth_file.parent.name + ".npz",
            crops,
            np.array(labels, np.float32),
        )


def samples(directory):
    x, y = [], []
    for file in sorted(directory.glob("*.npz")):
        with np.load(file) as data:
            x.extend((data["x"], data["m"]))
            y.extend((data["y"], -data["y"]))
    return torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(y))


def export(model, mean, scale, parts, out):
    graph = original_graph(parts)
    weight = model[0].weight.detach() / scale
    values = (
        weight,
        model[0].bias.detach() - weight @ mean,
        model[-1].weight.detach()[:BINS],
        model[-1].bias.detach()[:BINS],
    )
    names = ["body_azimuth_" + s for s in ("w1", "b1", "w2", "b2")]
    for name, value in zip(names, values, strict=True):
        graph.graph.initializer.append(numpy_helper.from_array(value.numpy(), name))
    for op, inputs, output in [
        ("Gemm", [pooled_tensor(graph), *names[:2]], "body_azimuth_hidden"),
        ("Relu", ["body_azimuth_hidden"], "body_azimuth_relu"),
        ("Gemm", ["body_azimuth_relu", *names[2:]], "body_azimuth_logits"),
    ]:
        graph.graph.node.append(
            helper.make_node(
                op,
                inputs,
                [output],
                name=output,
                **({"transB": 1} if op == "Gemm" else {}),
            )
        )
    graph.graph.output.append(
        helper.make_tensor_value_info(
            "body_azimuth_logits", TensorProto.FLOAT, [1, BINS]
        )
    )
    onnx.checker.check_model(graph)
    out.write_bytes(base64.encodebytes(graph.SerializeToString()))


def fit(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(84631)
    x, y = samples(args.features / "train")
    vx, vy = samples(args.features / "validation")
    mean, scale = x.mean(0), x.std(0).clamp_min(0.12)
    x, vx = (x - mean) / scale, (vx - mean) / scale
    model = nn.Sequential(
        nn.Linear(192, 96), nn.ReLU(), nn.Dropout(0.12), nn.Linear(96, BINS * 2)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 65)
    delta = (y[:, None] - torch.arange(BINS) * 2 * np.pi / BINS + np.pi) % (
        2 * np.pi
    ) - np.pi
    target = F.softmax(24 * delta.cos(), dim=1)
    offsets = delta / STEP
    local = target * (offsets.abs() < 1)
    bins = torch.round(y / STEP).long() % BINS
    weight = 1 / bins.bincount(minlength=BINS).clamp_min(1)[bins]
    for epoch in range(45):
        model.train()
        for ids in torch.multinomial(weight, len(y) // 2, replacement=True).split(192):
            output = model(x[ids])
            loss = -(F.log_softmax(output[:, :BINS], 1) * target[ids]).sum(1).mean()
            loss += (
                0.30
                * ((output[:, BINS:].tanh() - offsets[ids]).square() * local[ids]).sum()
                / local[ids].sum().clamp_min(1)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        if epoch in (4, 14, 29, 44):
            model.eval()
            with torch.no_grad():
                out = model(vx)
                idx = out[:, :BINS].argmax(1)
                az = (idx + out[torch.arange(len(vy)), BINS + idx].tanh()) * STEP
                err = ((az - vy + np.pi) % (2 * np.pi) - np.pi).abs().rad2deg()
                print(
                    f"epoch {epoch + 1}: signed azimuth MAE {err.mean():.2f} degrees",
                    flush=True,
                )
    export(model, mean, scale, args.parts, args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--crops", type=Path, required=True)
    prepare.add_argument("--head-scenes", type=Path, required=True)
    train = commands.add_parser("train")
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--threads", type=int, default=2)
    for command in (prepare, train):
        command.add_argument("--parts", type=Path, required=True)
        command.add_argument("--features", type=Path, required=True)
    args = parser.parse_args()
    (extract if args.command == "prepare" else fit)(args)
