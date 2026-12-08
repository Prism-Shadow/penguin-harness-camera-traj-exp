"""Train the azimuth and pelvis landmark heads from separated Blender training scenes."""

import argparse
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from heading import ANCHORS, BINS, CV_AXES, PATCH, STEP, body_parts
from pelvis_solver import calibration, load_model, observe
from score import matrices


def prepare(args):
    out = args.cache
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    net = load_model("detail")
    manifest = []
    for root in args.inputs:
        for d in sorted(root.glob("*/truth.json")):
            raw = d.read_bytes()
            truth = json.loads(raw)
            if truth["case"] != "training":
                raise ValueError(f"Unexpected evaluation labels in {d}")
            _, k = calibration(truth["intrinsics"])
            positions, rotations = matrices(truth["frames"])
            samples, labels = [], []
            paths = sorted((d.parent / "images").glob("*.png"))
            for path, p, r, frame in zip(
                paths, positions, rotations, truth["frames"], strict=True
            ):
                content = path.read_bytes()
                if hashlib.sha256(content).hexdigest() != frame["png_sha256"]:
                    raise ValueError(f"Mismatched training image {path}")
                image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
                pose = observe(image, k, net, "detail")
                if pose is None:
                    continue
                parts, base, axes = body_parts(image, k, *pose[:2])
                xyz = (ANCHORS - p) @ r * CV_AXES
                rays = xyz[:, :2] / xyz[:, 2:]
                offsets = (rays - base[:2] / base[2]) @ axes * base[2]
                samples.append(parts)
                labels.append(
                    np.r_[
                        np.arctan2(p[0], -p[1]),
                        np.log(xyz[0, 2] / base[2]),
                        offsets.ravel(),
                    ]
                )
            index = len(manifest)
            np.savez(
                out / f"{index}.npz",
                x=np.stack(samples),
                y=np.asarray(labels, dtype=np.float32),
            )
            manifest.append(
                {
                    "index": index,
                    "seed": truth["seed"],
                    "samples": len(samples),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


def network():
    layers = []
    for i, o in ((4, 16), (16, 24), (24, 36), (36, 48)):
        layers.extend(
            (nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        )
    model = nn.Sequential(
        *layers,
        nn.Flatten(),
        nn.Linear(48 * 4 * 4, 128),
        nn.ReLU(),
        nn.Dropout(0.12),
        nn.Linear(128, BINS * 2 + 13),
    )
    with torch.no_grad():
        model[-1].bias[-4:] = -3.0
    return model


def normalize(x):
    return (x - x.mean((-1, -2), keepdim=True)) / x.std(
        (-1, -2), correction=0, keepdim=True
    ).clamp_min(0.1)


def training_loss(out, y):
    angles = torch.arange(BINS) * STEP
    delta = (y[:, :1] - angles + np.pi) % (2 * np.pi) - np.pi
    target = torch.softmax(25 * delta.cos(), dim=1)
    classify = -(F.log_softmax(out[:, :BINS], dim=1) * target).sum(1).mean()
    local = target * (delta.abs() < STEP)
    offset = (out[:, BINS : 2 * BINS].tanh() - delta / STEP).square()
    refine = (local * offset).sum() / local.sum()
    geom = out[:, 2 * BINS :]
    depth = F.smooth_l1_loss(geom[:, 0], y[:, 1], beta=0.06)
    error = (geom[:, 1:9] - y[:, 2:]).reshape(-1, 4, 2)
    log_scale = geom[:, 9:].clamp(-4.6, -1.6)
    reprojection = (error.abs().mean(2) * torch.exp(-log_scale) + log_scale).mean()
    return classify + 0.38 * refine + 2 * depth + 0.25 * reprojection


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    manifest = json.loads((args.cache / "manifest.json").read_text())
    train_x, train_y, val_x, val_y = [], [], [], []
    for row in manifest:
        with np.load(args.cache / f"{row['index']}.npz") as data:
            x, y = (val_x, val_y) if row["index"] % 15 == 0 else (train_x, train_y)
            x.append(data["x"])
            y.append(data["y"])
    x, y, vx, vy = [
        torch.from_numpy(np.concatenate(a)) for a in (train_x, train_y, val_x, val_y)
    ]
    del train_x, train_y, val_x, val_y
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    which = torch.round(y[:, 0] / STEP).long() % BINS
    sampling = 1 / which.bincount(minlength=BINS).clamp_min(1)[which]
    for epoch in range(args.epochs):
        model.train()
        for ids in torch.multinomial(sampling, len(y), replacement=True).split(112):
            patch = x[ids].float() / 255.0
            label = y[ids].clone()
            flip = torch.rand(len(ids)) < 0.5
            patch[flip] = patch[flip].flip([-1])
            label[flip, 0] *= -1
            reflected = label[flip, 2:].reshape(-1, 4, 2)[:, [0, 2, 1, 3]]
            reflected[:, :, 0] *= -1
            label[flip, 2:] = reflected.reshape(-1, 8)
            patch = normalize(patch)
            patch *= torch.empty(len(ids), 4, 1, 1).uniform_(0.78, 1.22)
            missing = torch.rand(len(ids), 4, 1, 1) < 0.045
            patch = patch.masked_fill(missing, 0)
            out = model(patch)
            loss = training_loss(out, label)
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        if epoch % 5 == 0 or epoch + 1 == args.epochs:
            model.eval()
            with torch.no_grad():
                preds = torch.cat(
                    [model(normalize(v.float() / 255.0)) for v in vx.split(128)]
                )
                k = preds[:, :BINS].argmax(1)
                az = (k + preds[torch.arange(len(k)), BINS + k].tanh()) * STEP
                error = ((az - vy[:, 0] + np.pi) % (2 * np.pi) - np.pi).abs().rad2deg()
                print(
                    f"epoch {epoch + 1}; validation single-frame azimuth {error.mean():.2f} deg; >90 {100 * (error > 90).float().mean():.2f}%; depth log MAE {(preds[:, 2 * BINS] - vy[:, 1]).abs().mean():.3f}",
                    flush=True,
                )
    model.eval()
    buffer = io.BytesIO()
    torch.onnx.export(
        model,
        torch.zeros(1, 4, PATCH, PATCH),
        buffer,
        input_names=["parts"],
        output_names=["observation"],
        opset_version=13,
    )
    args.out.write_bytes(base64.encodebytes(buffer.getvalue()))
    print(
        f"{len(x)} training, {len(vx)} validation, ONNX SHA256 {hashlib.sha256(buffer.getvalue()).hexdigest()}",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    a = cmds.add_parser("prepare")
    a.add_argument("--inputs", type=Path, nargs="+", required=True)
    t = cmds.add_parser("train")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=38)
    t.add_argument("--seed", type=int, default=3721)
    t.add_argument("--threads", type=int, default=3)
    for sub in (a, t):
        sub.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    (prepare if args.command == "prepare" else train)(args)
