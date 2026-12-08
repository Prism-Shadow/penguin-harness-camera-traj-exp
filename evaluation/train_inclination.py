"""Train an optical pelvis-up observation and an occlusion score from Blender training scenes."""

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
from occlusion_windows import covered
from score import matrices
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from body_view import CV_AXES
from inclination import HEIGHT, WIDTH, calibrated_views
from pelvis_solver import calibration


def prepare(inputs, cache):
    cache.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for parent in inputs:
        for f in sorted(parent.glob("*/truth.json")):
            raw = f.read_bytes()
            seq = json.loads(raw)
            if seq["case"] != "training":
                raise ValueError("Only training scenes may be used")
            dest = cache / f"{seq['seed']}.npz"
            sha = hashlib.sha256(raw).hexdigest()
            if dest.exists():
                with np.load(dest) as old:
                    if old["sha256"].item() != sha:
                        raise ValueError("Scene identity changed")
                continue
            _, k = calibration(seq["intrinsics"])
            frames = seq["frames"]
            _, r = matrices(frames)
            _, camera = matrices([frame["world_camera"] for frame in frames])
            target = np.column_stack(
                (
                    r[:, 2] * CV_AXES,
                    camera[:, 2] * CV_AXES,
                    [
                        covered(frame, frame["blocker_bounds"])
                        if "blocker_bounds" in frame
                        else False
                        for frame in frames
                    ],
                )
            )
            views = []
            for frame, path in zip(
                frames, sorted((f.parent / "images").glob("*.png")), strict=True
            ):
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != frame["png_sha256"]:
                    raise ValueError(f"Training image changed: {path}")
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                views.append(calibrated_views(image, k))
            np.savez(dest, x=np.stack(views), y=target.astype(np.float32), sha256=sha)


def network():
    layers = []
    for i, o, s in ((3, 16, 2), (16, 24, 2), (24, 32, 2), (32, 48, 2)):
        layers.extend(
            (nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        )
    return nn.Sequential(
        *layers,
        nn.Flatten(),
        nn.Linear(48 * 3 * 4, 96),
        nn.ReLU(),
        nn.Dropout(0.075),
        nn.Linear(96, 8),
    )


def normalize(x):
    return (x - x.mean((-1, -2), keepdim=True)) / x.std(
        (-1, -2), correction=0, keepdim=True
    ).clamp_min(0.12)


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(1627)
    groups = {"train": ([], []), "validation": ([], [])}
    split = {}
    for i, f in enumerate(sorted(args.cache.glob("*.npz"), key=lambda p: int(p.stem))):
        key = "validation" if i % 11 == 0 else "train"
        with np.load(f) as data:
            groups[key][0].append(data["x"])
            groups[key][1].append(data["y"])
            split[f.stem] = {
                "split": key,
                "frames": len(data["y"]),
                "truth_sha256": data["sha256"].item(),
            }
    (args.out.parent / "inclination-training.json").write_text(
        json.dumps(split, indent=2)
    )
    x, y, vx, vy = [
        torch.from_numpy(np.concatenate(a)) for pair in groups.values() for a in pair
    ]
    if y[:, 6].sum() < 20 or vy[:, 6].sum() < 5:
        raise ValueError("Both splits require physically occluded training views")
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0018)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    weight = torch.where(y[:, 6] > 0.5, 5.0, 1.0)
    for epoch in range(args.epochs):
        model.train()
        for ids in torch.multinomial(weight, len(y), replacement=True).split(128):
            images = normalize(x[ids].float() / 255)
            lab = y[ids].clone()
            flip = torch.rand(len(ids)) < 0.5
            images[flip] = images[flip].flip([-1])
            lab[flip, 0] *= -1
            lab[flip, 3] *= -1
            images *= torch.empty(len(ids), 3, 1, 1).uniform_(0.72, 1.25)
            out = model(images)
            gravity = out[:, :3]
            up = gravity + out[:, 3:6]
            err = torch.linalg.vector_norm(up - lab[:, :3], dim=1)
            sigma = out[:, 6].clamp(-4, 0.2)
            loss = (
                (err * torch.exp(-sigma) + sigma).mean()
                + 3.0 * F.smooth_l1_loss(gravity, lab[:, 3:6], beta=0.025)
                + 0.75 * F.binary_cross_entropy_with_logits(out[:, 7], lab[:, 6])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        if epoch % 4 == 0 or epoch + 1 == args.epochs:
            model.eval()
            with torch.no_grad():
                out = torch.cat(
                    [model(normalize(v.float() / 255)) for v in vx.split(128)]
                )
                errors = torch.acos(
                    (F.normalize(out[:, :3] + out[:, 3:6]) * vy[:, :3])
                    .sum(1)
                    .clamp(-1, 1)
                ).rad2deg()
                occluded = vy[:, 6] > 0.5
                print(
                    f"epoch {epoch + 1} clear up {errors[~occluded].mean():.2f} deg, blocked {errors[occluded].mean():.2f} deg, blocker recall {(out[occluded, 7] > 0).float().mean():.3f}, false alarm {(out[~occluded, 7] > 0).float().mean():.3f}",
                    flush=True,
                )
    model.eval()
    buf = io.BytesIO()
    torch.onnx.export(
        model,
        torch.zeros(1, 3, HEIGHT, WIDTH),
        buf,
        input_names=["views"],
        output_names=["inclination"],
        opset_version=13,
    )
    args.out.write_bytes(base64.encodebytes(buf.getvalue()))
    print(hashlib.sha256(buf.getvalue()).hexdigest(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="cmd", required=True)
    a = cmds.add_parser("prepare")
    a.add_argument("--inputs", nargs="+", type=Path, required=True)
    b = cmds.add_parser("train")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--threads", type=int, default=3)
    b.add_argument("--epochs", type=int, default=28)
    for sub in (a, b):
        sub.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "prepare":
        prepare(args.inputs, args.cache)
    else:
        train(args)
