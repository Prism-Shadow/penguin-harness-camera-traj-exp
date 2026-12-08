"""Train the compact CPU inference network on renderer training clips, using only their training labels."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from body_view import body_crop
from score import matrices


def samples(root, detail):
    crops, targets = [], []
    for d in sorted(root.glob("*/truth.json")):
        truth = json.loads(d.read_text())
        if truth["case"] != "training":
            raise ValueError("Only explicitly generated training views are allowed")
        params = truth["intrinsics"]
        k = np.array(
            [
                [params["fx"], 0, params["cx"]],
                [0, params["fy"], params["cy"]],
                [0, 0, 1],
            ]
        )
        pos, rot = matrices(truth["frames"])
        basis = rot.transpose(0, 2, 1) * np.array([1.0, -1.0, -1.0])[None, :, None]
        t = -(basis @ pos[..., None]).squeeze(-1)
        observed = np.c_[
            5 * t[:, :2] / t[:, 2:3],
            np.log(t[:, 2] / 3.5),
            basis[:, :, 0],
            basis[:, :, 1],
            np.ones(len(t)),
        ]
        paths = sorted((d.parent / "images").glob("*.png"))
        if len(paths) != len(t):
            raise ValueError("Incomplete training sequence")
        for path, label in zip(paths, observed):
            crops.append(body_crop(cv2.imread(str(path)), k, detail))
            targets.append(label)
    if not crops:
        raise ValueError("Missing training sequences")
    return torch.tensor(np.stack(crops)), torch.tensor(
        np.stack(targets), dtype=torch.float32
    )


def network(detail):
    layers = []
    for i, o in ((3 if detail else 2, 12), (12, 20), (20, 32), (32, 40)):
        layers.extend(
            (nn.Conv2d(i, o, 3, stride=2, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        )
    return nn.Sequential(
        *layers,
        nn.Flatten(),
        nn.Linear(1000 if detail else 640, 96),
        nn.ReLU(),
        nn.Linear(96, 10),
    )


def main(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    data, labels = samples(args.train, args.detail)
    model = network(args.detail)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    weights = torch.tensor([3.0, 3.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    for epoch in range(args.epochs):
        for ids in torch.randperm(len(data)).split(64):
            x = data[ids].float() / 255.0
            y = labels[ids].clone()
            flip = torch.rand(len(ids)) < 0.5
            x[flip] = x[flip].flip([-1])
            # Mirroring both camera and body keeps the relative rotation right-handed.
            y[flip] *= torch.tensor([-1, 1, 1, 1, -1, -1, -1, 1, 1, 1])
            x = (
                x * torch.empty(len(ids), 1, 1, 1).uniform_(0.8, 1.2)
                + torch.empty(len(ids), 1, 1, 1).uniform_(-0.09, 0.09)
            ).clamp(0, 1)
            # Fully blank or blocked crops teach the visibility head a missing observation.
            absent = torch.rand(len(ids)) < 0.07
            x[absent] = torch.rand(int(absent.sum()), 1, 1, 1)
            y[absent, 9] = 0
            output = model(x - 0.5)
            reg = ((output[:, :9] - y[:, :9]).square() * weights * y[:, 9:10]).mean()
            loss = reg + 0.08 * nn.functional.binary_cross_entropy_with_logits(
                output[:, 9], y[:, 9]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(
                f"epoch {epoch + 1}/{args.epochs}: loss {float(loss.detach()):.4f}",
                flush=True,
            )
    model.eval()
    buffer = io.BytesIO()
    torch.onnx.export(
        model,
        torch.zeros(1, *data.shape[1:]),
        buffer,
        input_names=["image"],
        output_names=["pose"],
        opset_version=13,
    )
    args.out.write_bytes(base64.encodebytes(buffer.getvalue()))
    print(
        f"{len(data)} views; model SHA256 {hashlib.sha256(buffer.getvalue()).hexdigest()}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--detail", action="store_true", help="Add a higher-resolution upper-body crop"
    )
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=6201)
    main(parser.parse_args())
