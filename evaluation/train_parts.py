"""Train separate evidence for facing direction, projected body landmarks and their depth differences."""

import argparse
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from body_evidence import MAP
from heading import PATCH
from train_heading import normalize


class PartModel(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        for i, o, stride in (
            (1, 8, 2),
            (8, 16, 2),
            (16, 20, 1),
            (20, 24, 1),
            (24, 24, 1),
        ):
            blocks.extend(
                (
                    nn.Conv2d(i * 3, o * 3, 3, stride, 1, groups=3, bias=False),
                    nn.BatchNorm2d(o * 3),
                    nn.ReLU(),
                )
            )
        self.features = nn.Sequential(*blocks)
        self.heat = nn.ModuleList(nn.Conv2d(24, n, 1) for n in (2, 1, 2))
        self.evidence = nn.Sequential(
            nn.Linear(24 * 5 + 72, 80), nn.ReLU(), nn.Dropout(0.1), nn.Linear(80, 9)
        )

    def forward(self, x):
        features = self.features(x).split(24, dim=1)
        maps = []
        pooled = []
        for f, head in zip(features, self.heat):
            m = head(f)
            maps.append(m)
            evidence = torch.softmax(m.flatten(2), 2)
            pooled.append(torch.bmm(evidence, f.flatten(2).transpose(1, 2)).flatten(1))
            pooled.append(f.amax(dim=(2, 3)))
        out = self.evidence(torch.cat(pooled, dim=1))
        return torch.cat(maps, dim=1), out[:, :5], out[:, 5:7], out[:, 7:]


def load_data(cache, labels):
    rows = json.loads((cache / "manifest.json").read_text())
    training, validation = ([], []), ([], [])
    for row in rows:
        i = row["index"]
        x, y = validation if i % 15 == 0 else training
        with np.load(cache / f"{i}.npz") as data:
            x.append(data["x"][:, :3])
            y.append(np.c_[data["y"][:, 0], np.load(labels / f"{i}.npy")])
    return [
        torch.from_numpy(np.concatenate(a))
        for parts in (training, validation)
        for a in parts
    ]


def loss_terms(outputs, labels):
    maps, visibility, face, dz = outputs
    az = labels[:, 0]
    xy = labels[:, 1:11].reshape(-1, 5, 2)
    visible = labels[:, 11:16]
    grid = (torch.arange(MAP) + 0.5) / MAP
    delta = (grid[None, None, :] - xy[:, :, :, None]) * MAP
    blob = torch.softmax(
        (-0.5 / 0.72**2)
        * (delta[:, :, 0, None, :].square() + delta[:, :, 1, :, None].square()).flatten(
            2
        ),
        dim=2,
    )
    loc = -(blob * F.log_softmax(maps.flatten(2), dim=2)).sum(2)
    loc = (loc * visible).sum() / visible.sum().clamp_min(1)
    presence = F.binary_cross_entropy_with_logits(visibility, visible)
    axis = torch.stack((az.sin(), az.cos()), dim=1)
    face_loss = (F.softplus(-face * axis.sign()) * axis.abs()).mean()
    depth = F.smooth_l1_loss(dz, labels[:, 16:], beta=0.04)
    return loc + 0.35 * presence + 1.6 * face_loss + 2 * depth


def main(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(5093)
    x, y, vx, vy = load_data(args.cache, args.labels)
    model = PartModel()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    bins = torch.round(y[:, 0] * 12 / np.pi).long() % 24
    weights = 1 / bins.bincount(minlength=24).clamp_min(1)[bins]
    for epoch in range(args.epochs):
        model.train()
        for ids in torch.multinomial(weights, len(y), replacement=True).split(96):
            images = normalize(x[ids].float() / 255.0)
            labels = y[ids].clone()
            flip = torch.rand(len(ids)) < 0.5
            images[flip] = images[flip].flip([-1])
            labels[flip, 0] *= -1
            landmarks = labels[flip, 1:11].reshape(-1, 5, 2)[:, [0, 1, 2, 4, 3]]
            landmarks[:, :, 0] = 1 - landmarks[:, :, 0]
            labels[flip, 1:11] = landmarks.reshape(-1, 10)
            labels[flip, 11:16] = labels[flip, 11:16][:, [0, 1, 2, 4, 3]]
            images *= torch.empty(len(ids), 3, 1, 1).uniform_(0.85, 1.15)
            loss = loss_terms(model(images), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        if epoch % 4 == 0 or epoch + 1 == args.epochs:
            model.eval()
            with torch.no_grad():
                faces = torch.cat(
                    [model(normalize(v.float() / 255.0))[2] for v in vx.split(128)]
                )
                axis = torch.stack((vy[:, 0].sin(), vy[:, 0].cos()), dim=1)
                sign = (faces * axis).sum(1) < 0
                print(
                    f"epoch {epoch + 1}, incorrect antipode with oracle axis {100 * sign.float().mean():.2f}%",
                    flush=True,
                )
    model.eval()
    buf = io.BytesIO()
    torch.onnx.export(
        model,
        torch.zeros(1, 3, PATCH, PATCH),
        buf,
        opset_version=13,
        input_names=["parts"],
        output_names=["heatmaps", "visibility", "facing", "depth_offsets"],
    )
    args.out.write_bytes(base64.encodebytes(buf.getvalue()))
    print(hashlib.sha256(buf.getvalue()).hexdigest(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "labels", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--threads", type=int, default=3)
    main(p.parse_args())
