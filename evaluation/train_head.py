"""Train a heatmap head locator and a separate signed view classifier on scene-disjoint data."""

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
from head_view import BINS, CELLS, PART_SIZE, SIZE


def block(i, o, s=1, d=1):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, s, padding=d, dilation=d, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(),
    )


def network(mode):
    if mode == "locate":
        model = nn.Sequential(
            block(1, 12, 2),
            block(12, 20, 2),
            block(20, 24),
            block(24, 24, d=2),
            block(24, 24, d=2),
            nn.Conv2d(24, 4, 1),
        )
        with torch.no_grad():
            model[-1].bias[0] = -2.4
        return model
    return nn.Sequential(
        block(2, 16, 2),
        block(16, 24, 2),
        block(24, 32),
        block(32, 48, 2),
        block(48, 48),
        nn.Flatten(),
        nn.Linear(48 * 5 * 5, 96),
        nn.ReLU(),
        nn.Dropout(0.12),
        nn.Linear(96, 2 * BINS + 2),
    )


def normalized(x):
    x = x.float() / 255
    return (x - x.mean((-1, -2), keepdim=True)) / x.std(
        (-1, -2), correction=0, keepdim=True
    ).clamp_min(0.10)


def locate_loss(out, labels):
    point = labels[:, :2] * CELLS - 0.5
    cell = point.round().long().clamp(0, CELLS - 1)
    i = torch.arange(len(out))
    a = out[i, :, cell[:, 1], cell[:, 0]]
    grid = torch.arange(CELLS)
    dx = grid[None, None, :] - point[:, 0, None, None]
    dy = grid[None, :, None] - point[:, 1, None, None]
    pos = labels[:, 3]
    ignore = torch.exp(-(dx * dx + dy * dy) / (2 * 0.9**2)) * pos[:, None, None]
    neg = (1 - ignore) ** 3
    neg[i, cell[:, 1], cell[:, 0]] *= 1 - pos
    logits = out[:, 0]
    loss_neg = (neg * F.softplus(logits) * logits.sigmoid().square()).sum((1, 2))
    loss_pos = F.softplus(-a[:, 0]) * (1 - a[:, 0].sigmoid()).square()
    sub = F.smooth_l1_loss(a[:, 1:3], point - cell, reduction="none", beta=0.15).mean(1)
    depth = F.smooth_l1_loss(a[:, 3], labels[:, 2], reduction="none", beta=0.06)
    return (0.65 * loss_neg + pos * (loss_pos + 2 * sub + 4 * depth)).mean()


def face_loss(out, y):
    angles = torch.arange(BINS) * (2 * np.pi / BINS)
    delta = torch.atan2(torch.sin(y[:, 4:5] - angles), torch.cos(y[:, 4:5] - angles))
    target = torch.softmax(40 * delta.cos(), dim=1)
    logits = out[:, :BINS]
    cls = -(target * logits.log_softmax(dim=1)).sum(1)
    local = target * (delta.abs() < 2 * np.pi / BINS)
    off = (
        local * (out[:, BINS : 2 * BINS].tanh() - delta * (BINS / (2 * np.pi))).square()
    ).sum(1) / local.sum(1).clamp_min(1e-6)
    nose = F.smooth_l1_loss(out[:, -2:], y[:, 5:7], reduction="none", beta=0.12).mean(1)
    return (cls + 0.45 * off + 0.65 * nose).mean()


def validate(mode, model, vx, vy):
    with torch.no_grad():
        o = torch.cat([model(normalized(v)) for v in vx.split(128)])
    vis = vy[:, 3] > 0.5
    if mode == "locate":
        xy = o[:, 0].flatten(1).argmax(1)
        xx, yy = xy % CELLS, xy // CELLS
        at = o[torch.arange(len(o)), :, yy, xx]
        pt = (torch.stack([xx, yy], 1) + 0.5 + at[:, 1:3]) / CELLS
        distance = (pt - vy[:, :2]).norm(dim=1) * SIZE
        confident = at[:, 0].sigmoid() > 0.4
        return f"visible median search-pixel error {distance[vis].median():.2f}, located within 3 px {(confident[vis] & (distance[vis] < 3)).float().mean():.3f}, hidden false positives {confident[~vis].float().mean():.3f}"
    centers = torch.arange(BINS) * 2 * np.pi / BINS
    d = centers + o[:, BINS : 2 * BINS].tanh() * 2 * np.pi / BINS
    prob = o[:, :BINS].softmax(dim=1)
    a = torch.atan2((prob * d.sin()).sum(1), (prob * d.cos()).sum(1)) - vy[:, 4]
    err = torch.atan2(a.sin(), a.cos()).abs().rad2deg()
    return f"signed azimuth MAE {err.mean():.2f} deg, beyond 90 deg {100 * (err > 90).float().mean():.2f}%"


def main(args):
    torch.manual_seed(4273)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    groups = [([], []), ([], [])]
    split = {}
    for i, f in enumerate(sorted(args.cache.glob("*.npz"), key=lambda p: int(p.stem))):
        valid_scene = i % 11 == 0
        with np.load(f) as data:
            y = data["y"]
            x = data["view"][:, None] if args.mode == "locate" else data["parts"]
            if args.mode == "face":
                shown = y[:, 3] > 0.5
                x, y = x[shown], y[shown]
            a, b = groups[valid_scene]
            a.append(x)
            b.append(y)
            split[f.stem] = {
                "split": "validation" if valid_scene else "train",
                "count": len(y),
                "sha256": data["sha256"].item(),
            }
    (args.out.parent / (args.mode + "-split.json")).write_text(
        json.dumps(split, indent=2)
    )
    x, y, vx, vy = [
        torch.from_numpy(np.concatenate(t)) for group in groups for t in group
    ]
    del groups
    weights = torch.where(y[:, 3] > 0.5, 1.0, 3.0)
    if args.mode == "face":
        bins = torch.round(y[:, 4] * BINS / (2 * np.pi)).long() % BINS
        weights = bins.bincount(minlength=BINS).clamp_min(1).float()[bins].rsqrt()
    model = network(args.mode)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0023)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    fn = locate_loss if args.mode == "locate" else face_loss
    for ep in range(args.epochs):
        model.train()
        for ix in torch.multinomial(weights, len(y), replacement=True).split(128):
            im = normalized(x[ix])
            lab = y[ix].clone()
            flip = torch.rand(len(ix)) < 0.5
            im[flip] = im[flip].flip([-1])
            lab[flip, 0] = 1 - lab[flip, 0]
            lab[flip, 4] *= -1
            lab[flip, 5] *= -1
            im *= torch.rand(len(ix), 1, 1, 1) * 0.55 + 0.75
            loss = fn(model(im), lab)
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        if ep % 5 == 0 or ep + 1 == args.epochs:
            model.eval()
            print(f"epoch {ep + 1}, " + validate(args.mode, model, vx, vy), flush=True)
    model.eval()
    buffer = io.BytesIO()
    sample = (
        torch.zeros(1, 1, SIZE, SIZE)
        if args.mode == "locate"
        else torch.zeros(1, 2, PART_SIZE, PART_SIZE)
    )
    torch.onnx.export(
        model,
        sample,
        buffer,
        input_names=["image"],
        output_names=["observation"],
        opset_version=13,
    )
    args.out.write_bytes(base64.encodebytes(buffer.getvalue()))
    print(hashlib.sha256(buffer.getvalue()).hexdigest(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["locate", "face"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--epochs", type=int, required=True)
    main(p.parse_args())
