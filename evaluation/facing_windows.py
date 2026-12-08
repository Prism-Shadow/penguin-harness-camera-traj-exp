"""Measure signed azimuth errors and raw position after occlusion using geometry-only labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from occlusion_windows import COLUMN, covered
from score import matrices


def metrics(x):
    angle, distance = x.T
    return {
        "frames": len(x),
        "azimuth_mae_deg": float(angle.mean()),
        "wrong_side_frames": int((angle > 90).sum()),
        "wrong_side_pct": float(100 * (angle > 90).mean()),
        "rmse_cm": float(100 * np.sqrt((distance**2).mean())),
    }


def score_windows(clips, results):
    by_clip = {}
    groups = {}
    for src in sorted(clips.glob("*/truth.json")):
        truth = json.loads(src.read_text())
        if truth["case"] != "occlusion":
            continue
        frames = truth["frames"]
        t, _ = matrices(frames)
        p, _ = matrices(
            json.loads((results / src.parent.name / "trajectory.json").read_text())[
                "frames"
            ]
        )
        if len(t) != len(p):
            raise ValueError("Frame counts differ")
        a = np.arctan2(p[:, 0], -p[:, 1]) - np.arctan2(t[:, 0], -t[:, 1])
        values = np.column_stack(
            (np.degrees(abs(np.angle(np.exp(1j * a)))), np.linalg.norm(t - p, axis=1))
        )
        blocked = np.array(
            [covered(f, truth.get("occluder_bounds", COLUMN)) for f in frames]
        )
        if not blocked.any():
            continue
        time = np.arange(len(t))
        last = np.maximum.accumulate(np.where(blocked, time, -1))
        age = (time - last) / truth["fps"]
        after = (~blocked) & (last >= 0)
        masks = {
            "blocked": blocked,
            "after_0_0.4": after & (age <= 0.4),
            "after_0.4_1.2": after & (age > 0.4) & (age <= 1.2),
            "remaining_clear": ~blocked & ~(after & (age <= 1.2)),
        }
        angle = truth.get("actor_yaw_deg", [0, 0])
        group = (
            "turning"
            if angle[1]
            else "rear_start"
            if abs(angle[0]) >= 90
            else "front_start"
        )
        masks["after_0_0.4_" + group] = masks["after_0_0.4"]
        local = {}
        for key, mask in masks.items():
            if mask.any():
                local[key] = metrics(values[mask])
                groups.setdefault(key, []).append(values[mask])
        by_clip[src.parent.name] = local
    return {
        "per_clip": by_clip,
        "pooled": {k: metrics(np.concatenate(v)) for k, v in groups.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(score_windows(args.clips, args.results), indent=2))
