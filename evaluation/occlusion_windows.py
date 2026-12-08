"""Score relative trajectories while a rendered obstacle covers the pelvis origin and after it clears."""

import argparse
import json
from pathlib import Path

import numpy as np
from score import matrices, rmse_cm

# The ordinary occlusion scene has one axis-aligned 0.34 x 0.25 x 2 m foreground box.
COLUMN = [[-0.17, -1.525, 0.0], [0.17, -1.275, 2.0]]


def covered(frame, bounds):
    start = np.asarray(frame["world_camera"]["position"])
    delta = np.asarray(frame["world_pelvis"]["position"]) - start
    near, far = 0.0, 1.0
    for origin, step, low, high in zip(start, delta, *bounds, strict=True):
        if abs(step) < 1e-9:
            if not low <= origin <= high:
                return False
        else:
            a, b = (low - origin) / step, (high - origin) / step
            near, far = max(near, min(a, b)), min(far, max(a, b))
    return near < far


def score_windows(clips, results):
    groups = {k: [] for k in ("blocked", "first_0.4s_after_clear", "other_clear")}
    per_clip = {}
    for f in sorted(clips.glob("*/truth.json")):
        ref = json.loads(f.read_text())
        if ref["case"] != "occlusion":
            continue
        poses = json.loads((results / f.parent.name / "trajectory.json").read_text())
        truth, _ = matrices(ref["frames"])
        pred, _ = matrices(poses["frames"])
        mask = np.array(
            [
                covered(frame, ref.get("occluder_bounds", COLUMN))
                for frame in ref["frames"]
            ]
        )
        if not mask.any():
            continue
        times = np.arange(len(mask))
        last = np.maximum.accumulate(np.where(mask, times, -len(mask)))
        after = (~mask) & (times - last <= 0.4 * ref["fps"])
        row = {}
        for name, active in zip(groups, (mask, after, ~mask & ~after), strict=True):
            if active.any():
                v = pred[active] - truth[active]
                row[name] = {"frames": len(v), "rmse_cm": rmse_cm(v)}
                groups[name].append(v)
        per_clip[f.parent.name] = row
    return {
        "per_clip": per_clip,
        "pooled": {
            k: {"frames": sum(map(len, v)), "rmse_cm": rmse_cm(np.concatenate(v))}
            for k, v in groups.items()
            if v
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(score_windows(args.clips, args.results), indent=2))
