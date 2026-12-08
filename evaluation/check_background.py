"""Compare rotation measured on background tracks with adjacent camera and pelvis-relative rotations."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from background_motion import measure, sample
from pelvis_solver import calibration, load_model, observe, ordered_pngs
from score import angles, matrices


def check(sequence):
    truth = json.loads((sequence / "truth.json").read_text())
    _, k = calibration(truth["intrinsics"])
    _, world = matrices([f["world_camera"] for f in truth["frames"]])
    _, root = matrices(truth["frames"])
    net = load_model("torso")
    residuals, err_world, err_root = [], [], []
    previous = None
    for i, path in enumerate(ordered_pngs(sequence / "images")):
        img = cv2.imread(str(path))
        current = sample(img, k, observe(img, k, net, "torso"))
        motion = measure(previous, current) if previous is not None else None
        if motion is not None:
            delta, residual = motion
            residuals.append(residual)
            for rotation, errors in ((world, err_world), (root, err_root)):
                reference = rotation[i - 1].T @ rotation[i]
                errors.append(angles((reference.T @ delta)[None])[0])
        previous = current
    return {
        "clip": sequence.name,
        "pairs": len(world) - 1,
        "accepted": len(residuals),
        "median_residual_px": float(np.median(residuals)) if residuals else None,
        "mean_world_delta_error_deg": float(np.mean(err_world)) if err_world else None,
        "mean_pelvis_delta_error_deg": float(np.mean(err_root)) if err_root else None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clips", type=Path, nargs="+")
    args = p.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps([check(d) for d in args.clips], indent=2))
