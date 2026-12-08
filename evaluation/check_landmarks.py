"""Measure the PnP geometry ceiling independently of errors in RGB landmark localization."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pelvis_solver import CV_FROM_BLENDER, calibration, solve_landmarks
from pose_crop import JOINTS
from score import angles, matrices


def measure(sequence, sigma, missing):
    truth = json.loads((sequence / "truth.json").read_text())
    centers, rotations = matrices(truth["frames"])
    _, k = calibration(truth["intrinsics"])
    rng = np.random.default_rng(412)
    positions, errors = [], []
    for center, rotation in zip(centers, rotations):
        basis = CV_FROM_BLENDER @ rotation.T
        points = JOINTS[:9]
        if missing:
            points = points[
                np.sort(rng.choice(len(points), len(points) - missing, replace=False))
            ]
        uv = cv2.projectPoints(
            points, cv2.Rodrigues(basis)[0], -basis @ center, k, None
        )[0][:, 0]
        estimate = solve_landmarks(uv + rng.normal(0, sigma, uv.shape), points, k)
        if estimate:
            p, r, _ = estimate
            positions.append(np.linalg.norm(p - center) * 100)
            errors.append(angles((rotation.T @ r)[None])[0])
    return {
        "clip": sequence.name,
        "sigma_px": sigma,
        "missing": missing,
        "frames": len(centers),
        "solved": len(positions),
        "median_cm": float(np.median(positions)),
        "median_deg": float(np.median(errors)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        json.dumps(
            [
                measure(clip, sigma, missing)
                for clip in args.clips
                for sigma, missing in ((0, 0), (1, 0), (2, 2))
            ],
            indent=2,
        )
    )
