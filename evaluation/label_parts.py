"""Map Blender-evaluated landmarks into the crops actually seen by the CPU model."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from body_evidence import rays_to_crops
from heading import CV_AXES, body_parts
from pelvis_solver import calibration, load_model, observe


def main(args):
    cv2.setNumThreads(1)
    net = load_model("detail")
    args.out.mkdir(parents=True, exist_ok=False)
    entries = json.loads((args.cache / "manifest.json").read_text())
    by_seed = {row["seed"]: row for row in entries}
    for base in args.inputs:
        for truth_path in sorted(base.glob("*/truth.json")):
            truth = json.loads(truth_path.read_bytes())
            row = by_seed[truth["seed"]]
            labels = json.loads(
                (args.anatomy / str(truth["seed"]) / "landmarks.json").read_text()
            )
            if (
                truth["case"] != "training"
                or labels["truth_sha256"]
                != hashlib.sha256(truth_path.read_bytes()).hexdigest()
                or row["sha256"] != labels["truth_sha256"]
            ):
                raise ValueError("Wrong training scene")
            _, k = calibration(truth["intrinsics"])
            target = []
            for path, vertices in zip(
                sorted((truth_path.parent / "images").glob("*.png")),
                labels["blender_camera_centers"],
                strict=True,
            ):
                image = cv2.imread(str(path))
                result = observe(image, k, net, "detail")
                if result is None:
                    continue
                p, r, _ = result
                _, root, axes = body_parts(image, k, p, r)
                xyz = np.asarray(vertices)[[1, 2, 0, 3, 4]] * CV_AXES
                rays = xyz[:, :2] / xyz[:, 2:]
                xy = rays_to_crops(rays, root, r[2] * CV_AXES, axes)
                px = rays * k.diagonal()[:2] + k[:2, 2]
                visible = ((xy > 0.025) & (xy < 0.975)).all(axis=1) & (
                    (px >= 1) & (px < np.array(image.shape[1::-1]) - 1)
                ).all(axis=1)
                dz = np.r_[xyz[0, 2] - xyz[2, 2], xyz[3:, 2].mean() - xyz[2, 2]]
                target.append(np.r_[xy.ravel(), visible, dz])
            if len(target) != row["samples"]:
                raise ValueError("Training crop count changed")
            np.save(args.out / f"{row['index']}.npy", np.asarray(target, np.float32))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    for arg in ("cache", "anatomy", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    main(p.parse_args())
