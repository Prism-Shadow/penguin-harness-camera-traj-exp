"""Build optical head-search and high-resolution face crops from audited Blender training poses."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from occlusion_windows import covered
from score import matrices

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from head_view import CENTER_Y, SPAN, head_patches, search_view
from pelvis_solver import calibration


def prepare(inputs, anatomy, out):
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    for base in inputs:
        for f in sorted(base.glob("*/truth.json")):
            raw = f.read_bytes()
            seq = json.loads(raw)
            if seq["case"] != "training":
                raise ValueError("Only training scenes may supply labels")
            seed = seq["seed"]
            sha = hashlib.sha256(raw).hexdigest()
            dest = out / f"{seed}.npz"
            if dest.exists():
                with np.load(dest) as cached:
                    if cached["sha256"].item() != sha:
                        raise ValueError("Conflicting seed")
                continue
            labels = next(
                (
                    d / str(seed) / "landmarks.json"
                    for d in anatomy
                    if (d / str(seed) / "landmarks.json").exists()
                ),
                None,
            )
            if labels is None:
                raise ValueError(f"Missing posed anatomy for {seed}")
            labels = json.loads(labels.read_text())
            if labels["truth_sha256"] != sha:
                raise ValueError("Anatomy belongs to another render")
            _, k = calibration(seq["intrinsics"])
            frames = seq["frames"]
            positions, rotations = matrices([x["world_camera"] for x in frames])
            rng = np.random.default_rng(seed)
            views, parts, targets = [], [], []
            for i, (frame, verts, path) in enumerate(
                zip(
                    frames,
                    labels["blender_camera_centers"],
                    sorted((f.parent / "images").glob("*.png")),
                    strict=True,
                )
            ):
                png = path.read_bytes()
                if hashlib.sha256(png).hexdigest() != frame["png_sha256"]:
                    raise ValueError(f"Image identity mismatch {path}")
                gray = cv2.cvtColor(
                    cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR),
                    cv2.COLOR_BGR2GRAY,
                )
                head, nose = np.asarray(verts)[[1, 2]]
                z = -head[2]
                ray = head[:2] * [1, -1] / z
                grid = (ray - [0, CENTER_Y]) / SPAN + 0.5
                pixel = ray * k.diagonal()[:2] + k[:2, 2]
                valid = (
                    np.all((grid > 0.018) & (grid < 0.982))
                    and np.all(pixel >= 1)
                    and np.all(pixel < np.array(gray.shape[::-1]) - 1)
                )
                if "blocker_bounds" in frame:
                    endpoint = positions[i] + rotations[i] @ head
                    valid = valid and not covered(
                        {
                            "world_camera": frame["world_camera"],
                            "world_pelvis": {"position": endpoint},
                        },
                        frame["blocker_bounds"],
                    )
                # Training perturbations model the location and scale errors of a detected head.
                noisy_ray = ray + rng.normal(0, 0.014, 2) / z
                noisy_z = z * np.exp(rng.normal(0, 0.09))
                views.append(search_view(gray, k))
                parts.append(head_patches(gray, k, noisy_ray, noisy_z))
                p = frame["position"]
                nose_offset = (nose[:2] * [1, -1] / (-nose[2]) - ray) * z / 0.12
                targets.append(
                    [
                        *grid,
                        np.log(z / 3.4),
                        float(valid),
                        np.arctan2(p[0], -p[1]),
                        *nose_offset,
                    ]
                )
            np.savez(
                dest,
                view=np.stack(views),
                parts=np.stack(parts),
                y=np.asarray(targets, np.float32),
                sha256=sha,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "anatomy"):
        parser.add_argument("--" + key, type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.inputs, args.anatomy, args.out)
