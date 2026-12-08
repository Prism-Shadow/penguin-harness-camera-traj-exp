"""Score only supported world frames; retain the original scale, gaps and anchor."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from heading import rotation


def angles(matrices):
    return np.rad2deg(
        np.arccos(np.clip((np.trace(matrices, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    )


def score(data, truth=None):
    w = data["world"]
    valid = np.flatnonzero(w["camera_valid"])
    result = {
        "frames": len(data["frames"]),
        "valid": len(valid),
        "unit": w["unit"],
        "state": w["motion_state"],
        "origin": (w.get("frame0_anchor") or {}).get("origin"),
        "ground_ms": w["diagnostics"]["latency_ms"],
        "total_ms": data["diagnostics"]["latency_ms"],
    }
    if not len(valid):
        return result
    p = np.array([w["camera_positions"][i] for i in valid])
    r = np.stack([rotation(w["camera_quaternions"][i]) for i in valid])
    connected = np.diff(valid) == 1
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)[connected]
    rot_step = angles(r[:-1].transpose(0, 2, 1) @ r[1:])[connected]
    yaw = np.unwrap(np.arctan2(-r[:, 1, 2], -r[:, 0, 2]))
    result.update(
        span_frames=[int(valid[0]), int(valid[-1])],
        extent=float(np.linalg.norm(p - p[0], axis=1).max()),
        net=float(np.linalg.norm(p[-1] - p[0])),
        max_step=float(steps.max(initial=0)),
        yaw_range_deg=float(np.rad2deg(np.ptp(yaw))),
        max_step_deg=float(rot_step.max(initial=0)),
    )
    if truth is None:
        return result
    assert len(truth["frames"]) == len(data["frames"])
    reference = [truth["frames"][i]["world_camera"] for i in valid]
    gt = np.array([f["position"] for f in reference])
    gr = np.stack([rotation(f["quaternion"]) for f in reference])
    # Compare rotations and translations relative to the same first valid camera.
    pr = p - p[0]
    gt_delta = (gt - gt[0]) @ gr[0] @ r[0].T
    rel_r = (gr[0].T @ gr).transpose(0, 2, 1) @ (r[0].T @ r)
    result.update(
        rotation_change_mae_deg=float(angles(rel_r).mean()),
        gt_net_m=float(np.linalg.norm(gt[-1] - gt[0])),
    )
    if w["unit"] == "m":
        result["displacement_rmse_cm"] = float(
            100 * np.sqrt(np.mean(np.sum((pr - gt_delta) ** 2, axis=1)))
        )
        anchor = truth["frames"][w["frame0_anchor"]["frame"]]
        fixed_ground = w["frame0_anchor"]["origin"] == "camera_projection_on_fixed_floor"
        if fixed_ground or "world_soles_on_floor" in anchor:
            vertical = np.array([0, 0, 1])
            forward = -rotation(anchor["world_camera"]["quaternion"])[:, 2]
            forward[2] = 0
            forward /= np.linalg.norm(forward)
            axes = np.stack([np.cross(forward, vertical), forward, vertical])
            if fixed_ground:
                origin = np.array(anchor["world_camera"]["position"])
                origin[2] = 0.0  # The evaluated Blender stage lies at Z=0.
            else:
                origin = np.mean(anchor["world_soles_on_floor"], axis=0)
            target = (gt - origin) @ axes.T
            result["ground_raw_rmse_cm"] = float(
                100 * np.sqrt(np.mean(np.sum((p - target) ** 2, axis=1)))
            )
            result["ground_rotation_mae_deg"] = float(
                angles((axes @ gr).transpose(0, 2, 1) @ r).mean()
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--truth", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            score(
                json.loads(args.trajectory.read_text()),
                json.loads(args.truth.read_text()) if args.truth else None,
            ),
            indent=2,
        )
    )
