"""Score all frames of a camera-to-pelvis trajectory; align only the ATE metric."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

COORDINATES = "blender_z_up_camera_to_subject_root_quaternion_wxyz"


def matrices(frames):
    p = np.asarray([f["position"] for f in frames], float)
    q = np.asarray([f["quaternion"] for f in frames], float)
    n = len(frames)
    if (
        p.shape != (n, 3)
        or q.shape != (n, 4)
        or not np.isfinite(p).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError("Invalid pose dimensions or nonfinite components")
    norms = np.linalg.norm(q, axis=1)
    if not np.allclose(norms, 1, atol=1e-4):
        raise ValueError("Expected unit quaternions in wxyz order")
    w, x, y, z = (q / norms[:, None]).T
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    ).transpose(2, 0, 1)
    return p, r


def angles(r):
    return np.degrees(
        np.arccos(np.clip((np.trace(r, axis1=1, axis2=2) - 1) / 2, -1, 1))
    )


def rmse_cm(v):
    return float(100 * np.sqrt(np.mean(np.sum(v * v, axis=1))))


def score(truth, prediction):
    a, b = truth["frames"], prediction["frames"]
    if (
        prediction["coordinate_system"] != COORDINATES
        or len(b) != len(a)
        or len(a) < 2
        or truth["fps"] != prediction["fps"]
    ):
        raise ValueError("Mismatched coordinate system, frame count or frame rate")
    for i, (ref, est) in enumerate(zip(a, b)):
        if (
            ref["frame"] != i
            or est["frame"] != i
            or not np.isclose(ref["t"], est["t"], rtol=0, atol=1e-6)
        ):
            raise ValueError(f"Frame mismatch at {i}")
    p, r = matrices(a)
    x, s = matrices(b)
    centered_p, centered_x = p - p.mean(axis=0), x - x.mean(axis=0)
    u, _, vh = np.linalg.svd(centered_x.T @ centered_p)
    u[:, -1] *= np.linalg.det(u @ vh)
    ate = rmse_cm(centered_x @ u @ vh - centered_p)
    inv_r, inv_s = r.transpose(0, 2, 1), s.transpose(0, 2, 1)
    dp = (inv_r[:-1] @ np.diff(p, axis=0)[..., None]).squeeze(-1)
    dx = (inv_s[:-1] @ np.diff(x, axis=0)[..., None]).squeeze(-1)
    dr, ds = inv_r[:-1] @ r[1:], inv_s[:-1] @ s[1:]
    return {
        "frames": len(a),
        "raw_rmse_cm": rmse_cm(x - p),
        "ate_cm": ate,
        "rotation_deg": float(angles(inv_r @ s).mean()),
        "rpe_translation_cm": rmse_cm(dx - dp),
        "rpe_rotation_deg": float(angles(dr.transpose(0, 2, 1) @ ds).mean()),
    }


def audit(truth, images):
    """Independently verify the transform composition, projection and rendered frame identity."""
    frames = truth["frames"]
    p, r = matrices(frames)
    pp, rp = matrices([f["world_pelvis"] for f in frames])
    pc, rc = matrices([f["world_camera"] for f in frames])
    np.testing.assert_allclose(rp @ r, rc, atol=1e-5)
    np.testing.assert_allclose((rp @ p[..., None]).squeeze(-1) + pp, pc, atol=1e-5)
    probes = np.array(
        [[0, 0, 0], [0.103, 0, -0.035], [-0.103, 0, -0.035], [0, -0.08, 0.12]]
    )
    local = (probes - p[:, None, :]) @ r * [1, -1, -1]
    k = truth["intrinsics"]
    uv = local[:, :, :2] / local[:, :, 2:] * [k["fx"], k["fy"]] + [k["cx"], k["cy"]]
    np.testing.assert_allclose(
        uv, np.array([f["probe_pixels"] for f in frames]), atol=0.002
    )
    paths = sorted(images.glob("*.png"))
    if len(paths) != len(frames) or any(
        hashlib.sha256(path.read_bytes()).hexdigest() != frame["png_sha256"]
        for path, frame in zip(paths, frames)
    ):
        raise ValueError("Rendered images do not match frozen labels")
    case = truth["case"]
    if case in ("pelvis-tilt", "chest-bend", "co-motion"):
        delta = angles((r[0].T @ r[-1])[None])[0]
        expected = 20 if case == "pelvis-tilt" else 0
        np.testing.assert_allclose(delta, expected, atol=0.002)
        h, hr = matrices([f["heading_camera"] for f in frames])
        np.testing.assert_allclose(h - h[0], 0, atol=1e-5)
        np.testing.assert_allclose(hr - hr[0], 0, atol=1e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--prediction", type=Path)
    args = parser.parse_args()
    truth = json.loads((args.sequence / "truth.json").read_text())
    audit(truth, args.sequence / "images")
    if args.prediction:
        print(
            json.dumps(score(truth, json.loads(args.prediction.read_text())), indent=2)
        )
