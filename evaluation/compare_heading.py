"""Recompute paired heading and range diagnostics from trajectories on identical RGB clips."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from score import audit, matrices, score
from trial import write


def heading_metrics(p, r, x, s):
    az_true = np.arctan2(p[:, 0], -p[:, 1])
    az_pred = np.arctan2(x[:, 0], -x[:, 1])
    angle = np.degrees(np.abs(np.angle(np.exp(1j * (az_pred - az_true)))))
    measured = (np.linalg.norm(p[:, :2], axis=1) > 1e-6) & (
        np.linalg.norm(x[:, :2], axis=1) > 1e-6
    )
    root_error = np.einsum("nji,nj->ni", s, x) - np.einsum("nji,nj->ni", r, p)
    return {
        "pelvis_up_mae_deg": float(
            np.degrees(
                np.arccos(np.clip(np.sum(r[:, 2] * s[:, 2], axis=1), -1, 1))
            ).mean()
        ),
        "elevation_mae_deg": float(
            np.mean(
                np.abs(
                    np.degrees(
                        np.arctan2(p[:, 2], np.linalg.norm(p[:, :2], axis=1))
                        - np.arctan2(x[:, 2], np.linalg.norm(x[:, :2], axis=1))
                    )
                )
            )
        ),
        "azimuth_mae_deg": float(np.mean(angle[measured])),
        "azimuth_gt90_pct": float(100 * np.mean(angle[measured] > 90)),
        "camera_root_rmse_cm": float(
            100 * np.sqrt(np.mean(np.sum(root_error**2, axis=1)))
        ),
        "radius_rmse_cm": float(
            100
            * np.sqrt(
                np.mean((np.linalg.norm(p, axis=1) - np.linalg.norm(x, axis=1)) ** 2)
            )
        ),
    }


def compare(args):
    args.out.mkdir(parents=True, exist_ok=False)
    clips = sorted(args.clips.glob("*/truth.json"))
    if not clips:
        raise ValueError("No evaluation clips")
    results = []
    checks = []
    for truth_path in clips:
        clip = truth_path.parent
        truth = json.loads(truth_path.read_bytes())
        audit(truth, clip / "images")
        p, r = matrices(truth["frames"])
        poses = []
        for directory in args.results:
            run = directory / clip.name
            pred = json.loads((run / "trajectory.json").read_bytes())
            saved = json.loads((run / "metrics.json").read_bytes())
            if (
                saved["truth_sha256"]
                != hashlib.sha256(truth_path.read_bytes()).hexdigest()
            ):
                raise ValueError(f"Truth identity mismatch for {run}")
            result = score(truth, pred)
            for key, val in result.items():
                np.testing.assert_allclose(saved[key], val, atol=1e-6)
            x, s = matrices(pred["frames"])
            poses.append((x, s))
            results.append(
                {
                    "variant": pred["diagnostics"]["variant"],
                    "clip": clip.name,
                    "case": truth["case"],
                    **result,
                    **heading_metrics(p, r, x, s),
                    "input_to_output_ms": saved["input_to_output_ms"],
                    "wall_ms": saved.get("docker_wall_ms", saved.get("process_ms")),
                }
            )
        if args.check_yaw_only:
            (x1, s1), (x2, s2) = poses
            diff = heading_metrics(x1, s1, x2, s2)
            if (
                max(
                    diff["radius_rmse_cm"],
                    diff["camera_root_rmse_cm"],
                    100 * abs(x1[:, 2] - x2[:, 2]).max(),
                )
                > 1e-4
            ):
                raise ValueError(
                    f"Yaw-only candidate changed translation coordinates on {clip.name}"
                )
            checks.append(clip.name)
    with (args.out / "scores.csv").open("w") as f:
        table = csv.DictWriter(f, fieldnames=results[0].keys())
        table.writeheader()
        table.writerows(results)
    variants = list(dict.fromkeys(row["variant"] for row in results))
    metrics = list(results[0])[4:]
    means = {}
    for name in variants:
        rows = [r for r in results if r["variant"] == name]
        if len(rows) != len(clips):
            raise ValueError("Each candidate needs one prediction per clip")
        means[name] = {key: float(np.mean([r[key] for r in rows])) for key in metrics}
        means[name]["wall_ms_per_frame"] = float(
            np.average(
                [r["wall_ms"] for r in rows], weights=[r["frames"] for r in rows]
            )
        )
    write(
        args.out / "comparison.json",
        {
            "clips": len(clips),
            "frames": sum(
                row["frames"] for row in results if row["variant"] == variants[0]
            ),
            "rigid_invariant_verified": checks,
            "clip_means": means,
            "per_clip": results,
        },
    )
    print(json.dumps(means, indent=2))


def plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for col, case in enumerate(("turn", "orbit", "dolly")):
        matches = sorted(args.clips.glob("*" + case + "/truth.json"))
        path = matches[0]
        truth = json.loads(path.read_text())
        series = [("Ground truth", truth["frames"], "#30343b", "-")]
        colors = ("#bc674b", "#147d82", "#764da6", "#567537")
        for i, directory in enumerate(args.results):
            color = colors[i % len(colors)]
            style = "--" if i == 0 else "-"
            pred = json.loads(
                (directory / path.parent.name / "trajectory.json").read_text()
            )
            series.append(
                (pred["diagnostics"]["variant"], pred["frames"], color, style)
            )
        for label, frames, color, style in series:
            xyz = np.array([f["position"] for f in frames])
            t = np.array([f["t"] for f in frames])
            axes[0, col].plot(*xyz[:, :2].T, color=color, linestyle=style, label=label)
            axes[1, col].plot(
                t, np.linalg.norm(xyz, axis=1), color=color, linestyle=style
            )
        axes[0, col].set(
            aspect="equal",
            xlabel="Pelvis X (m)",
            ylabel="Pelvis Y (m)",
            title=path.parent.name,
        )
        axes[1, col].set(xlabel="Time (s)", ylabel="Camera to pelvis (m)")
        for ax in axes[:, col]:
            ax.grid(alpha=0.22)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside upper center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(args.plot)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--results", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check-yaw-only", action="store_true")
    p.add_argument(
        "--plot",
        type=Path,
        help="Optional trajectory comparison for turn, orbit and dolly (Matplotlib)",
    )
    args = p.parse_args()
    if len(args.results) < 2:
        p.error("At least two result directories are required")
    if args.check_yaw_only and len(args.results) != 2:
        p.error("--check-yaw-only compares exactly two trajectories")
    compare(args)
    if args.plot:
        plot(args)
