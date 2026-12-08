"""Recompute the geometry of every scored clip from its saved prediction before publishing results."""

import argparse
import json
from pathlib import Path

import numpy as np
from score import score
from trial import METRICS, digest, write


def load(path):
    return json.loads(path.read_text())


def verify(sequence, directory):
    saved = load(directory / "metrics.json")
    if digest(sequence / "truth.json") != saved["truth_sha256"]:
        raise ValueError(f"Ground truth changed: {sequence}")
    if "failure" not in saved:
        measured = score(
            load(sequence / "truth.json"), load(directory / "trajectory.json")
        )
        for key in measured:
            np.testing.assert_allclose(measured[key], saved[key], rtol=1e-7, atol=1e-7)
    return saved


def summarize(root):
    rounds = []
    core = load(root / "round-1/round.json")["clips"]
    for i in range(1, 6):
        directory = root / f"round-{i}"
        r = load(directory / "round.json")
        fixed = {}
        for v in (r["parent"], r["candidate"]):
            metrics = [
                verify(root / "development" / clip, directory / v / clip)
                for clip in r["clips"]
            ]
            base = [m for m in metrics if m["clip"] in core]
            fixed[v] = {key: float(np.mean([m[key] for m in base])) for key in METRICS}
            m = fixed[v]
            m["cost"] = (
                m["raw_rmse_cm"] / 20
                + m["rotation_deg"] / 3
                + m["rpe_translation_cm"] / 5
                + m["rpe_rotation_deg"] / 3
            )
        rounds.append(
            {
                "round": i,
                "parent": r["parent"],
                "candidate": r["candidate"],
                "selected": r["selected"],
                "clips": r["clips"],
                "hypothesis": r["hypothesis"],
                "averages": r["averages"],
                "fixed_core": fixed,
                "round_sha256": digest(directory / "round.json"),
            }
        )
    held = load(root / "holdout-results/report.json")
    for row in held["per_clip"]:
        verify(root / "holdout" / row["clip"], root / "holdout-results" / row["clip"])
    return {
        "coordinate_system": "blender_z_up_camera_to_subject_root_quaternion_wxyz",
        "core": core,
        "rounds": rounds,
        "holdout": held,
        "ablation": {
            v: load(root / f"ablation-{v}/round.json")["averages"][v]
            for v in ("temporal", "background")
        },
        "geometry": load(root / "geometry-ceiling.json"),
    }


def plot(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rounds = report["rounds"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.45), layout="constrained")
    for axis, key, label in zip(
        axes,
        ("cost", "rotation_deg"),
        ("Internal selection cost", "Mean rotation error (degrees)"),
    ):
        for field, name, marker, color in (
            ("candidate", "Candidate", "o", "#a04e33"),
            ("selected", "Retained solver", "s", "#146b72"),
        ):
            values = [row["fixed_core"][row[field]][key] for row in rounds]
            axis.plot(
                range(1, len(rounds) + 1),
                values,
                marker=marker,
                color=color,
                label=name,
                linewidth=1.7,
                linestyle="--" if field == "candidate" else "-",
            )
        axis.set(xlabel="Round", ylabel=label, xticks=range(1, len(rounds) + 1))
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("Pelvis tracking on four fixed development clips")
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plot", type=Path, help="Optional curve, requires Matplotlib")
    args = p.parse_args()
    report = summarize(args.runs)
    write(args.out, report)
    if args.plot:
        plot(report, args.plot)
