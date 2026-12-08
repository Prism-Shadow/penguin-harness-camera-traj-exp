"""Run paired CPU variants on identical input clips and save recomputable experimental evidence."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from score import audit, score

TOOLS = Path(__file__).resolve().parents[1] / "tools"
METRICS = (
    "raw_rmse_cm",
    "rotation_deg",
    "ate_cm",
    "rpe_translation_cm",
    "rpe_rotation_deg",
    "input_to_output_ms",
)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(sequence, variant, out, tools):
    truth_path = sequence / "truth.json"
    truth = json.loads(truth_path.read_text())
    audit(truth, sequence / "images")
    out.mkdir()
    args = [
        sys.executable,
        "-B",
        str(tools / "pelvis_solver.py"),
        "--images",
        str(sequence / "images"),
        "--intrinsics",
        str(sequence / "intrinsics.json"),
        "--variant",
        variant,
        "--out",
        str(out / "trajectory.json"),
    ]
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENCV_OPENCL_RUNTIME": "disabled",
    }
    start = perf_counter()
    run = subprocess.run(args, capture_output=True, text=True, env=env, check=False)
    wall = 1000 * (perf_counter() - start) / len(truth["frames"])
    entry = {
        "clip": sequence.name,
        "case": truth["case"],
        "variant": variant,
        "command": args,
        "truth_sha256": digest(truth_path),
        "intrinsics_sha256": digest(sequence / "intrinsics.json"),
        "process_ms": wall,
    }
    if run.returncode:
        entry["failure"] = run.stderr[-1500:]
    else:
        prediction = json.loads((out / "trajectory.json").read_text())
        entry.update(
            score(truth, prediction),
            **json.loads(run.stdout),
            coverage=prediction["diagnostics"]["subject_coverage"],
        )
    write(out / "metrics.json", entry)
    return entry


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    snapshot = args.out / "solver"
    shutil.copytree(
        TOOLS, snapshot, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    sources = {
        str(p.relative_to(snapshot)): digest(p)
        for p in sorted(snapshot.rglob("*"))
        if p.is_file()
    }
    runs = []
    summaries = {}
    for variant in dict.fromkeys((args.parent, args.candidate)):
        directory = args.out / variant
        directory.mkdir()
        rows = [
            evaluate(path.resolve(), variant, directory / path.name, snapshot)
            for path in args.clips
        ]
        runs.extend(rows)
        failed = sum("failure" in row for row in rows)
        if failed:
            summaries[variant] = {"failed": failed}
            continue
        values = {k: float(np.mean([row[k] for row in rows])) for k in METRICS}
        # Internal paired selection in fixed units; both position and rotation must contribute.
        values["cost"] = (
            values["raw_rmse_cm"] / 20
            + values["rotation_deg"] / 3
            + values["rpe_translation_cm"] / 5
            + values["rpe_rotation_deg"] / 3
        )
        summaries[variant] = values

    def rank(v):
        m = summaries[v]
        return (
            m.get("failed", 0),
            float(m.get("input_to_output_ms", 0) >= 20),
            m.get("cost", 0),
        )

    winner = min((args.parent, args.candidate), key=rank)
    result = {
        "hypothesis": args.hypothesis,
        "parent": args.parent,
        "candidate": args.candidate,
        "selected": winner,
        "source_sha256": sources,
        "scorer_sha256": digest(Path(__file__).with_name("score.py")),
        "clips": [p.name for p in args.clips],
        "averages": summaries,
    }
    write(args.out / "round.json", result)
    with (args.out / "scores.csv").open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=("clip", "variant", *METRICS, "failure"),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(runs)
    print(json.dumps(result["averages"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hypothesis", required=True)
    p.add_argument("--parent", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("clips", nargs="+", type=Path)
    main(p.parse_args())
