"""Render a deterministic, disjoint test split and evaluate a frozen Docker image without label access."""

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
from score import audit, score
from trial import METRICS, digest, write

CASES = (
    "orbit",
    "occlusion",
    "low-texture",
    "dolly",
    "spline",
    "turn",
    "pelvis-tilt",
    "chest-bend",
    "chest-follow",
    "camera-roll",
    "co-motion",
    "spline",
    "low-texture",
    "spline",
    "dolly",
    "orbit",
    "spline",
    "occlusion",
    "low-texture",
    "spline",
)
HERE = Path(__file__).resolve().parent


def render(args):
    args.clips.mkdir(parents=True, exist_ok=True)
    for i, case in enumerate(CASES):
        clip = args.clips / f"{i:02d}-{case}"
        if (clip / "truth.json").is_file():
            truth = json.loads((clip / "truth.json").read_text())
            if (
                truth["case"],
                truth["seed"],
                truth["appearance"],
                len(truth["frames"]),
            ) != (
                case,
                args.seed_base + i * 53,
                args.appearance_base + i,
                125 + 25 * (i % 4),
            ):
                raise ValueError(
                    f"Existing clip has a different split identity: {clip}"
                )
            audit(truth, clip / "images")
            continue
        cmd = [
            args.blender,
            "-b",
            "-t",
            "2",
            "--python-exit-code",
            "1",
            "-P",
            str(HERE / "render_sequence.py"),
            "--",
            "--out",
            str(clip),
            "--case",
            case,
            "--seed",
            str(args.seed_base + i * 53),
            "--appearance",
            str(args.appearance_base + i),
            "--frames",
            str(125 + 25 * (i % 4)),
            "--performance",
        ]
        env = {**os.environ, "LIBGL_ALWAYS_SOFTWARE": "1", "LP_NUM_THREADS": "2"}
        with (args.clips / (clip.name + ".log")).open("w") as log:
            subprocess.run(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )


def evaluate(args):
    args.out.mkdir(parents=True, exist_ok=False)
    image = subprocess.check_output(
        ["docker", "image", "inspect", "-f", "{{.Id}}", args.image], text=True
    ).strip()

    rows = []
    specs = (
        json.loads(args.manifest.read_text())["clips"]
        if args.manifest
        else [{"name": f"{i:02d}-{case}", "case": case} for i, case in enumerate(CASES)]
    )
    if not specs or len({s["name"] for s in specs}) != len(specs):
        raise ValueError("Expected distinct clip names")
    write(
        args.out / "freeze.json",
        {
            "docker_image": image,
            "cpu": args.cpu,
            "cases": [spec["case"] for spec in specs],
        },
    )
    for spec in specs:
        case = spec["case"]
        if Path(spec["name"]).name != spec["name"] or spec["name"] in ("", ".", ".."):
            raise ValueError("Expected a single clip directory name")
        clip = args.clips / spec["name"]
        truth = json.loads((clip / "truth.json").read_text())
        if (
            truth["case"] != case
            or any(
                truth[key] != spec[key] for key in ("seed", "appearance") if key in spec
            )
            or ("frames" in spec and len(truth["frames"]) != spec["frames"])
        ):
            raise ValueError(f"Input does not match manifest for {clip}")
        audit(truth, clip / "images")
        out = args.out / clip.name
        out.mkdir()
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cpuset-cpus",
            args.cpu,
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            f"{clip / 'images'}:/input/images:ro",
            "-v",
            f"{clip / 'intrinsics.json'}:/input/intrinsics.json:ro",
            "-v",
            f"{out}:/output",
            "--entrypoint",
            "python",
            image,
            "/camera/pelvis_solver.py",
            "--images",
            "/input/images",
            "--intrinsics",
            "/input/intrinsics.json",
            "--out",
            "/output/trajectory.json",
        ]
        start = perf_counter()
        run = subprocess.run(cmd, capture_output=True, text=True, check=False)
        total = 1000 * (perf_counter() - start) / len(truth["frames"])
        row = {
            "clip": clip.name,
            "case": case,
            "frames": len(truth["frames"]),
            "docker_wall_ms": total,
            "truth_sha256": digest(clip / "truth.json"),
            "intrinsics_sha256": digest(clip / "intrinsics.json"),
        }
        if run.returncode:
            row["failure"] = run.stderr[-1500:]
        else:
            result = json.loads((out / "trajectory.json").read_text())
            row.update(
                score(truth, result),
                **json.loads(run.stdout),
                frame_p95_ms=result["diagnostics"]["frame_p95_ms"],
                coverage=result["diagnostics"]["subject_coverage"],
            )
        write(out / "metrics.json", {**row, "command": cmd})
        rows.append(row)
    with (args.out / "scores.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=sorted(set().union(*(row.keys() for row in rows)))
        )
        writer.writeheader()
        writer.writerows(rows)
    ok = [r for r in rows if "failure" not in r]
    report = {
        "docker_image": image,
        "clips": len(rows),
        "completed": len(ok),
        "expected_frames": sum(r["frames"] for r in rows),
        "frames": sum(r["frames"] for r in ok),
        "per_clip": rows,
    }
    if ok:
        report["clip_means"] = {
            key: float(np.mean([r[key] for r in ok]))
            for key in (*METRICS, "docker_wall_ms", "coverage")
        }
        report["wall_ms_per_frame"] = {
            key: float(
                np.average([r[key] for r in ok], weights=[r["frames"] for r in ok])
            )
            for key in ("input_to_output_ms", "docker_wall_ms")
        }
    write(args.out / "report.json", report)
    if len(ok) != len(rows):
        raise SystemExit(
            f"{len(rows) - len(ok)} held-out clips failed; see report.json"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    r = commands.add_parser("render")
    r.add_argument("--blender", required=True)
    r.add_argument("--seed-base", type=int, default=155009)
    r.add_argument("--appearance-base", type=int, default=700)
    e = commands.add_parser("evaluate")
    e.add_argument("--image", required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--cpu", default="0")
    e.add_argument(
        "--manifest",
        type=Path,
        help="Use the registered clip names, seeds and durations in this JSON",
    )
    for sub in (r, e):
        sub.add_argument("--clips", type=Path, required=True)
    args = p.parse_args()
    args.clips = args.clips.resolve()
    if args.command == "render":
        render(args)
    else:
        args.out = args.out.resolve()
        evaluate(args)
