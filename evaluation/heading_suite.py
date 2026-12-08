"""Render or replay the azimuth development experiment with the published split identities."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from score import audit
from trial import TOOLS, evaluate

DEV_CASES = (
    "turn",
    "orbit",
    "dolly",
    "pelvis-tilt",
    "camera-roll",
    "co-motion",
    "spline",
    "occlusion",
    "low-texture",
    "turn-reverse",
    "turn-fast",
    "chest-bend",
)
HERE = Path(__file__).resolve().parent


def blender_run(blender, out, params):
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        blender,
        "-b",
        "-t",
        "2",
        "--python-exit-code",
        "1",
        "-P",
        str(HERE / "render_sequence.py"),
        "--",
        "--out",
        str(out),
        *params,
    ]
    with (out.parent / (out.name + ".log")).open("w") as log:
        subprocess.run(
            cmd,
            check=True,
            env={**os.environ, "LIBGL_ALWAYS_SOFTWARE": "1", "LP_NUM_THREADS": "2"},
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def render(args):
    training = args.command == "training"
    names = [f"view-{i}" for i in range(24)] if training else DEV_CASES
    for i, name in enumerate(names):
        case = "training" if training else "turn" if name.startswith("turn-") else name
        seed = 411923 + i * 59 if training else 513217 + i * 43
        appearance = 1210 + i if training else 2200 + i
        n = 240 if training else 125
        out = args.out / name
        if out.exists():
            truth = json.loads((out / "truth.json").read_text())
            if (
                truth["case"],
                truth["seed"],
                truth["appearance"],
                len(truth["frames"]),
            ) != (case, seed, appearance, n):
                raise ValueError(f"Split identity mismatch for {out}")
            audit(truth, out / "images")
            continue
        extras = ["--balanced-heading"] if training else ["--performance"]
        if name == "turn-reverse":
            extras += ["--turn-start", "100", "--turn-arc", "-240"]
        if name == "turn-fast":
            extras += ["--turn-start", "-80", "--turn-arc", "440"]
        blender_run(
            args.blender,
            out,
            [
                "--case",
                case,
                "--frames",
                str(n),
                "--seed",
                str(seed),
                "--appearance",
                str(appearance),
                *extras,
            ],
        )


def replay(args):
    datasets = [
        (args.original, []),
        (args.varied, ["--varied-training"]),
        (args.balanced, ["--balanced-heading"]),
    ]
    datasets.extend(
        (path, ["--balanced-heading", "--inclination-training"])
        for path in args.inclination
    )
    for base, extra in datasets:
        for path in sorted(base.glob("*/truth.json")):
            truth = json.loads(path.read_text())
            out = args.out / str(truth["seed"])
            blender_run(
                args.blender,
                out,
                [
                    "--case",
                    "training",
                    "--frames",
                    str(len(truth["frames"])),
                    "--seed",
                    str(truth["seed"]),
                    "--appearance",
                    str(truth["appearance"]),
                    "--landmarks-for",
                    str(path.parent.resolve()),
                    *extra,
                ],
            )


def solve(args):
    args.out.mkdir(parents=True, exist_ok=False)
    for name in DEV_CASES:
        row = evaluate(
            (args.clips / name).resolve(),
            args.variant,
            (args.out / name).resolve(),
            args.tools.resolve(),
        )
        if "failure" in row:
            raise ValueError(row["failure"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("development", "training", "replay", "solve"):
        c = commands.add_parser(name)
        c.add_argument("--out", type=Path, required=True)
        if name == "solve":
            c.add_argument("--tools", type=Path, default=TOOLS)
            c.add_argument("--clips", type=Path, required=True)
            c.add_argument("--variant", required=True)
        else:
            c.add_argument("--blender", default="blender")
            if name == "replay":
                c.add_argument(
                    "--inclination",
                    type=Path,
                    nargs="*",
                    default=[],
                    help="Additional training sets with physical occluders and independent pelvis tilt",
                )
                for arg in ("original", "varied", "balanced"):
                    c.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "solve":
        solve(args)
    elif args.command == "replay":
        replay(args)
    else:
        render(args)
