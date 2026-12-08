"""Replay the five staged experiments, passing each selected solver to the next round."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from trial import write

HERE = Path(__file__).resolve().parent
STAGES = (
    (
        "mirror",
        ("pelvis-tilt", "chest-bend", "orbit", "turn"),
        "Mirrored landmark observations could reduce left/right localization bias.",
    ),
    (
        "torso",
        ("chest-follow", "camera-roll"),
        "Excluding independently moving feet could improve rigid pelvis PnP.",
    ),
    (
        "body",
        ("co-motion", "dolly"),
        "Direct camera-space pelvis depth and orientation regression could resolve PnP ambiguities.",
    ),
    (
        "stable",
        ("occlusion", "low-texture"),
        "Filtering rotation separately from the pelvis ray could reduce transient PnP flips.",
    ),
    (
        "detail",
        ("spline",),
        "An upper-body detail crop and independently randomized world heading could reduce front/back confusion.",
    ),
)


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    args.clips.mkdir(parents=True, exist_ok=True)
    parent = "single"
    active = []
    decisions = []
    for number, (candidate, extra, hypothesis) in enumerate(STAGES, 1):
        for case in extra:
            clip = args.clips / case
            if not (clip / "truth.json").exists():
                render = [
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
                    "101",
                ]
                subprocess.run(
                    render,
                    env={
                        **os.environ,
                        "LIBGL_ALWAYS_SOFTWARE": "1",
                        "LP_NUM_THREADS": "2",
                    },
                    check=True,
                )
            active.append(clip)
        directory = args.out / f"round-{number}"
        subprocess.run(
            [
                sys.executable,
                str(HERE / "trial.py"),
                "--out",
                str(directory),
                "--hypothesis",
                hypothesis,
                "--parent",
                parent,
                "--candidate",
                candidate,
                *map(str, active),
            ],
            check=True,
        )
        result = json.loads((directory / "round.json").read_text())
        parent = result["selected"]
        decisions.append(
            {
                "round": number,
                "parent": result["parent"],
                "candidate": candidate,
                "selected": parent,
            }
        )
        write(args.out / "decisions.json", decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--blender", default="blender")
    main(parser.parse_args())
