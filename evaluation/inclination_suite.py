"""Recreate the 0.5 inclination-development and training splits from the run protocol."""

import argparse
import json
from pathlib import Path

from heading_suite import blender_run
from score import audit


def render(args):
    spec = json.loads(args.protocol.read_text())[args.split]
    training = args.split == "training"
    names = (
        [f"incline-{i:02d}" for i in range(spec["added_scenes"])]
        if training
        else spec["cases"]
    )
    for i, name in enumerate(names):
        case = (
            "training"
            if training
            else name.split("-")[0]
            if name.startswith(("turn-", "occlusion-"))
            else name
        )
        seed = spec["seed_base"] + i * spec["step"]
        appearance = spec["appearance_base"] + i
        count = 240 if training else spec["frames"]
        out = args.out / name
        if out.exists():
            truth = json.loads((out / "truth.json").read_text())
            if (
                truth["case"],
                truth["seed"],
                truth["appearance"],
                len(truth["frames"]),
            ) != (case, seed, appearance, count):
                raise ValueError(f"Split identity mismatch for {out}")
            audit(truth, out / "images")
            continue
        params = (
            ["--balanced-heading", "--inclination-training"]
            if training
            else ["--performance"]
        )
        if name == "turn-fast":
            params += ["--turn-start", "-80", "--turn-arc", "440"]
        if name == "turn-reverse":
            params += ["--turn-start", "100", "--turn-arc", "-240"]
        blender_run(
            args.blender,
            out,
            [
                "--case",
                case,
                "--seed",
                str(seed),
                "--appearance",
                str(appearance),
                "--frames",
                str(count),
                *params,
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["development", "training"])
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blender", required=True)
    render(p.parse_args())
