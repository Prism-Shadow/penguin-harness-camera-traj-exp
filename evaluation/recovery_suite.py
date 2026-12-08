"""Render motion and physical occluders specified by a registered stress-test manifest."""

import argparse
import json
from pathlib import Path

from heading_suite import blender_run
from score import audit


def render(args):
    for spec in json.loads(args.manifest.read_text())["clips"]:
        out = args.out / spec["name"]
        if out.exists():
            truth = json.loads((out / "truth.json").read_text())
            if (
                truth["seed"],
                truth["appearance"],
                truth["case"],
                len(truth["frames"]),
            ) != (spec["seed"], spec["appearance"], spec["case"], spec["frames"]):
                raise ValueError(f"Split identity mismatch at {out}")
            if truth.get("actor_yaw_deg", [0, 0]) != [
                spec.get("yaw_offset", 0),
                spec.get("yaw_sweep", 0),
            ]:
                raise ValueError(f"Actor heading mismatch at {out}")
            if "width" in spec:
                bounds = truth["occluder_bounds"]
                if (
                    abs(bounds[1][0] - bounds[0][0] - spec["width"]) > 1e-8
                    or abs((bounds[1][0] + bounds[0][0]) / 2 - spec["offset_x"]) > 1e-8
                ):
                    raise ValueError(f"Occluder mismatch at {out}")
            audit(truth, out / "images")
            continue
        params = [
            a
            for key in ("case", "frames", "seed", "appearance")
            for a in ("--" + key, str(spec[key]))
        ] + ["--performance"]
        for key, flag in (
            ("yaw_offset", "actor-yaw-offset"),
            ("yaw_sweep", "actor-yaw-sweep"),
            ("arc", "occlusion-arc"),
            ("width", "column-width"),
            ("offset_x", "column-x"),
            ("radius_change", "occlusion-radius-change"),
        ):
            if key in spec:
                params += ["--" + flag, str(spec[key])]
        blender_run(args.blender, out, params)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blender", required=True)
    render(p.parse_args())
