"""Read an exported subject-mode .blend in Blender and verify every camera key."""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector


def check(payload):
    scene = bpy.context.scene
    if scene["camera_trajectory_mode"] != "subject":
        raise ValueError("Expected a camera in the subject frame")
    position_error, angle_error = 0.0, 0.0
    for frame in payload["frames"]:
        scene.frame_set(frame["frame"])
        camera = scene.camera.evaluated_get(bpy.context.evaluated_depsgraph_get())
        local = camera.matrix_local
        position_error = max(
            position_error, (local.translation - Vector(frame["position"])).length
        )
        delta = (
            Quaternion(frame["quaternion"])
            .rotation_difference(local.to_quaternion())
            .angle
        )
        angle_error = max(
            angle_error, math.degrees(min(delta, abs(2 * math.pi - delta)))
        )
    print(
        json.dumps(
            {
                "frames": len(payload["frames"]),
                "max_m": position_error,
                "max_deg": angle_error,
            }
        )
    )
    if position_error > 1e-5 or angle_error > 0.1:
        raise ValueError("Exported animation differs from its input poses")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trajectory", type=Path)
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    check(json.loads(args.trajectory.read_text()))
