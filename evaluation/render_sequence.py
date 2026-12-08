"""Generate calibrated RGB inputs and separate pelvis-relative labels in Blender 4.x."""

import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector

CASES = (
    "pelvis-tilt",
    "chest-bend",
    "chest-follow",
    "turn",
    "orbit",
    "co-motion",
    "ground-crossing",
    "ground-dolly",
    "ground-pivot",
    "pan-turn",
    "pan-dolly-turn",
    "camera-roll",
    "dolly",
    "occlusion",
    "low-texture",
    "spline",
    "training",
)


def pose(matrix):
    return {
        "position": list(matrix.translation),
        "quaternion": list(matrix.to_quaternion().normalized()),
    }


def create_actor(material_color, build, independent_head=False):
    armature = bpy.data.armatures.new("Subject skeleton")
    rig = bpy.data.objects.new("Subject", armature)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    skeleton = [
        ("Pelvis", None, (0, 0, 0)),
        ("Chest", "Pelvis", (0, 0, 0.15)),
        ("Left leg", "Pelvis", (0.103, 0, -0.035)),
        ("Right leg", "Pelvis", (-0.103, 0, -0.035)),
        ("Left arm", "Chest", (0.174, 0, 0.39)),
        ("Right arm", "Chest", (-0.174, 0, 0.39)),
    ]
    head_bone = "Head pivot" if independent_head else "Chest"
    if independent_head:
        skeleton.append((head_bone, "Chest", (0, 0, 0.545)))
    for name, parent, head in skeleton:
        bone = armature.edit_bones.new(name)
        bone.head = head
        bone.tail = Vector(head) + Vector((0, 0.1, 0))
        if parent:
            bone.parent = armature.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.location.z = 0.86
    for bone in rig.pose.bones:
        bone.rotation_mode = "XYZ"

    def part(bone, name, center, radii):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10)
        obj = bpy.context.object
        obj.name = name
        obj.parent = rig
        obj.location = (center[0] * build, center[1] * build, center[2])
        obj.scale = (radii[0] * build, radii[1] * build, radii[2])
        obj.color = (*material_color, 1)
        group = obj.vertex_groups.new(name=bone)
        group.add(range(len(obj.data.vertices)), 1, "REPLACE")
        obj.modifiers.new("Skeleton", "ARMATURE").object = rig

    part("Pelvis", "Hips", (0, 0, 0), (0.158, 0.113, 0.14))
    part("Chest", "Torso", (0, 0, 0.28), (0.184, 0.118, 0.23))
    part("Chest", "Neck", (0, 0, 0.495), (0.065, 0.06, 0.10))
    part(head_bone, "Head", (0, 0, 0.635), (0.108, 0.105, 0.139))
    part(head_bone, "Nose", (0, -0.105, 0.62), (0.028, 0.032, 0.037))
    for side, sign in (("Left", 1), ("Right", -1)):
        part(
            side + " leg", side + " leg", (sign * 0.104, 0, -0.39), (0.077, 0.087, 0.41)
        )
        part(
            side + " leg",
            side + " foot",
            (sign * 0.104, -0.046, -0.792),
            (0.074, 0.131, 0.064),
        )
        part(
            side + " arm", side + " arm", (sign * 0.204, 0, 0.155), (0.059, 0.06, 0.24)
        )
    return rig


def create_set(rng, case, tiles=25, column_width=0.34, column_x=0.0):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=tiles, y_subdivisions=tiles, size=18)
    floor = bpy.context.object
    for grey in (0.27, 0.29 if case == "low-texture" else 0.44):
        material = bpy.data.materials.new("Floor")
        material.diffuse_color = (grey, grey, grey, 1)
        floor.data.materials.append(material)
    for polygon in floor.data.polygons:
        x, y, _ = polygon.center
        tile_size = 0.75 if tiles == 25 else 18 / tiles
        polygon.material_index = (
            math.floor(x / tile_size) + math.floor(y / tile_size)
        ) % 2
    for i in range(10):
        angle = rng.uniform(-math.pi, math.pi)
        radius = rng.uniform(6.5, 8)
        bpy.ops.mesh.primitive_cube_add(
            size=1, location=(radius * math.cos(angle), radius * math.sin(angle), 0.9)
        )
        bpy.context.object.scale = (0.4, 0.5, 1.8)
        bpy.context.object.color = (rng.uniform(0.2, 0.7), 0.33, 0.28, 1)
    if case == "occlusion":
        bpy.ops.mesh.primitive_cube_add(size=1, location=(column_x, -1.4, 1.0))
        bpy.context.object.scale = (column_width, 0.25, 2.0)
        bpy.context.object.color = (0.37, 0.35, 0.32, 1)


def camera_path(rng, case, count, occlusion_arc=1.4, radius_change=0.0):
    n = rng.randint(4, 8)
    phase = rng.uniform(-0.7, 0.7)
    points = []
    for i, u in enumerate(np.linspace(0, 1, n)):
        angle = phase + 2.8 * (u - 0.5)
        radius = rng.uniform(2.8, 4.9)
        elevation = rng.uniform(0.04, 0.48)
        if case == "dolly":
            radius, angle, elevation = 5.8 - 4.25 * u, phase, 0.16
        elif case == "orbit":
            angle, radius, elevation = phase + 3.8 * (u - 0.5), 3.2, 0.13
        elif case == "occlusion":
            angle, radius, elevation = (
                occlusion_arc * (u - 0.5),
                3.2 + radius_change * (u - 0.5),
                0.12,
            )
        points.append(
            radius
            * np.array(
                [
                    np.sin(angle) * np.cos(elevation),
                    -np.cos(angle) * np.cos(elevation),
                    np.sin(elevation),
                ]
            )
        )
    dense = []
    for i in range(n - 1):
        a, b, c, d = (points[max(0, min(n - 1, j))] for j in (i - 1, i, i + 1, i + 2))
        for t in np.linspace(0, 1, 128, endpoint=False):
            dense.append(
                0.5
                * (
                    2 * b
                    + (-a + c) * t
                    + (2 * a - 5 * b + 4 * c - d) * t * t
                    + (-a + 3 * b - 3 * c + d) * t**3
                )
            )
    dense = np.array([*dense, points[-1]])
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    clock = np.linspace(0, distances[-1], count)
    return np.stack([np.interp(clock, distances, col) for col in dense.T], axis=1)


def generate(args):
    if bpy.app.version[0] != 4:
        raise ValueError("The evaluation renderer requires Blender 4.x")
    args.out.mkdir(parents=True, exist_ok=False)
    images = args.out / "images"
    images.mkdir()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    rng = random.Random(args.seed)
    appearance = random.Random(args.appearance)
    tone = appearance.uniform(0.34, 0.76)
    color = (
        (tone, tone, tone)
        if args.appearance % 2 == 0
        else tuple(appearance.uniform(0.27, 0.8) for _ in range(3))
    )
    rig = create_actor(
        color if args.appearance else (0.59, 0.57, 0.54),
        appearance.uniform(0.89, 1.12) if args.appearance else 1.0,
        independent_head=bool(args.head_yaw_deg),
    )
    floor_case = (
        "low-texture"
        if args.inclination_training and args.appearance % 3 == 0
        else args.case
    )
    vary_tiles = args.performance or args.inclination_training
    create_set(
        rng,
        floor_case,
        rng.choice((18, 22, 26, 30)) if vary_tiles else 25,
        args.column_width,
        args.column_x,
    )
    blocker = None
    if args.inclination_training:
        bpy.ops.mesh.primitive_cube_add(size=1)
        blocker = bpy.context.object
        blocker.scale = (
            rng.uniform(0.22, 0.46),
            rng.uniform(0.24, 0.40),
            rng.uniform(1.45, 2.5),
        )
        blocker.color = (rng.uniform(0.25, 0.46), 0.36, 0.34, 1)
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    scene.camera = cam
    cam.data.lens, cam.data.sensor_width, cam.data.sensor_fit = 35, 36, "HORIZONTAL"
    cam.rotation_mode = "QUATERNION"
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.render_aa = "OFF"
    # Material colors let the floor alternate; assign the actor and pillar colors as materials.
    for obj in scene.objects:
        if obj.type == "MESH" and not obj.data.materials:
            mat = bpy.data.materials.new(obj.name)
            mat.diffuse_color = obj.color
            obj.data.materials.append(mat)
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.light = "STUDIO"
    scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
    scene.render.resolution_percentage = 100
    scene.render.fps = 25
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15
    scene.frame_start, scene.frame_end = 0, args.frames - 1
    bones = rig.pose.bones
    path = camera_path(
        rng, args.case, args.frames, args.occlusion_arc, args.occlusion_radius_change
    )
    target = None
    moving = args.case in ("orbit", "spline", "occlusion", "low-texture", "dolly")
    heading_bins = list(range(24))
    for i, offset in enumerate(path):
        u = i / (args.frames - 1)
        if args.head_yaw_deg:
            bones["Head pivot"].rotation_euler.z = math.radians(
                args.head_yaw_deg * math.sin(2 * math.pi * u)
            )
        rig.location.x = u if args.case == "co-motion" else 0
        bones["Pelvis"].rotation_euler.y = (
            math.radians(20) * u if args.case == "pelvis-tilt" else 0
        )
        bones["Pelvis"].rotation_euler.z = (
            math.radians(args.turn_start + args.turn_arc * u)
            if args.case == "turn"
            else 0
        )
        bend = (
            0.6 * u
            if args.case in ("chest-bend", "chest-follow")
            else 0.1 * math.sin(4 * math.pi * u)
            if moving
            else 0
        )
        bones["Chest"].rotation_euler.x = bend
        if args.performance and moving:
            phase = 2 * math.pi * u + args.seed % 7
            rig.location.x, rig.location.y = (
                0.5 * math.sin(phase),
                0.35 * math.cos(phase),
            )
            bones["Pelvis"].rotation_euler = (
                0.04 * math.cos(phase),
                0.09 * math.sin(phase),
                0.55 * math.sin(phase),
            )

        if args.case == "occlusion" and (args.actor_yaw_offset or args.actor_yaw_sweep):
            turn_phase = min(1.0, max(0.0, (u - 0.12) / 0.76))
            bones["Pelvis"].rotation_euler.z += math.radians(
                args.actor_yaw_offset
                + args.actor_yaw_sweep * turn_phase**2 * (3 - 2 * turn_phase)
            )

        training = args.case == "training"
        if training:
            distance, azimuth, elevation = (
                rng.uniform(1.5, 5.9),
                rng.uniform(-math.pi, math.pi),
                rng.uniform(-0.22, 0.72),
            )
            offset = (
                distance * math.cos(elevation) * math.sin(azimuth),
                -distance * math.cos(elevation) * math.cos(azimuth),
                distance * math.sin(elevation),
            )
            bones["Pelvis"].rotation_euler = (
                rng.uniform(-0.12, 0.12),
                rng.uniform(-0.36, 0.36),
                rng.uniform(-0.8, 0.8),
            )
            bones["Chest"].rotation_euler.x = rng.uniform(-0.22, 0.55)
            if args.varied_training or args.balanced_heading:
                # Random world heading decouples the background from the camera-to-pelvis view.
                yaw = rng.uniform(-math.pi, math.pi)
                heading = (
                    rng.gauss(0, 0.55)
                    if rng.random() < 0.50
                    else rng.uniform(-math.pi, math.pi)
                )
                if args.balanced_heading:
                    if i % 24 == 0:
                        rng.shuffle(heading_bins)
                    heading = 2 * math.pi * (heading_bins[i % 24] + rng.random()) / 24
                    if rng.random() < 0.35:
                        bones["Chest"].rotation_euler.x = 0
                azimuth = heading + yaw
                offset = (
                    distance * math.cos(elevation) * math.sin(azimuth),
                    -distance * math.cos(elevation) * math.cos(azimuth),
                    distance * math.sin(elevation),
                )
                bones["Pelvis"].rotation_euler = (
                    rng.uniform(-0.08, 0.08),
                    rng.uniform(-0.22, 0.22),
                    yaw,
                )
                if rng.random() < 0.5:
                    bones["Pelvis"].rotation_euler.x = bones[
                        "Pelvis"
                    ].rotation_euler.y = 0
        for side, sign in (("Left", 1), ("Right", -1)):
            swing = sign * 0.37 * math.sin(4 * math.pi * u) if moving or training else 0
            if args.balanced_heading and (i // 24) % 3 == 0:
                swing = 0
            bones[side + " leg"].rotation_euler.x = swing
            bones[side + " arm"].rotation_euler.x = -swing
        if args.inclination_training:
            bones["Pelvis"].rotation_euler.x = rng.uniform(-0.37, 0.37)
            bones["Pelvis"].rotation_euler.y = rng.uniform(-0.40, 0.40)
            if i % 5 == 0:
                bones["Pelvis"].rotation_euler.x = bones["Pelvis"].rotation_euler.y = 0
        root = rig.location.copy()
        cam.location = root + Vector(offset if moving or training else (0, -3, 0.5))
        if args.case in ("ground-crossing", "ground-dolly", "ground-pivot"):
            # Both feet rest through the first second; only one of the cameras travels.
            progress = max(0.0, (u - 0.2) / 0.8)
            rig.location.x = 1.35 * progress
            for side, sign in (("Left", 1), ("Right", -1)):
                bones[side + " leg"].rotation_euler.x = sign * 0.32 * math.sin(4 * math.pi * progress)
            cam.location = (0.15, -4.5 + (1.1 * u if args.case == "ground-dolly" else 0), 1.5)
            if args.case == "ground-pivot":
                rig.location.x = 0.35 * progress
                bones["Pelvis"].rotation_euler.z = math.radians(135) * progress
        if args.case in ("pan-turn", "pan-dolly-turn"):
            rig.location.x = -0.85 + 1.7 * u
            bones["Pelvis"].rotation_euler.z = math.radians(140) * u
            travel = 0.65 * u if args.case == "pan-dolly-turn" else 0.0
            cam.location = (0.1 + travel, -4.5, 1.45)
        if blocker is not None:
            center = root.lerp(cam.location, rng.uniform(0.24, 0.62))
            lateral = Vector((-offset[1], offset[0], 0)).normalized()
            side_offset = (
                rng.uniform(-0.42, 0.42)
                if rng.random() < 0.55
                else rng.choice((-2.1, 2.1))
            )
            center += lateral * side_offset
            center.z = blocker.scale.z / 2
            blocker.location = center
            blocker.keyframe_insert(data_path="location", frame=i)
        if training:
            target = root + Vector(
                (rng.uniform(-0.17, 0.17), 0, rng.uniform(0.16, 0.62))
            )
        elif moving or args.case == "chest-follow":
            chest_tip = Vector((0, 0, 0.15)) + bones[
                "Chest"
            ].rotation_euler.to_matrix() @ Vector((0, 0, 0.43))
            aim = root + bones["Pelvis"].rotation_euler.to_matrix() @ chest_tip
            target = aim if target is None else target.lerp(aim, 0.25)
        else:
            target = root + Vector((0, 0, 0.46))
        if args.case in ("ground-crossing", "ground-dolly", "ground-pivot"):
            target = Vector((0.15, 0, 0.86))
        if args.case in ("pan-turn", "pan-dolly-turn"):
            # Same movement and pan in both shots, with an independent sideways dolly.
            aim_x = rig.location.x + travel + 0.24 * math.sin(4 * math.pi * u)
            target = Vector((aim_x, 0, 0.95))
        rotation = (target - cam.location).to_track_quat("-Z", "Y")
        if training and (
            not (args.varied_training or args.balanced_heading) or rng.random() < 0.50
        ):
            rotation @= Quaternion((0, 0, 1), rng.uniform(-0.28, 0.28))
        if args.case == "camera-roll":
            rotation @= Quaternion((0, 0, 1), 0.38 * u)
        cam.rotation_quaternion = rotation
        for obj, prop in (
            (rig, "location"),
            (cam, "location"),
            (cam, "rotation_quaternion"),
        ):
            obj.keyframe_insert(data_path=prop, frame=i)
        for bone in bones:
            bone.keyframe_insert(data_path="rotation_euler", frame=i)

    k = {
        "width": args.width,
        "height": args.height,
        "fx": args.width * 35 / 36,
        "fy": args.width * 35 / 36,
        "cx": args.width / 2,
        "cy": args.height / 2,
        "fps": 25,
    }
    frames = []
    anatomy = []
    if args.landmarks_for:
        reference = json.loads((args.landmarks_for / "truth.json").read_text())
        if (
            reference["case"] != "training"
            or reference["seed"] != args.seed
            or len(reference["frames"]) != args.frames
        ):
            raise ValueError("Training labels must match the rendered sequence")
    deps = bpy.context.evaluated_depsgraph_get()
    for i in range(args.frames):
        scene.frame_set(i)
        arm = rig.evaluated_get(deps)
        bone = arm.pose.bones["Pelvis"]
        # The rest bone basis is removed so the standard subject axes match armature space at rest.
        pelvis = (
            arm.matrix_world
            @ bone.matrix
            @ bone.bone.matrix_local.to_quaternion().inverted().to_matrix().to_4x4()
        )
        camera = cam.evaluated_get(deps).matrix_world.copy()
        full = pelvis.inverted() @ camera
        forward = pelvis.to_quaternion() @ Vector((0, -1, 0))
        yaw = math.atan2(forward.x, -forward.y)
        heading = Matrix.Translation(pelvis.translation) @ Matrix.Rotation(yaw, 4, "Z")
        probes = []
        for point in (
            (0, 0, 0),
            (0.103, 0, -0.035),
            (-0.103, 0, -0.035),
            (0, -0.08, 0.12),
        ):
            ndc = world_to_camera_view(
                scene, cam.evaluated_get(deps), pelvis @ Vector(point)
            )
            probes.append([ndc.x * args.width, (1 - ndc.y) * args.height])
        frames.append(
            {
                "frame": i,
                "t": i / 25,
                **pose(full),
                "world_pelvis": pose(pelvis),
                "world_camera": pose(camera),
                "heading_camera": pose(heading.inverted() @ camera),
                "probe_pixels": probes,
            }
        )
        if args.case in ("ground-crossing", "ground-dolly", "ground-pivot"):
            soles = []
            for name in ("Left foot", "Right foot"):
                foot = bpy.data.objects[name].evaluated_get(deps)
                surface = [foot.matrix_world @ v.co for v in foot.data.vertices]
                lowest = min(surface, key=lambda point: point.z)
                soles.append([lowest.x, lowest.y, 0.0])
            frames[-1]["world_soles_on_floor"] = soles
        if blocker is not None:
            obstacle = blocker.evaluated_get(deps)
            half = obstacle.scale * 0.5
            frames[-1]["blocker_bounds"] = [
                list(obstacle.location - half),
                list(obstacle.location + half),
            ]
        if args.landmarks_for:
            # The average of each symmetric mesh in bind space is its object origin.
            # Transform that origin with the evaluated pose bone just as the rigid skin does.
            vertices = []
            for name, bone_name in (
                ("Hips", "Pelvis"),
                ("Head", "Head pivot" if args.head_yaw_deg else "Chest"),
                ("Nose", "Head pivot" if args.head_yaw_deg else "Chest"),
                ("Left foot", "Left leg"),
                ("Right foot", "Right leg"),
            ):
                b = arm.pose.bones[bone_name]
                xyz = (
                    arm.matrix_world
                    @ b.matrix
                    @ b.bone.matrix_local.inverted()
                    @ bpy.data.objects[name].location
                )
                vertices.append(list(camera.inverted() @ xyz))
            ref = reference["frames"][i]
            for key in ("position", "quaternion", "probe_pixels"):
                np.testing.assert_allclose(frames[-1][key], ref[key], atol=1e-5)
            anatomy.append(vertices)
    if args.landmarks_for:
        (args.out / "landmarks.json").write_text(
            json.dumps(
                {
                    "truth_sha256": hashlib.sha256(
                        (args.landmarks_for / "truth.json").read_bytes()
                    ).hexdigest(),
                    "blender_camera_centers": anatomy,
                }
            )
        )
        return
    if args.save_scene:
        scene.render.filepath = "//images/#####"
        bpy.ops.wm.save_as_mainfile(filepath=str(args.out / "source.blend"))
    scene.render.filepath = str(images / "#####")
    bpy.ops.render.render(animation=True)
    paths = sorted(images.glob("*.png"))
    if len(paths) != args.frames:
        raise RuntimeError("Incomplete render")
    for path, frame in zip(paths, frames):
        frame["png_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    truth = {
        "case": args.case,
        "seed": args.seed,
        "appearance": args.appearance,
        "fps": 25,
        "intrinsics": k,
        "frames": frames,
    }
    if args.case == "occlusion":
        truth["actor_yaw_deg"] = [args.actor_yaw_offset, args.actor_yaw_sweep]
        truth["occluder_bounds"] = [
            [args.column_x - args.column_width / 2, -1.525, 0.0],
            [args.column_x + args.column_width / 2, -1.275, 2.0],
        ]
    if args.head_yaw_deg:
        truth["head_yaw_amplitude_deg"] = args.head_yaw_deg
    (args.out / "truth.json").write_text(json.dumps(truth, allow_nan=False))
    (args.out / "intrinsics.json").write_text(json.dumps(k))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--case", choices=CASES, default="spline")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--appearance", type=int, default=0, help="Seed for subject material and build"
    )
    parser.add_argument("--frames", type=int, default=125)
    parser.add_argument(
        "--head-yaw-deg",
        type=float,
        default=0,
        help="Amplitude of an independent left-right head turn over the clip",
    )
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument(
        "--performance",
        action="store_true",
        help="Vary floor spacing and add independent subject motion to moving-camera cases",
    )
    parser.add_argument(
        "--varied-training",
        action="store_true",
        help="Scatter world heading independently of the camera-to-pelvis view",
    )
    parser.add_argument(
        "--balanced-heading",
        action="store_true",
        help="Balance azimuth in independently shuffled 24-view blocks during training",
    )
    parser.add_argument(
        "--turn-start",
        type=float,
        default=0,
        help="Initial pelvis yaw in degrees for the turn control",
    )
    parser.add_argument(
        "--turn-arc",
        type=float,
        default=180,
        help="Signed yaw change in degrees for the turn control",
    )
    parser.add_argument(
        "--landmarks-for",
        type=Path,
        help="Replay a training sequence, validate its labels and export posed part centers without re-rendering",
    )
    parser.add_argument("--actor-yaw-offset", type=float, default=0.0)
    parser.add_argument("--actor-yaw-sweep", type=float, default=0.0)
    parser.add_argument("--column-width", type=float, default=0.34)
    parser.add_argument("--column-x", type=float, default=0.0)
    parser.add_argument(
        "--occlusion-arc",
        type=float,
        default=1.4,
        help="Signed horizontal camera arc in radians",
    )
    parser.add_argument(
        "--occlusion-radius-change",
        type=float,
        default=0.0,
        help="Signed difference in orbit radii in meters",
    )
    parser.add_argument("--save-scene", action="store_true")
    parser.add_argument(
        "--inclination-training",
        action="store_true",
        help="Randomize pelvis tilt, floor texture and a separate physical occluder",
    )
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if args.frames < 2 or min(args.width, args.height) < 16:
        parser.error("At least two frames and dimensions >= 16 required")
    if (
        args.balanced_heading or args.landmarks_for or args.inclination_training
    ) and args.case != "training":
        parser.error("Training-only options require --case training")
    destination = args.out.resolve()
    if destination.exists():
        parser.error(f"Output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".render-", dir=destination.parent
    ) as temporary:
        args.out = Path(temporary) / "sequence"
        generate(args)
        args.out.rename(destination)
