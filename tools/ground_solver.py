"""Independent camera-in-ground tracking. Optional subject export consumes the finished camera track."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import cv2
import numpy as np

import fixed_floor
import floor_lattice
import ground_camera as scene
import ground_fusion
from heading import matrix_quaternion, rotation
from pelvis_solver import calibration, load_model, ordered_pngs, save_result, track
from subject_track import slerp

COORDINATES = "blender_z_up_camera_to_ground_quaternion_wxyz"


def find_floor(keys, read, k, fps, spec, tile, lines):
    metric = False
    seed = None
    first = 0
    if spec and "corners" in spec:
        seed = fixed_floor.rect_plane(spec, read(0), k)
        metric = True
    else:
        # A plausible pattern in one image must also contain repeatable checker intersections.
        hop = max(1, round(0.55 * fps / scene.STRIDE))
        for j in range(0, len(keys) - 1, hop):
            a, b = read(keys[j]), read(keys[j + 1])
            hom = floor_lattice.register(a.gray, a.mask.copy(), k)
            if hom is not None and floor_lattice.carry_chart(hom, a, b, k) is not None:
                seed = fixed_floor.Plane(hom, None, "floor_lattice")
                first, metric = j, tile is not None
                break
            if tile is None:
                marked = fixed_floor.paved_plane(read(keys[j], True), k, lines)
                if marked is not None:
                    other = read(keys[j + 1], True)
                    confirmed = fixed_floor.paved_plane(other, k, lines)
                    transported = fixed_floor.transport(
                        marked, read(keys[j], True), other, k
                    )
                    if confirmed is not None and transported is not None:
                        normals = [
                            floor_lattice.floor_normal(plane.hom, k)[0]
                            for plane in (confirmed, transported)
                        ]
                        if normals[0] @ normals[1] > np.cos(np.deg2rad(4)):
                            first, seed = j, marked
                            break
            if j and tile is None:
                earlier = read(keys[j - hop], True)
                seed = fixed_floor.natural_plane(earlier, read(keys[j], True), k, lines)
                if seed is not None:
                    first = j - hop
                    break

    return first, seed, metric


def follow_floor(
    plane, previous, current, direction, motion_prior, read, k, lines, fps
):
    steps = range(previous.index + direction, current.index, direction)
    next_plane = None
    observed = (
        fixed_floor.paved_plane(current, k, lines)
        if plane.source == "pavement_vanishing_points"
        else None
    )
    up = (
        floor_lattice.floor_normal(observed.hom, k)[0] if observed is not None else None
    )
    if abs(previous.index - current.index) <= max(scene.STRIDE, round(0.4 * fps)):
        between = [read(i, True) for i in steps]
        next_plane = fixed_floor.transport(
            plane, previous, current, k, between, motion_prior, up
        )
        if next_plane is None and motion_prior is not None:
            next_plane = fixed_floor.transport(
                plane, previous, current, k, between, observed_up=up
            )
        if next_plane is None and len(between) >= 2:
            mid = len(between) // 2
            halfway = fixed_floor.transport(
                plane, previous, between[mid], k, between[:mid], motion_prior
            )
            if halfway is not None:
                next_plane = fixed_floor.transport(
                    halfway,
                    between[mid],
                    current,
                    k,
                    between[mid + 1 :],
                    motion_prior,
                    up,
                )
    if next_plane is not None and observed is not None:
        tracked_up = floor_lattice.floor_normal(next_plane.hom, k)[0]
        if up @ tracked_up > np.cos(np.deg2rad(6)):
            pixels = floor_lattice.transform(observed.hom, observed.region)
            next_plane.region = floor_lattice.transform(
                np.linalg.inv(next_plane.hom), pixels
            )
    return next_plane


def solve(paths, raw, spec=None, progress=False):
    start = process_time()
    params, k = calibration(raw)
    n, fps = len(paths), params["fps"]
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    views = fixed_floor.Views(paths, params, k)
    read = lru_cache(maxsize=12)(views.read)
    keys = sorted(set(range(0, n, scene.STRIDE)) | {n - 1})
    tile = (spec or {}).get("tile_size_m")
    if tile is not None and (not np.isfinite(tile) or tile <= 0):
        raise ValueError("invalid_ground_calibration")
    k = views.k
    lines = cv2.createLineSegmentDetector()
    first, seed, metric = find_floor(keys, read, k, fps, spec, tile, lines)

    positions, quats = [None] * n, [None] * n
    status = ["missing"] * n
    fixed_keys = set()
    measured = {}
    anchor = None
    reasons = []
    if seed:
        mask_people = seed.source != "floor_lattice"
        ref = read(keys[first], mask_people)
        fixed_keys.add(ref.index)
        measured[ref.index] = fixed_floor.camera_pose(seed, k)
        for direction in (-1, 1):
            previous, plane = ref, seed
            motion_prior = None
            for j in range(
                first + direction, -1 if direction < 0 else len(keys), direction
            ):
                current = read(keys[j], mask_people)
                if scene.fixed_background(ref, current):
                    next_plane = seed
                    fixed_keys.add(current.index)
                elif seed.source != "floor_lattice":
                    # Short optical-flow steps disambiguate repeating pavement. Never
                    # relocalize on a distant, similar-looking tile after losing the chart.
                    next_plane = follow_floor(
                        plane,
                        previous,
                        current,
                        direction,
                        motion_prior,
                        read,
                        k,
                        lines,
                        fps,
                    )
                else:
                    next_plane = (
                        fixed_floor.transport(plane, previous, current, k)
                        if plane is not None
                        else None
                    )
                    if (
                        next_plane is None
                        and abs(current.index - ref.index) <= 2 * scene.STRIDE
                    ):
                        next_plane = fixed_floor.transport(seed, ref, current, k)
                if next_plane is not None:
                    measured[current.index] = fixed_floor.camera_pose(next_plane, k)
                if next_plane is not None:
                    if plane is not None:
                        motion_prior = (
                            next_plane.hom @ np.linalg.inv(plane.hom),
                            abs(current.index - previous.index),
                        )
                    previous, plane = current, next_plane
                elif seed.source == "floor_lattice":
                    previous, plane = current, None
                if progress and j % 20 == 0:
                    print(
                        "CAMERA_PROGRESS "
                        + json.dumps(
                            {
                                "phase": "tracking",
                                "percent": int(100 * (len(measured) / len(keys))),
                            }
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
        # A crossing actor can cover many high-contrast corners of the reference.
        # Require distributed unchanged patches over the entire shot to confirm a lock.
        if len(fixed_keys) != len(keys):
            # The calibration image may have a person over the most useful
            # corners. Each alternative must independently match the entire
            # shot, including the original anchor. Never chain static votes.
            probes = list(dict.fromkeys([keys[0], keys[-1], *keys]))
            for reference_i in dict.fromkeys([ref.index, keys[len(keys) // 2], keys[-1]]):
                reference = read(reference_i, mask_people)
                def same_view(i):
                    if reference_i == ref.index and i in fixed_keys:
                        return True
                    current = read(i, mask_people)
                    return scene.fixed_background(reference, current) or (
                        fixed_floor.distributed_static_support(reference, current)
                    )
                if all(same_view(i) for i in probes):
                    fixed_keys = set(keys)
                    measured = dict.fromkeys(keys, measured[ref.index])
                    break
        anchor_i = min(measured)
        center, attitude = measured[anchor_i]
        axes = scene.horizontal_axes(attitude)
        if np.linalg.norm(axes[0]) < 0.9:
            # A nadir camera has no horizontal forward direction. Its right axis fixes yaw.
            right = scene.unit(np.r_[attitude[:2, 0], 0])
            axes = np.stack((right, np.cross([0, 0, 1], right), [0, 0, 1]))
            horizontal = "camera_right_projected_to_horizontal"
        else:
            horizontal = "camera_forward_projected_to_horizontal"
        origin = np.r_[center[:2], 0.0]
        scale = float(tile) if metric and seed.source == "floor_lattice" else 1.0
        anchor = {
            "frame": anchor_i,
            "registration_frame": ref.index,
            "origin": "camera_projection_on_fixed_floor",
            "up": "registered_floor_normal",
            "horizontal_facing": horizontal,
        }
        poses = {
            i: (i, axes @ (p - origin) * scale, axes @ r)
            for i, (p, r) in measured.items()
        }
        for i in poses:
            _, p, r = poses[i]
            positions[i], quats[i] = (
                p.tolist(),
                matrix_quaternion(r @ scene.AXES).tolist(),
            )
            status[i] = "observed"
        for lo, hi in zip(keys, keys[1:]):
            if lo not in poses or hi not in poses or hi - lo < 2:
                continue
            p, q = scene.interpolate(
                [(0, *poses[lo][1:]), (hi - lo, *poses[hi][1:])], hi - lo + 1
            )
            positions[lo + 1 : hi], quats[lo + 1 : hi] = p[1:-1], q[1:-1]
            status[lo + 1 : hi] = ["interpolated"] * (hi - lo - 1)
        prior = None
        for i, q in enumerate(quats):
            if q is not None and prior is not None and np.dot(q, prior) < 0:
                q = quats[i] = [-v for v in q]
            prior = q
    valid = [p is not None for p in positions]
    available = any(a and b for a, b in zip(valid, valid[1:]))
    if not available:
        positions, quats, valid, status = (
            [None] * n,
            [None] * n,
            [False] * n,
            ["missing"] * n,
        )
        anchor = None
        reasons.append("ground_support_insufficient")
    warnings = []
    if raw.get("estimated"):
        warnings.append("estimated_intrinsics")
    if available and not metric:
        warnings.append("relative_scale")
    if available and not all(valid):
        warnings.append("background_gaps")
    state = "unobservable"
    if available:
        base = np.array(positions[anchor_i])
        excursion = max(
            np.linalg.norm(np.asarray(p) - base) for p in positions if p is not None
        )
        if len(fixed_keys) == len(keys):
            state = "stationary"
        elif excursion < 0.035 * base[2]:
            # Small changes of centre can be below the resolution of the floor.
            # Preserve the measured poses and avoid claiming exactly zero translation.
            state = "translation_unresolved"
        else:
            state = "metric_translation" if metric else "relative_scale"
    diagnostics = {
        "camera_state": state,
        "confidence": "general" if metric and available else "low",
        "ground_registered": available,
        "ground_coverage": len(measured) / len(keys),
        "metric_coverage": sum(valid) / n if metric else 0.0,
        "pose_coverage": sum(valid) / n,
        "warnings": warnings,
    }
    cpu_ms = 1000 * (process_time() - start) / n
    diagnostics["latency_ms"] = cpu_ms
    world = {
        "coordinate_system": "blender_z_up_camera_to_world_quaternion_wxyz",
        "unit": "m" if metric and available else "relative",
        "scale_s": scale if available and metric else None,
        "status": "observable" if available else "unobservable",
        "motion_state": state,
        "ground_source": seed.source if available else None,
        "frame0_anchor": anchor,
        "camera_positions": positions if available else None,
        "camera_quaternions": quats if available else None,
        "camera_valid": valid,
        "subject_positions": None,
        "reason_codes": reasons,
        "diagnostics": diagnostics,
    }
    return {
        "version": 2,
        "coordinate_system": COORDINATES,
        "primary_output": "fixed_ground",
        "reference_frame": "fixed_ground",
        "unit": world["unit"],
        "fps": fps,
        "intrinsics": {**params, "estimated": raw.get("estimated", False)},
        "world": world,
        "frames": [
            {
                "frame": i,
                "t": i / fps,
                "position": positions[i],
                "quaternion": quats[i],
                "observation": status[i],
            }
            for i in range(n)
        ],
        "diagnostics": {
            "variant": "fixed_ground",
            "latency_ms": cpu_ms,
            "pose_coverage": sum(valid) / n,
            "scale_source": seed.source if available and metric else None,
        },
    }


def refine_subject_on_floor(images, primary, data, raw):
    """Use the finished floor poses as observations; never re-estimate the camera from the actor."""
    world = primary.get("world", {})
    counts = {"ground_depth_frames": 0, "ground_heading_frames": 0}
    source = world.get("ground_source")
    if not source or (source != "floor_lattice" and primary["unit"] != "m"):
        return counts
    frames, cameras = data["frames"], primary["frames"]
    params, k = calibration(raw)
    paths = ordered_pngs(images)
    if source != "floor_lattice":
        counts["ground_depth_frames"] = ground_fusion.refine_metric_feet(
            paths, frames, cameras, k, data["fps"], scene.STRIDE, load_model
        )
        return counts
    height = data["subject_height_m"]
    size = np.array([params["width"], params["height"]])
    small = np.maximum(16, np.rint(size * min(1, 360 / max(size)))).astype(int)
    small_k = np.diag([*(small / size), 1]) @ k
    for lo, end in ground_fusion.intervals(world["camera_valid"]):
        poses, contacts = [], {}
        for i in sorted(set(range(lo, end, scene.STRIDE)) | {end - 1}):
            camera, frame = cameras[i], frames[i]
            center = np.asarray(camera["position"])
            optical = rotation(camera["quaternion"]) @ scene.AXES
            poses.append((i, center, optical))
            if frame.get("occlusion_bridged") or not (
                frame["observation"] in ("observed", "recovered") or frame.get("sole_search_hint")
            ):
                continue
            hip = scene.AXES @ ground_fusion.hip_in_camera(frame)
            if hip[2] <= 0.1:
                continue
            color = cv2.resize(cv2.imread(str(paths[i])), tuple(small), interpolation=cv2.INTER_AREA)
            soles = floor_lattice.sole_pair(color, center, optical, small_k, hip, height)
            if soles is not None:
                contacts[i] = soles
        pair = scene.contact_window(poses, contacts, data["fps"])
        if pair is None:
            continue
        if primary["unit"] == "m":
            # A measured tile already sets the scale. The standing-window scale
            # is an anthropometric estimate only for an otherwise unscaled chart.
            pair = (*pair[:3], 1.0)
        corrected = ground_fusion.refine_contacts(
            paths, frames, k, poses, contacts, pair, data["fps"], scene.STRIDE, load_model
        )
        for key in counts:
            counts[key] += corrected[key]
    return counts


def subject_export(images, raw, primary, progress):
    if primary.get("coordinate_system") != COORDINATES:
        raise ValueError("Expected fixed-ground trajectory")
    data = track(images, raw, "anatomical", progress)
    frames, cameras = data["frames"], primary["frames"]
    if len(frames) != len(cameras) or primary["fps"] != data["fps"]:
        raise ValueError("Ground and subject timelines differ")
    quats = [f["quaternion"] for f in cameras]
    ground_fusion.fill_foreground_headings(frames, quats)
    ground_fusion.stabilize(frames, quats, data["fps"])
    data.setdefault("diagnostics", {})["floor_contact"] = refine_subject_on_floor(
        images, primary, data, raw
    )
    for f, camera in zip(frames, cameras):
        f.pop("coarse_mask_center_cv", None)
        f["pelvis_in_ground"] = None
        f["relative_pose_source"] = "camera_space_subject_estimate"
        if camera["position"] is None or primary["unit"] != "m":
            continue
        # T_GP = T_GC inverse(T_PC). The observed pelvis depth is in metres.
        camera_r, relative = rotation(camera["quaternion"]), rotation(f["quaternion"])
        pelvis_r = camera_r @ relative.T
        pelvis_p = camera["position"] - pelvis_r @ f["position"]
        f["pelvis_in_ground"] = {
            "position": pelvis_p.tolist(),
            "quaternion": matrix_quaternion(pelvis_r).tolist(),
        }
    # Bridge brief occlusions in the common metric frame using both visible ends.
    # A camera moving while the person is hidden should still change T_PC.
    for lo, end in ground_fusion.intervals(
        [f["pelvis_in_ground"] is not None for f in frames]
    ):
        observed = [
            i
            for i in range(lo, end)
            if frames[i].get("observation") in ("observed", "recovered")
            and not frames[i].get("occlusion_bridged")
        ]
        for a, b in zip(observed, observed[1:]):
            if not 1 < b - a <= 0.4 * data["fps"]:
                continue
            start, finish = (frames[i]["pelvis_in_ground"] for i in (a, b))
            for i in range(a + 1, b):
                t = (i - a) / (b - a)
                frames[i]["pelvis_in_ground"] = {
                    "position": (
                        (1 - t) * np.asarray(start["position"])
                        + t * np.asarray(finish["position"])
                    ).tolist(),
                    "quaternion": slerp(
                        np.array(start["quaternion"]), np.array(finish["quaternion"]), t
                    ).tolist(),
                    "observation": "interpolated",
                }
    for f, camera in zip(frames, cameras):
        pelvis = f["pelvis_in_ground"]
        if pelvis is None:
            continue
        pelvis.setdefault("observation", f.get("observation", "estimated"))
        pelvis_r = rotation(pelvis["quaternion"])
        f["position"] = (
            pelvis_r.T @ (np.asarray(camera["position"]) - pelvis["position"])
        ).tolist()
        f["quaternion"] = matrix_quaternion(
            pelvis_r.T @ rotation(camera["quaternion"])
        ).tolist()
        f["relative_pose_source"] = "common_metric_ground"
    prior = None
    for f in frames:
        q = f["quaternion"]
        if prior is not None and np.dot(q, prior) < 0:
            q = f["quaternion"] = [-v for v in q]
        prior = q
    data["primary_output"] = "subject_relative"
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--intrinsics", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--ground-calibration", type=Path)
    p.add_argument("--subject-from", type=Path)
    p.add_argument("--progress", action="store_true")
    args = p.parse_args()
    start = perf_counter()
    raw = json.loads(args.intrinsics.read_text())
    if args.subject_from and args.subject_from.resolve() == args.out.resolve():
        p.error("--subject-from and --out must point to different files")
    if args.subject_from:
        result = subject_export(
            args.images, raw, json.loads(args.subject_from.read_text()), args.progress
        )
    else:
        spec = (
            json.loads(args.ground_calibration.read_text())
            if args.ground_calibration
            else None
        )
        result = solve(ordered_pngs(args.images), raw, spec, args.progress)
    save_result(args.out, result)
    print(
        json.dumps(
            {
                "frames": len(result["frames"]),
                "input_to_output_ms": 1000
                * (perf_counter() - start)
                / len(result["frames"]),
            }
        )
    )


if __name__ == "__main__":
    main()
