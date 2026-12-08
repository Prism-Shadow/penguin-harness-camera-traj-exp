"""Offline calibrated RGB to camera-in-pelvis tracking."""

import argparse
import base64
import itertools
import json
import lzma
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from time import perf_counter, process_time

import background_motion
import body_evidence
import cv2
import edge_pass
import ground_fusion
import head_view
import heading
import human_heading
import inclination
import numpy as np
import registered_subject
import scene_vertical
import stationary_root
import subject_track
from body_view import body_crop, decode_view
from heading import matrix_quaternion as quaternion
from pose_crop import JOINTS, MIRROR, REFERENCE_HEIGHT, pose_patch

COORDINATES = "blender_z_up_camera_to_subject_root_quaternion_wxyz"
CV_FROM_BLENDER = np.diag(heading.CV_AXES)


def calibration(raw):
    values = {key: raw[key] for key in ("width", "height", "fx", "fy", "cx", "cy")}
    values["fps"] = raw.get("fps", 25)
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values.values()):
        raise ValueError("Camera parameters must be finite numbers")
    w, h = values["width"], values["height"]
    if (
        type(w) is not int
        or type(h) is not int
        or min(w, h) < 16
        or w * h > 3840 * 2160
        or min(values["fx"], values["fy"]) <= 0
        or not 1 <= values["fps"] <= 240
        or not 0 <= values["cx"] <= w
        or not 0 <= values["cy"] <= h
    ):
        raise ValueError("Invalid camera intrinsics")
    k = np.array(
        [
            [values["fx"], 0.0, values["cx"]],
            [0.0, values["fy"], values["cy"]],
            [0.0, 0.0, 1.0],
        ]
    )
    return values, k


def solve_landmarks(pixels, points, k):
    """Return Blender camera-to-pelvis and median reprojection error in pixels."""
    if len(points) < 4:
        return None
    ok, vector, t = cv2.solvePnP(points, pixels, k, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    r = cv2.Rodrigues(vector)[0]
    if (points @ r.T + t.ravel())[:, 2].min() <= 0.05:
        return None
    projected = cv2.projectPoints(points, vector, t, k, None)[0][:, 0]
    error = float(np.median(np.linalg.norm(pixels - projected, axis=1)))
    return -r.T @ t.ravel(), r.T @ CV_FROM_BLENDER, error


def load_model(variant):
    name = {
        "detail": "body-detail.onnx.b64",
        "heading-model": "pelvis-heading.onnx.b64",
        "head-locate": "head-locate.onnx.b64",
        "person-detector": "person_detection_mediapipe_2023mar_int8bq.onnx.xz.b64",
        "human-landmarks": "pose_estimation_mediapipe_2023mar_int8bq.onnx.xz.b64",
        "head-face": "head-face.onnx.b64",
        "inclination-model": "pelvis-inclination.onnx.b64",
        "parts-model": "pelvis-parts.onnx.b64",
        "body": "body-view.onnx.b64",
        "temporal": "body-view.onnx.b64",
        "background": "body-view.onnx.b64",
    }.get(variant, "pelvis-landmarks-review.onnx.b64")
    source = Path(__file__).with_name("weights") / name
    decoded = base64.b64decode(source.read_bytes())
    if name.endswith(".xz.b64"):
        decoded = lzma.decompress(decoded)
    weights = np.frombuffer(decoded, np.uint8)
    net = cv2.dnn.readNetFromONNX(weights)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def observe(image, k, net, variant):
    if variant in ("body", "temporal", "background", "detail"):
        crop = body_crop(image, k, detail=variant == "detail")
        if np.ptp(crop[0]) < 4:
            return None
        net.setInput(crop.astype(np.float32)[None] / 255.0 - 0.5)
        out = net.forward().ravel()
        if out[9] < 0:
            return None
        pose = decode_view(out)
        return (*pose, None) if pose is not None else None
    blob = pose_patch(image, k).astype(np.float32)[None] / 255.0 - 0.5
    if np.ptp(blob) < 0.015:
        return None
    net.setInput(blob)
    out = net.forward().ravel()
    rays = out[: len(JOINTS) * 2].reshape(-1, 2)
    if variant == "mirror":
        net.setInput(np.ascontiguousarray(blob[:, :, :, ::-1]))
        flipped = net.forward().ravel()[: rays.size].reshape(-1, 2)[MIRROR]
        flipped[:, 0] *= -1
        rays = (rays + flipped) / 2
    pixels = np.ascontiguousarray(rays * k.diagonal()[:2] + k[:2, 2])
    # Feet move independently of the root. Only the baseline fits them as rigid points.
    ids = np.arange(len(JOINTS)) if variant in ("single", "mirror") else np.arange(9)
    visible = (pixels[ids] >= 0).all(axis=1) & (pixels[ids] < image.shape[1::-1]).all(
        axis=1
    )
    ids = ids[visible]
    if len(ids) < 5:
        return None
    estimate = solve_landmarks(pixels[ids], JOINTS[ids], k)
    if estimate is None:
        return None
    position, rotation, error = estimate
    if not 0.4 < np.linalg.norm(position) < 12 or error > 0.055 * k[0, 0]:
        return None
    return position, rotation, error


def ordered_pngs(directory):
    paths = [
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".png"
    ]

    def natural_key(p):
        return [
            int(s) if i % 2 else s.casefold()
            for i, s in enumerate(re.split(r"(\d+)", p.name))
        ]

    paths.sort(key=lambda p: (natural_key(p), p.name))
    if len(paths) < 2:
        raise ValueError("At least two PNG frames required")
    return paths


def fill_gaps(frames):
    measured = [i for i, frame in enumerate(frames) if frame["position"] is not None]
    if not measured:
        raise ValueError("No usable body pose in the sequence")
    # Interpolate on SO(3) within gaps; hold the nearest observation outside them.
    for index in range(1, len(measured)):
        a, b = measured[index - 1 : index + 1]
        if np.dot(frames[a]["quaternion"], frames[b]["quaternion"]) < 0:
            frames[b]["quaternion"] = (-np.array(frames[b]["quaternion"])).tolist()
    left = 0
    for i, f in enumerate(frames):
        if f["position"] is not None:
            continue
        while left + 1 < len(measured) and measured[left + 1] < i:
            left += 1
        a = measured[left]
        b = measured[min(left + 1, len(measured) - 1)]
        weight = float(np.clip((i - a) / max(1, b - a), 0, 1))
        qa, qb = map(np.array, (frames[a]["quaternion"], frames[b]["quaternion"]))
        angle = math.acos(float(np.clip(qa @ qb, -1, 1)))
        if angle > 1e-6:
            q = (
                math.sin((1 - weight) * angle) * qa + math.sin(weight * angle) * qb
            ) / math.sin(angle)
        else:
            q = qa
        f["quaternion"] = q.tolist()
        f["position"] = (
            (1 - weight) * np.array(frames[a]["position"])
            + weight * np.array(frames[b]["position"])
        ).tolist()


def smooth_track(frames, fps):
    positions = np.array([f["position"] for f in frames])
    quats = np.array([f["quaternion"] for f in frames])
    # Symmetric window uses the supplied offline sequence without adding a phase delay.
    radius = max(1, min(5, round(0.08 * fps)))
    for i, f in enumerate(frames):
        indices = np.arange(max(0, i - radius), min(len(frames), i + radius + 1))
        weights = (radius + 1 - abs(indices - i)).astype(float)
        local = quats[indices].copy()
        local[(local @ quats[i]) < 0] *= -1
        q = np.average(local, axis=0, weights=weights)
        f["position"] = np.average(positions[indices], axis=0, weights=weights).tolist()
        f["quaternion"] = (q / np.linalg.norm(q)).tolist()


def smooth_rigid(frames, fps):
    """Filter attitude independently from the pelvis ray and range in camera space."""
    q = np.array([f["quaternion"] for f in frames])
    p = np.array([f["position"] for f in frames])

    centers = np.stack([heading.rotation(qi).T @ pi for qi, pi in zip(q, p)])
    radius = max(2, min(24, round(0.44 * fps)))
    previous = None
    for i, f in enumerate(frames):
        ids = np.arange(max(0, i - radius), min(len(frames), i + radius + 1))
        weights = np.exp(-0.5 * ((ids - i) / (0.62 * radius)) ** 2)
        local = q[ids]
        # The dominant eigenvector of sum(q q^T) is invariant to quaternion sign.
        _, vectors = np.linalg.eigh(local.T @ (weights[:, None] * local))
        orientation = vectors[:, -1]
        if previous is not None and previous @ orientation < 0:
            orientation *= -1
        previous = orientation
        center = np.median(centers[ids], axis=0)
        f["quaternion"] = orientation.tolist()
        f["position"] = (heading.rotation(orientation) @ center).tolist()


def track(images, raw, variant, progress=False):
    started = perf_counter()
    cpu = process_time()
    params, k = calibration(raw)
    paths = ordered_pngs(images)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if variant == "anatomical":
        edge = edge_pass.solve(paths, params, k, lambda: load_model("human-landmarks"))
        if edge is not None:
            frames, elapsed, decode = edge
            observed = sum(f["subject_root_observed"] for f in frames)
            diagnostics = {
                "azimuth_support_source": "foreground_guided_torso_landmarks",
                "subject_root_observations": observed,
                "anatomical_heading_observations": observed,
                "background_motion": "stationary",
                "background_coverage": 0.0,
                "background_residual_px": None,
            }
            if progress:
                print(
                    'CAMERA_PROGRESS {"phase":"tracking","percent":100}',
                    file=sys.stderr,
                )
            return trajectory_result(
                frames,
                params,
                raw,
                variant,
                diagnostics,
                observed,
                started,
                cpu,
                elapsed,
                decode,
            )
        size = np.array([params["width"], params["height"]])
        detail = None

        def estimate_hip(image):
            nonlocal detail
            if detail is None:
                detail = load_model("detail")
            estimate = observe(image, k, detail, "detail")
            if estimate is None:
                return None
            p, r, _ = estimate
            ray = -heading.CV_AXES * (r.T @ p)
            return ray[:2] / ray[2] * k.diagonal()[:2] + k[:2, 2]

        elapsed = np.zeros(len(paths))
        decode = np.zeros(len(paths))
        moving = registered_subject.find_track(
            paths,
            k,
            size,
            params["fps"],
            estimate_hip,
            lambda: load_model("human-landmarks"),
            elapsed,
            decode,
        )
        if moving:
            # A separately detected person has priority over an alternative moving region.
            human_check = human_heading.HumanHeading(
                load_model("person-detector"), load_model("human-landmarks")
            )
            checks = np.linspace(0, len(moving) - 1, 3).round().astype(int)
            confirmed = 0
            for j in checks:
                i, subject = moving[j]
                started_check = perf_counter()
                image = cv2.imread(str(paths[i]))
                decode[i] += perf_counter() - started_check
                candidates = subject_track.candidates(image, k, human_check)
                elapsed[i] += perf_counter() - started_check
                distances = [
                    np.linalg.norm(o.hip - subject.hip) / max(o.span, subject.span)
                    for o in candidates
                ]
                if any(d > 1.5 for d in distances):
                    moving = []
                    break
                if distances and min(distances) < 0.5:
                    confirmed += 1
            if confirmed >= 2:
                # The standard tracker already locates the same person in wide views.
                moving = []
        if moving:
            # A constant prior is needed if the hips track well but no heading
            # is corroborated in time. Quaternion signs do not affect this mean.
            raw_angles = np.stack(
                [o.orientation for _, o in moving if o.orientation is not None]
            )
            initial = np.linalg.eigh(raw_angles.T @ raw_angles)[1][:, -1]
            first = moving[0][1]
            center = np.r_[(first.hip - k[:2, 2]) / k.diagonal()[:2], 1.0] * first.depth
            position = -heading.rotation(initial) @ (heading.CV_AXES * center)
            frames = [
                {
                    "frame": i,
                    "t": i / params["fps"],
                    "position": position.tolist(),
                    "quaternion": initial.tolist(),
                }
                for i in range(len(paths))
            ]
            observed = registered_subject.refine(frames, moving, k, size, params["fps"])
            diagnostics = {
                "azimuth_support_source": "registered_foreground_torso_landmarks",
                "subject_root_observations": observed,
                "registered_foreground_observations": observed,
                "anatomical_heading_observations": sum(
                    f["anatomical_heading_observed"] for f in frames
                ),
                "background_coverage": 0.0,
                "background_residual_px": None,
            }
            if progress:
                print(
                    'CAMERA_PROGRESS {"phase":"tracking","percent":100}',
                    file=sys.stderr,
                )
            return trajectory_result(
                frames,
                params,
                raw,
                variant,
                diagnostics,
                observed,
                started,
                cpu,
                elapsed,
                decode,
            )
    head_mode = variant in (
        "anatomical",
        "headvote",
        "relocate",
        "reacquire",
        "sequence",
    )
    geometry_mode = "arcs" if head_mode else variant
    vertical = geometry_mode in (
        "inclination",
        "recovery",
        "verticals",
        "anchors",
        "guarded",
        "arcs",
        "visibility",
        "crossing",
    )
    base_mode = "motion" if vertical else variant
    directional = base_mode in (
        "heading",
        "metric",
        "axis",
        "facing",
        "landmarks",
        "lean",
        "motion",
    )
    body_variant = "detail" if directional else variant
    net = detail if variant == "anatomical" and detail is not None else load_model(body_variant)
    heading_net = load_model("heading-model") if directional else None
    parts_net = (
        load_model("parts-model")
        if base_mode in ("facing", "landmarks", "lean", "motion")
        else None
    )
    vertical_net = load_model("inclination-model") if vertical else None
    locator = load_model("head-locate") if head_mode else None
    face = (
        load_model("head-face")
        if variant in ("anatomical", "headvote", "reacquire", "sequence")
        else None
    )
    human = None
    anatomical_angles = np.full(len(paths), np.nan)
    hip_axes = np.full((len(paths), 3), np.nan) if variant == "anatomical" else None
    subject_samples = []
    paired_torsos = {}
    hip_track = {}
    search_targets = {}
    displaced_tracks = []
    head_support = np.zeros(len(paths))
    localized = np.zeros(len(paths), dtype=bool)
    guard_frames = round(0.45 * params["fps"])
    last_localized = -guard_frames - 1
    head_measurements = []
    vertical_outputs = []
    gravity_samples = []
    detector = (
        cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE)
        if geometry_mode in ("verticals", "anchors", "arcs", "visibility", "crossing")
        else None
    )
    observations = []
    stationary = (
        stationary_root.HeadMotionIntervals(params["fps"])
        if variant == "anatomical"
        else None
    )
    part_logits = {}
    part_outputs = ["heatmaps", "visibility", "facing", "depth_offsets"]
    if variant == "anatomical":
        part_outputs.append("body_azimuth_logits")
    frames, elapsed, decode = [], [], []
    observed = 0
    previous_scene = previous_rotation = None
    background_errors = []
    scan_percent = 75 if variant == "anatomical" else 100
    for i, path in enumerate(paths):
        begin = perf_counter()
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        decode.append(perf_counter() - begin)
        if img is None or img.shape[:2] != (params["height"], params["width"]):
            raise ValueError(f"Invalid or incorrectly sized PNG: {path.name}")
        if vertical_net is not None:
            vertical_net.setInput(
                inclination.view_input(inclination.calibrated_views(img, k))[None]
            )
            result = vertical_net.forward().ravel()
            vertical_outputs.append(result)
            if head_mode:
                up = inclination.normalize_rows(result[:3] + result[3:6])
                head_measurements.append(
                    head_view.evidence(
                        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                        k,
                        locator,
                        face,
                        heading_net
                        if variant in ("relocate", "reacquire", "sequence")
                        else None,
                        up,
                    )
                )
            if detector is not None:
                normal = None
                if i % max(1, round(params["fps"] * 0.12)) == 0:
                    lines = scene_vertical.vertical_lines(
                        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), k, detector
                    )
                    normal = scene_vertical.vertical_estimate(
                        lines, inclination.normalize_rows(result[:3])
                    )
                gravity_samples.append(normal)
        estimate = observe(img, k, net, body_variant)
        if directional:
            observation = None
            if estimate is not None:
                p, r, _ = estimate
                parts, center, axes = heading.body_parts(img, k, p, r)
                local = heading.model_input(parts)[None]
                heading_net.setInput(local)
                scores = heading_net.forward().ravel()
                evidence = None
                if parts_net is not None:
                    parts_net.setInput(local[:, :3])
                    outputs = parts_net.forward(part_outputs)
                    evidence = body_evidence.decode(outputs[:4])
                    if variant == "anatomical":
                        part_logits[i] = outputs[4].ravel()
                observation = heading.HeadingObservation(
                    scores,
                    center,
                    axes,
                    r[2] * heading.CV_AXES,
                    evidence,
                )
            observations.append(observation)
            if stationary is not None:
                stationary.observe(i, img, k, observation if result[7] <= 0 else None)
        if variant == "background":
            scene = background_motion.sample(img, k, estimate)
            if (
                previous_scene is not None
                and previous_rotation is not None
                and estimate is not None
            ):
                motion = background_motion.measure(previous_scene, scene)
                if motion is not None:
                    relative, residual = motion
                    p, r, error = estimate
                    proposal = previous_rotation @ relative
                    delta = cv2.Rodrigues(r.T @ proposal)[0]
                    if np.linalg.norm(delta) < 0.20:
                        estimate = p, r @ cv2.Rodrigues(0.35 * delta)[0], error
                        background_errors.append(residual)
            previous_scene = scene
            previous_rotation = estimate[1] if estimate is not None else None
        if variant == "anatomical":
            _, concentration, prob = head_measurements[-1]
            head_support[i] = head_view.direction_quality(concentration, prob)
            localized[i] = (
                observation is not None
                and head_support[i] > 0.65
                and heading.part_support(observation.parts.support) > 0.90
            )
            if localized[i]:
                last_localized = i
            if i - last_localized > guard_frames:
                if i % max(1, round(params["fps"] / 6)) == 0:
                    if human is None:
                        human = human_heading.HumanHeading(
                            load_model("person-detector"), load_model("human-landmarks")
                        )
                    subject_samples.append((i, subject_track.candidates(img, k, human)))
                if i % max(1, round(params["fps"] / 25)) == 0:
                    target = k[:2, 2]
                    if estimate is not None:
                        target = center[:2] / center[2] * k.diagonal()[:2] + target
                    search_targets[i] = target
        f = {
            "frame": i,
            "t": i / params["fps"],
            "position": None,
            "quaternion": None,
            "observation": "predicted",
        }
        if estimate is not None:
            p, r, error = estimate
            recovered = i > 0 and frames[-1]["position"] is None
            observed += 1
            f.update(
                position=p.tolist(),
                quaternion=quaternion(r).tolist(),
                reprojection_px=error,
                observation="recovered" if recovered else "observed",
            )
        frames.append(f)
        elapsed.append(perf_counter() - begin)
        if progress and (i % 10 == 0 or i + 1 == len(paths)):
            print(
                "CAMERA_PROGRESS "
                + json.dumps(
                    {
                        "phase": "tracking",
                        "percent": round(scan_percent * (i + 1) / len(paths)),
                    }
                ),
                file=sys.stderr,
            )
    independent = []
    independent_edges = []
    independent_joined = False
    if not observed and subject_samples:
        # A person can pass entirely outside the calibrated central crops.
        track = subject_track.associate(subject_samples, params["fps"])
        joined = subject_track.reconnect_track(
            subject_samples, track, params["fps"], paths
        )
        independent_joined = bool(joined)
        track = joined or track
        if len(track) >= 5 and any(obs.orientation is not None for _, obs in track):
            edges = subject_track.translation_edges(track, k, params["fps"], paths)
            if edges or independent_joined:
                independent = track
                independent_edges = edges
                for i, obs in track:
                    if obs.orientation is None:
                        continue
                    center = (
                        np.r_[(obs.hip - k[:2, 2]) / k.diagonal()[:2], 1] * obs.depth
                    )
                    frames[i]["quaternion"] = obs.orientation.tolist()
                    frames[i]["position"] = (
                        -heading.rotation(obs.orientation) @ (heading.CV_AXES * center)
                    ).tolist()
                    frames[i]["observation"] = "observed"
    fill_gaps(frames)
    if body_variant in ("stable", "detail"):
        smooth_rigid(frames, params["fps"])
    elif variant in ("temporal", "background"):
        smooth_track(frames, params["fps"])
    if variant == "visibility":
        observations = inclination.clear_observations(
            observations, vertical_outputs, params["fps"]
        )
    if variant == "anatomical":
        # A well localized body plus a confident independent head brackets short
        # occlusions. Keep that solution through the existing occlusion guard.
        kernel = np.ones(2 * guard_frames + 1, dtype=np.uint8)
        protected = (
            cv2.dilate(localized.astype(np.uint8).reshape(1, -1), kernel[None, :])
            .ravel()
            .astype(bool)
        )
        # Discover the principal displaced subject separately in each unguarded run.
        # Otherwise use the existing mirrored anatomical observations for that run.
        changes = np.flatnonzero(np.diff(np.r_[False, ~protected, False]))
        size = np.array([params["width"], params["height"]])
        for start, stop in changes.reshape(-1, 2):
            samples = [
                (i, candidates)
                for i, candidates in subject_samples
                if start <= i < stop
            ]
            if independent:
                track, reconnected = independent, independent_joined
            else:
                primary = subject_track.associate(samples, params["fps"])
                joined = subject_track.reconnect_track(
                    samples, primary, params["fps"], paths
                )
                track = subject_track.displaced_track(
                    frames, samples, k, params["fps"], joined or primary
                )
                reconnected = bool(joined) and any(
                    b - a > 0.65 * params["fps"]
                    for (a, _), (b, _) in itertools.pairwise(track)
                )
                if joined and not track:
                    track = subject_track.displaced_track(
                        frames, samples, k, params["fps"], primary
                    )
            covered = range(0)
            guided = {}
            if track:
                first, last = subject_track.support_interval(
                    track, params["fps"], size, start, stop
                )
                edges = independent_edges or subject_track.translation_edges(
                    track, k, params["fps"], paths
                )
                if reconnected:
                    # Only extend a joined track beyond its last measured hips with visual support.
                    first, last = track[0][0], track[-1][0]
                    if start == 0 and subject_track.supported_tail(
                        track[::-1], start, params["fps"], size, paths
                    ):
                        first = start
                    if stop == len(frames) and subject_track.supported_tail(
                        track, stop - 1, params["fps"], size, paths
                    ):
                        last = stop - 1
                displaced_tracks.append((track, edges, first, last, reconnected))
                if edges or reconnected:
                    covered = range(first, last + 1)
                else:
                    guided = subject_track.heading_targets(track, params["fps"])
            for i in range(start, stop):
                if progress and i % 10 == 0:
                    print(
                        "CAMERA_PROGRESS "
                        + json.dumps(
                            {
                                "phase": "tracking",
                                "percent": 75 + round(23 * i / len(paths)),
                            }
                        ),
                        file=sys.stderr,
                    )
                if i in covered or i not in search_targets:
                    continue
                if human is None:
                    human = human_heading.HumanHeading(
                        load_model("person-detector"), load_model("human-landmarks")
                    )
                begin = perf_counter()
                image = cv2.imread(str(paths[i]), cv2.IMREAD_COLOR)
                target, span = search_targets[i], None
                if i in guided:
                    target, span = guided[i][:2], guided[i][2]
                torso = human.paired_torso(image, k, target, i / params["fps"], span)
                paired_torsos[i] = torso
                elapsed[i] += perf_counter() - begin
                if torso is not None:
                    anatomical_angles[i] = torso.angle
                    if torso.axis is not None:
                        hip_axes[i] = torso.axis
        head_support[protected] = 1
    body_consensus = False
    if variant == "anatomical":
        hidden = np.asarray(vertical_outputs)[:, 7] > 0
        # The circular sequence decoder selects the direction on both sides of a gap
        # jointly. Strong single-frame logits can flip that branch during reacquisition.
        gaps = np.flatnonzero(np.diff(np.r_[False, hidden, False])).reshape(-1, 2)
        body_consensus = not np.any(
            gaps[:, 1] - gaps[:, 0] >= max(2, round(0.16 * params["fps"]))
        )
        if body_consensus:
            for i, logits in part_logits.items():
                obs = observations[i]
                if not hidden[i] and obs is not None:
                    heading.add_part_heading(obs.scores, logits, obs.parts.support)
        stationary.finish(len(frames))
    if directional:
        heading.refine(
            frames,
            observations,
            params["fps"],
            mode=base_mode,
            head_support=head_support if variant == "anatomical" else None,
        )
    if variant == "anatomical" and not displaced_tracks:
        centers = np.stack(
            [
                -heading.CV_AXES * (heading.rotation(f["quaternion"]).T @ f["position"])
                for f in frames
            ]
        )
        blocked = hidden | (centers[:, 2] <= 0)
        for start, stop in stationary.intervals:
            blocked[start:stop] = True
        pixels = (
            centers[:, :2] / np.maximum(centers[:, 2:], 1e-6) * k.diagonal()[:2]
            + k[:2, 2]
        )
        checker = None

        def measure_pair(i):
            nonlocal checker
            if i not in paired_torsos:
                begin = perf_counter()
                if checker is None:
                    checker = human_heading.HumanHeading(
                        human.detector if human else load_model("person-detector"),
                        human.pose if human else load_model("human-landmarks"),
                    )
                image = cv2.imread(str(paths[i]))
                paired_torsos[i] = checker.paired_torso(
                    image, k, pixels[i], i / params["fps"]
                )
                elapsed[i] += perf_counter() - begin
            return paired_torsos[i]

        hip_track = subject_track.verified_hip_track(
            pixels, blocked, params["fps"], measure_pair, paired_torsos
        )
        corrected = np.zeros(len(frames), dtype=bool)
        paired_angles = np.full(len(frames), np.nan)
        for i, (_, weight, direct) in hip_track.items():
            corrected[i] = weight == 1
            if direct:
                torso = paired_torsos[i]
                anatomical_angles[i] = torso.angle
                paired_angles[i] = torso.angle
                if torso.axis is not None:
                    hip_axes[i] = torso.axis
        # Only release the heading guard where repeated, nearby facing samples
        # corroborate the relocated hips. A visible pelvis alone supplies no yaw.
        for lo, stop in ground_fusion.intervals(corrected):
            _, support = head_view.fit_anatomy(paired_angles[lo:stop], params["fps"])
            protected[lo:stop] &= support < 0.75
    if vertical:
        inclination.refine(
            frames,
            vertical_outputs,
            params["fps"],
            recover=variant != "inclination",
            adaptive_guard=variant == "crossing",
            visible_arcs=geometry_mode in ("arcs", "visibility", "crossing"),
            guard=geometry_mode
            in ("anchors", "guarded", "arcs", "visibility", "crossing"),
            gravity_samples=gravity_samples if detector is not None else None,
            hip_axes=hip_axes,
            protected=protected if variant == "anatomical" else None,
        )
    root_samples = 0
    # Measured azimuth is relative to the observed pelvis ray. Restore the ray
    # before yaw fusion so an off-axis subject's viewing angle is counted once.
    for track, edges, first, last, reconnected in displaced_tracks:
        if not edges and not reconnected:
            root_samples += subject_track.recover(
                frames, track, k, params["fps"], size, edges, first, last
            )

    # For a visually stationary pelvis, pool the body estimate before head yaw
    # can bias its absolute pose. Verified independent torso observations take priority.
    fixed_body = {
        i: (frames[i]["position"], frames[i]["quaternion"])
        for start, stop in (stationary.intervals if stationary is not None else [])
        for i in range(start, stop)
    }
    # The main pass has advanced to the end of the clip. Share weights,
    # but start a fresh ROI history for these chronological checks.
    torso_checker = None

    def measure_torso(i):
        nonlocal torso_checker
        f = frames[i]
        center = -heading.CV_AXES * (
            heading.rotation(f["quaternion"]).T @ f["position"]
        )
        if center[2] <= 0:
            return np.nan
        if torso_checker is None:
            torso_checker = human_heading.HumanHeading(
                human.detector if human is not None else load_model("person-detector"),
                human.pose if human is not None else load_model("human-landmarks"),
            )
        target = (k @ center)[:2] / center[2]
        span = 0.35 * REFERENCE_HEIGHT * k[1, 1] / center[2]
        begin = perf_counter()
        image = cv2.imread(str(paths[i]), cv2.IMREAD_COLOR)
        decode[i] += perf_counter() - begin
        angle, _ = torso_checker.measure(image, k, target, i / params["fps"], span)
        elapsed[i] += perf_counter() - begin
        return angle

    if head_mode:
        head_view.refine(
            frames,
            head_measurements,
            params["fps"],
            observations,
            sequence=variant == "sequence",
            body_consensus=body_consensus,
            measure_torso=measure_torso if variant == "anatomical" else None,
            anatomy=anatomical_angles if variant == "anatomical" else None,
            protected=protected if variant == "anatomical" else None,
        )
    if variant == "anatomical":
        for track, edges, first, last, reconnected in displaced_tracks:
            if edges or reconnected:
                root_samples += subject_track.recover(
                    frames,
                    track,
                    k,
                    params["fps"],
                    size,
                    edges,
                    first,
                    last,
                    reconnected,
                )
        if displaced_tracks:
            for prior, current in itertools.pairwise(frames):
                if np.dot(prior["quaternion"], current["quaternion"]) < 0:
                    current["quaternion"] = (
                        -np.asarray(current["quaternion"])
                    ).tolist()
        observed = sum(f["observation"] != "predicted" for f in frames)
    if stationary is not None:
        stationary_root.hold_confirmed(
            frames, stationary.intervals, params["fps"], fixed_body
        )
    for i, (target, weight, direct) in hip_track.items():
        f = frames[i]
        if f.get("occlusion_bridged") or f.get("stationary_root_weight"):
            continue
        r = heading.rotation(f["quaternion"])
        center = -heading.CV_AXES * (r.T @ f["position"])
        f["coarse_mask_center_cv"] = center.tolist()
        optical_xy = (target[:2] - k[:2, 2]) / k.diagonal()[:2] * center[2]
        center[:2] += weight * (optical_xy - center[:2])
        f["position"] = (-r @ (heading.CV_AXES * center)).tolist()
        f["pelvis_ray_weight"] = float(weight)
        f["torso_span_px"] = float(target[2])
        f["reprojection_px"] = None
        if weight == 1:
            f["subject_root_observed"] = direct
            f["observation"] = "observed" if direct else "predicted"
            f["occlusion_recovery"] = f["observation"]
            root_samples += int(direct)
    if variant == "anatomical":
        for i, (f, obs) in enumerate(zip(frames, observations)):
            if f["observation"] == "predicted" or f.get("subject_root_observed"):
                continue
            corroborated = np.isfinite(hip_axes[i, 0]) or np.isfinite(
                anatomical_angles[i]
            )
            if not f.get("occlusion_bridged") and (
                corroborated or visible_pelvis(f, obs)
            ):
                continue
            # A coarse proposal can still seed an independent two-shoe search
            # on a registered floor. It is never a measured pelvis position.
            if not f.get("occlusion_bridged") and f.get("occlusion_recovery") not in (
                "bridge",
                "predicted",
            ):
                f["sole_search_hint"] = True
            f["observation"] = "predicted"
            if f.get("occlusion_recovery") in ("observed", "recovered"):
                f["occlusion_recovery"] = "predicted"
        observed = sum(f["observation"] != "predicted" for f in frames)
    if progress and variant == "anatomical":
        print('CAMERA_PROGRESS {"phase":"tracking","percent":100}', file=sys.stderr)
    diagnostics = {
        **(
            {"azimuth_support_source": "azimuth_network_mass_within_25deg"}
            if directional
            else {}
        ),
        **(
            {
                "part_heading_enabled": bool(body_consensus),
                "subject_root_observations": root_samples,
                "registered_foreground_observations": 0,
                "anatomical_heading_observations": int(
                    np.isfinite(anatomical_angles).sum()
                ),
                "anatomical_hip_axis_observations": int(
                    np.isfinite(hip_axes[:, 0]).sum()
                ),
            }
            if variant == "anatomical"
            else {}
        ),
        "background_coverage": len(background_errors) / len(frames),
        "background_residual_px": float(np.median(background_errors))
        if background_errors
        else None,
    }
    return trajectory_result(
        frames,
        params,
        raw,
        variant,
        diagnostics,
        observed,
        started,
        cpu,
        elapsed,
        decode,
    )


def visible_pelvis(frame, observation):
    if observation is None or observation.parts is None:
        return False
    evidence = observation.parts
    if min(evidence.support[2], max(evidence.support[0], min(evidence.support[3:]))) < 0.55:
        return False
    # Check the hip heatmap against the final camera ray in normalized image units.
    root = observation.optical_root
    ray = body_evidence.crops_to_rays(
        evidence.crop_xy, root, observation.optical_up, observation.crop_axes
    )[2]
    center = -heading.CV_AXES * (heading.rotation(frame["quaternion"]).T @ frame["position"])
    return center[2] > 0 and np.linalg.norm(ray * center[2] - center[:2]) < 0.22


def trajectory_result(
    frames, params, raw, variant, diagnostics, observed, started, cpu, elapsed, decode
):
    n = len(frames)
    return {
        "version": 1,
        "coordinate_system": COORDINATES,
        "reference_frame": "full_pelvis_bone",
        "fps": params["fps"],
        "intrinsics": {
            **params,
            **(
                {"estimated": raw["estimated"]}
                if isinstance(raw.get("estimated"), bool)
                else {}
            ),
        },
        "subject_height_m": REFERENCE_HEIGHT,
        "frames": frames,
        "diagnostics": {
            "variant": variant,
            **diagnostics,
            "subject_coverage": observed / n,
            "pose_coverage": observed / n,
            "scale_source": "fixed_anthropometric_prior",
            "latency_ms": 1000 * (process_time() - cpu) / n,
            "wall_latency_ms": 1000 * (perf_counter() - started) / n,
            "decode_ms": 1000 * np.mean(decode),
            "frame_p95_ms": 1000 * np.percentile(elapsed, 95),
        },
    }


def save_result(output, result):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as f:
        part = Path(f.name)
        try:
            json.dump(result, f, allow_nan=False, separators=(",", ":"))
            f.close()
            os.replace(part, output)
        finally:
            part.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--intrinsics", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--variant",
        choices=(
            "single",
            "mirror",
            "torso",
            "body",
            "temporal",
            "background",
            "stable",
            "detail",
            "heading",
            "metric",
            "axis",
            "facing",
            "landmarks",
            "lean",
            "motion",
            "inclination",
            "recovery",
            "verticals",
            "anchors",
            "guarded",
            "arcs",
            "visibility",
            "crossing",
            "anatomical",
            "headvote",
            "relocate",
            "reacquire",
            "sequence",
        ),
        default="anatomical",
    )
    p.add_argument("--progress", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--subject-only", action="store_true",
        help="Solve in the moving pelvis frame without reconstructing the scene",
    )
    mode.add_argument(
        "--fusion", choices=("off", "background", "ground"),
        help="Scene constraints for camera-in-pelvis output (anatomical default: ground)",
    )
    args = p.parse_args()
    start = perf_counter()
    result = track(
        args.images,
        json.loads(args.intrinsics.read_text()),
        args.variant,
        args.progress,
    )
    frames = result["frames"]
    diagnostics = result["diagnostics"]
    if args.subject_only:
        cpu = process_time()
        result["unit"] = "m"
        diagnostics["camera_space_smoothed_frames"] = ground_fusion.stabilize(
            frames, cameras=None, fps=result["fps"]
        )
        previous_q = None
        for frame in frames:
            frame["relative_pose_source"] = "camera_space_subject_estimate"
            q = frame["quaternion"]
            if previous_q is not None and np.dot(previous_q, q) < 0:
                q = frame["quaternion"] = [-v for v in q]
            previous_q = q
        diagnostics["latency_ms"] += 1000 * (process_time() - cpu) / len(frames)
        diagnostics["pelvis_latency_ms"] = diagnostics["latency_ms"]
    else:
        import ground_camera

        diagnostics["pelvis_latency_ms"] = diagnostics["latency_ms"]
        paths = ordered_pngs(args.images)
        _, k = calibration(result["intrinsics"])
        fusion = args.fusion or ("ground" if args.variant == "anatomical" else "off")
        result["world"] = ground_camera.solve(
            paths, result, k, fusion=fusion, load_model=load_model
        )
        diagnostics["latency_ms"] += result["world"]["diagnostics"]["latency_ms"]
    for frame in frames:
        frame.pop("coarse_mask_center_cv", None)
    result["primary_output"] = "subject_relative"
    diagnostics["wall_latency_ms"] = 1000 * (perf_counter() - start) / len(result["frames"])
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
