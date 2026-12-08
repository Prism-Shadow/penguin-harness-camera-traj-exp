"""Refine camera-in-pelvis poses using independently tracked camera and foot observations."""

import body_evidence
import cv2
import heading
import human_heading
import numpy as np
from subject_track import slerp


def intervals(valid):
    edges = np.diff(np.r_[False, valid, False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def hip_in_camera(frame):
    return -heading.rotation(frame["quaternion"]).T @ frame["position"]


def eligible(frame):
    return (
        frame["position"] is not None
        and frame["quaternion"] is not None
        and not frame.get("stationary_root_weight")
        and not frame.get("occlusion_bridged")
        and frame.get("occlusion_recovery") != "bridge"
    )


def fill_foreground_headings(frames, cameras=None):
    """Interpolate body orientation between confirmed headings, keeping the hip ray and range."""
    valid = [
        f.get("heading_source") is not None
        and (cameras is None or cameras[i] is not None)
        for i, f in enumerate(frames)
    ]
    for lo, stop in intervals(valid):
        hi = stop - 1
        keys = [
            i for i in range(lo, stop) if frames[i]["heading_source"] != "predicted"
        ]
        if not keys and cameras is None:
            continue
        # At a break in background registration meet the existing camera-space
        # solution at the boundary. Never transport a rotation across a break.
        if not keys or lo > 0:
            keys.insert(0, lo)
        if stop < len(frames):
            keys.append(hi)
        keys = np.unique(keys)
        scene = (
            [heading.rotation(q) for q in cameras[lo:stop]]
            if cameras is not None
            else [np.eye(3)] * (stop - lo)
        )
        body = [
            heading.matrix_quaternion(
                scene[i - lo] @ heading.rotation(frames[i]["quaternion"]).T
            )
            for i in keys
        ]
        for i in range(lo, stop):
            if frames[i]["heading_source"] != "predicted":
                continue
            right = int(np.searchsorted(keys, i))
            if right == 0 or right == len(keys):
                q = body[0] if right == 0 else body[-1]
            else:
                left = right - 1
                q = slerp(
                    body[left],
                    body[right],
                    (i - keys[left]) / (keys[right] - keys[left]),
                )
            relative = heading.rotation(q).T @ scene[i - lo]
            frame = frames[i]
            hip = hip_in_camera(frame)
            frame["quaternion"] = heading.matrix_quaternion(relative).tolist()
            frame["position"] = (-relative @ hip).tolist()


def stabilize(frames, cameras, fps):
    """Smooth relative hip position and attitude in camera axes or supplied scene axes."""
    valid = [
        eligible(f) and (cameras is None or cameras[i] is not None)
        for i, f in enumerate(frames)
    ]
    radius = max(1, round(0.16 * fps))
    count = 0
    for start, end in intervals(valid):
        poses = frames[start:end]
        if cameras is None:
            basis = np.broadcast_to(np.eye(3), (len(poses), 3, 3))
        else:
            basis = np.array([heading.rotation(q) for q in cameras[start:end]], dtype=float)
        body = np.array([heading.rotation(f["quaternion"]) for f in poses])
        orientations = np.array(
            [heading.matrix_quaternion(r) for r in basis @ body.transpose(0, 2, 1)]
        )
        hips = np.array([r @ hip_in_camera(f) for r, f in zip(basis, poses)])
        for i, frame in enumerate(poses):
            width = min(radius, i, len(poses) - 1 - i)
            if width == 0:
                continue
            window = slice(i - width, i + width + 1)
            dots = orientations[window] @ orientations[i]
            if np.min(np.abs(dots)) < np.cos(np.deg2rad(30)):
                continue
            # Symmetric support preserves a constant-velocity turn or crossing.
            weights = (1 - (np.arange(-width, width + 1) / (radius + 1)) ** 2) ** 2
            mean = (weights * np.sign(dots)) @ orientations[window]
            r = heading.rotation(mean / np.linalg.norm(mean)).T @ basis[i]
            hip = basis[i].T @ np.average(hips[window], axis=0, weights=weights)
            q = heading.matrix_quaternion(r)
            if q @ frame["quaternion"] < 0:
                q = -q
            frame.update(quaternion=q.tolist(), position=(-r @ hip).tolist())
            count += 1
    return count


def observed_ranges(indices, stride):
    return np.split(
        np.arange(len(indices)), np.flatnonzero(np.diff(indices) > stride) + 1
    )


def blend_weight(i, first, last, length, fade):
    before = (i - first) / fade if first > 0 else 1.0
    after = (last - i) / fade if last < length - 1 else 1.0
    return min(before, after, 1.0)


def metric_foot_observations(image, k, camera, hip, detector, anchors, model):
    """Intersect visible sole rays with a metric floor and lift the observed hip ray."""
    optical = heading.rotation(camera["quaternion"]) * heading.CV_AXES
    center = np.asarray(camera["position"])
    target = k[:2, 2] + k.diagonal()[:2] * hip[:2] / hip[2]
    roi = human_heading.detect(image, np.zeros(2), target, detector, anchors)
    if roi is None:
        return []
    joints = human_heading.joint_observations(image, roi, model, [23, 24, 29, 30, 31, 32])
    if joints is None:
        return []
    pixels, body, confidence = joints
    hip_px = pixels[:2].mean(axis=0)
    if min(confidence[:2]) < 0.75 or np.linalg.norm(hip_px - target) > 0.5 * roi[1]:
        return []
    rays = np.c_[(pixels - k[:2, 2]) / k.diagonal()[:2], np.ones(len(body))]
    hip_ray = rays[:2].mean(axis=0)
    offsets = body - body[:2].mean(axis=0)
    lower = offsets @ optical[2]
    h, w = image.shape[:2]
    observations = []
    for side in range(2):
        # Prefer the lower of the visible heel and toe on this foot.
        visible = [j for j in (2 + side, 4 + side) if confidence[j] >= 0.55]
        if not visible:
            continue
        foot = min(visible, key=lambda j: lower[j])
        px = pixels[foot]
        down = -(optical[2] @ rays[foot])
        if (
            lower[foot] > min(lower[2:]) + 0.09
            or down < 0.12 or not (3 < px[0] < w - 3 and 3 < px[1] < h - 3)
        ):
            continue
        point = rays[foot] * (center[2] / down)
        measured = hip_ray * (point[2] - offsets[foot, 2])
        # The observed hip and sole rays must also fit the independent 3D limb.
        if measured[2] <= 0.1 or np.linalg.norm(measured + offsets[foot] - point) > 0.20:
            continue
        observations.append((side, center + optical @ point, measured * heading.CV_AXES))
    return observations


def refine_metric_feet(paths, frames, cameras, k, fps, stride, load_model):
    """Require a sustained planted foot before correcting depth on a measured surface."""
    detector = load_model("person-detector")
    model = load_model("human-landmarks")
    anchors = human_heading.detector_anchors()
    count = 0
    valid = [c["position"] is not None and eligible(f) for c, f in zip(cameras, frames)]
    for lo, end in intervals(valid):
        windows = [[], []]
        estimates = {}
        for i in sorted(set(range(lo, end, stride)) | {end - 1}):
            hip = hip_in_camera(frames[i]) * heading.CV_AXES
            if hip[2] <= 0.1:
                continue
            image = cv2.imread(str(paths[i]))
            for side, foot, measured in metric_foot_observations(
                image, k, cameras[i], hip, detector, anchors, model
            ):
                window = windows[side]
                if window and i - window[-1][0] > stride:
                    window.clear()
                while window and np.linalg.norm(foot - window[0][1]) > 0.06:
                    window.pop(0)
                window.append((i, foot, measured))
                if i - window[0][0] >= 0.32 * fps:
                    for idx, _, value in window:
                        estimates.setdefault(idx, {})[side] = value
                    window.pop(0)
        keys = np.array(sorted(estimates), dtype=int)
        for group in observed_ranges(keys, stride):
            if len(group) < 3:
                continue
            ids = keys[group]
            delta = np.array([
                np.mean(list(estimates[i].values()), axis=0) - hip_in_camera(frames[i])
                for i in ids
            ])
            for i in range(ids[0], ids[-1] + 1):
                weight = blend_weight(i, ids[0], ids[-1], len(frames), max(stride, 0.32 * fps))
                if weight <= 0:
                    continue
                correction = [np.interp(i, ids, v) for v in delta.T]
                hip = hip_in_camera(frames[i]) + weight * np.asarray(correction)
                frames[i]["position"] = (-heading.rotation(frames[i]["quaternion"]) @ hip).tolist()
                count += 1
    return count


def correct_heading(frames, keys, targets, fade):
    # Resolve the sign of a near-180-degree correction consistently across a
    # fade. Independent shortest arcs can alternate +179 and -179 degrees.
    start, stop = keys[0], keys[-1] + 1
    changed = 0
    for lo, hi in intervals([eligible(f) for f in frames[start:stop]]):
        ids = np.arange(start + lo, start + hi)
        yaw = np.array(
            [
                np.arctan2(frames[i]["position"][0], -frames[i]["position"][1])
                for i in ids
            ]
        )
        delta = heading.wrap(np.interp(ids, keys, targets) - yaw)
        weights = np.array(
            [blend_weight(i, ids[0], ids[-1], len(frames), fade) for i in ids]
        )
        strength = np.clip(abs(delta) / np.deg2rad(22), 0, 1)
        # Where support is complete, the measured target fixes the angle modulo 2*pi.
        full = np.flatnonzero(weights == 1)
        if len(full):
            left, right = full[0], full[-1]
            delta[:left] = np.unwrap(delta[:left])
            delta[right + 1 :] = np.unwrap(delta[right + 1 :][::-1])[::-1]
        else:
            delta = np.unwrap(delta)
        for i, angle, weight in zip(ids, yaw + weights * strength * delta, weights):
            if weight > 0:
                heading.rotate_heading(frames[i], angle)
                changed += 1
    return changed


def measure_contacts(paths, frames, k, poses, contacts, pair, fps, load_model):
    anchor, end, _, scale = pair
    heights = [
        (c * scale + r @ (hip_in_camera(frames[i]) * heading.CV_AXES))[2]
        for i, c, r in poses
        if anchor <= i <= end
    ]
    standing_height = np.median(heights)
    indices = np.array([i for i, _, _ in poses if i in contacts])
    feet = np.array([contacts[i][0].mean(axis=0) for i in indices])
    net, parts = load_model("heading-model"), load_model("parts-model")
    samples, scores, measured_hips = [], [], []
    last_seen = None
    for i, c, r in poses:
        if not eligible(frames[i]):
            continue
        j = np.searchsorted(indices, i)
        if j < len(indices) and indices[j] == i:
            foot = feet[j]
            target = foot * scale + [0, 0, standing_height]
        elif 0 < j < len(indices) and indices[j] - indices[j - 1] <= 1.4 * fps:
            # A temporary crop proposal only. Validate it on this image before using it.
            t = (i - indices[j - 1]) / (indices[j] - indices[j - 1])
            foot = (1 - t) * feet[j - 1] + t * feet[j]
            target = foot * scale + [0, 0, standing_height]
        elif samples and i - samples[-1] <= max(1, round(0.2 * fps)):
            # Transport the most recent visible torso with the registered camera.
            # A fresh foreground observation is required at every subsequent step.
            target = last_seen
        else:
            continue
        center = r.T @ (target - c * scale)
        if center[2] < 0.1:
            continue
        image = cv2.imread(str(paths[i]), cv2.IMREAD_GRAYSCALE)
        patches, axes = heading.calibrated_parts(image, k, center, r[2])
        inputs = heading.model_input(patches)[None]
        parts.setInput(inputs[:, :3])
        heat, vis, face, depth, logits = parts.forward(
            ["heatmaps", "visibility", "facing", "depth_offsets", "body_azimuth_logits"]
        )
        evidence = body_evidence.decode([heat, vis, face, depth])
        support = evidence.support
        if min(support[0], support[2]) < (0.65 if i in contacts else 0.8):
            continue
        net.setInput(inputs)
        score = net.forward().ravel()
        heading.add_part_heading(score, logits.ravel(), support)
        samples.append(i)
        scores.append(score)
        # Height is only a crop proposal. Locate the actual pelvis along an
        # image ray and use the observed body span, including when it bends.
        hip = body_evidence.metric_from_parts(evidence, center, r[2], axes, center)
        measured_hips.append(hip)
        last_seen = c * scale + r @ hip

    return (
        np.array(samples, dtype=int),
        np.array(scores),
        np.asarray(measured_hips).reshape(-1, 3) * heading.CV_AXES,
    )


def refine_contacts(paths, frames, k, poses, contacts, pair, fps, stride, load_model):
    samples, scores, measured_hips = measure_contacts(
        paths, frames, k, poses, contacts, pair, fps, load_model
    )
    fade = max(stride, 0.16 * fps)
    depth_count = angle_count = 0
    for group in observed_ranges(samples, stride):
        if len(group) < 3:
            continue
        ids, observations = samples[group], scores[group]
        for i in range(ids[0], ids[-1] + 1):
            f = frames[i]
            if not eligible(f):
                continue
            w = blend_weight(i, ids[0], ids[-1], len(frames), fade)
            if w > 0:
                target = np.array(
                    [np.interp(i, ids, v) for v in measured_hips[group].T]
                )
                hip = hip_in_camera(f)
                hip += 0.8 * w * (target - hip)
                f["position"] = (-heading.rotation(f["quaternion"]) @ hip).tolist()
                depth_count += 1
        angles = heading.yaw_path(observations, ids, fps)
        confidence = heading.heading_support(observations, angles)
        for lo, hi in intervals(confidence >= 0.65):
            if hi - lo < 3:
                continue
            angle_count += correct_heading(frames, ids[lo:hi], angles[lo:hi], fade)
    return {"ground_heading_frames": angle_count, "ground_depth_frames": depth_count}
