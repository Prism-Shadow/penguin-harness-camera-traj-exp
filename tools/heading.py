"""Calibrated body-part observations, circular sequence decoding and pelvis geometry."""

from typing import NamedTuple

import cv2
import numpy as np
from body_evidence import BODY_REGIONS, PartEvidence, metric_from_parts, tilt_correction
from body_view import CV_AXES

BINS = 24
STEP = 2 * np.pi / BINS
CENTERS = np.arange(BINS) * STEP
# Root, the two hips and the base of the chest share the pelvis rigid transform in the reference skeleton.
ANCHORS = np.array(
    [[0.0, 0.0, 0.0], [0.103, 0.0, -0.035], [-0.103, 0.0, -0.035], [0.0, 0.0, 0.15]]
)
PATCH = 56


class HeadingObservation(NamedTuple):
    scores: np.ndarray
    optical_root: np.ndarray
    crop_axes: np.ndarray
    optical_up: np.ndarray | None = None
    parts: PartEvidence | None = None


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def body_parts(image, k, p, r):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    camera_root = -(r.T @ p) * CV_AXES
    up = r[2] * CV_AXES
    patches, axes = calibrated_parts(gray, k, camera_root, up)
    return patches, camera_root, axes


def calibrated_parts(gray, k, camera_root, up):
    base_ray = camera_root[:2] / camera_root[2]
    vertical = up[:2] - base_ray * up[2]
    length = np.linalg.norm(vertical)
    vertical = vertical / length if length > 1e-6 else np.array([0.0, -1.0])
    right = np.array([-vertical[1], vertical[0]])
    axes = np.stack((right, -vertical), axis=1)
    # Deroll all views and sample them at an approximately constant anatomical scale.
    patches = []
    for height, span in BODY_REGIONS:
        center = camera_root + height * up
        if center[2] <= 0.1:
            patches.append(np.zeros((PATCH, PATCH), np.uint8))
            continue
        xy = center[:2] / center[2] * k.diagonal()[:2] + k[:2, 2]
        basis = (k.diagonal()[:2, None] * axes) * (span / (PATCH * center[2]))
        affine = np.column_stack((basis, xy - basis @ np.full(2, (PATCH - 1) / 2)))
        patches.append(
            cv2.warpAffine(
                gray,
                affine,
                (PATCH, PATCH),
                flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        )
    return np.stack(patches), axes


def model_input(patches):
    x = patches.astype(np.float32) / 255.0
    return (x - x.mean(axis=(-2, -1), keepdims=True)) / np.maximum(
        0.10, x.std(axis=(-2, -1), keepdims=True)
    )


def yaw_path(outputs, indices, fps):
    """Viterbi over continuous bin proposals, followed by local circular averaging."""
    logits = outputs[:, :BINS].astype(float)
    logp = logits - np.logaddexp.reduce(logits, axis=1)[:, None]
    angle = CENTERS + np.tanh(outputs[:, BINS : 2 * BINS]) * STEP
    cost = -logp[0]
    parents = np.zeros((len(outputs), BINS), np.int32)
    for t in range(1, len(outputs)):
        dt = (indices[t] - indices[t - 1]) / fps
        sigma = np.deg2rad(3.0 + 95 * dt)
        delta = abs(wrap(angle[t][None, :] - angle[t - 1][:, None])) / sigma
        # A Huber penalty allows fast genuine turns and relaxes across missing frames.
        penalty = np.where(delta <= 2, 0.5 * delta**2, 2 * delta - 2)
        candidates = cost[:, None] + penalty
        parents[t] = candidates.argmin(axis=0)
        cost = candidates.min(axis=0) - logp[t]
    path = np.empty(len(outputs), np.int32)
    path[-1] = cost.argmin()
    for t in range(len(path) - 2, -1, -1):
        path[t] = parents[t + 1, path[t + 1]]
    chosen = angle[np.arange(len(path)), path]
    # Refine within the selected mode without averaging a conflicting back-facing mode.
    nearby = wrap(angle - chosen[:, None])
    weights = np.exp(logp - 0.5 * (nearby / np.deg2rad(18)) ** 2)
    return np.unwrap(chosen + np.sum(weights * nearby, axis=1) / weights.sum(axis=1))


def continuous_heading(outputs, indices, prior, fps, facing=None, part_quality=None):
    """Track an unoriented axis, then choose its sign using all frames in each visible segment."""

    logits = outputs[:, :BINS]
    weights = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    dirs = CENTERS + STEP * np.tanh(outputs[:, BINS : 2 * BINS])
    axis_obs = (weights * np.exp(2j * dirs)).sum(axis=1)
    concentration = np.abs(axis_obs)
    if part_quality is not None:
        concentration *= np.clip(part_quality / 0.6, 0, 1)
    high = np.flatnonzero(concentration >= 0.58)
    if not len(high):
        return np.unwrap(prior)
    # Re-assess sign after a long blind interval, when a half-turn could go unseen.
    chunks = np.split(
        high, np.flatnonzero(np.diff(indices[high]) > max(3, 0.45 * fps)) + 1
    )
    values = []
    times = []
    for chunk in chunks:
        a = 0.5 * np.unwrap(np.angle(axis_obs[chunk]))
        orient = np.sum(weights[chunk] * np.cos(dirs[chunk] - a[:, None]), axis=1)
        evidence = orient + 0.45 * np.cos(prior[chunk] - a)
        if facing is not None:
            evidence += np.sum(
                facing[chunk] * np.stack((np.sin(a), np.cos(a)), axis=1), axis=1
            )
        vote = np.sum(concentration[chunk] * np.clip(evidence, -3.0, 3.0))
        if values:
            gap = (indices[chunk[0]] - times[-1][-1]) / fps
            vote += np.cos(a[0] - values[-1][-1]) * min(5.0, 1 / max(0.1, gap))
        if vote < 0:
            a += np.pi
        if values:
            a += 2 * np.pi * np.round((values[-1][-1] - a[0]) / (2 * np.pi))
        values.append(a)
        times.append(indices[chunk])
    return np.interp(indices, np.concatenate(times), np.concatenate(values))


def slow_sample_path(grid, costs, indices, fps):
    # At low sample rates one transition can span any bin, including a fast orbit.
    delta = abs(wrap(grid[:, None] - grid))
    scores = costs[0]
    parents = np.empty(costs.shape, np.uint8)
    for i in range(1, len(indices)):
        scale = np.deg2rad(5 + 95 * (indices[i] - indices[i - 1]) / fps)
        distance = delta / scale
        candidates = scores[:, None] + np.where(
            distance < 2, distance**2 / 2, 2 * distance - 2
        )
        parents[i] = candidates.argmin(axis=0)
        scores = candidates.min(axis=0) + costs[i]
    path = np.empty(len(indices), int)
    path[-1] = scores.argmin()
    for i in range(len(indices) - 1, 0, -1):
        path[i - 1] = parents[i, path[i]]
    return np.unwrap(grid[path])


def motion_heading(outputs, indices, prior, fps, facing, quality, head_support=None):
    """Decode signed angles and velocity jointly across occlusions on a periodic grid."""
    if fps < 10 and head_support is None:
        return continuous_heading(outputs, indices, prior, fps, facing, quality)
    grid = np.arange(240) * (2 * np.pi / 240)
    logits = outputs[:, :BINS]
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    dirs = CENTERS + STEP * np.tanh(outputs[:, BINS : 2 * BINS])
    doubled = np.sum(weights * np.exp(2j * dirs), axis=1)
    axis = 0.5 * np.angle(doubled)
    concentration = abs(doubled)
    reliability = np.clip(quality / 0.65, 0, 1)
    gap = grid[None, :] - axis[:, None]
    alignment = np.minimum(0.5 * (np.sin(gap) / np.sin(np.deg2rad(9))) ** 2, 3.0)
    costs = (reliability * concentration**2)[:, None] * alignment
    signed = np.sum(weights * np.exp(1j * dirs), axis=1)
    costs -= np.real(signed[:, None] * np.exp(-1j * grid))
    costs -= 0.25 * np.cos(grid[None, :] - prior[:, None])
    costs -= facing @ np.stack((np.sin(grid), np.cos(grid)))
    if head_support is not None:
        # A strong unsigned axis alone cannot choose the front/back branch. When
        # neither head nor well-localized parts confirm the sign, defer to the
        # initial pose. The final signed direction is fitted after occlusion recovery.
        weak = (
            (1 - np.clip(head_support[indices] / 0.32, 0, 1))
            * (1 - np.clip((quality - 0.65) / 0.25, 0, 1))
            * (1 - np.clip(abs(signed) / 0.65, 0, 1))
        )
        costs *= (1 - weak)[:, None]
        costs -= (2.5 * weak)[:, None] * np.cos(grid - prior[:, None])
        if fps < 10:
            if not np.any(weak):
                return continuous_heading(outputs, indices, prior, fps, facing, quality)
            return slow_sample_path(grid, costs, indices, fps)
    count = indices[-1] - indices[0] + 1
    measurement = np.zeros((count, len(grid)))
    measurement[indices - indices[0]] = costs
    return velocity_path(grid, measurement, fps)[indices - indices[0]]


def velocity_path(grid, measurement, fps):
    """Decode an angular path on a uniform periodic grid with bounded acceleration."""
    count = len(measurement)
    step = grid[1]
    max_speed = max(2, min(12, int(np.ceil(np.deg2rad(300) / (fps * step)))))
    velocities = np.arange(-max_speed, max_speed + 1)
    old_position = (np.arange(len(grid))[:, None] - velocities) % len(grid)
    # Penalize accelerations, with a deadband for changes of one discrete velocity bin.
    dv = np.maximum(0, abs(velocities[:, None] - velocities[None, :]) - 0.65)
    acceleration = 0.48 * (dv * fps**2 * step / np.deg2rad(800)) ** 2
    history = np.empty((count, len(grid), len(velocities)), np.uint8)
    scores = np.broadcast_to(measurement[0, :, None], history.shape[1:]).copy()
    for i in range(1, count):
        branches = scores[old_position] + acceleration
        history[i] = branches.argmin(axis=2)
        scores = branches.min(axis=2) + measurement[i, :, None]
    pos, velocity = np.unravel_index(scores.argmin(), scores.shape)
    chosen = np.empty(count)
    for i in range(count - 1, 0, -1):
        chosen[i] = grid[pos]
        previous = int(history[i, pos, velocity])
        pos = (pos - velocities[velocity]) % len(grid)
        velocity = previous
    chosen[0] = grid[pos]
    return np.unwrap(chosen)


def smooth_samples(values, indices, count, fps):
    full = np.interp(np.arange(count), indices, values)
    sigma = max(0.7, min(8.0, 0.105 * fps))
    radius = int(np.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return np.convolve(
        np.pad(full, radius, mode="edge"), kernel / kernel.sum(), mode="valid"
    )


def rotate_heading(frame, target):
    p = np.asarray(frame["position"])
    if np.hypot(*p[:2]) < 1e-7:
        return
    delta = wrap(target - np.arctan2(p[0], -p[1]))
    c, s = np.cos(delta), np.sin(delta)
    frame["position"] = [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]
    w, x, y, z = frame["quaternion"]
    c, s = np.cos(delta / 2), np.sin(delta / 2)
    frame["quaternion"] = [c * w - s * z, c * x - s * y, s * x + c * y, s * w + c * z]


def matrix_quaternion(matrix):
    vector = cv2.Rodrigues(matrix)[0].ravel()
    angle = np.linalg.norm(vector)
    if angle < 1e-10:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.r_[np.cos(angle / 2), vector * (np.sin(angle / 2) / angle)]


def rotation(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def camera_root(output, initial, axes, r):
    """Fit translation against anatomical rays, regularized by a learned relative depth."""
    extra = output[2 * BINS :]
    rays = initial[:2] / initial[2] + extra[1:9].reshape(4, 2) @ axes.T / initial[2]
    sigma = np.exp(np.clip(extra[9:13], -4.6, -1.6))
    depth_prior = initial[2] * np.exp(np.clip(extra[0], -0.7, 0.7))
    offsets = ANCHORS @ r * CV_AXES
    # With t_z and a known rotation the normalized-image equations are linear in translation.
    design = np.zeros((4, 2, 3))
    design[:, 0, 0] = design[:, 1, 1] = 1
    design[:, :, 2] = -rays
    rhs = rays * offsets[:, 2:] - offsets[:, :2]
    weights = 1 / (sigma * (depth_prior / initial[2]))
    a = np.vstack(
        (
            (design * weights[:, None, None]).reshape(-1, 3),
            [0.0, 0.0, 1 / (0.1 * depth_prior)],
        )
    )
    b = np.r_[(rhs * weights[:, None]).ravel(), depth_prior / (0.1 * depth_prior)]
    fitted = np.linalg.lstsq(a, b, rcond=None)[0]
    z = np.clip(fitted[2], 0.65 * depth_prior, 1.45 * depth_prior)
    xy = np.average(rhs + rays * z, axis=0, weights=weights**2)
    return np.r_[xy, z]


def heading_support(outputs, angles):
    logits = outputs[:, :BINS].astype(float)
    likelihood = np.exp(logits - np.logaddexp.reduce(logits, axis=1)[:, None])
    directions = CENTERS + STEP * np.tanh(outputs[:, BINS : 2 * BINS])
    return (
        likelihood * (abs(wrap(directions - angles[:, None])) <= np.deg2rad(25))
    ).sum(axis=1)


def add_part_heading(scores, logits, support):
    """Use learned part features only when the head and a lower body anchor are localized."""
    quality = min(support[0], max(support[2], min(support[3:])))
    weight = np.clip((quality - 0.5) / 0.38, 0, 1)
    scores[:BINS] += weight * logits


def part_support(supports):
    """Strength of a localized head, pelvis, or pair of feet in body-centered crops."""
    return np.maximum(
        np.maximum(supports[..., 0], supports[..., 2]),
        np.min(supports[..., 3:], axis=-1),
    )


def refine(frames, observations, fps, mode="heading", head_support=None):
    indices = np.array([i for i, v in enumerate(observations) if v is not None])
    if not len(indices):
        return
    outputs = np.stack([observations[i].scores for i in indices])
    if mode in ("axis", "facing", "landmarks", "lean", "motion"):
        p = np.asarray([frames[i]["position"] for i in indices])
        prior = np.arctan2(p[:, 0], -p[:, 1])
        facing = None
        part_quality = None
        if mode in ("facing", "landmarks", "lean", "motion"):
            facing = np.stack(
                [np.tanh(observations[i].parts.facing / 2) for i in indices]
            )
            supports = np.stack([observations[i].parts.support for i in indices])
            part_quality = part_support(supports)
            facing *= np.clip(part_quality[:, None] / 0.65, 0, 1)
        if mode == "motion":
            path = motion_heading(
                outputs, indices, prior, fps, facing, part_quality, head_support
            )
        else:
            path = continuous_heading(
                outputs, indices, prior, fps, facing, part_quality
            )
    else:
        path = yaw_path(outputs, indices, fps)
    angles = smooth_samples(path, indices, len(frames), fps)
    support = heading_support(outputs, angles[indices])
    for i, strength in zip(indices, support):
        frames[i]["azimuth_support"] = float(strength)
    for frame, angle in zip(frames, angles):
        rotate_heading(frame, angle)
    if mode in ("metric", "landmarks", "lean", "motion"):
        if mode in ("landmarks", "lean", "motion"):
            roots = []
            tilts = []
            for i in indices:
                _, root, axes, up, evidence = observations[i]
                frame = frames[i]
                prior = -(rotation(frame["quaternion"]).T @ frame["position"]) * CV_AXES
                roots.append(metric_from_parts(evidence, root, up, axes, prior))
                if mode in ("lean", "motion"):
                    tilts.append(
                        tilt_correction(
                            evidence,
                            root,
                            up,
                            axes,
                            roots[-1],
                            rotation(frame["quaternion"]),
                        )
                    )
        else:
            roots = [
                camera_root(
                    o,
                    observations[i].optical_root,
                    observations[i].crop_axes,
                    rotation(frames[i]["quaternion"]),
                )
                for i, o in zip(indices, outputs)
            ]
        roots = np.asarray(roots)
        smoothed = np.column_stack(
            [smooth_samples(axis, indices, len(frames), fps) for axis in roots.T]
        )
        if mode in ("lean", "motion"):
            updates = np.column_stack(
                [
                    smooth_samples(axis, indices, len(frames), fps)
                    for axis in np.asarray(tilts).T
                ]
            )
            for frame, update in zip(frames, updates):
                # Optical and Blender camera coordinates differ by a proper 180-degree rotation.
                new_r = (
                    rotation(frame["quaternion"]) @ cv2.Rodrigues(update * CV_AXES)[0].T
                )
                frame["quaternion"] = matrix_quaternion(new_r).tolist()
        for frame, t in zip(frames, smoothed):
            frame["position"] = (
                -rotation(frame["quaternion"]) @ (t * CV_AXES)
            ).tolist()
        if mode in ("lean", "motion"):
            for frame, angle in zip(frames, angles):
                rotate_heading(frame, angle)
    for i in range(1, len(frames)):
        if np.dot(frames[i - 1]["quaternion"], frames[i]["quaternion"]) < 0:
            frames[i]["quaternion"] = (-np.array(frames[i]["quaternion"])).tolist()
