"""Reacquire camera azimuth using an independently localized head and upper torso."""

import itertools

import cv2
import numpy as np
from heading import (
    BINS,
    calibrated_parts,
    heading_support,
    model_input,
    rotate_heading,
    slow_sample_path,
    smooth_samples,
    velocity_path,
    wrap,
)

SIZE = 64
CELLS = 16
PART_SIZE = 40
SPAN = 0.54
CENTER_Y = -0.085
ANGLES = np.arange(BINS) * (2 * np.pi / BINS)


def crop(gray, k, center, span, size):
    sx, sy = k.diagonal()[:2] * (span / size)
    x, y = center * k.diagonal()[:2] + k[:2, 2]
    t = (size - 1) / 2
    affine = np.array([[sx, 0, x - t * sx], [0, sy, y - t * sy]])
    return cv2.warpAffine(
        gray, affine, (size, size), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
    )


def search_view(gray, k):
    return crop(gray, k, np.array([0.0, CENTER_Y]), SPAN, SIZE)


def head_patches(gray, k, ray, z):
    return np.stack(
        [
            crop(gray, k, ray, 0.43 / z, PART_SIZE),
            crop(gray, k, ray + np.array([0.0, 0.19 / z]), 0.92 / z, PART_SIZE),
        ]
    )


def normalized(x):
    x = x.astype(np.float32) / 255
    return (x - x.mean(axis=(-2, -1), keepdims=True)) / np.maximum(
        x.std(axis=(-2, -1), keepdims=True), 0.10
    )


def head_location(raw):
    # Channels encode objectness, subcell offsets and log optical depth.
    iy, ix = np.unravel_index(raw[0].argmax(), raw[0].shape)
    prob = 1 / (1 + np.exp(-float(np.clip(raw[0, iy, ix], -30, 30))))
    dxy = np.clip(raw[1:3, iy, ix], -0.75, 0.75)
    ray = ((np.array([ix, iy]) + 0.5 + dxy) / CELLS - 0.5) * SPAN + [0.0, CENTER_Y]
    depth = 3.4 * np.exp(np.clip(raw[3, iy, ix], -1.5, 1.5))
    return ray, depth, prob


def body_measurement(gray, k, ray, z, up, heading_net):
    """Recenter the existing heading network on a pelvis inferred from the detected head."""
    head = np.r_[ray, 1.0] * z
    root = head - 0.635 * up
    if root[2] < 0.2:
        return 0.0, 0.0
    patches, _ = calibrated_parts(gray, k, root, up)
    heading_net.setInput(model_input(patches)[None])
    out = heading_net.forward().ravel()
    return signed_angle(out)


def signed_angle(raw):
    weights = np.exp(raw[:BINS] - np.max(raw[:BINS]))
    weights /= weights.sum()
    angle = ANGLES + np.tanh(raw[BINS : 2 * BINS]) * (2 * np.pi / BINS)
    moment = weights @ np.exp(1j * angle)
    return np.angle(moment), abs(moment)


def evidence(gray, k, locator, face, heading_net, up):
    locator.setInput(normalized(search_view(gray, k))[None, None])
    ray, z, prob = head_location(locator.forward()[0])
    pixel = ray * k.diagonal()[:2] + k[:2, 2]
    if np.any(pixel < 0) or np.any(pixel >= gray.shape[::-1]):
        prob = 0.0
    if prob < 0.10:
        return 0.0, 0.0, prob
    measurements = []
    if face is not None:
        face.setInput(normalized(head_patches(gray, k, ray, z))[None])
        angle, concentration = signed_angle(face.forward().ravel())
        measurements.append((angle, concentration, 1.0))
    if heading_net is not None:
        angle, concentration = body_measurement(gray, k, ray, z, up, heading_net)
        measurements.append((angle, concentration, 0.85))
    total = sum(w for _, _, w in measurements)
    combined = sum(w * c * np.exp(1j * a) for a, c, w in measurements) / total
    return float(np.angle(combined)), float(abs(combined)), float(prob)


def direction_quality(concentration, probability):
    return np.clip((probability - 0.16) / 0.55, 0, 1) * np.clip(
        (concentration - 0.28) / 0.62, 0, 1
    )


def fit_anatomy(angles, fps):
    """Fit signed directions locally, interpolating on the circle between reliable samples."""
    indices = np.flatnonzero(np.isfinite(angles))
    supported = []
    fitted = []
    radius = max(2, round(0.45 * fps))
    for i in indices:
        lo, hi = np.searchsorted(indices, [i - radius, i + radius + 1])
        near = indices[lo:hi]
        if len(near) < 3:
            continue
        dt = (near - i) / fps
        temporal = np.exp(-0.5 * (dt / max(0.21, 1 / fps)) ** 2)
        center = np.angle(temporal @ np.exp(1j * angles[near]))
        y = wrap(angles[near] - center)
        weights = temporal
        for _ in range(3):
            mean_t = weights @ dt / weights.sum()
            mean_y = weights @ y / weights.sum()
            slope = ((weights * (dt - mean_t)) @ y) / max(
                weights @ (dt - mean_t) ** 2, 1e-8
            )
            intercept = mean_y - slope * mean_t
            residual = abs(wrap(y - intercept - slope * dt))
            weights = temporal * np.minimum(
                1, np.deg2rad(13) / np.maximum(residual, 1e-8)
            )
        if np.count_nonzero(residual < np.deg2rad(25)) >= 3 and np.median(
            residual
        ) < np.deg2rad(24):
            fitted.append(center + intercept)
            supported.append(i)
    t = np.arange(len(angles))
    if len(supported) < 3:
        return np.zeros(len(t)), np.zeros(len(t))
    measured = np.asarray(supported)
    reference = np.interp(t, measured, np.unwrap(fitted))
    j = np.searchsorted(measured, t)
    left = measured[(j - 1).clip(min=0)]
    right = measured[j.clip(max=len(measured) - 1)]
    nearest = np.minimum(abs(t - left), abs(t - right)) / fps
    # A short, bracketed occlusion supports interpolation. Long gaps and end
    # extrapolations progressively return control to the other observations.
    bracketed = (left != right) & ((right - left) / fps <= 1.6)
    support = np.clip(1 - np.maximum(0, nearest - 0.32) / 0.60, 0, 1)
    support[bracketed] = np.maximum(0.75, support[bracketed])
    return reference, support


def circular_fusion(first, second, first_weight, second_weight, fps):
    """Fit absolute directions on a periodic grid without a branch cut between sources."""
    grid = np.arange(240) * (2 * np.pi / 240)
    costs = -first_weight[:, None] * np.cos(grid - first[:, None])
    costs -= second_weight[:, None] * np.cos(grid - second[:, None])
    if fps < 10:
        return slow_sample_path(grid, costs, np.arange(len(costs)), fps)
    return velocity_path(grid, costs, fps)


def angle_track(base, evidence, fps, guard_wrap=False):
    """Fit a circular track to independent signed observations and bridge unsupported intervals."""
    a, concentration, probability = np.asarray(evidence).T
    quality = direction_quality(concentration, probability)
    trusted = np.flatnonzero(quality > 0.32)
    if len(trusted) < 2:
        return base.copy(), quality
    # Estimate a local angular velocity from image-supported frames. A short bilateral
    # temporal fit retains actual motion through the angle wrap and damps isolated bad detections.
    fitted = []
    for i in trusted:
        radius = max(2, round(0.22 * fps))
        lo, hi = np.searchsorted(trusted, [i - radius, i + radius + 1])
        nearby = trusted[lo:hi]
        dt = (nearby - i) / fps
        w = quality[nearby] * np.exp(-0.5 * (dt / 0.115) ** 2)
        mode = np.angle(np.sum(w * np.exp(1j * a[nearby])))
        y = wrap(a[nearby] - mode)
        w *= np.minimum(1.0, np.deg2rad(18) / np.maximum(np.abs(y), 1e-6))
        total = w.sum()
        tbar = w @ dt / total
        slope = ((w * (dt - tbar)) @ y) / max((w * (dt - tbar) ** 2).sum(), 1e-7)
        fitted.append(mode + (w @ y) / total - slope * tbar)
    t = np.arange(len(base))
    absolute = np.interp(t, trusted, np.unwrap(fitted))
    right = np.searchsorted(trusted, t)
    left = trusted[np.maximum(right - 1, 0)]
    right = trusted[np.minimum(right, len(trusted) - 1)]
    # The gap may include independent character motion. Two distant anchors do not
    # justify replacing the parent trajectory with a fully certain heading.
    nearest = np.minimum(abs(t - left), abs(t - right)) / fps
    bracket = (t >= trusted[0]) & (t <= trusted[-1])
    q = np.interp(t, trusted, quality[trusted])
    blend = q * np.where(
        bracket, np.clip(1 - nearest / 3.0, 0.45, 1), np.clip(1 - nearest / 0.32, 0, 1)
    )
    # Parent retains its local precision when the independent estimates agree.
    delta = wrap(absolute - base)
    gain = np.clip(0.45 + abs(delta) / np.deg2rad(34), 0.45, 1)
    fraction = blend * gain
    track = base + fraction * delta
    if np.any(guard_wrap):
        # Near antipodal disagreement the two shortest arcs exchange sign. A
        # fractional correction can jump even if both observations move smoothly.
        cut = abs(np.diff(delta)) > np.pi
        jump = abs(wrap(np.diff(track))) > np.deg2rad(25 + 180 / fps)
        allowed = np.broadcast_to(guard_wrap, base.shape)
        if np.any(cut & jump & (allowed[1:] | allowed[:-1])):
            track = circular_fusion(
                base, absolute, 6 * (1 - fraction), 6 * fraction, fps
            )
    return track, quality


def sequence_track(base, measurements, fps):
    reference, quality = angle_track(base, measurements, fps)
    if fps < 10 or np.count_nonzero(quality > 0.32) < 2:
        return reference, quality
    grid = np.arange(120) * (2 * np.pi / 120)

    def angular_cost(values, scale, limit):
        return np.minimum(
            (1 - np.cos(grid[None, :] - values[:, None])) / np.deg2rad(scale) ** 2,
            limit,
        )

    direct = np.asarray(measurements)[:, 0]
    conflict = abs(wrap(reference - base))
    parent_weight = 0.16 + 0.65 * np.exp(-0.5 * (conflict / np.deg2rad(18)) ** 2)
    cost = quality[:, None] ** 2 * angular_cost(direct, 8, 6)
    cost += 0.85 * angular_cost(reference, 10, 9)
    cost += parent_weight[:, None] * angular_cost(base, 12, 6)
    track = velocity_path(grid, cost, fps)
    return smooth_samples(track, np.arange(len(track)), len(track), fps), quality


def conflicting_turns(head, body, times, fps):
    """Intervals where the head proposes a large turn absent from body motion."""
    horizon = max(1, round(0.6 * fps))
    changes = np.zeros(len(times) + 1, dtype=int)
    for offset in range(1, min(len(times), horizon + 1)):
        head_delta = wrap(head[offset:] - head[:-offset])
        difference = wrap(head_delta - wrap(body[offset:] - body[:-offset]))
        starts = np.flatnonzero(
            (times[offset:] - times[:-offset] <= horizon)
            & (abs(head_delta) > np.deg2rad(60))
            & (abs(difference) > np.deg2rad(55))
        )
        changes[starts] += 1
        changes[starts + offset + 1] -= 1
    return np.cumsum(changes[:-1]) > 0


def check_head_motion(base, head, anatomy, protected, fps, measure):
    """Reopen head-dominated intervals only when their motion conflicts with the body."""
    verified = np.zeros(len(head), dtype=bool)
    corrected = head.copy()
    stride = max(1, round(0.16 * fps))
    margin = max(stride, round(0.6 * fps))
    boundaries = np.flatnonzero(np.diff(np.r_[False, protected, False]))
    for start, stop in boundaries.reshape(-1, 2):
        times = np.arange(start, stop)
        suspect = conflicting_turns(head[times], base[times], times, fps)
        if not suspect.any():
            continue
        window = cv2.dilate(
            suspect.astype(np.uint8)[None], np.ones((1, 2 * margin + 1), np.uint8)
        )[0]
        edges = np.flatnonzero(np.diff(np.r_[False, window.astype(bool), False]))
        for lo, hi in edges.reshape(-1, 2) + start:
            ids = np.unique(np.r_[np.arange(lo, hi, stride), hi - 1])
            angles = np.array([measure(i) for i in ids])
            valid = np.isfinite(angles)
            ids, angles = ids[valid], angles[valid]
            if len(ids) >= 3:
                sparse = np.full(hi - lo, np.nan)
                sparse[ids - lo] = angles
                fitted, weight = fit_anatomy(sparse, fps)
                reliable = (weight[ids - lo] > 0.9) & (
                    abs(wrap(angles - fitted[ids - lo])) < np.deg2rad(25)
                )
                ids = ids[reliable]
                if len(ids) >= 3:
                    if conflicting_turns(head[ids], fitted[ids - lo], ids, fps).any():
                        anatomy[ids] = sparse[ids - lo]
                        verified[lo:hi] = weight > 0.9
                    continue
            # With no opening torso observations, preserve the body's relative
            # motion and anchor its unknown azimuth to the far side of the suspect turn.
            if lo == 0:
                anchor = min(hi, len(head) - 1)
                direction = head[anchor]
                # Use a measured body direction at the handoff if the following
                # samples support it. One isolated shoulder/hip estimate is insufficient.
                following = anatomy[anchor : anchor + margin + 1]
                if np.isfinite(following).sum() >= 3:
                    reference, support = fit_anatomy(following, fps)
                    if support[0] > 0.9:
                        direction = reference[0]
                corrected[:hi] = base[:hi] + wrap(direction - base[anchor])
    return corrected, verified


def anchored_head_track(base, head, observations, fps):
    """Bridge a transient head/body conflict using the body motion between agreed headings."""
    indices = np.array(
        [i for i, o in enumerate(observations) if o is not None and o.parts is not None]
    )
    if len(indices) < 3:
        return head
    offsets = wrap(head - base)
    support = np.zeros(len(base))
    scores = np.stack([observations[i].scores for i in indices])
    strength = heading_support(scores, base[indices])
    alternative = heading_support(scores, head[indices])
    head_support = np.zeros(len(base))
    for j, i in enumerate(indices):
        parts = observations[i].parts.support
        visible = min(parts[0], max(parts[2], min(parts[3:])))
        support[i] = strength[j] * visible
        head_support[i] = alternative[j] * visible
    anchors = np.flatnonzero((support >= 0.65) & (abs(offsets) <= np.deg2rad(13)))
    result = head.copy()
    for lo, hi in itertools.pairwise(anchors):
        if hi - lo < 3 or hi - lo > 2.5 * fps:
            continue
        sl = slice(lo, hi + 1)
        extra_turn = abs(np.sum(wrap(np.diff(offsets[sl])))) > np.pi
        body_mass, head_mass = np.mean(support[sl]), np.mean(head_support[sl])
        # A full extra revolution between agreeing endpoints needs independent
        # directional evidence, especially when the body track stays continuous.
        if (
            abs(offsets[sl]).max() < np.deg2rad(22)
            or body_mass < 0.32
            or body_mass < head_mass + (0 if extra_turn else 0.025)
            or np.max(abs(wrap(np.diff(base[sl])))) > np.deg2rad(12 + 140 / fps)
        ):
            continue
        correction = np.linspace(offsets[lo], offsets[hi], hi - lo + 1)
        result[sl] = base[sl] + correction
    return result


def refine(
    frames,
    measurements,
    fps,
    observations=None,
    sequence=False,
    anatomy=None,
    protected=None,
    measure_torso=None,
    body_consensus=False,
):
    p = np.asarray([f["position"] for f in frames])
    base = np.arctan2(p[:, 0], -p[:, 1])
    if sequence:
        track, quality = sequence_track(base, measurements, fps)
    else:
        track, quality = angle_track(
            base,
            measurements,
            fps,
            guard_wrap=(~protected if protected is not None else anatomy is not None),
        )
    head_track = track
    if anatomy is not None:
        if measure_torso is not None and protected is not None:
            head_track, verified = check_head_motion(
                base, head_track, anatomy, protected, fps, measure_torso
            )
            protected = protected & ~verified
            track = head_track
        if body_consensus and observations is not None:
            head_track = anchored_head_track(base, head_track, observations, fps)
            track = head_track
        reference, weight = fit_anatomy(anatomy, fps)
        if protected is not None:
            weight[protected] = 0
        if np.any(weight):
            track = circular_fusion(
                head_track, reference, 0.15 + 3 * (1 - weight), 12 * weight, fps
            )
        for i, frame in enumerate(frames):
            frame["anatomical_heading_observed"] = bool(np.isfinite(anatomy[i]))
            frame["anatomical_heading_weight"] = float(weight[i])
            frame["anatomical_heading_adjustment_deg"] = float(
                np.rad2deg(wrap(track[i] - head_track[i]))
            )
    if observations is not None:
        indices = [i for i, o in enumerate(observations) if o is not None]
        if indices:
            outputs = np.stack([observations[i].scores for i in indices])
            for i, value in zip(
                indices, heading_support(outputs, track[indices]), strict=True
            ):
                frames[i]["azimuth_support"] = float(value)
    for frame, angle, support, adjustment in zip(
        frames, track, quality, wrap(head_track - base), strict=True
    ):
        rotate_heading(frame, angle)
        frame["head_heading_support"] = float(support)
        frame["head_heading_adjustment_deg"] = float(np.rad2deg(adjustment))
    for i in range(1, len(frames)):
        if np.dot(frames[i - 1]["quaternion"], frames[i]["quaternion"]) < 0:
            frames[i]["quaternion"] = (-np.array(frames[i]["quaternion"])).tolist()
