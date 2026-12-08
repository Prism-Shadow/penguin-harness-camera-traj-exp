"""Estimate the pelvis vertical in optical coordinates from calibrated views of body and scene."""

import cv2
import numpy as np
from body_view import CV_AXES
from heading import matrix_quaternion, rotation

HEIGHT, WIDTH = 48, 64
# (width, height, optical y at the center) in normalized pinhole image coordinates.
WINDOWS = ((1.08, 0.64, 0.0), (0.50, 0.39, 0.045), (0.46, 0.40, 0.22))


def calibrated_views(image, k):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    result = []
    for width, height, y in WINDOWS:
        sx, sy = k[0, 0] * width / WIDTH, k[1, 1] * height / HEIGHT
        matrix = np.array(
            [
                [sx, 0, k[0, 2] - sx * (WIDTH - 1) / 2],
                [0, sy, k[1, 2] + y * k[1, 1] - sy * (HEIGHT - 1) / 2],
            ]
        )
        result.append(
            cv2.warpAffine(
                gray,
                matrix,
                (WIDTH, HEIGHT),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )
    return np.stack(result)


def view_input(patches):
    x = patches.astype(np.float32) / 255.0
    return (x - x.mean(axis=(-2, -1), keepdims=True)) / np.maximum(
        x.std(axis=(-2, -1), keepdims=True), 0.12
    )


def normalize_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def local_trend(values, weights, fps, span=0.15):
    """Fit local lines at observed frames and interpolate between their fitted values."""
    observed = np.flatnonzero(weights > 0)
    if not len(observed):
        return values.copy()
    times = np.arange(len(weights))
    fitted = values[observed].copy()
    radius = max(2, int(np.ceil(2.8 * span * fps)))
    for j, i in enumerate(observed):
        lo, hi = max(0, i - radius), min(len(weights), i + radius + 1)
        dt = (times[lo:hi] - i) / fps
        kernel = np.exp(-0.5 * (dt / max(span, radius / (2.8 * fps))) ** 2)
        w = weights[lo:hi] * kernel
        total = w.sum()
        if total < 1e-7:
            continue
        mean_t = w @ dt / total
        centered = dt - mean_t
        v = values[lo:hi]
        slope = (w * centered) @ v / max(w @ (centered**2), 1e-7)
        # At either end the camera can have unknown acceleration. Bound extrapolation.
        fitted[j] = (w @ v) / total - slope * np.clip(mean_t, -span, span)
    if len(observed) == len(times):
        return fitted
    # Missing frames share the same two anchors. Outside their range hold the
    # nearest tilt instead of extrapolating angular velocity through an occlusion.
    return np.column_stack([np.interp(times, observed, v) for v in fitted.T])


def align_up(r, p, up, target_azimuth):
    """Align the optical up axis, then restore azimuth while preserving camera-space pelvis."""
    observed = normalize_rows(up) * CV_AXES
    current = r[2]
    axis = np.cross(current, observed)
    length = np.linalg.norm(axis)
    new_r = r
    if length >= 1e-8 and current @ observed > 0:
        delta = cv2.Rodrigues(axis * (np.arctan2(length, current @ observed) / length))[
            0
        ]
        new_r = r @ delta.T
    center = r.T @ p
    new_p = new_r @ center
    if np.hypot(*new_p[:2]) < 1e-7:
        return new_r, new_p
    turn = target_azimuth - np.arctan2(new_p[0], -new_p[1])
    c, s = np.cos(turn), np.sin(turn)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return rz @ new_r, rz @ new_p


def supported_curve(times, good, anchors):
    """Cubic Hermite interpolation with bounded endpoint tangents on each missing interval."""
    straight = np.column_stack([np.interp(times, good, a) for a in anchors.T])
    for j in np.flatnonzero(np.diff(good) > 1):
        left, right = good[j : j + 2]
        gap = right - left
        diff = anchors[j + 1] - anchors[j]
        before = j - 1 if j > 0 and good[j] - good[j - 1] == 1 else j
        after = j + 2 if j + 2 < len(good) and good[j + 2] - good[j + 1] == 1 else j + 1
        v0 = anchors[j] - anchors[before] if before != j else diff / gap
        v1 = anchors[after] - anchors[j + 1] if after != j + 1 else diff / gap
        sign = np.sign(diff)
        m0 = sign * np.clip(v0 * gap * sign, 0, 1.5 * abs(diff))
        m1 = sign * np.clip(v1 * gap * sign, 0, 1.5 * abs(diff))
        u = np.arange(1, gap)[:, None] / gap
        straight[left + 1 : right] = (
            anchors[j]
            + u * u * (3 - 2 * u) * diff
            + u * (1 - u) ** 2 * m0
            - u * u * (1 - u) * m1
        )
    return straight


def clear_observations(observations, outputs, fps):
    """Exclude pose measurements adjacent to an occluder before decoding azimuth or depth."""
    logits = np.asarray(outputs)[:, 7]
    bad = logits > 0
    radius = max(1, round(0.16 * fps))
    mask = bad.copy()
    for offset in range(1, min(radius + 1, len(bad))):
        mask[offset:] |= bad[:-offset]
        mask[:-offset] |= bad[offset:]
    clear = [
        None if outside else obs
        for obs, outside in zip(observations, mask, strict=True)
    ]
    return clear if sum(obs is not None for obs in clear) >= 2 else observations


def guarded_visibility(visible, fps):
    """Keep anchor frames outside the partial-body obstruction on either side of each crossing."""
    strength = 1 - visible
    extended = strength.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, strength > 0.50, False]))
    for lo, end in edges.reshape(-1, 2):
        duration = (end - lo) / fps
        radius = max(2, round(fps * np.clip(0.22 + 0.25 * duration, 0.32, 0.90)))
        start, stop = max(0, lo - radius), min(len(visible), end + radius)
        time = np.arange(start, stop)
        distance = np.maximum.reduce((lo - time, time - end + 1, np.zeros(len(time))))
        influence = np.clip((radius + 1 - distance) / (0.42 * radius), 0, 1)
        extended[start:stop] = np.maximum(
            extended[start:stop], strength[lo:end].max() * influence
        )
    return 1 - extended


def constrain_by_hips(target, samples, fps, excluded):
    """Project optical up onto the plane perpendicular to the measured hip line."""
    indices = np.flatnonzero(np.isfinite(samples).all(axis=1) & ~excluded)
    anchors, axes = [], []
    radius = max(2, round(0.45 * fps))
    for i in indices:
        lo, hi = np.searchsorted(indices, [i - radius, i + radius + 1])
        nearby = indices[lo:hi]
        if len(nearby) < 3:
            continue
        # Average unoriented lines. A swapped left/right label has the same
        # outer product. Discard isolated poses that disagree with their neighbors.
        lines = samples[nearby]
        weights = np.exp(-0.5 * ((nearby - i) / max(1, 0.18 * fps)) ** 2)
        axis = np.linalg.eigh((lines.T * weights) @ lines)[1][:, -1]
        consistent = abs(lines @ axis) >= np.cos(np.deg2rad(25))
        if consistent.sum() < 3 or not consistent[np.searchsorted(nearby, i)]:
            continue
        weights *= consistent
        axis = np.linalg.eigh((lines.T * weights) @ lines)[1][:, -1]
        if axes and axis @ axes[-1] < 0:
            axis = -axis
        axes.append(axis)
        anchors.append(i)

    times = np.arange(len(target))
    if len(anchors) < 3:
        return target, np.zeros(len(target))
    anchors = np.asarray(anchors)
    axes = np.asarray(axes)
    lateral = normalize_rows(
        np.column_stack([np.interp(times, anchors, v) for v in axes.T])
    )

    def neighbors(indices):
        right = np.searchsorted(indices, times)
        return (right - 1).clip(min=0), right.clip(max=len(indices) - 1)

    # Brief detection gaps still have nearby support. Attenuate the constraint
    # at longer gaps, at protected poses and when the projection is ill-conditioned.
    left, right = neighbors(anchors)
    distances = abs(np.stack((anchors[left], anchors[right])) - times) / fps
    weights = np.clip((0.55 - distances) / 0.39, 0, 1)
    # Two agreeing anchors support the short interval between them, avoiding
    # a one-frame return toward the prior at the midpoint of a detection gap.
    agreement = abs((axes[left] * axes[right]).sum(axis=1))
    corroboration = (left != right) * np.clip((agreement - 0.75) / 0.20, 0, 1)
    support = np.minimum(1, weights.max(axis=0) + corroboration * weights.min(axis=0))
    if excluded.any():
        blocked = np.flatnonzero(excluded)
        left, right = neighbors(blocked)
        distance = np.minimum(abs(times - blocked[left]), abs(times - blocked[right]))
        support *= np.clip(distance / (0.24 * fps), 0, 1)
    orthogonal = target - (target * lateral).sum(axis=1)[:, None] * lateral
    support *= np.clip((np.linalg.norm(orthogonal, axis=1) - 0.35) / 0.35, 0, 1)
    corrected = normalize_rows(
        target * (1 - support[:, None]) + normalize_rows(orthogonal) * support[:, None]
    )
    return np.where(support[:, None] > 0, corrected, target), support


def refine(
    frames,
    outputs,
    fps,
    recover=False,
    gravity_samples=None,
    guard=False,
    visible_arcs=False,
    adaptive_guard=False,
    hip_axes=None,
    protected=None,
):
    preds = np.asarray(outputs)
    matrices = np.stack([rotation(f["quaternion"]) for f in frames])
    positions = np.asarray([f["position"] for f in frames])
    center = np.einsum("nji,nj->ni", matrices, positions)
    az = np.unwrap(np.arctan2(positions[:, 0], -positions[:, 1]))
    original_up = matrices[:, 2] * CV_AXES
    predicted = normalize_rows(preds[:, :3] + preds[:, 3:6])
    if gravity_samples is not None:
        known = [i for i, g in enumerate(gravity_samples) if g is not None]
        if known:
            # Interpolate only between nearby geometric observations. Retain the
            # learned pelvis-to-gravity tilt even when the scene vertical is well observed.
            ti = np.arange(len(frames))
            delta = np.stack(
                [gravity_samples[i] - normalize_rows(preds[i, :3]) for i in known]
            )
            correction = np.column_stack([np.interp(ti, known, v) for v in delta.T])
            right = np.searchsorted(known, ti)
            left = np.asarray(known)[np.maximum(0, right - 1)]
            right = np.asarray(known)[np.minimum(right, len(known) - 1)]
            distance = np.minimum(abs(ti - left), abs(ti - right)) / fps
            scale = np.clip(1 - distance / 0.32, 0, 1)
            predicted = normalize_rows(predicted + correction * (0.85 * scale[:, None]))
    sigma = np.exp(np.clip(preds[:, 6], -4, 0.2))
    blocked = 1 / (1 + np.exp(-np.clip(preds[:, 7], -25, 25)))
    visible = np.clip((0.85 - blocked) / 0.65, 0, 1) if recover else np.ones(len(az))
    if adaptive_guard:
        visible = guarded_visibility(visible, fps)
    elif guard:
        # The parent uses temporal filtering, so nearby poses can share the occluder's depth.
        # Use clear runs on either side as anchors and feather the guard interval.
        radius = max(1, round(0.24 * fps))
        strength = 1 - visible
        extended = strength.copy()
        for offset in range(1, min(radius + 1, len(visible))):
            attenuate = min(1.0, (radius + 1 - offset) / max(1, 0.45 * radius))
            extended[offset:] = np.maximum(
                extended[offset:], strength[:-offset] * attenuate
            )
            extended[:-offset] = np.maximum(
                extended[:-offset], strength[offset:] * attenuate
            )
        visible = 1 - extended
    weight = visible / np.maximum(sigma, 0.035)
    trend = normalize_rows(local_trend(predicted, weight, fps))
    # Preserve the earlier estimate when the new calibrated view is uninformative.
    strength = np.clip(1 - (sigma - 0.09) / 0.33, 0.22, 0.97)
    bridge = np.zeros(len(az))
    gap_seconds = np.zeros(len(az))
    if recover and np.any(visible > 0.5):
        strength = np.maximum(strength, 0.85 * (1 - visible))
        clean = visible**3
        # A sample with a covered pelvis may have locked onto the occluder.
        # Only bridge bounded gaps bracketed by confident body detections.
        good = np.flatnonzero(visible >= 0.65)
        if len(good) >= 2:
            t = np.arange(len(az))
            left = np.searchsorted(good, t, side="right") - 1
            right = np.searchsorted(good, t, side="left")
            bracket = (left >= 0) & (right < len(good))
            gap = good[np.minimum(right, len(good) - 1)] - good[np.maximum(left, 0)]
            if visible_arcs:
                bridge = (1 - visible) * bracket
                gap_seconds = np.where(bracket & (gap > 1), gap / fps, 0.0)
            else:
                bridge = (1 - visible) * bracket * (gap <= 4 * fps)

            def repair(v):
                anchors = local_trend(v, clean, fps, span=0.11)[good]
                interp = (
                    supported_curve(t, good, anchors)
                    if guard
                    else np.column_stack([np.interp(t, good, a) for a in anchors.T])
                )
                return v + bridge[:, None] * (interp - v)

            center = repair(center)
            if visible_arcs:
                # Count revolutions only through visible observations. A false turn traced on
                # the occluder must not change which arc connects two observed headings.
                seen_angles = np.unwrap(az[good])
                measured = np.interp(t, good, seen_angles)
                anchors = local_trend(measured[:, None], clean, fps, span=0.11)[good]
                interp = supported_curve(t, good, anchors)[:, 0]
                az += bridge * np.angle(np.exp(1j * (interp - az)))
            else:
                az = repair(az[:, None])[:, 0]
    target = normalize_rows(
        original_up * (1 - strength[:, None]) + trend * strength[:, None]
    )
    if hip_axes is not None:
        # A guarded, interpolated pose already uses anchors across an obstruction.
        # Outside such gaps mirrored human detections provide independent visibility.
        excluded = bridge >= 0.5
        if protected is not None:
            excluded |= protected
        target, hip_weight = constrain_by_hips(target, hip_axes, fps, excluded)
    last = None
    for i, frame in enumerate(frames):
        r, p = align_up(matrices[i], matrices[i] @ center[i], target[i], az[i])
        q = matrix_quaternion(r)
        if last is not None and q @ last < 0:
            q = -q
        last = q
        if hip_axes is not None:
            frame["anatomical_tilt_weight"] = float(hip_weight[i])
        if visible_arcs:
            frame["occlusion_bracket_s"] = float(gap_seconds[i])
            if visible[i] < 0.35 and bridge[i] < 0.5:
                frame["occlusion_recovery"] = "unbracketed"
            elif bridge[i] >= 0.5:
                frame["occlusion_recovery"] = "interpolated"
            else:
                frame["occlusion_recovery"] = (
                    "observed"
                    if frame.get("observation", "observed") != "predicted"
                    else "predicted"
                )
        if recover:
            frame["occlusion_bridged"] = bool(bridge[i] >= 0.5)
        frame.update(
            position=p.tolist(),
            quaternion=q.tolist(),
            pelvis_occlusion_score=float(blocked[i]),
        )
