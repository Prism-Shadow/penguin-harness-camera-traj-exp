"""Track a person exiting and returning to the same border of a fixed shot."""

import itertools
from functools import lru_cache
from time import perf_counter

import cv2
import numpy as np
from heading import CV_AXES, rotation
from human_heading import landmarks
from subject_track import slerp, torso_from_pose, torso_histogram


def foreground_box(image, background, corners):
    change = cv2.absdiff(image, background)
    fixed = corners[change[corners[:, 1], corners[:, 0]].max(axis=1) < 16]
    if len(fixed) < 0.62 * len(corners) or np.any(
        np.ptp(fixed, axis=0) < 0.45 * np.array(change.shape[1::-1])
    ):
        raise ValueError("moving background")
    mask = cv2.morphologyEx(
        cv2.bitwise_not(cv2.inRange(change, (0, 0, 0), (22, 22, 22))),
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
    )
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    boxes = stats[stats[:, -1] >= max(10, mask.size * 0.00075)]
    if not len(boxes):
        return np.full(4, np.nan)
    x, _, w, h, area = boxes[np.argmax(boxes[:, -1])]
    # A railing can split the head, torso and legs into separate components.
    margin = max(3, 0.35 * h)
    aligned = (boxes[:, 0] < x + w + margin) & (boxes[:, 0] + boxes[:, 2] > x - margin)
    if np.any(~aligned & (boxes[:, -1] > 0.28 * area)):
        raise ValueError("competing foregrounds")
    parts = boxes[aligned & (boxes[:, -1] >= 0.04 * area)]
    return np.r_[parts[:, :2].min(0), (parts[:, :2] + parts[:, 2:4]).max(0)]


def passages(boxes, size, fps):
    visible = np.flatnonzero(np.isfinite(boxes[:, 0]))
    runs = np.split(visible, np.flatnonzero(np.diff(visible) > max(1, 0.24 * fps)) + 1)
    if (
        not len(visible)
        or visible[0] > 0.24 * fps
        or len(boxes) - 1 - visible[-1] > 0.24 * fps
    ):
        return []
    if len(runs) < 2 or any(len(run) < max(3, 0.48 * fps) for run in runs):
        return []
    sides = []
    for left, right in itertools.pairwise(runs):
        if (right[0] - left[-1]) / fps > 3:
            return []

        # Both fragments must reach the same border and move away from it on
        # either side of the gap. A pillar in the interior is a different case.
        def distance(ids):
            return np.column_stack((boxes[ids, 0], size[0] - boxes[ids, 2])) / size[0]

        before, after = distance(left), distance(right)
        ends = np.maximum(before[-1], after[0])
        retreat = np.minimum(
            np.quantile(before, 0.8, axis=0) - before[-1],
            np.quantile(after, 0.8, axis=0) - after[0],
        )
        fits = (ends < 0.06) & (retreat > 0.20)
        if not fits.any():
            return []
        sides.append(int(np.argmax(np.where(fits, retreat, -1))))
    return runs, sides


def fit_pass(paths, boxes, ids, k, fps, net, elapsed, decode):
    # Use the visible foreground to aim the pose crop. Retain the recent crop
    # scale when a rail hides the lower body so the remaining head isn't fitted
    # as an entire, much more distant person.
    track, heights, hip_offsets, colors = [], [], [], []
    stride = max(1, round(0.20 * fps))
    next_sample = ids[0]
    for i in range(ids[0], ids[-1] + 1):
        if i < next_sample:
            continue
        next_sample = i + max(1, stride // 2)
        b = boxes[i]
        if not np.isfinite(b[0]):
            continue
        start = perf_counter()
        x, y, right, bottom = b
        h = bottom - y
        height = max(h, 0.96 * np.median(heights[-3:])) if heights else h
        if right - x < 0.09 * height or h < 0.42 * height:
            continue
        ratio = np.clip(np.median(hip_offsets[-3:]), 0.40, 0.72) if heights else 0.54
        guess = np.array([(x + right) / 2, y + ratio * height])
        roi = (guess, max(12, 0.68 * height, 0.65 * (right - x)), np.array([0.0, -1.0]))
        decoding = perf_counter()
        image = cv2.imread(str(paths[i]))
        decode[i] += perf_counter() - decoding
        obs = torso_from_pose(landmarks(image, roi, net), roi, k)
        elapsed[i] += perf_counter() - start
        if (
            obs is None
            or obs.orientation is None
            or not x - 0.1 * height <= obs.hip[0] <= right + 0.1 * height
            or not 0.22 * height < obs.hip[1] - y < 0.85 * height
        ):
            continue
        next_sample = i + stride
        track.append((i, obs))
        heights.append(max(h, height * 0.98))
        hip_offsets.append((obs.hip[1] - y) / heights[-1])
        hist = torso_histogram(image, obs.hip, obs.span)
        if hist is not None:
            colors.append(hist)
    if len(track) < 3 or not colors:
        return None
    measured = np.array([i for i, _ in track])
    if np.diff(np.r_[ids[0], measured, ids[-1]]).max() > max(2, 0.85 * fps):
        return None
    hips = np.array([o.hip for _, o in track])
    quats = np.array([o.orientation for _, o in track])
    depths = np.log([o.depth for _, o in track])
    # Average rotations on SO(3), rejecting isolated opposite-facing estimates.
    targets, log_depth = [], []
    for i in measured:
        distances = abs(measured - i)
        use = distances <= max(0.5 * fps, np.partition(distances, 2)[2])
        local = quats[use]
        agreement = np.abs(local @ local.T)
        medoid = np.argmax(agreement.sum(axis=1))
        weight = np.exp(-0.5 * ((measured[use] - i) / (0.32 * fps)) ** 2)
        weight *= agreement[medoid] >= np.cos(np.deg2rad(40) / 2)
        targets.append(np.linalg.eigh(local.T @ (weight[:, None] * local))[1][:, -1])
        log_depth.append(np.median(depths[use]))
    rows = {}
    # A small railing fragment can jump between legs. Median-filter the
    # foreground bounds in this pass, including partially clipped frames.
    envelope = np.stack(
        [
            np.interp(np.arange(ids[0], ids[-1] + 1), ids, boxes[ids, j])
            for j in range(4)
        ],
        axis=1,
    )
    radius = max(1, round(0.08 * fps))
    envelope = np.median(
        np.lib.stride_tricks.sliding_window_view(
            np.pad(envelope, ((radius, radius), (0, 0)), mode="edge"),
            2 * radius + 1,
            axis=0,
        ),
        axis=2,
    )
    for i in range(ids[0], ids[-1] + 1):
        j = np.clip(np.searchsorted(measured, i), 0, len(measured) - 1)
        l = max(0, j - 1)
        f = np.clip((i - measured[l]) / max(1, measured[j] - measured[l]), 0, 1)
        xy = hips[l] * (1 - f) + hips[j] * f
        if i < measured[0] or i > measured[-1]:
            end = measured[0] if i < measured[0] else measured[-1]
            b, ref = envelope[i - ids[0]], envelope[end - ids[0]]
            xy[0] = np.clip(xy[0] + (b[0] + b[2] - ref[0] - ref[2]) / 2, b[0], b[2])
            # Changes in the visible length of a leg do not measure vertical travel.
            span = track[0 if i < measured[0] else -1][1].span
            xy[1] += np.clip(b[1] - ref[1], -0.20 * span, 0.20 * span)
        q = slerp(targets[l], targets[j], f)
        rows[i] = (
            xy,
            (1 - f) * log_depth[l] + f * log_depth[j],
            q,
            bool(measured[j] == i),
        )
    # Bound the appearance comparison on long clips.
    samples = np.linspace(0, len(colors) - 1, min(24, len(colors))).round().astype(int)
    return rows, np.stack(colors)[samples]


def solve(paths, params, k, load_landmarks):
    """Return None unless the image evidence supports both visible passages."""
    fps = params["fps"]
    size = np.array([params["width"], params["height"]])
    thumb = np.maximum(1, np.rint(size * min(1, 176 / max(size))).astype(int))
    if min(thumb) < 20 or len(paths) < max(7, 1.3 * fps):
        return None
    elapsed = np.zeros(len(paths))
    decode = np.zeros(len(paths))

    @lru_cache(maxsize=33)
    def small(i):
        start = perf_counter()
        im = cv2.imread(str(paths[i]))
        decode[i] += perf_counter() - start
        if im is None or im.shape[:2] != tuple(size[::-1]):
            raise ValueError(f"Invalid or incorrectly sized PNG: {paths[i].name}")
        sm = cv2.resize(im, tuple(thumb), interpolation=cv2.INTER_AREA)
        elapsed[i] += perf_counter() - start
        return sm

    probe = np.unique(
        np.linspace(0, len(paths) - 1, min(25, len(paths))).round().astype(int)
    )
    # Reject moving shots before computing a dense foreground sequence.
    middle = small(probe[len(probe) // 2])
    if np.mean(cv2.absdiff(middle, small(0)).max(axis=2) > 22) > 0.40:
        return None
    bg = np.median([small(i) for i in probe], axis=0).astype(np.uint8)
    corners = cv2.goodFeaturesToTrack(
        cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), 120, 0.012, 4
    )
    if corners is None or len(corners) < 16:
        return None
    corners = corners[:, 0].round().astype(int)
    boxes = np.full((len(paths), 4), np.nan)

    def locate(i):
        image = small(i)
        start = perf_counter()
        try:
            boxes[i] = foreground_box(image, bg, corners) * np.tile(size / thumb, 2)
        except ValueError:
            return False
        elapsed[i] += perf_counter() - start
        return True

    if not all(locate(i) for i in probe) or np.isfinite(boxes[probe, 0]).all():
        return None
    if not all(locate(i) for i in np.setdiff1d(np.arange(len(paths)), probe)):
        return None
    visible = np.isfinite(boxes[:, 0])
    # Drop isolated residuals in an otherwise empty border interval.
    isolated = np.flatnonzero(visible[1:-1] & ~visible[:-2] & ~visible[2:]) + 1
    boxes[isolated] = np.nan
    segments = passages(boxes, size, fps)
    if not segments:
        return None
    runs, sides = segments
    net = load_landmarks()
    rows = {}
    confirmed = set()
    bracket = np.zeros(len(paths))
    outside = np.zeros(len(paths), dtype=bool)
    previous = None
    for n, ids in enumerate(runs):
        fitted = fit_pass(paths, boxes, ids, k, fps, net, elapsed, decode)
        if fitted is None:
            return None
        local, colors = fitted
        rows.update(local)
        if previous is not None:
            overlap = np.minimum(previous[:, None, :], colors[None, :, :]).sum(axis=2)
            if (
                min(
                    np.quantile(overlap.max(axis=0), 0.65),
                    np.quantile(overlap.max(axis=1), 0.65),
                )
                < 0.55
            ):
                return None
            a, b = runs[n - 1][-1], ids[0]
            xy0, xy1 = rows[a][0], local[b][0]
            last = max(i for i in range(runs[n - 1][0], a + 1) if rows[i][3])
            first = next(i for i, row in local.items() if row[3])
            _, z0, q0, _ = rows[last]
            _, z1, q1, _ = local[first]
            edge = 0 if sides[n - 1] == 0 else size[0] - 1
            for i in range(a + 1, b):
                f = (i - a) / (b - a)
                xy = xy0 * (1 - f) + xy1 * f
                # The person left through this edge. Keep the unobserved ray at
                # that border, easing the last visible pixels in and out.
                alpha = min(
                    1.0, (i - a) / max(1, 0.12 * fps), (b - i) / max(1, 0.12 * fps)
                )
                xy[0] += alpha * (edge - xy[0])
                rows[i] = (xy, z0, q0, False)
            outside[a + 1 : b] = True
            bracket[last + 1 : first] = (first - last) / fps
            # The direction of the hidden turn is ambiguous. Use a single shortest
            # rotation across the entire interval without measured hips.
            for i in range(last + 1, first):
                f = (i - last) / (first - last)
                xy = rows[i][0]
                rows[i] = (
                    xy,
                    z0 * (1 - f) + z1 * f,
                    slerp(q0, q1, f * f * (3 - 2 * f)),
                    False,
                )
            confirmed.add(first)
        previous = colors
    frames = []
    last_q = None
    for i in range(len(paths)):
        xy, z, q, observed = rows[int(np.clip(i, runs[0][0], runs[-1][-1]))]
        observed = observed and i in rows
        if last_q is not None and last_q @ q < 0:
            q = -q
        last_q = q
        if not observed:
            xy = np.clip(xy, 0, size - 1)
        ray = np.r_[(xy - k[:2, 2]) / k.diagonal()[:2], 1.0]
        state = (
            "recovered" if i in confirmed else "observed" if observed else "predicted"
        )
        frames.append(
            {
                "frame": i,
                "t": i / fps,
                "position": (-rotation(q) @ (CV_AXES * ray * np.exp(z))).tolist(),
                "quaternion": q.tolist(),
                "observation": state,
                "subject_root_observed": observed,
                "pose_source": "edge_pass",
                "reprojection_px": None,
                "occlusion_bridged": bool(bracket[i]),
                "occlusion_bracket_s": bracket[i],
                "occlusion_recovery": "out_of_view"
                if outside[i]
                else "interpolated"
                if bracket[i]
                else state,
            }
        )
    return frames, elapsed, decode
