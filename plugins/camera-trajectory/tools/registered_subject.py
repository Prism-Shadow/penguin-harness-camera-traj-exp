"""Locate moving people against a registered background, then verify their torso in RGB."""

import itertools
from dataclasses import replace
from time import perf_counter

import cv2
import ground_fusion
import numpy as np
from heading import matrix_quaternion, rotation
from human_heading import landmarks
from subject_track import recover, torso_from_pose, torso_histogram


def register(gray, reference, points):
    pts, ok, _ = cv2.calcOpticalFlowPyrLK(reference, gray, points, None)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(gray, reference, pts, None)
    keep = (ok[:, 0] != 0) & (rev[:, 0] != 0)
    keep &= np.linalg.norm(points[:, 0] - back[:, 0], axis=1) < 0.8
    if keep.sum() < 20:
        return None
    h, inliers = cv2.findHomography(points[keep], pts[keep], cv2.RANSAC, 1.1)
    if h is None or inliers.sum() < max(20, 0.65 * len(points)):
        return None
    support = points[keep][inliers.ravel() != 0, 0]
    if np.any(np.ptp(support, axis=0) < 0.55 * np.array(gray.shape[::-1])):
        return None
    return h


def timed(indices, elapsed):
    for i in indices:
        start = perf_counter()
        yield i
        elapsed[i] += perf_counter() - start


def foreground_boxes(read_image, ids, size, elapsed):
    scale = np.minimum(1, 360 / max(size))
    small = tuple(np.rint(size * scale).astype(int))
    full_scale = size / small

    def read(i):
        return cv2.resize(read_image(i), small, interpolation=cv2.INTER_AREA)

    probes = np.unique(
        np.linspace(0, len(ids) - 1, min(15, len(ids))).round().astype(int)
    )
    reference = cv2.cvtColor(read(ids[probes[len(probes) // 2]]), cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(reference, 220, 0.012, 5)
    if points is None or len(points) < 20:
        return None
    mask = np.full(reference.shape, 255, np.uint8)
    common = mask.copy()
    stack, matrices = [], {}
    inverse = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    for i in timed(ids[probes], elapsed):
        image = read(i)
        h = register(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), reference, points)
        if h is None:
            return None
        matrices[i] = h
        stack.append(cv2.warpPerspective(image, h, small, flags=inverse))
        common &= cv2.warpPerspective(
            mask, h, small, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        )
    if np.mean(common > 0) < 0.5:
        return None
    bg = cv2.GaussianBlur(np.uint8(np.median(stack, axis=0)), (3, 3), 0.8)
    common = cv2.erode(
        common, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    boxes = {}
    for i in timed(ids, elapsed):
        image = read(i)
        h = matrices.get(i)
        if h is None:
            h = register(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), reference, points)
        if h is None:
            continue
        region = cv2.warpPerspective(common, h, small, flags=cv2.INTER_NEAREST)
        change = cv2.absdiff(
            cv2.GaussianBlur(image, (3, 3), 0.8), cv2.warpPerspective(bg, h, small)
        )
        moving = (change.max(axis=2) > 18) & (region != 0)
        if moving.sum() > 0.15 * np.count_nonzero(region):
            continue
        moving = cv2.morphologyEx(
            moving.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)
        )
        moving = cv2.morphologyEx(moving, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        stats = cv2.connectedComponentsWithStats(moving)[2][1:]
        people = [
            s for s in stats if s[4] >= 16 and s[3] >= 9 and 0.09 < s[2] / s[3] < 1.55
        ]
        people.sort(key=lambda s: -s[4])
        # A competing motion region can belong to a different person.
        if not people or (len(people) > 1 and people[1][4] > 0.48 * people[0][4]):
            continue
        boxes[i] = people[0][:4] * np.tile(full_scale, 2)
    return boxes


def mirrored_torso(image, roi, k, model):
    width = image.shape[1]
    center = np.array([width - 1 - roi[0][0], roi[0][1]])
    mirrored_k = k.copy()
    mirrored_k[0, 2] = width - 1 - k[0, 2]
    flipped_roi = (center, roi[1], roi[2])
    other = torso_from_pose(
        landmarks(cv2.flip(image, 1), flipped_roi, model), flipped_roi, mirrored_k
    )
    if other is not None:
        other.hip[0] = width - 1 - other.hip[0]
        if other.orientation is not None:
            reflection = np.diag([-1.0, 1.0, 1.0])
            other.orientation = matrix_quaternion(
                reflection @ rotation(other.orientation) @ reflection
            )
    return other


def verify_views(direct, mirrored, box):
    x, y, w, h = box
    views = [
        o
        for o in (direct, mirrored)
        if o is not None
        and x - 0.08 * h <= o.hip[0] <= x + w + 0.08 * h
        and y + 0.20 * h <= o.hip[1] <= y + 0.88 * h
    ]
    if not views:
        return None
    obs = views[0]
    obs.orientation_weight = 0.15
    if len(views) < 2:
        return obs
    other = views[1]
    if np.linalg.norm(other.hip - obs.hip) > 0.45 * max(other.span, obs.span):
        return None
    obs.hip = (obs.hip + other.hip) / 2
    obs.depth = np.sqrt(obs.depth * other.depth)
    obs.span = (obs.span + other.span) / 2
    if obs.orientation is None or other.orientation is None:
        obs.orientation = (
            other.orientation if obs.orientation is None else obs.orientation
        )
    else:
        dot = obs.orientation @ other.orientation
        if abs(dot) < np.cos(np.deg2rad(20)):
            obs.orientation = None
        else:
            mean = obs.orientation + np.sign(dot) * other.orientation
            obs.orientation = mean / np.linalg.norm(mean)
            obs.orientation_weight = 1.0
    return obs


def measure(read_image, boxes, ids, k, fps, model, elapsed):
    track, colors = [], []
    for i in timed(ids, elapsed):
        if i not in boxes:
            continue
        x, y, w, h = boxes[i]
        # Limbs disappearing behind an occluder can split the foreground.
        near = [boxes[j][3] for j in ids if j in boxes and abs(j - i) <= 0.32 * fps]
        height = max(h, np.percentile(near, 75))
        if h < 0.50 * height:
            continue
        image = read_image(i)
        for factor in (0.68, 0.85):
            guess = np.array([x + 0.5 * w, y + 0.50 * height])
            roi = (guess, max(12, factor * height, 0.6 * w), np.array([0.0, -1.0]))
            direct = torso_from_pose(landmarks(image, roi, model), roi, k)
            mirrored = mirrored_torso(image, roi, k, model)
            obs = verify_views(direct, mirrored, boxes[i])
            if obs is None:
                continue
            hist = torso_histogram(image, obs.hip, obs.span)
            if hist is not None:
                track.append((i, obs))
                colors.append(hist)
                break
    return track, colors


def trim_edge_outliers(track, colors, size, fps):
    # A partial crop at the frame boundary can snap back onto the occluder.
    # Extrapolate only the short, already visible outward movement.
    for boundary in (0, -1):
        if boundary == 0:
            track.reverse()
            colors.reverse()
        while len(track) >= 4:
            (i, current), (j, next_obs) = track[-2:]
            axis = int(np.argmin(np.minimum(current.hip, size - current.hip)))
            sign = -1 if current.hip[axis] < size[axis] / 2 else 1
            edge_distance = min(current.hip[axis], size[axis] - current.hip[axis])
            nearby = [
                (t, o.hip[axis]) for t, o in track[:-1] if abs(t - i) <= 0.4 * fps
            ]
            if (
                edge_distance > 1.5 * current.span
                or len(nearby) < 3
                or abs(j - i) > 0.25 * fps
            ):
                break
            times, coords = np.array(nearby).T
            slope = np.polyfit(times - times.mean(), coords, 1)[0]
            expected = sign * slope * (j - i)
            actual = sign * (next_obs.hip[axis] - current.hip[axis])
            if (
                expected <= 0
                or actual >= -0.45 * current.span
                or expected - actual < 0.75 * current.span
            ):
                break
            track.pop()
            colors.pop()
        if boundary == 0:
            track.reverse()
            colors.reverse()


def same_subject(track, colors, fps):
    times = np.array([i for i, _ in track])
    colors = np.asarray(colors)
    for (a, left), (b, right) in itertools.pairwise(track):
        dt = (b - a) / fps
        span = max(left.span, right.span)
        if (
            dt > 1.5
            or abs(np.log(right.span / left.span)) > 0.48 + 0.45 * dt
            or np.linalg.norm(right.hip - left.hip) > (0.6 + 6 * dt) * span
        ):
            return False
        if dt > 0.36:
            before = (times <= a) & (times >= a - fps)
            after = (times >= b) & (times <= b + fps)
            if min(before.sum(), after.sum()) < 2:
                return False
            overlap = np.minimum(colors[before, None], colors[None, after]).sum(axis=2)
            if (
                min(np.median(overlap.max(axis=0)), np.median(overlap.max(axis=1)))
                < 0.47
            ):
                return False
    return True


def find_track(paths, k, size, fps, estimate, load_landmarks, elapsed, decode):
    def read_image(i):
        start = perf_counter()
        image = cv2.imread(str(paths[i]))
        decode[i] += perf_counter() - start
        return image

    stride = max(1, round(0.12 * fps))
    ids = np.unique(np.r_[np.arange(0, len(paths), stride), len(paths) - 1])
    if len(ids) < 6:
        return []
    boxes = foreground_boxes(read_image, ids, size, elapsed)
    if not boxes or len(boxes) < 0.3 * len(ids):
        return []
    # Only replace a conflicting full-frame hypothesis. A motion mask alone
    # cannot decide who the subject is, especially in a stationary or tracking shot.
    keys = list(boxes)
    probe = [
        keys[j]
        for j in np.unique(
            np.linspace(0, len(keys) - 1, min(9, len(keys))).round().astype(int)
        )
    ]
    conflicts = 0
    for i in timed(probe, elapsed):
        box = boxes[i]
        hip = estimate(read_image(i))
        if (
            hip is None
            or np.linalg.norm(np.clip(hip, box[:2], box[:2] + box[2:]) - hip)
            > 0.4 * box[3]
        ):
            conflicts += 1
    if conflicts < max(3, 0.5 * len(probe)):
        return []
    track, colors = measure(read_image, boxes, ids, k, fps, load_landmarks(), elapsed)
    trim_edge_outliers(track, colors, size, fps)
    if len(track) < max(5, 0.25 * len(ids)) or not same_subject(track, colors, fps):
        return []
    for (i, obs), boundary in ((track[0], 0), (track[-1], len(paths) - 1)):
        near_edge = np.min(np.minimum(obs.hip, size - obs.hip)) < 1.5 * obs.span
        if abs(i - boundary) > (0.5 if near_edge else 0.35) * fps:
            return []
    spans = [o.span for _, o in track]
    travel = np.ptp([o.hip for _, o in track], axis=0)
    if np.linalg.norm(travel) < 2 * np.median(spans):
        return []
    if sum(o.orientation is not None for _, o in track) < 3:
        return []
    return track


def corroborated_headings(track, size, fps):
    # A crop and its mirror share the same pixels. Require evidence from a
    # different instant before using either view to rotate the pelvis frame.
    rows = [
        (i, o)
        for i, o in track
        if o.orientation is not None
        and np.min(np.minimum(o.hip, size - o.hip)) >= 0.9 * o.span
    ]
    if not rows:
        return {}
    times = np.array([i for i, _ in rows])
    angles = np.stack([o.orientation for _, o in rows])
    weights = np.array([o.orientation_weight for _, o in rows])
    separation = max(1, round(0.06 * fps))
    radius = max(2 * separation, round(0.36 * fps))
    keep = np.zeros(len(rows), bool)
    for j, i in enumerate(times):
        lo, hi = np.searchsorted(times, [i - radius, i + radius + 1])
        delta = abs(times[lo:hi] - i)
        # Allow a sustained turn between samples, with a bounded angular
        # tolerance so a long gap cannot validate a contradictory facing.
        limit = np.minimum(55.0, 20.0 + 180.0 * delta / fps)
        peer = (delta >= separation) & (
            abs(angles[lo:hi] @ angles[j]) >= np.cos(np.deg2rad(limit / 2))
        )
        peers = np.flatnonzero(peer) + lo
        if len(peers):
            keep[j] = (
                weights[j] == 1
                or np.any(weights[peers] == 1)
                or np.ptp(times[peers]) >= separation
            )
    times, angles, weights = times[keep], angles[keep], weights[keep]
    fitted = {}
    radius = max(1, round(0.7 * fps))
    for i in times:
        lo, hi = np.searchsorted(times, [i - radius, i + radius + 1])
        local = angles[lo:hi]
        weight = weights[lo:hi] * np.exp(
            -0.5 * ((times[lo:hi] - i) / (0.30 * fps)) ** 2
        )
        agreement = abs(local @ local.T)
        medoid = np.argmax(agreement @ weight)
        weight *= np.clip((agreement[medoid] - 0.80) / 0.15, 0, 1)
        fitted[i] = np.linalg.eigh(local.T @ (weight[:, None] * local))[1][:, -1]
    return fitted


def refine(frames, track, k, size, fps):
    times = np.array([i for i, _ in track])
    stride = max(1, round(0.12 * fps))
    headings = corroborated_headings(track, size, fps)
    track = [(i, replace(obs, orientation=headings.get(i))) for i, obs in track]
    recover(frames, track, k, fps, size, [], 0, len(frames) - 1, reconnected=True)
    observed = {i: o for i, o in track}
    for i, f in enumerate(frames):
        f["pose_source"] = "registered_foreground"
        f["heading_source"] = "predicted"
        if i in headings:
            f["heading_source"] = (
                "torso_multiview"
                if observed[i].orientation_weight == 1
                else "torso_temporal"
            )
        f["anatomical_heading_observed"] = f["heading_source"] == "torso_multiview"
        f["reprojection_px"] = None
    ground_fusion.fill_foreground_headings(frames)
    for first, second in itertools.pairwise(frames):
        if np.dot(first["quaternion"], second["quaternion"]) < 0:
            second["quaternion"] = [-v for v in second["quaternion"]]
    for a, b in itertools.pairwise(times):
        if b - a <= max(2 * stride, 0.30 * fps):
            continue
        for i in range(a + 1, b):
            frames[i].update(
                occlusion_bridged=True,
                occlusion_bracket_s=float((b - a) / fps),
                occlusion_recovery="interpolated",
            )
        frames[b].update(observation="recovered", occlusion_recovery="recovered")
    return len(track)
