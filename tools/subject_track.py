"""Associate full-image pelvis observations and recover a displaced subject's camera pose."""

import itertools
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from heading import CV_AXES, matrix_quaternion, rotation
from human_heading import detect, landmarks, torso_projection


@dataclass
class Torso:
    hip: np.ndarray
    span: float
    depth: float
    orientation: np.ndarray | None
    orientation_weight: float = 0.35


def candidates(image, k, human):
    h, w = image.shape[:2]
    # Search the original image as well as overlapping regions along its long axis.
    length = max(h, w)
    side = min(min(h, w), (length + 1) // 2)
    windows = [(0, 0, w, h)]
    if max(h, w) > 1.2 * min(h, w):
        for start in np.linspace(0, length - side, 3).astype(int):
            windows.append((start, 0, side, h) if w > h else (0, start, w, side))
    found = []
    for x, y, width, height in windows:
        origin = np.array([x, y])
        middle = origin + np.array([width, height]) / 2
        roi = detect(
            image[y : y + height, x : x + width],
            origin,
            middle,
            human.detector,
            human.anchors,
        )
        if roi is None:
            continue
        pose = landmarks(image, roi, human.pose)
        obs = torso_from_pose(pose, roi, k)
        if obs is not None:
            found.append(obs)
    return found


def torso_from_pose(pose, roi, k):
    if pose is None:
        return None
    pixels, body = pose
    hip, chest = pixels[2:].mean(axis=0), pixels[:2].mean(axis=0)
    span = np.linalg.norm(chest - hip)
    if span < max(9, 0.14 * roi[1]) or np.linalg.norm(roi[0] - hip) > 0.75 * roi[1]:
        return None
    _, _, depth, _ = torso_projection(pixels, body, k)
    if not np.isfinite(depth) or depth <= 0:
        return None
    lateral = body[2] - body[3]
    up = body[:2].mean(axis=0) - body[2:].mean(axis=0)
    up /= max(np.linalg.norm(up), 1e-8)
    lateral -= (lateral @ up) * up
    lateral /= max(np.linalg.norm(lateral), 1e-8)
    shoulders = body[0] - body[1]
    orient = None
    if lateral @ shoulders > 0.55 * np.linalg.norm(shoulders):
        orient = matrix_quaternion(
            np.stack([lateral, np.cross(up, lateral), up]) * CV_AXES
        )
    return Torso(hip, span, depth, orient)


def associate(samples, fps):
    """Longest temporally connected track, scored by agreement between crop detections."""
    nodes = []
    for frame, proposals in samples:
        recent = []
        for old in reversed(nodes):
            if frame - old[0] > max(1, 0.65 * fps):
                break
            recent.append(old)
        current = []
        for obs in proposals:
            votes = sum(
                np.linalg.norm(other.hip - obs.hip) < 0.30 * obs.span
                for other in proposals
            )
            reward = 1 + 0.35 * min(2, votes - 1)
            score, parent = reward, None
            for prev in recent:
                i, last, total, _ = prev
                dt = (frame - i) / fps
                distance = np.linalg.norm(obs.hip - last.hip) / max(obs.span, last.span)
                size_change = abs(np.log(obs.span / last.span))
                if distance > 0.40 + 4.5 * dt or size_change > 0.35 + dt:
                    continue
                value = total + reward - 0.35 * distance - size_change - dt
                if value > score:
                    score, parent = value, prev
            current.append((frame, obs, score, parent))
        nodes.extend(current)
    if not nodes:
        return []
    node = max(nodes, key=lambda n: n[2])
    track = []
    while node is not None:
        frame, observation, _, node = node
        track.append((frame, observation))
    groups = dict(samples)
    for i, obs in track:
        # Different crop scales often localize the same hips but disagree on
        # their facing in profile. Keep that disagreement out of the rotation fit.
        quaternions = [
            o.orientation
            for o in groups[i]
            if o.orientation is not None
            and abs(np.log(o.span / obs.span)) < 0.27
            and np.linalg.norm(o.hip - obs.hip) < 0.35 * obs.span
        ]
        if len(quaternions) >= 2:
            q = np.stack(quaternions)
            cosine = np.clip(abs(q @ q.T), 0, 1)
            medoid = np.argmax(cosine.sum(axis=0))
            agree = 2 * np.arccos(cosine[medoid]) < np.deg2rad(28)
            _, vectors = np.linalg.eigh(q[agree].T @ q[agree])
            obs.orientation = vectors[:, -1]
            obs.orientation_weight = (agree.sum() - 1) / (len(q) - 1)
    return track[::-1]


def torso_flow(a, b, first, second):
    """Track torso texture with a forward/backward check, initialized by hip displacement."""
    span = first.span
    x, y = first.hip
    mask = np.zeros(a.shape, np.uint8)
    cv2.rectangle(
        mask,
        (round(x - 0.37 * span), round(y - 0.86 * span)),
        (round(x + 0.37 * span), round(y + 0.30 * span)),
        255,
        -1,
    )
    pts = cv2.goodFeaturesToTrack(a, 80, 0.008, max(2, 0.045 * span), mask=mask)
    if pts is None:
        return None
    delta = (second.hip - first.hip).astype(np.float32)
    args = {"winSize": (15, 15), "maxLevel": 2, "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}
    end, valid, error = cv2.calcOpticalFlowPyrLK(a, b, pts, pts + delta, **args)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, end, pts.copy(), **args)
    xy = pts[:, 0]
    shifts = (end - pts)[:, 0]
    good = (valid[:, 0] & reverse[:, 0]).astype(bool)
    good &= (np.linalg.norm(back[:, 0] - xy, axis=1) < 1.0) & (error[:, 0] < 25)
    good &= np.linalg.norm(shifts - delta, axis=1) < 0.45 * span
    if good.sum() < 8:
        return None
    residual = np.linalg.norm(shifts - np.median(shifts[good], axis=0), axis=1)
    good &= residual <= max(2, 3 * np.median(residual[good]))
    if good.sum() < 8:
        return None
    xy, shifts = xy[good], shifts[good]
    centered = xy - xy.mean(axis=0)
    if np.linalg.eigvalsh(centered.T @ centered / len(xy))[0] < (0.07 * span) ** 2:
        return None
    deformation = np.linalg.lstsq(centered, shifts - shifts.mean(axis=0), rcond=None)[0]
    scatter = (
        np.quantile(np.linalg.norm(shifts - shifts.mean(axis=0), axis=1), 0.75) / span
    )
    return max(np.linalg.norm(deformation, ord=2), 2 * scatter)


def slerp(a, b, fraction):
    dot = a @ b
    if dot < 0:
        b, dot = -b, -dot
    angle = np.arccos(np.clip(dot, 0, 1))
    if angle < 1e-7:
        return a
    return (np.sin((1 - fraction) * angle) * a + np.sin(fraction * angle) * b) / np.sin(
        angle
    )


def torso_histogram(image, hip, span):
    # Compare a patch inside the upper torso, avoiding the occluder around it.
    h, w = image.shape[:2]
    x, y = np.rint(hip - [0, 0.5 * span]).astype(int)
    dx, dy = max(2, round(0.18 * span)), max(2, round(0.26 * span))
    patch = image[
        max(0, y - dy) : min(h, y + dy + 1), max(0, x - dx) : min(w, x + dx + 1)
    ]
    if patch.shape[0] < dy or patch.shape[1] < dx or x < 0 or y < 0:
        return None
    hue, saturation, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    # Hue is unreliable for gray clothes. Retain their brightness instead.
    bins = np.where(
        saturation < 48, 48 + value // 64, (hue // 15) * 4 + saturation // 64
    )
    histogram = np.bincount(bins.ravel(), minlength=52)
    return histogram / histogram.sum()


def visible_velocity(track):
    return np.median(
        [
            (b.hip - a.hip) / (j - i)
            for h, (j, b) in enumerate(track)
            for i, a in track[:h]
        ],
        axis=0,
    )


def stationary_background(paths, first, last, fps):
    first_image = cv2.imread(str(paths[first]), cv2.IMREAD_GRAYSCALE)
    scale = min(1.0, 240 / max(first_image.shape))
    ref = cv2.resize(
        first_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    pts = cv2.goodFeaturesToTrack(ref, 100, 0.015, 5)
    if pts is None or len(pts) < 16:
        return False
    steps = max(1, int(np.ceil((last - first) / max(1, 0.24 * fps))))
    for i in np.linspace(first, last, steps + 1).round().astype(int)[1:]:
        image = cv2.imread(str(paths[i]), cv2.IMREAD_GRAYSCALE)
        gray = cv2.resize(image, ref.shape[::-1], interpolation=cv2.INTER_AREA)
        dst, valid, error = cv2.calcOpticalFlowPyrLK(ref, gray, pts, None)
        fixed = valid.ravel().astype(bool) & (error.ravel() < 15)
        fixed &= np.linalg.norm((dst - pts)[:, 0], axis=1) < 1
        if fixed.sum() < max(12, 0.65 * len(pts)):
            return False
        if np.any(np.ptp(pts[fixed, 0], axis=0) < 0.45 * np.array(ref.shape[::-1])):
            return False
    return True


def reconnect_track(samples, primary, fps, paths):
    """Join the principal track only across corroborated holes in a static view."""
    if len(primary) < 2:
        return []
    span = np.median([o.span for _, o in primary])
    groups = []
    for i, proposals in samples:
        if not proposals:
            continue
        obs = min(proposals, key=lambda o: abs(np.log(o.span / span)))
        if abs(np.log(obs.span / span)) > 0.32:
            continue
        if any(
            np.linalg.norm(o.hip - obs.hip) > max(o.span, obs.span) for o in proposals
        ):
            return []  # Competing people in this interval make identity ambiguous.
        if not groups or i - groups[-1][-1][0] > 0.65 * fps:
            groups.append([])
        elif (
            np.linalg.norm(obs.hip - groups[-1][-1][1].hip) / obs.span
            > 0.40 + 4.5 * (i - groups[-1][-1][0]) / fps
        ):
            return []
        groups[-1].append((i, obs))
    if len(groups) < 2:
        return []

    def histogram(block):
        patches = [
            torso_histogram(cv2.imread(str(paths[i])), o.hip, o.span) for i, o in block
        ]
        return None if any(p is None for p in patches) else np.mean(patches, axis=0)

    def matches(before, after):
        a, left = before[-1]
        b, right = after[0]
        delta = right.hip - left.hip
        if (
            b - a > 2 * fps
            or np.linalg.norm(delta) <= span
            or abs(np.log(right.span / left.span)) >= 0.35
        ):
            return False
        past = [
            row
            for row in before
            if a - row[0] <= 0.5 * fps and row[1].orientation is not None
        ]
        future = [
            row
            for row in after
            if row[0] - b <= 0.5 * fps and row[1].orientation is not None
        ]
        if min(len(past), len(future)) < 2:
            return False
        speed = delta / (b - a)
        velocities = np.stack([visible_velocity(past), visible_velocity(future)])
        ratio = np.linalg.norm(velocities, axis=1) / np.linalg.norm(speed)
        cosine = velocities @ speed / np.maximum(1e-8, ratio * (speed @ speed))
        if not np.all((ratio > 0.5) & (ratio < 2) & (cosine > 0.8)):
            return False
        p, q = histogram(past), histogram(future)
        return (
            p is not None
            and q is not None
            and np.minimum(p, q).sum() > 0.55
            and stationary_background(paths, a, b, fps)
        )

    chains = [groups[0].copy()]
    for before, after in itertools.pairwise(groups):
        if matches(before, after):
            chains[-1].extend(after)
        else:
            chains.append(after.copy())
    # An independent pair of short tracks elsewhere must not replace the subject.
    principal = {i for i, _ in primary}
    for chain in chains:
        if len(principal.intersection(i for i, _ in chain)) > len(primary) / 2 and any(
            b - a > 0.65 * fps for (a, _), (b, _) in itertools.pairwise(chain)
        ):
            return chain
    return []


def supported_tail(track, boundary, fps, size, paths):
    """Extrapolate a short exit only while the visible shirt corroborates it."""
    last, obs = track[-1]
    if not 0 < abs(boundary - last) <= 0.8 * fps:
        return False
    near = [row for row in track if abs(last - row[0]) <= 0.5 * fps]
    if len(near) < 2:
        return False
    v = visible_velocity(near)
    end = obs.hip + (boundary - last) * v

    def distance(xy):
        return np.min(np.minimum(xy, size - xy))

    if distance(end) >= min(1.25 * obs.span, distance(obs.hip)) or distance(end) < 0:
        return False
    reference = torso_histogram(cv2.imread(str(paths[last])), obs.hip, obs.span)
    if reference is None:
        return False
    steps = int(np.ceil(abs(boundary - last) / max(1, 0.16 * fps)))
    for i in np.linspace(last, boundary, steps + 1).round().astype(int)[1:]:
        patch = torso_histogram(
            cv2.imread(str(paths[i])), obs.hip + (i - last) * v, obs.span
        )
        if patch is None or np.minimum(reference, patch).sum() < 0.45:
            return False
    return True


def displaced_track(frames, samples, k, fps, track=None):
    if track is None:
        track = associate(samples, fps)
    if len(track) < 5:
        return []
    # An isolated background detection at the start/end can be connected to the
    # real subject through a detection gap. Check the boundary motion against
    # the velocity of the next two observations in the established track.
    for _ in range(2):
        for j in range(min(3, len(track) - 3), 0, -1):
            i, obs = track[j]
            end, other = track[j + 2]
            prev, earlier = track[j - 1]
            extrapolated = obs.hip + (prev - i) / (end - i) * (other.hip - obs.hip)
            if (
                abs(i - prev) / fps > 0.30
                and np.linalg.norm(earlier.hip - extrapolated) > obs.span
            ):
                track = track[j:]
                break
        track.reverse()
    ids = np.array([i for i, _ in track])
    spans = np.array([obs.span for _, obs in track])
    xy = np.array([obs.hip for _, obs in track])
    base = np.array(
        [
            -CV_AXES * (rotation(frames[i]["quaternion"]).T @ frames[i]["position"])
            for i in ids
        ]
    )
    pixels = base[:, :2] / base[:, 2:] * k.diagonal()[:2] + k[:2, 2]
    miss = pixels - xy
    spread = np.quantile(miss, 0.9, axis=0) - np.quantile(miss, 0.1, axis=0)
    displaced = np.linalg.norm(miss, axis=1) > 0.8 * spans
    if (
        ids[-1] - ids[0] < fps * 0.6
        or displaced.sum() < max(4, len(ids) * 0.30)
        or np.linalg.norm(spread) < np.median(spans)
    ):
        return []
    return track


def heading_targets(track, fps):
    """Full-frame hips and torso spans for aiming both views at the associated person."""
    anchors = np.array([i for i, _ in track])
    values = np.array([[*obs.hip, obs.span] for _, obs in track])
    targets = dict(zip(anchors, values, strict=True))
    for j in range(1, len(track)):
        a, b = anchors[j - 1 : j + 1]
        if b - a > max(1, round(0.4 * fps)):
            continue
        for i in range(a + 1, b):
            targets[i] = values[j - 1] + (i - a) / (b - a) * (values[j] - values[j - 1])
    return targets


def verified_hip_track(pixels, blocked, fps, measure, measured):
    """Find a repeatable projection error in torso-length units before relocating the root."""
    n = len(pixels)
    stride = max(1, round(0.36 * fps))

    def offset(i):
        torso = measure(i)
        return (torso.hip - pixels[i]) / torso.span if torso is not None else None

    def agrees(i, first, last, reference):
        delta = offset(i)
        if delta is None or np.linalg.norm(delta - reference) > 0.55:
            return False
        fraction = (i - first) / (last - first)
        left, right, current = measure(first), measure(last), measure(i)
        expected = (1 - fraction) * left.hip + fraction * right.hip
        return np.linalg.norm(current.hip - expected) < 0.6 * current.span

    fixed = {}
    probes = np.unique(np.r_[np.arange(0, n, stride), n - 1])
    runs = []
    run = []
    for i in probes:
        delta = None if blocked[i] else offset(i)
        if delta is None or not 0.65 < np.linalg.norm(delta) < 2.0:
            run = []
            continue
        if run and (
            blocked[run[-1][0] : i].any()
            or np.linalg.norm(delta - np.median([d for _, d in run], axis=0)) > 0.55
            or abs(np.log(measure(i).span / measure(run[-1][0]).span)) > 0.35
        ):
            run = []
        if not run:
            runs.append(run)
        run.append((i, delta))

    sample_step = max(1, round(0.08 * fps))
    for run in runs:
        if len(run) < 3 or run[-1][0] - run[0][0] < 0.6 * fps:
            continue
        reference = np.median([delta for _, delta in run], axis=0)
        ids = [i for i, _ in run]
        verified = set(ids)
        for left, right in itertools.pairwise(ids):
            for i in range(left + 1, right):
                if (i in measured or (i - left) % sample_step == 0) and agrees(
                    i, left, right, reference
                ):
                    verified.add(i)
        verified = sorted(verified)
        for group in np.split(
            verified, np.flatnonzero(np.diff(verified) > max(1, round(0.24 * fps))) + 1
        ):
            if len(group) < 3:
                continue
            first, last = group[0], group[-1]
            times = np.arange(first, last + 1)
            samples = np.stack([np.r_[measure(i).hip, measure(i).span] for i in group])
            targets = np.column_stack([np.interp(times, group, axis) for axis in samples.T])
            direct = set(group)
            fade = max(1, round(0.2 * fps))
            for i, target in zip(times, targets):
                weight = min(
                    1,
                    (i - first) / fade if first else 1,
                    (last - i) / fade if last < n - 1 else 1,
                )
                if weight > 0:
                    fixed[i] = (target, weight, i in direct)
    return fixed


def support_interval(track, fps, size, start, stop):
    first, a = track[0]
    last, b = track[-1]
    # Only extend beyond detections when the person is entering/leaving at an image edge.
    if np.min(np.minimum(a.hip, size - a.hip)) < 0.9 * a.span and first - start < fps:
        first = start
    if np.min(np.minimum(b.hip, size - b.hip)) < 0.9 * b.span and stop - 1 - last < fps:
        last = stop - 1
    return first, last


def translation_edges(track, k, fps, paths):
    ids = np.array([i for i, _ in track])
    observations = [obs for _, obs in track]
    xy = np.array([obs.hip for obs in observations])

    @lru_cache(maxsize=8)
    def gray(i):
        return cv2.imread(str(paths[i]), cv2.IMREAD_GRAYSCALE)

    # Constrain both adjacent and longer baselines. Several small noisy changes
    # must not accumulate into a large turn when the same torso texture persists.
    rays = np.column_stack([(xy - k[:2, 2]) / k.diagonal()[:2], np.ones(len(ids))])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    edges = []
    translating = 0
    for j, i in enumerate(ids):
        for h in range(j + 1, len(ids)):
            dt = (ids[h] - i) / fps
            if dt > 1.05:
                break
            motion = torso_flow(gray(i), gray(ids[h]), observations[j], observations[h])
            if motion is not None:
                bearing = np.arccos(np.clip(rays[j] @ rays[h], -1, 1))
                if (
                    h == j + 1
                    and motion < 0.14
                    and np.linalg.norm(xy[h] - xy[j]) > 0.18 * observations[j].span
                ):
                    translating += 1
                bound = np.arctan(motion) + bearing + np.deg2rad(4) * dt
                edges.append((j, h, bound))
    # Require corroboration repeatedly over a shot. Articulated motion, turning
    # in place, or too little texture leaves the existing full pelvis attitude in control.
    return edges if translating >= max(4, (len(ids) - 1) / 2) else []


def recover(frames, track, k, fps, size, edges, first, last, reconnected=False):
    ids = np.array([i for i, _ in track])
    observations = [obs for _, obs in track]
    xy = np.array([obs.hip for obs in observations])
    spans = np.array([obs.span for obs in observations])
    near_edge = np.min(np.minimum(xy, size - xy), axis=1) < 0.9 * spans
    angles = np.stack(
        [
            obs.orientation if obs.orientation is not None else frames[i]["quaternion"]
            for i, obs in track
        ]
    )
    # A small neighborhood rejects individual swapped sides and span/depth outliers.
    values = np.column_stack([xy, np.log([obs.depth for obs in observations])])
    fitted = values.copy()
    target = angles.copy()
    confidence = np.array(
        [
            o.orientation_weight if o.orientation is not None else 0.0
            for o in observations
        ]
    )
    confidence[near_edge] = 0
    confident = confidence > 0
    interior = np.flatnonzero(~near_edge)
    if len(interior) >= 2:
        # Partial torsos at a frame edge can greatly underestimate apparent body size.
        values[:, 2] = np.interp(ids, ids[interior], values[interior, 2])
    for j, i in enumerate(ids):
        window = abs(ids - i) <= max(1, 0.34 * fps)
        dt = (ids[window] - i) / fps
        local = values[window]
        # Remove local linear motion before robust averaging, including at endpoints.
        centered = dt - dt.mean()
        slope = centered @ local / max(centered @ centered, 1e-8)
        fitted[j] = np.median(local - dt[:, None] * slope, axis=0)
        use = np.flatnonzero(window & confident)
        if not len(use) and np.any(confident):
            use = np.array(
                [np.flatnonzero(confident)[np.argmin(abs(ids[confident] - i))]]
            )
        if len(use):
            distance = ((ids[use] - i) / fps / 0.20) ** 2
            weight = confidence[use] * np.exp(-0.5 * (distance - distance.min()))
            q = angles[use]
            _, vectors = np.linalg.eigh(q.T @ (weight[:, None] * q))
            target[j] = vectors[:, -1]

    if edges:
        # Anatomical orientations are noisy in profile. Fit them together with the
        # rotation differences supported by the registered texture. Matrices avoid
        # quaternion sign changes when a genuine turn passes through 180 degrees.
        source, dest, bounds = np.asarray(edges).T
        source, dest = source.astype(int), dest.astype(int)
        weights = (np.deg2rad(40) / np.maximum(bounds, np.deg2rad(3))) ** 2
        anchors = np.stack([rotation(q) for q in target]).reshape(-1, 9)
        absolute = np.maximum(confidence, 0.04)
        total = (
            absolute
            + np.bincount(source, weights, len(ids))
            + np.bincount(dest, weights, len(ids))
        )
        state = anchors.copy()
        for _ in range(120):
            sums = absolute[:, None] * anchors
            np.add.at(sums, source, weights[:, None] * state[dest])
            np.add.at(sums, dest, weights[:, None] * state[source])
            next_state = sums / total[:, None]
            delta = np.max(np.abs(next_state - state))
            state = next_state
            if delta < 1e-5:
                break
        u, _, vt = np.linalg.svd(state.reshape(-1, 3, 3))
        u[:, :, -1] *= np.linalg.det(u @ vt)[:, None]
        target = np.stack([matrix_quaternion(m) for m in u @ vt])
    velocities = {}
    if reconnected:
        for endpoint in (ids[0], ids[-1]):
            nearby = [row for row in track if abs(row[0] - endpoint) <= 0.5 * fps]
            if len(nearby) >= 2:
                velocities[endpoint] = visible_velocity(nearby)
    for i in range(first, last + 1):
        right = np.searchsorted(ids, i).clip(0, len(ids) - 1)
        left = max(0, right - 1)
        weight = np.clip((i - ids[left]) / max(1, ids[right] - ids[left]), 0, 1)
        point = fitted[left] * (1 - weight) + fitted[right] * weight
        if reconnected and (i < ids[0] or i > ids[-1]):
            endpoint = ids[0] if i < ids[0] else ids[-1]
            if endpoint in velocities:
                point[:2] += (i - endpoint) * velocities[endpoint]
        f = frames[i]
        prior = np.asarray(f["quaternion"])
        original = -CV_AXES * (rotation(prior).T @ f["position"])
        q = (
            slerp(target[left], target[right], weight)
            if edges or reconnected
            else prior
        )
        depth = np.exp(point[2]) if edges or reconnected else original[2]
        center = np.r_[(point[:2] - k[:2, 2]) / k.diagonal()[:2], 1.0] * depth
        # Join independent parts of a clip continuously in camera coordinates.
        fade = max(1, round(0.30 * fps))
        mix = min(
            1.0,
            (i - first) / fade if first else 1.0,
            (last - i) / fade if last < len(frames) - 1 else 1.0,
        )
        q = slerp(prior, q, mix)
        center = (1 - mix) * original + mix * center
        f["position"] = (-rotation(q) @ (CV_AXES * center)).tolist()
        f["quaternion"] = q.tolist()
        f["observation"] = "observed" if ids[right] == i else "predicted"
        f["subject_root_observed"] = bool(ids[right] == i)
        f["pose_source"] = "tracked_torso" if edges else "tracked_hips"
        if reconnected:
            gap = ids[right] - ids[left]
            bridged = bool(ids[left] < i < ids[right] and gap > 0.65 * fps)
            if ids[right] == i and gap > 0.65 * fps:
                f["observation"] = "recovered"
            f["pose_source"] = "reconnected_torso"
            f["occlusion_bridged"] = bridged
            f["occlusion_bracket_s"] = float(gap / fps) if bridged else 0.0
            f["occlusion_recovery"] = "interpolated" if bridged else f["observation"]
            if not f["subject_root_observed"]:
                f["reprojection_px"] = None
    return len(ids)
