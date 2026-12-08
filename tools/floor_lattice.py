"""Calibrate a shared square-floor lattice from disconnected cells."""

import cv2
import numpy as np

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], np.float32)


def collect_cells(gray, mask):
    h, w = gray.shape
    allowed = np.full_like(gray, 255)
    allowed[: round(0.48 * h)] = 0
    allowed[-4:] = 0
    allowed[:, :5] = allowed[:, -5:] = 0
    allowed &= mask
    samples = gray[allowed > 0]
    if not len(samples):
        return []
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    cells, centers = [], []
    for level in np.unique(
        np.percentile(samples, [14, 26, 42, 54, 69, 81]).astype(int)
    ):
        for white in (True, False):
            binary = (gray > level if white else gray <= level).astype(np.uint8) * 255
            field = cv2.erode(binary & allowed, kernel)
            contours, _ = cv2.findContours(
                field, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                pixels = cv2.contourArea(contour)
                if not 0.00032 * w * h < pixels < 0.13 * w * h:
                    continue
                edge = cv2.approxPolyDP(
                    contour, 0.022 * cv2.arcLength(contour, True), True
                )
                if len(edge) != 4 or not cv2.isContourConvex(edge):
                    continue
                xy = edge[:, 0].astype(np.float32)
                length = np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1).min()
                if length < 7.5:
                    continue
                center = xy.mean(axis=0)
                if any(np.linalg.norm(center - other) < 3.6 for other in centers):
                    continue
                radius = int(np.clip(0.23 * length, 3, 6))
                cv2.cornerSubPix(
                    gray,
                    xy,
                    (radius, radius),
                    (-1, -1),
                    (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 0.018),
                )
                if not cv2.isContourConvex(xy):
                    continue
                diagonal = xy - center
                first = diagonal + np.roll(xy, 1, axis=0) - xy
                second = diagonal + np.roll(xy, -1, axis=0) - xy
                directions = np.stack((diagonal, first, second), axis=1)
                directions /= np.maximum(
                    1e-6, np.linalg.norm(directions, axis=2, keepdims=True)
                )
                sample = xy[:, None] + min(4.0, 0.23 * length) * directions
                mask = np.rint(sample).astype(int).clip([0, 0], [w - 1, h - 1])
                if not allowed[mask[:, :, 1], mask[:, :, 0]].all():
                    continue
                level_at = cv2.remap(
                    gray, sample[:, :, 0], sample[:, :, 1], cv2.INTER_LINEAR
                ).astype(float)
                deltas = (level_at[:, 0:1] - level_at[:, 1:]) * (1 if white else -1)
                if (deltas.min(axis=1) > 7).sum() < 3 or np.median(deltas) < 12:
                    continue
                cells.append(xy)
                centers.append(center)
    return np.asarray(cells, dtype=np.float32)


def grid_links(h, cells, tolerance):
    flat = cells.reshape(-1, 1, 2)
    vertices = cv2.perspectiveTransform(flat, np.linalg.inv(h)).reshape(-1, 4, 2)
    ij = np.rint(vertices)
    spill = np.linalg.norm(vertices - ij, axis=2).max(axis=1)
    edge = ij - np.roll(ij, 1, axis=1)
    unit_edges = (np.abs(edge).sum(axis=2) == 1).all(axis=1)
    extent = (np.ptp(ij, axis=1) == 1).all(axis=1)
    ok = (spill < tolerance) & unit_edges & extent
    return ij[ok].reshape(-1, 2), cells[ok].reshape(-1, 2), ok.sum()


def best_lattice(cells, shape):
    if len(cells) < 3:
        return None
    h, w = shape[:2]
    edge = np.linalg.norm(cells - np.roll(cells, 1, axis=1), axis=2)
    ranking = np.argsort(edge.min(axis=1))[::-1][:18]
    best = None
    for idx in ranking:
        proj = cv2.getPerspectiveTransform(SQUARE, cells[idx])
        try:
            for tolerance in (0.30, 0.19):
                a, b, n = grid_links(proj, cells, tolerance)
                if n < 3 or len(np.unique(a, axis=0)) < 9:
                    break
                refined, inliers = cv2.findHomography(
                    a, b, cv2.RANSAC, 1.25, maxIters=60, confidence=0.985
                )
                if refined is None:
                    break
                proj = refined
            else:
                use = inliers.ravel() > 0
                a, b = a[use], b[use]
                if len(a) < 11 or len(np.unique(a, axis=0)) < 9:
                    continue
                if np.ptp(b[:, 0]) < 0.19 * w or np.ptp(b[:, 1]) < 0.09 * h:
                    continue
                if (np.ptp(a, axis=0) < 2).any():
                    continue
                error = np.linalg.norm(
                    cv2.perspectiveTransform(a[:, None], proj)[:, 0] - b, axis=1
                )
                cost = (len(np.unique(a, axis=0)), int(n), -float(np.mean(error)))
                if best is None or cost > best[0]:
                    best = cost, proj, float(np.quantile(error, 0.8))
        except (cv2.error, np.linalg.LinAlgError):
            continue
    return best


def floor_normal(projection, k):
    calibrated = np.linalg.solve(k, projection)
    a, b, t = calibrated.T
    lengths = np.linalg.norm([a, b], axis=1)
    if (
        not 0.89 < lengths[0] / lengths[1] < 1.12
        or abs(a @ b) / np.prod(lengths) > 0.095
    ):
        return None
    vertical = np.cross(a, b)
    vertical /= np.linalg.norm(vertical)
    if vertical[1] > 0:
        vertical = -vertical
    if vertical[1] > -0.46:
        return None
    distance = abs(float(vertical @ t)) / lengths.mean()
    return vertical, distance


# The checkerboard has no labelled corners. Consecutive charts can differ by
# an integer origin, a quarter turn or a reflection.
SYMMETRIES = [
    np.array([[x, 0], [0, y]]) @ p
    for x in (-1, 1)
    for y in (-1, 1)
    for p in (np.eye(2), np.array([[0, 1], [1, 0]]))
]


def transform(h, points):
    return cv2.perspectiveTransform(
        np.asarray(points, np.float64).reshape(-1, 1, 2), h
    )[:, 0]


def flat_cells(gray, mask):
    # Crisp Workbench tiles can be only a few pixels deep near the horizon.
    # Look for complete tile interiors in each of two dominant floor tones.
    h, w = gray.shape
    lower = gray[h // 2 :]
    counts = np.bincount(lower.ravel(), minlength=256)
    tones = []
    for _ in range(4):
        tone = int(counts.argmax())
        if counts[tone] < 0.055 * lower.size:
            break
        counts[max(0, tone - 4) : tone + 5] = 0
        tones.append(tone)
    cells = []
    for tone in tones:
        field = cv2.inRange(lower, max(0, tone - 1), min(255, tone + 1))
        field = cv2.erode(field, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(field, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 22 < area < 0.12 * w * h:
                continue
            edge = cv2.approxPolyDP(contour, 0.026 * cv2.arcLength(contour, True), True)
            if len(edge) != 4 or not cv2.isContourConvex(edge):
                continue
            xy = edge[:, 0].astype(np.float32)
            xy[:, 1] += h // 2
            if (
                xy[:, 0].min() < 4
                or xy[:, 0].max() > w - 5
                or xy[:, 1].max() > h - 5
                or xy[:, 1].min() < h // 2 + 2
            ):
                continue
            if np.min(np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1)) < 4:
                continue
            if not mask[tuple(np.round(xy.mean(axis=0)).astype(int)[::-1])]:
                continue
            cv2.cornerSubPix(
                gray,
                xy,
                (4, 3),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02),
            )
            if cv2.isContourConvex(xy):
                cells.append(xy)
    return np.asarray(cells, np.float32)


def corner_lattice(cells, gray, mask, k):
    if not len(cells):
        return None
    h, w = gray.shape
    mask = mask.copy()
    mask[: h // 2] = 0
    found = cv2.goodFeaturesToTrack(gray, 240, 0.004, 3, mask=mask, blockSize=3)
    if found is None or len(found) < 12:
        return None
    xy = found[:, 0]
    cv2.cornerSubPix(
        gray,
        xy,
        (3, 3),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.025),
    )
    options = []
    for seed in cells[:24]:
        distance = np.linalg.norm(seed[:, None] - xy[None, :], axis=2)
        nearest = distance.argmin(axis=1)
        if distance.min(axis=1).max() > 6 or len(set(nearest)) < 4:
            continue
        hom = cv2.getPerspectiveTransform(SQUARE, xy[nearest])
        for tol in (0.26, 0.16, 0.11):
            if abs(np.linalg.det(hom)) < 1e-9:
                break
            plane = transform(np.linalg.inv(hom), xy)
            ij = np.rint(plane)
            good = (np.linalg.norm(plane - ij, axis=1) < tol) & (
                np.max(abs(ij), axis=1) < 30
            )
            if good.sum() < 9:
                break
            fit, ok = cv2.findHomography(
                ij[good], xy[good], cv2.RANSAC, 1.4, maxIters=80
            )
            if fit is None:
                break
            hom = fit
        else:
            indices = ij[good][ok[:, 0] > 0]
            pixels = xy[good][ok[:, 0] > 0]
            if (
                len(indices) < 12
                or min(np.ptp(indices, axis=0)) < 2
                or np.ptp(pixels[:, 0]) < 0.36 * w
                or np.ptp(pixels[:, 1]) < 0.12 * h
            ):
                continue
            if floor_normal(hom, k) is not None:
                options.append((len(indices), hom))
    return max(options, key=lambda row: row[0])[1] if options else None


def register(gray, mask, k):
    cells = flat_cells(gray, mask)
    precise = corner_lattice(cells, gray, mask, k)
    if precise is not None:
        return precise
    fit = best_lattice(cells, gray.shape)
    if fit is None or floor_normal(fit[1], k) is None:
        fit = best_lattice(collect_cells(gray, mask), gray.shape)
    if fit is None or fit[2] > 1.0 or floor_normal(fit[1], k) is None:
        return None
    return fit[1]


def connect(previous, current, a, b, shape):
    """Register the new tile chart to the same physical tiles using static correspondences."""
    low = (a[:, 1] > 0.54 * shape[0]) & (b[:, 1] > 0.54 * shape[0])
    a, b = a[low], b[low]
    if len(a) < 6:
        return None
    old = transform(np.linalg.inv(previous), a)
    new = transform(np.linalg.inv(current), b)
    choices = []
    for axes in SYMMETRIES:
        offsets = np.rint(new - old @ axes.T)
        shifts, counts = np.unique(offsets, axis=0, return_counts=True)
        shift = shifts[counts.argmax()]
        change = np.eye(3)
        change[:2, :2], change[:2, 2] = axes, shift
        shared = current @ change
        residual = np.linalg.norm(transform(shared, old) - b, axis=1)
        good = residual < 1.5
        if good.sum() >= max(6, len(a) * 0.4) and np.ptp(a[good, 0]) > 0.22 * shape[1]:
            choices.append((int(good.sum()), -np.median(residual[good]), shared))
    if choices:
        return max(choices, key=lambda x: x[:2])[2]
    return None


def camera_pose(h, k):
    """Camera centre and optical-to-grid rotation, in tile units, with Z up."""
    a, b, t = np.linalg.solve(k, h).T
    scale = (np.linalg.norm(a) + np.linalg.norm(b)) * 0.5
    scale = np.copysign(scale, t[2])
    axes = np.stack((a / scale, b / scale, np.cross(a, b) / scale**2), axis=1)
    u, _, v = np.linalg.svd(axes)
    r = (u @ v).T
    center = -r @ (t / scale)
    if center[2] < 0:
        # Flip two axes to retain handedness and the camera projection.
        r[[1, 2]] *= -1
        center[[1, 2]] *= -1
    return center, r


def sole_pair(image, camera, optical_to_grid, k, hip, height):
    """Look for two separate visible shoe bottoms against the two local tile tones."""
    pixel = hip[:2] / hip[2] * k.diagonal()[:2] + k[:2, 2]
    size = height * k[1, 1] / hip[2]
    x, y = pixel
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if size < 32 or y + 0.30 * size >= h:
        return None
    x0, x1 = max(0, round(x - 0.22 * size)), min(w, round(x + 0.22 * size))
    y0, y1 = max(0, round(y + 0.27 * size)), min(h, round(y + 0.68 * size))
    if x1 - x0 < 12 or y1 - y0 < 7:
        return None
    # Sample paired tiles on both sides of the person. A textured floor or
    # non-checker surface fails this photometric check.
    margin = max(10, round(0.26 * size))
    strips = [
        gray[y0:y1, max(0, x0 - margin) : x0],
        gray[y0:y1, x1 : min(w, x1 + margin)],
    ]
    samples = np.concatenate([s.ravel() for s in strips])
    if len(samples) < 70:
        return None
    tones = np.bincount(samples, minlength=256)
    dark = int(tones.argmax())
    tones[max(0, dark - 8) : dark + 9] = 0
    light = int(tones.argmax())
    if tones[light] < 0.12 * len(samples):
        return None

    def difference(values):
        return np.minimum(
            abs(values.astype(float) - dark), abs(values.astype(float) - light)
        )

    if np.mean(difference(samples) < 5) < 0.85:
        return None
    color_samples = np.concatenate(
        [
            s.reshape(-1, 3)
            for s in (
                image[y0:y1, max(0, x0 - margin) : x0],
                image[y0:y1, x1 : min(w, x1 + margin)],
            )
        ]
    )
    palette = [
        np.median(color_samples[samples == tone], axis=0) for tone in (dark, light)
    ]
    roi_color = image[y0:y1, x0:x1].astype(float)
    deviation = np.minimum(
        *(np.max(abs(roi_color - color), axis=2) for color in palette)
    )
    roi = cv2.morphologyEx(
        (deviation > 7).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(roi)
    soles = []
    for idx in range(1, n):
        _left, top, width, depth, area = stats[idx]
        if (
            top > 2
            or area < 0.0015 * size**2
            or width > 0.24 * size
            or depth < 0.055 * size
        ):
            continue
        ys, xs = np.nonzero(labels == idx)
        bottom = int(ys.max())
        if y0 + bottom >= h - 2 or bottom >= y1 - y0 - 1:
            continue
        soles.append([x0 + np.median(xs[ys >= bottom - 1]), y0 + bottom])
    if len(soles) != 2:
        return None
    soles = np.asarray(sorted(soles))
    if not 0.045 * size < soles[1, 0] - soles[0, 0] < 0.35 * size:
        return None
    rays = np.c_[(soles - k[:2, 2]) / k.diagonal()[:2], np.ones(2)] @ optical_to_grid.T
    if np.any(rays[:, 2] > -0.05):
        return None
    feet = camera - rays * (camera[2] / rays[:, 2, None])
    horizontal = feet.mean(axis=0)[:2] - camera[:2]
    metric_hip = optical_to_grid @ hip
    scale = horizontal @ metric_hip[:2] / max(1e-8, horizontal @ horizontal)
    hip_height = camera[2] * scale + metric_hip[2]
    if not 0.12 < scale < 3 or not 0.37 * height < hip_height < 0.66 * height:
        return None
    if not 0.08 < np.linalg.norm(feet[1] - feet[0]) * scale < 0.58:
        return None
    return feet, scale


def carry_chart(chart, previous, current, k):
    """Reobserve numbered intersections so camera motion does not accumulate pixel drift."""
    gray, mask = previous.gray, previous.mask.copy()
    h, w = gray.shape
    mask[: round(0.48 * h)] = 0
    found = cv2.goodFeaturesToTrack(gray, 260, 0.002, 3, mask=mask, blockSize=3)
    if found is None:
        return None
    corners = found[:, 0]
    ij = np.rint(transform(np.linalg.inv(chart), corners))
    expected = transform(chart, ij)
    good = np.linalg.norm(corners - expected, axis=1) < 3.5
    ij, corners = ij[good], corners[good]
    if len(ij) < 8:
        return None

    def checker(image, xy, coords, homography):
        directions = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.22
        delta = (
            transform(
                homography, (coords[:, None, :] + directions).reshape(-1, 2)
            ).reshape(-1, 4, 2)
            - transform(homography, coords)[:, None, :]
        )
        loc = xy[:, None, :] + delta
        vals = cv2.remap(
            image, loc[:, :, 0].astype("f"), loc[:, :, 1].astype("f"), cv2.INTER_LINEAR
        ).astype(float)
        contrast = (vals[:, 0] + vals[:, 2] - vals[:, 1] - vals[:, 3]) * 0.5
        spread = np.maximum(abs(vals[:, 0] - vals[:, 2]), abs(vals[:, 1] - vals[:, 3]))
        return (abs(contrast) > 5) & (spread < abs(contrast) * 0.65)

    good = checker(gray, corners, ij, chart)
    corners, ij = corners[good], ij[good]
    if len(ij) < 8:
        return None
    q, ok, _ = cv2.calcOpticalFlowPyrLK(
        gray, current.gray, corners, None, winSize=(15, 15), maxLevel=3
    )
    back, rev, _ = cv2.calcOpticalFlowPyrLK(
        current.gray, gray, q, None, winSize=(15, 15), maxLevel=3
    )
    x, y = np.rint(q).astype(int).T
    good = (ok[:, 0] & rev[:, 0]).astype(bool) & (
        np.linalg.norm(corners - back, axis=1) < 0.75
    )
    good &= (
        (x > 4)
        & (x < w - 5)
        & (y > 4)
        & (y < h - 5)
        & (current.mask[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] > 0)
    )
    q, ij = q[good], ij[good]
    if len(ij) < 8:
        return None
    cv2.cornerSubPix(
        current.gray,
        q,
        (3, 3),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.025),
    )
    estimate, inliers = cv2.findHomography(ij, q, cv2.RANSAC, 1.0, maxIters=90)
    if estimate is None or floor_normal(estimate, k) is None:
        return None
    good = (inliers[:, 0] > 0) & checker(current.gray, q, ij, estimate)
    if good.sum() < 8 or np.ptp(q[good, 0]) < 0.28 * w or np.ptp(q[good, 1]) < 0.09 * h:
        return None
    return cv2.findHomography(ij[good], q[good], 0)[0]
