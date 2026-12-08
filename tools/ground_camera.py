"""Fixed scene camera motion, with a standing-ground origin only after observed contact."""

import itertools
from dataclasses import dataclass
from time import process_time

import cv2
import floor_lattice
import ground_fusion
import numpy as np
from heading import CV_AXES, matrix_quaternion, rotation
from world_motion import choose_motion, continuing_pose, overlap, relative_translation

AXES = np.diag(CV_AXES)
LEVEL = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
STRIDE = 4


def unit(v):
    return v / max(1e-12, np.linalg.norm(v))


def rays(points, k):
    return np.c_[(points - k[:2, 2]) / k.diagonal()[:2], np.ones(len(points))]


def project(points, k):
    return points[:, :2] / np.maximum(points[:, 2:], 1e-9) * k.diagonal()[:2] + k[:2, 2]


def rigid_rotation(source, target):
    u, _, vt = np.linalg.svd(target.T @ source)
    u[:, -1] *= np.linalg.det(u @ vt)
    return u @ vt


def rotation_only(a, b, k):
    source, target = rays(a, k), rays(b, k)
    source /= np.linalg.norm(source, axis=1, keepdims=True)
    target /= np.linalg.norm(target, axis=1, keepdims=True)
    r = rigid_rotation(source, target)
    for _ in range(2):
        residual = np.linalg.norm(project(source @ r.T, k) - b, axis=1)
        keep = residual <= np.quantile(residual, 0.75)
        r = rigid_rotation(source[keep], target[keep])
    residual = np.linalg.norm(project(source @ r.T, k) - b, axis=1)
    return r, residual


@dataclass
class View:
    index: int
    gray: np.ndarray
    mask: np.ndarray
    points: np.ndarray
    hip: np.ndarray | None


def view(path, frame, k, size, height, conservative=False):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read {path.name}")
    gray = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    mask = np.full(gray.shape, 255, np.uint8)

    def exclude_body(x, y, radius):
        cv2.rectangle(
            mask,
            (round(x - 0.32 * radius), round(y - 0.62 * radius)),
            (round(x + 0.32 * radius), round(y + 0.63 * radius)),
            0,
            -1,
        )

    hip = None
    if frame["position"] is not None and frame["quaternion"] is not None:
        r = rotation(frame["quaternion"])
        center = -r.T @ frame["position"] * CV_AXES
        if center[2] > 0.1:
            x, y = center[:2] / center[2] * k.diagonal()[:2] + k[:2, 2]
            radius = k[1, 1] * height / center[2]
            if "torso_span_px" in frame:
                # Mask the person's observed image size even when monocular
                # depth is uncertain. Retain background features beside them.
                image_height = frame["torso_span_px"] / 0.30 * size[1] / image.shape[0]
                radius += frame["pelvis_ray_weight"] * (image_height - radius)
            exclude_body(x, y, radius)
            if conservative and "coarse_mask_center_cv" in frame:
                coarse = np.asarray(frame["coarse_mask_center_cv"])
                cx, cy = coarse[:2] / coarse[2] * k.diagonal()[:2] + k[:2, 2]
                span = k[1, 1] * height / coarse[2]
                exclude_body(cx, cy, span)
            if (
                frame.get("observation") in ("observed", "recovered")
                or frame.get("sole_search_hint")
            ) and frame.get("occlusion_bridged") is not True:
                hip = center
    return View(frame["frame"], gray, mask, distributed_corners(gray, mask), hip)


def distributed_corners(gray, mask):
    # Spread corners spatially; a moving figure or one small textured object
    # should not outvote the entire scene when the projected subject mask is weak.
    points = []
    h, w = gray.shape
    for ya, yb in zip(
        np.linspace(0, h, 4, dtype=int)[:-1], np.linspace(0, h, 4, dtype=int)[1:]
    ):
        for xa, xb in zip(
            np.linspace(0, w, 5, dtype=int)[:-1], np.linspace(0, w, 5, dtype=int)[1:]
        ):
            corners = cv2.goodFeaturesToTrack(
                gray[ya:yb, xa:xb], 16, 0.008, 3, mask=mask[ya:yb, xa:xb]
            )
            if corners is not None:
                points.extend(corners[:, 0] + [xa, ya])
    return np.asarray(points, np.float32).reshape(-1, 2)


def matches(before, after, carry):
    fresh, _ = overlap(before.points, carry, 2.5)
    keep = np.ones(len(before.points), bool)
    keep[fresh] = False
    p = np.vstack((carry[:140], before.points[keep])).astype(np.float32)
    q, good = flow_points(before, after, p)
    return p[good], q[good]


def flow_points(before, after, p, predicted=None):
    if not len(p):
        return p, np.zeros(0, bool)
    cfg = {"winSize": (19, 19), "maxLevel": 3}
    if predicted is not None:
        cfg = {"winSize": (13, 13), "maxLevel": 1, "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}
    q, ok, error = cv2.calcOpticalFlowPyrLK(before.gray, after.gray, p, predicted, **cfg)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(after.gray, before.gray, q, p.copy() if predicted is not None else None, **cfg)
    h, w = before.gray.shape
    good = (ok[:, 0] & reverse[:, 0]).astype(bool) & (error[:, 0] < 26)
    good &= np.linalg.norm(back - p, axis=1) < 0.85
    for xy, mask in ((p, before.mask), (q, after.mask)):
        x, y = np.rint(xy).astype(int).T
        good &= (
            (x >= 2)
            & (x < w - 2)
            & (y >= 2)
            & (y < h - 2)
            & (mask[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] > 0)
        )
    return q, good


def fixed_background(reference, current):
    if len(reference.points) < 15:
        return False
    x, y = np.rint(reference.points).astype(int).T
    h, w = reference.gray.shape
    visible = (current.mask[y, x] > 0) & (x >= 4) & (x < w - 4) & (y >= 4) & (y < h - 4)
    x, y = x[visible], y[visible]
    if len(x) < 15:
        return False
    change = cv2.boxFilter(
        cv2.absdiff(reference.gray, current.gray), cv2.CV_32F, (7, 7)
    )
    fixed = change[y, x] < 2.0
    return (
        fixed.sum() >= max(15, 0.72 * len(x))
        and np.ptp(x[fixed]) > 0.48 * w
        and np.ptp(y[fixed]) > 0.23 * h
    )


def background_edges(paths, frames, k, height, fps, conservative=False):
    h, w = cv2.imread(str(paths[0]), cv2.IMREAD_GRAYSCALE).shape
    ratio = min(1.0, 360 / max(w, h))
    size = max(16, round(w * ratio)), max(16, round(h * ratio))
    k = np.diag([size[0] / w, size[1] / h, 1]) @ k
    keys = list(range(0, len(paths), STRIDE))
    if keys[-1] != len(paths) - 1:
        keys.append(len(paths) - 1)
    # A person at the edge can cover much of the first frame. Each candidate
    # must agree with every sampled frame, including the beginning and end.
    reference_ids = {keys[0], keys[len(keys) // 2], keys[-1]}
    references = {i: view(paths[i], frames[i], k, size, height, conservative) for i in reference_ids}
    fixed_refs = set(reference_ids)
    previous = None
    carry = np.empty((0, 2), np.float32)
    edges, charts, contacts = [], [], {}
    shared = None
    probe_at = 0
    for index in keys:
        current = references.get(index) or view(
            paths[index], frames[index], k, size, height, conservative
        )
        fixed_refs = {i for i in fixed_refs if fixed_background(references[i], current)}
        motion = None
        if previous is not None:
            a, b = matches(previous, current, carry)
            carry = b
            if len(a) >= 15 and np.all(
                np.ptp(a, axis=0) > np.array(size) * [0.30, 0.19]
            ):
                rot, residual = rotation_only(a, b, k)
                motion = choose_motion(a, b, k, rot, residual, size, size[1])
            edges.append((a, b, motion))
        prior_chart = shared
        shared = None
        if prior_chart is not None:
            shared = floor_lattice.carry_chart(prior_chart, previous, current, k)
        linked = shared is not None
        if not linked and index >= probe_at:
            chart = floor_lattice.register(current.gray, current.mask, k)
            if chart is not None:
                if prior_chart is not None:
                    shared = floor_lattice.connect(
                        prior_chart, chart, a, b, current.gray.shape
                    )
                linked = shared is not None
                if not linked:
                    shared = chart
            else:
                probe_at = index + max(STRIDE, round(0.6 * fps))
        if shared is not None:
            center, attitude = floor_lattice.camera_pose(shared, k)
            charts.append((index, linked, center, attitude))
            if current.hip is not None:
                color = cv2.resize(
                    cv2.imread(str(paths[index])), size, interpolation=cv2.INTER_AREA
                )
                pair = floor_lattice.sole_pair(
                    color, center, attitude, k, current.hip, height
                )
                if pair is not None:
                    contacts[index] = pair
        previous = current
    return keys, edges, charts, contacts, k, bool(fixed_refs)


def static_or_rotation(m):
    return m is not None and m.kind in ("stationary", "rotation")


def scene_segments(keys, edges, k):
    """Keep each independently scaled segment separate after a lost translation."""
    segments = []
    pts = np.empty((0, 2))
    xyz = np.empty((0, 3))
    history = []
    plane = None
    poses = []
    for i, (a, b, m) in enumerate(edges):
        if not poses:
            center, att = np.zeros(3), LEVEL.copy()
            poses = [(keys[i], center, att)]
        ok = static_or_rotation(m)
        if ok:
            r = m.rotation
            take, old = overlap(a, pts)
            pts, xyz = b[take], xyz[old] @ r.T
        elif m is not None or (history and len(a) >= 15):
            baseline = m.rotation if m is not None else rotation_only(a, b, k)[0]
            posed = continuing_pose(a, b, pts, xyz, k, baseline) if history else None
            if posed is not None:
                r, step, end, depth = posed
                if np.linalg.norm(step) <= max(4.0, 5 * np.median(history)):
                    # Retain depth for new feature points before old points leave the image.
                    if m is not None and m.offset is not None:
                        linked = relative_translation(
                            (a, b), m, k, pts, xyz, plane, att, center, True
                        )
                        travel = np.linalg.norm(step)
                        if linked is not None and abs(
                            np.linalg.norm(linked[0]) - travel
                        ) < max(0.1, 0.35 * travel):
                            duplicate, _ = overlap(linked[1], end, 2.0)
                            fresh = np.ones(len(linked[1]), bool)
                            fresh[duplicate] = False
                            end = np.vstack((end, linked[1][fresh]))
                            depth = np.vstack((depth, linked[2][fresh]))
                            plane = linked[3]
                    pts, xyz = end, depth
                    ok = True
            if not ok and m is not None and m.offset is not None:
                fit = relative_translation(
                    (a, b), m, k, pts, xyz, plane, att, center, bool(history)
                )
                if fit is not None:
                    step, pts, xyz, plane = fit
                    r = m.rotation
                    ok = True
            if ok:
                center = center - att @ r.T @ step
                history.append(np.linalg.norm(step))
        if ok:
            att = att @ r.T
            poses.append((keys[i + 1], center, att))
        else:
            segments.append(poses)
            poses, history, plane = [], [], None
            pts, xyz = np.empty((0, 2)), np.empty((0, 3))
            # Start a new scale at this edge if it independently supports translation.
            if m is not None and m.offset is not None:
                center, att = np.zeros(3), LEVEL.copy()
                fit = relative_translation(
                    (a, b), m, k, pts, xyz, None, att, center, False
                )
                if fit is not None:
                    step, pts, xyz, plane = fit
                    poses = [(keys[i], center, att)]
                    att = att @ m.rotation.T
                    center = center - att @ step
                    poses.append((keys[i + 1], center, att))
                    history.append(np.linalg.norm(step))
    segments.append(poses)
    return [p for p in segments if len(p) >= 2]


def chart_segments(charts):
    segments = []
    for i, linked, c, r in charts:
        if not linked:
            segments.append([])
        segments[-1].append((i, c, r))
    return [p for p in segments if len(p) >= 2]


def contact_window(poses, contacts, fps):
    group = []
    for i, _, _ in poses:
        if i not in contacts:
            group = []
            continue
        feet, s = contacts[i]
        # Foot identities are exchangeable in a view from the other side.
        if group and np.linalg.norm(feet[::-1] - group[0][1]) < np.linalg.norm(
            feet - group[0][1]
        ):
            feet = feet[::-1]
        group.append((i, feet, s))
        while group:
            pairs = np.array([row[1] for row in group])
            scales = np.array([row[2] for row in group])
            scale = np.median(scales)
            if (
                np.max(np.linalg.norm(pairs - pairs[0], axis=2)) * scale < 0.055
                and np.ptp(scales) / scale < 0.15
            ):
                break
            group.pop(0)
        if group and i - group[0][0] >= 0.4 * fps:
            return group[0][0], i, np.median(pairs, axis=0), float(scale)
    return None


def horizontal_axes(camera_rotation):
    forward = camera_rotation[:, 2].copy()
    forward[2] = 0
    forward = unit(forward)
    return np.stack((np.cross(forward, [0, 0, 1]), forward, [0, 0, 1]))


def interpolate(poses, n):
    positions = [None] * n
    quaternions = [None] * n
    last = None
    for (i, c, r), (j, d, s) in itertools.pairwise(poses):
        rv = cv2.Rodrigues(r.T @ s)[0]
        for idx in range(i, j + 1):
            t = (idx - i) / (j - i)
            positions[idx] = ((1 - t) * c + t * d).tolist()
            q = matrix_quaternion(r @ cv2.Rodrigues(t * rv)[0] @ AXES)
            if last is not None and q @ last < 0:
                q = -q
            quaternions[idx] = q.tolist()
            last = q
    return positions, quaternions


def solve(paths, data, k, *, fusion="off", load_model=None):
    start = process_time()
    frames = data["frames"]
    n = len(paths)
    fps = data["fps"]

    def span(poses):
        return poses[-1][0] - poses[0][0]

    def register(conservative):
        keys, edges, charts, contacts, small_k, fixed = background_edges(
            paths, frames, k, data["subject_height_m"], fps, conservative
        )
        scene = max(scene_segments(keys, edges, small_k), key=span, default=None)
        grid = max(chart_segments(charts), key=span, default=None)
        return keys, edges, charts, contacts, fixed, scene, grid

    keys, edges, charts, contacts, fixed, scene, grid = register(False)
    # When the narrow measured silhouette leaves a broken registration, verify
    # the background outside both plausible body bounds. Only prefer a longer
    # connected track, retaining the measured hips for all shoe searches.
    if (
        not fixed
        and grid is None
        and (scene is None or span(scene) < n - 1 - STRIDE)
        and any("coarse_mask_center_cv" in f for f in frames)
    ):
        alternate = register(True)
        other_scene = alternate[-2]
        if other_scene and (scene is None or span(other_scene) > span(scene)):
            keys, edges, charts, contacts, fixed, scene, grid = alternate
    use_grid = (
        grid is not None
        and span(grid) >= min(n - 1, max(STRIDE, round(0.5 * fps)))
        and (scene is None or span(grid) >= 0.78 * span(scene))
    )
    poses = grid if use_grid else scene
    counts = {
        name: 0 for name in ("stationary", "rotation", "translation", "unobservable")
    }
    errors = []
    for a, b, m in edges:
        counts[m.kind if m else "unobservable"] += 1
        if m is not None:
            errors.extend(m.residual[m.inliers])
    if fixed and not use_grid:
        poses = [(keys[0], np.zeros(3), LEVEL), (keys[-1], np.zeros(3), LEVEL)]
    usable = poses is not None and span(poses) >= min(n - 1, max(2, round(0.4 * fps)))
    w = {
        "coordinate_system": "blender_z_up_camera_to_world_quaternion_wxyz",
        "unit": "relative",
        "scale_s": None,
        "status": "unobservable",
        "motion_state": "unobservable",
        "reason_codes": [],
        "camera_positions": None,
        "camera_quaternions": None,
        "subject_positions": None,
        "camera_valid": [False] * n,
    }
    warnings = []
    fused = {
        "mode": fusion,
        "background_frames": 0,
        "ground_heading_frames": 0,
        "ground_depth_frames": 0,
        "latency_ms": 0.0,
    }
    if usable:
        pair = contact_window(poses, contacts, fps) if use_grid else None
        first = poses[0][0]
        anchor = first
        origin = poses[0][1]
        axes = horizontal_axes(poses[0][2])
        scale = 1.0
        if pair:
            anchor, end, feet, scale = pair
            origin = feet.mean(axis=0)
            axes = horizontal_axes(next(r for i, c, r in poses if i == anchor))
            w["unit"] = "m"
            w["scale_s"] = scale
            w["metric_reference"] = {
                "scale_source": "observed_hip_depth_anthropometric_prior",
                "ground_contact_pair": {
                    "frames": [anchor, end],
                    "mode": "simultaneous",
                    "sole_points_m": ((feet - origin) @ axes.T * scale).tolist(),
                },
            }
        else:
            warnings.extend(["standing_contact_unavailable", "relative_scale"])
        adjusted = [(i, axes @ (c - origin) * scale, axes @ r) for i, c, r in poses]
        position, quats = interpolate(adjusted, n)
        model = "metric_translation" if pair else "relative_scale"
        supported_models = [
            m
            for (_, _, m), lo, hi in zip(edges, keys, keys[1:])
            if lo >= first and hi <= poses[-1][0]
        ]
        grid_excursion = (
            max(np.linalg.norm(c - poses[0][1]) for _, c, _ in poses) if use_grid else 0
        )
        if fixed or (
            grid_excursion < 0.10
            and all(static_or_rotation(m) for m in supported_models)
        ):
            model = (
                "pure_rotation"
                if not fixed and any(m.kind == "rotation" for m in supported_models)
                else "stationary"
            )
            # The background directly supports a common optical centre.
            fixed = position[anchor]
            position = [fixed if p is not None else None for p in position]
            if model == "stationary":
                quats = [quats[anchor] if q is not None else None for q in quats]
        if fusion != "off":
            begin = process_time()
            ground_fusion.fill_foreground_headings(frames, quats)
            fused["background_frames"] = ground_fusion.stabilize(frames, quats, fps)
            if fusion == "ground" and pair:
                fused.update(
                    ground_fusion.refine_contacts(
                        paths, frames, k, poses, contacts, pair, fps, STRIDE, load_model
                    )
                )
            prior = None
            for f in frames:
                q = f["quaternion"]
                if prior is not None and q is not None and np.dot(prior, q) < 0:
                    q = f["quaternion"] = [-v for v in q]
                prior = q
            fused["latency_ms"] = 1000 * (process_time() - begin) / n
        if pair:
            subject = []
            for f, pos, q in zip(frames, position, quats):
                if (
                    pos is None
                    or f.get("observation") not in ("observed", "recovered")
                    or f.get("occlusion_bridged")
                    or f.get("occlusion_recovery") in ("bridge", "predicted")
                ):
                    subject.append(None)
                    continue
                root_in_camera = -rotation(f["quaternion"]).T @ f["position"]
                subject.append((pos + rotation(q) @ root_in_camera).tolist())
            w["subject_positions"] = (
                subject if any(p is not None for p in subject) else None
            )
        w.update(
            status="observable",
            motion_state=model,
            camera_positions=position,
            camera_quaternions=quats,
            camera_valid=[p is not None for p in position],
            frame0_anchor={
                "frame": anchor,
                "origin": "ground_contact_pair" if pair else "initial_camera",
                "up": "registered_floor_normal" if use_grid else "initial_level_prior",
                "horizontal_facing": "camera_forward_projected_to_horizontal",
            },
        )
        if first or poses[-1][0] < n - 1:
            warnings.append("background_gaps")
    else:
        w["reason_codes"] = ["insufficient_static_features"]
    if fusion != "off":
        data["diagnostics"]["pelvis_scene_fusion"] = fused
    w["diagnostics"] = {
        "camera_state": w["motion_state"],
        "confidence": "general" if w["unit"] == "m" else "low",
        "warnings": warnings,
        "model_counts": counts,
        "ground_coverage": len(charts) / len(keys),
        "metric_coverage": sum(w["camera_valid"]) / n,
        "ground_registered": bool(use_grid and usable),
        "background_reprojection_px": {
            f"p{p}": float(np.percentile(errors, p)) if len(errors) else None
            for p in (50, 90)
        },
        "latency_ms": 1000 * (process_time() - start) / n,
    }
    return w
