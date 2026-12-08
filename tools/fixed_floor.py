"""Register a fixed ground plane from image observations, in one chart for the shot."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

import floor_lattice as lattice
import ground_camera as scene
import scene_vertical
from human_heading import detect, detector_anchors
from pelvis_solver import load_model


class Views:
    def __init__(self, paths, params, k):
        self.paths = paths
        self.input_size = np.array([params["width"], params["height"]])
        ratio = min(1.0, 640 / max(self.input_size))
        self.size = np.maximum(16, np.rint(self.input_size * ratio)).astype(int)
        self.k = np.diag([*(self.size / self.input_size), 1.0]) @ k
        self.anchors = detector_anchors()
        self.detector = None
        self.exclusion = lru_cache(maxsize=8)(self.detect_exclusion)

    def detect_exclusion(self, i):
        if self.detector is None:
            self.detector = load_model("person-detector")
        image = cv2.resize(
            cv2.imread(str(self.paths[i])),
            tuple(self.size),
            interpolation=cv2.INTER_AREA,
        )
        return detect(image, np.zeros(2), self.size / 2, self.detector, self.anchors)

    def read(self, i, exclude_people=False):
        color = cv2.imread(str(self.paths[i]))
        if color is None or tuple(color.shape[1::-1]) != tuple(self.input_size):
            raise ValueError(f"Invalid image dimensions at frame {i}")
        color = cv2.resize(color, tuple(self.size), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        mask = np.full_like(gray, 255)
        # This detector only excludes image pixels. No body pose, height or depth is used.
        mask_i = min(len(self.paths) - 1, 12 * ((i + 6) // 12))
        box = self.exclusion(mask_i) if exclude_people else None
        if box is not None:
            center, radius, up = box
            angle = np.degrees(np.arctan2(up[0], -up[1]))
            cv2.ellipse(
                mask,
                tuple(np.rint(center).astype(int)),
                (max(1, round(0.55 * radius)), max(1, round(1.05 * radius))),
                float(angle),
                0,
                360,
                0,
                -1,
            )
        return scene.View(i, gray, mask, scene.distributed_corners(gray, mask), None)


@dataclass
class Plane:
    hom: np.ndarray
    region: np.ndarray | None
    source: str


def distributed_static_support(reference, current):
    """Verify the reference against distributed background patches or subpixel tracks."""
    h, w = reference.gray.shape
    x, y = np.rint(reference.points).astype(int).T
    usable = (x >= 4) & (x < w - 4) & (y >= 4) & (y < h - 4) & (current.mask[y, x] > 0)
    x, y = x[usable], y[usable]
    if len(x) < 30:
        return False
    # Compare local contrast as well as brightness. A common exposure offset
    # cancels in the variance of the pixel differences within each patch.
    diff = current.gray.astype(np.float32) - reference.gray
    mean = cv2.blur(diff, (7, 7))[y, x]
    variance = cv2.blur(diff * diff, (7, 7))[y, x] - mean * mean
    keep = variance < 1.5**2

    def distributed(x, y):
        cells_seen = np.unique((4 * y // h) * 6 + 6 * x // w)
        return (
            len(cells_seen) >= 9
            and len(np.unique(cells_seen % 6)) >= 4
            and len(np.unique(cells_seen // 6)) >= 3
            and np.count_nonzero(cells_seen >= 12) >= 4
        )

    if keep.mean() >= 0.55 and distributed(x[keep], y[keep]):
        return True
    # Absolute brightness can change on a fixed set. Match directly to the
    # reference, so a slow pan cannot masquerade as many small, static steps.
    points = np.column_stack((x, y)).astype(np.float32)
    tracked, good = scene.flow_points(reference, current, points)
    still = good & (np.linalg.norm(tracked - points, axis=1) < 0.4)
    return still.sum() >= max(24, 0.65 * len(points)) and distributed(x[still], y[still])


def rect_plane(spec, view, k):
    h, w = view.gray.shape
    corners = np.float32(spec["corners"]) * [w, h]
    if (
        corners.shape != (4, 2)
        or not np.isfinite(corners).all()
        or np.any(corners < 0)
        or np.any(corners > [w, h])
        or not cv2.isContourConvex(corners.astype("f"))
        or cv2.contourArea(corners.astype("f")) < 0.002 * w * h
    ):
        raise ValueError("invalid_ground_rectangle")
    lengths = np.array([spec["width_m"], spec["depth_m"]], dtype=float)
    if not np.isfinite(lengths).all() or min(lengths) <= 0:
        raise ValueError("invalid_ground_rectangle")
    region = np.float32(lattice.SQUARE * lengths)
    hom = cv2.getPerspectiveTransform(region, corners.astype("f"))
    ex, ey = np.linalg.solve(k, hom).T[:2]
    lx, ly = np.linalg.norm(ex), np.linalg.norm(ey)
    if not 0.89 < lx / ly < 1.12 or abs(ex @ ey) / (lx * ly) > 0.095:
        raise ValueError("ground_rectangle_inconsistent")
    return Plane(hom, region, "measured_rectangle")


def camera_pose(plane, k):
    if plane.source == "floor_lattice":
        return lattice.camera_pose(plane.hom, k)
    # The sign was fixed using a visible patch at registration. Its origin can
    # subsequently pass behind the camera while other ground stays visible.
    a, b, t = np.linalg.solve(k, plane.hom).T
    scale = 0.5 * (np.linalg.norm(a) + np.linalg.norm(b))
    axes = np.stack((a / scale, b / scale, np.cross(a, b) / scale**2), axis=1)
    u, _, vt = np.linalg.svd(axes)
    attitude = (u @ vt).T
    center = -attitude @ (t / scale)
    if center[2] < 0:
        attitude[[1, 2]] *= -1
        center[[1, 2]] *= -1
    return center, attitude


def fit_pixels(a, b, shape, minimum=10, fraction=0.65):
    if len(a) < minimum:
        return None
    h, mask = cv2.findHomography(a, b, cv2.RANSAC, 1.25, maxIters=200)
    if h is None or not np.isfinite(h).all():
        return None
    used = mask.ravel() > 0
    if used.sum() < max(minimum, fraction * len(a)) or cv2.contourArea(
        cv2.convexHull(a[used].astype("f"))
    ) < 0.002 * np.prod(shape):
        return None
    return h, used


def transport(plane, before, after, k, between=(), motion_prior=None, observed_up=None):
    if plane.source == "floor_lattice":
        h = lattice.carry_chart(plane.hom, before, after, k)
        if h is None:
            return None
        return Plane(h, None, plane.source)
    mask = np.zeros_like(before.mask)
    corners = lattice.transform(plane.hom, plane.region)
    if not np.isfinite(corners).all() or abs(corners).max() > 1e6:
        return None
    cv2.fillConvexPoly(mask, np.rint(corners).astype("int32"), 255)
    points = cv2.goodFeaturesToTrack(
        before.gray, 160, 0.005, 3, mask=mask & before.mask
    )
    if points is None:
        return None
    a = b = points[:, 0]
    previous_view = before
    for current in (*between, after):
        predicted = None
        if motion_prior is not None and len(b):
            warp, elapsed = motion_prior
            fraction = abs(current.index - previous_view.index) / elapsed
            predicted = (b + fraction * (lattice.transform(warp, b) - b)).astype("f")
        moved, good = scene.flow_points(previous_view, current, b, predicted)
        a, b = a[good], moved[good]
        previous_view = current
    if len(a) < 10:
        return None
    # Constrain the update to a rigid camera viewing the original plane. A free
    # eight-parameter image warp is poorly conditioned for shallow floor patches.
    xy = lattice.transform(np.linalg.inv(plane.hom), a)
    points = np.c_[xy, np.zeros(len(xy))]
    previous = np.linalg.solve(k, plane.hom)
    scale = np.mean(np.linalg.norm(previous[:, :2], axis=0))
    ex, ey, offset = (previous / scale).T
    prior = np.stack((ex, ey, np.cross(ex, ey)), axis=1)
    axis = cv2.Rodrigues(prior)[0]
    ok, axis, offset, inliers = cv2.solvePnPRansac(
        points,
        b.astype(float),
        k,
        None,
        axis,
        offset.copy(),
        True,
        iterationsCount=160,
        reprojectionError=1.75,
        confidence=0.995,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or inliers is None or len(inliers) < max(9, 0.39 * len(a)):
        return None
    used = inliers.ravel()
    if cv2.contourArea(cv2.convexHull(a[used])) < 0.002 * np.prod(mask.shape) or (
        plane.source != "measured_rectangle"
        and np.any(
            np.ptp(a[used], axis=0) < [0.16 * mask.shape[1], 0.065 * mask.shape[0]]
        )
    ):
        return None
    points = points[used]
    axis, offset = cv2.solvePnPRefineLM(
        points, b[used].astype(float), k, None, axis, offset
    )
    if observed_up is not None:
        # Fit the measured pixels and the independently observed floor normal together.
        # The normal constrains roll and pitch, leaving yaw and translation to the tracks.
        target = observed_up.copy()
        normal = cv2.Rodrigues(axis)[0][:, 2]
        if normal @ target < 0:
            target = -target
        if normal @ target > np.cos(np.deg2rad(6)):
            weight = 0.22 * k[0, 0] * np.sqrt(len(points))
            for _ in range(3):
                rot, dr = cv2.Rodrigues(axis)
                jac = np.zeros((3, 6))
                jac[:, :3] = weight * dr.reshape(3, 3, 3)[:, :, 2].T
                pixels, derivatives = cv2.projectPoints(points, axis, offset, k, None)
                delta = np.linalg.lstsq(
                    np.vstack((derivatives[:, :6], jac)),
                    np.r_[
                        (b[used] - pixels[:, 0]).ravel(), weight * (target - rot[:, 2])
                    ],
                    rcond=None,
                )[0]
                axis = axis.reshape(3, 1) + delta[:3, None]
                offset = offset.reshape(3, 1) + delta[3:, None]
    rot = cv2.Rodrigues(axis)[0]
    hom = k @ np.column_stack((rot[:, :2], offset))
    model = points @ rot.T + offset.ravel()
    if (
        np.any(model[:, 2] <= 0)
        or (
            plane.source != "measured_rectangle"
            and lattice.floor_normal(hom, k) is None
        )
        or np.trace(rot.T @ prior) < 2.70
        or np.sign(rot[:, 2] @ offset.ravel())
        != np.sign(np.cross(ex, ey) @ (previous[:, 2] / scale))
        or np.quantile(np.linalg.norm(scene.project(model, k) - b[used], axis=1), 0.8)
        > 1.6
    ):
        return None
    return Plane(hom, plane.region, plane.source)


def floor_patch(hom, pixels, source):
    # Put the chart origin on visible floor. Its forward optical depth must be
    # positive even for a camera pointed slightly above the horizon.
    xy = lattice.transform(np.linalg.inv(hom), pixels)
    center = xy.mean(axis=0)
    shift = np.eye(3)
    shift[:2, 2] = center
    return Plane(hom @ shift, xy - center, source)


def natural_plane(before, after, k, lines):
    """Require motion parallax on a lower plane and independent scene verticals in both views."""
    h, w = before.gray.shape
    a, b = scene.matches(before, after, np.empty((0, 2), np.float32))
    low = (a[:, 1] > 0.58 * h) & (b[:, 1] > 0.54 * h)
    a, b = a[low], b[low]
    if len(a) < 24 or np.ptp(a[:, 0]) < 0.48 * w or np.ptp(a[:, 1]) < 0.14 * h:
        return None
    # Hold out spatially distributed points from the planar fit.
    held = np.arange(len(a)) % 3 == 0
    fit = fit_pixels(a[~held], b[~held], (h, w), 12)
    if fit is None:
        return None
    warp, _ = fit
    keep = np.linalg.norm(lattice.transform(warp, a) - b, axis=1) < 1.4
    if keep[held].mean() < 0.75 or np.ptp(a[keep, 0]) < 0.45 * w:
        return None
    _, residual = scene.rotation_only(a[keep], b[keep], k)
    if np.median(residual) < 1.3:
        return None
    prior = np.array([0.0, -1.0, 0.0])

    def up(view):
        return scene_vertical.vertical_estimate(
            scene_vertical.vertical_lines(view.gray, k, lines), prior
        )

    u, v = up(before), up(after)
    if u is None or v is None:
        return None
    _, rotations, _, normals = cv2.decomposeHomographyMat(warp, k)
    for rot, normal in zip(rotations, normals):
        normal = normal.ravel()
        if normal @ u < 0:
            normal = -normal
        if min(normal @ u, (rot @ normal) @ v) < np.cos(np.deg2rad(8)):
            continue
        forward = scene.unit(np.array([0.0, 0.0, 1.0]) - normal[2] * normal)
        right = np.cross(forward, normal)
        hom = k @ np.stack((right, forward, -normal), axis=1)
        # Height is one arbitrary unit. The support polygon stays on the observed patch.
        region = lattice.transform(np.linalg.inv(hom), cv2.convexHull(a[keep])[:, 0])
        if not np.isfinite(region).all() or abs(region).max() > 40:
            continue
        return floor_patch(hom, cv2.convexHull(a[keep])[:, 0], "parallax_and_verticals")
    return None


def paved_plane(view, k, detector):
    """Two families of floor markings must agree with the vertical of the surrounding scene."""
    gray = view.gray
    h, w = gray.shape
    vertical = scene_vertical.vertical_estimate(
        scene_vertical.vertical_lines(gray, k, detector), np.array([0.0, -1.0, 0.0])
    )
    if vertical is None:
        return None
    segments = detector.detect(gray)[0]
    if segments is None:
        return None
    ends = segments.reshape(-1, 2, 2)
    mid = ends.mean(axis=1)
    length = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    valid = (
        (ends[:, :, 1].min(axis=1) > 0.51 * h)
        & (length > 0.045 * w)
        & (
            view.mask[np.rint(mid[:, 1]).astype(int), np.rint(mid[:, 0]).astype(int)]
            > 0
        )
    )
    ends, mid, length = ends[valid], mid[valid], length[valid]
    if len(ends) < 6:
        return None
    a, b = (scene.rays(x, k) for x in ends.transpose(1, 0, 2))
    normals = np.cross(a, b)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    # Vote for horizontal line directions. Separated lines must constrain each axis.
    dirs = np.cross(normals, vertical)
    dirs /= np.maximum(1e-9, np.linalg.norm(dirs, axis=1, keepdims=True))
    first = np.argmax(
        ((abs(normals @ dirs.T) < 0.014) * np.minimum(length, 0.35 * w)[:, None]).sum(
            axis=0
        )
    )
    axes = (dirs[first], np.cross(vertical, dirs[first]))
    fits = []
    for axis in axes:
        used = abs(normals @ axis) < 0.018
        if (
            used.sum() < 3
            or length[used].sum() < 0.35 * w
            or max(np.ptp(mid[used], axis=0) / [w, h]) < 0.23
            or np.linalg.svd(normals[used], compute_uv=False)[1] < 0.14
        ):
            return None
        fits.append(
            np.linalg.svd(
                normals[used] * np.sqrt(length[used, None]), full_matrices=False
            )[2][-1]
        )
    normal = scene.unit(np.cross(*fits))
    if normal @ vertical < 0:
        normal = -normal
    if abs(fits[0] @ fits[1]) > 0.12 or normal @ vertical < np.cos(np.deg2rad(5)):
        return None
    forward = scene.unit(np.array([0.0, 0.0, 1.0]) - normal * normal[2])
    hom = k @ np.stack((np.cross(forward, normal), forward, -normal), axis=1)
    pixels = np.float32(
        [
            [0.03 * w, 0.62 * h],
            [0.97 * w, 0.62 * h],
            [0.97 * w, 0.98 * h],
            [0.03 * w, 0.98 * h],
        ]
    )
    if (scene.rays(pixels, k) @ normal).max() > -0.045:
        return None
    return floor_patch(hom, pixels, "pavement_vanishing_points")
