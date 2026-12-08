"""Pelvis heading and lateral axis from a person and their mirrored image."""

from dataclasses import dataclass

import cv2
import numpy as np
from heading import wrap


def detector_anchors():
    grids = []
    for width, repeats in ((28, 2), (14, 2), (7, 6)):
        cell = (np.arange(width, dtype=np.float32) + 0.5) / width
        grid = np.stack(np.meshgrid(cell, cell), axis=-1).reshape(-1, 2)
        grids.append(np.repeat(grid, repeats, axis=0))
    return np.vstack(grids)


def detect(image, origin, target, net, anchors):
    height, width = image.shape[:2]
    scale = 224 / max(height, width)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (224 - w) // 2, (224 - h) // 2
    pixels = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    blob = np.zeros((224, 224, 3), np.float32)
    blob[y : y + h, x : x + w] = pixels[:, :, ::-1] * (2 / 255) - 1
    net.setInput(blob.transpose(2, 0, 1)[None])
    offsets, logits = net.forward(net.getUnconnectedOutLayersNames())
    scores = 1 / (1 + np.exp(-np.clip(logits[0, :, 0], -60, 60)))
    indices = np.flatnonzero(scores > 0.31)
    if not len(indices):
        return None
    points = (
        offsets[0, indices, 4:8].reshape(-1, 2, 2) + 224 * anchors[indices, None, :]
    )
    centers, tops = ((points - (x, y)) / scale + origin).transpose(1, 0, 2)
    up = tops - centers
    radii = np.linalg.norm(up, axis=1)
    distance = np.linalg.norm(centers - target, axis=1)
    valid = (radii > 9) & (radii < 1.1 * max(height, width)) & (distance < 1.6 * radii)
    if not np.any(valid):
        return None
    best = np.argmax(
        np.where(valid, scores[indices] - 0.25 * distance / radii.clip(1), -np.inf)
    )
    return centers[best], radii[best], up[best]


def joint_observations(image, roi, net, indices):
    center, radius, up = roi
    angle = np.degrees(np.arctan2(up[0], -up[1]))
    affine = cv2.getRotationMatrix2D(tuple(center), float(angle), 128 / radius)
    affine[:, 2] += 128 - center
    crop = cv2.warpAffine(image, affine, (256, 256))
    net.setInput(np.ascontiguousarray(crop[None, :, :, ::-1], dtype=np.float32) / 255)
    key, confidence, _, _, body = net.forward(net.getUnconnectedOutLayersNames())
    if confidence.item() < 0.52:
        return None
    key = key.reshape(-1, 5)[indices]
    # The visibility and presence logits must both support each labelled joint.
    joint_conf = 1 / (1 + np.exp(-np.clip(key[:, 3:].min(axis=1), -60, 60)))
    inv = cv2.invertAffineTransform(affine)
    pixels = key[:, :2] @ inv[:, :2].T + inv[:, 2]
    body = body.reshape(-1, 3)[indices]
    body[:, :2] = body[:, :2] @ inv[:, :2].T * np.linalg.norm(affine[0, :2])
    return pixels, body, joint_conf


def landmarks(image, roi, net):
    result = joint_observations(image, roi, net, [11, 12, 23, 24])
    if result is None:
        return None
    pixels, body, confidence = result
    if min(confidence[:2].mean(), confidence[2:].mean()) < 0.72 or confidence.min() < 0.50:
        return None
    return pixels, body


def pelvis_angle(pixels, body, k):
    chest, hip = pixels[:2].mean(axis=0), pixels[2:].mean(axis=0)
    if np.linalg.norm(chest - hip) < 9:
        return None
    shoulders, hips = body[0] - body[1], body[2] - body[3]
    up = body[:2].mean(axis=0) - body[2:].mean(axis=0)
    axes = np.stack((shoulders, hips, up))
    lengths = np.linalg.norm(axes, axis=1)
    if np.min(lengths) < 1e-4:
        return None
    shoulders, hips, up = axes / lengths[:, None]
    if hips @ shoulders < 0.55:
        return None
    lateral = 0.8 * hips + 0.2 * shoulders
    left = lateral - (lateral @ up) * up
    forward = np.cross(left, up)
    ray = -np.r_[(hip - k[:2, 2]) / k.diagonal()[:2], 1.0]
    x, y = ray @ left, ray @ forward
    if np.hypot(x, y) < 0.3 * np.linalg.norm(ray):
        return None
    return np.arctan2(x, y)


def torso_projection(pixels, body, k):
    """Fit optical root depth to the perspective shoulder-to-hip displacement."""
    rays = (pixels - k[:2, 2]) / k.diagonal()[:2]
    depth = body[:, 2] - body[2:, 2].mean()
    # For a root at distance D, X = ray * (D + relative_depth).
    # Subtract the hip midpoint from the shoulder midpoint to cancel translation.
    flat = body[:, :2] - rays * depth[:, None]
    span = rays[:2].mean(axis=0) - rays[2:].mean(axis=0)
    torso = flat[:2].mean(axis=0) - flat[2:].mean(axis=0)
    distance = (span @ torso) / max(span @ span, 1e-10)
    residual = np.linalg.norm(distance * span - torso)
    return rays, depth, distance, residual <= 0.40 * np.linalg.norm(torso)


def optical_hip_axis(pixels, body, k):
    """Lift both visible hip rays using the torso scale and landmark relative depths."""
    rays, depth, distance, consistent = torso_projection(pixels, body, k)
    if (distance + depth).min() <= 0 or not consistent:
        return None
    points = np.column_stack((rays[2:] * (distance + depth[2:, None]), depth[2:]))
    axis = points[0] - points[1]
    width = np.linalg.norm(axis)
    model_width = np.linalg.norm(body[2] - body[3])
    if not 0.55 * model_width < width < 1.6 * model_width:
        return None
    return axis / width


def paired_hip_axis(hips, mirrored):
    # Undo both the image reflection and the interchange of left/right labels.
    other = mirrored * [1, -1, -1]
    agreement = hips @ other
    # Orthogonality is unchanged when either estimate reverses its sign.
    if abs(agreement) < np.cos(np.deg2rad(25)):
        return None
    axis = hips + np.sign(agreement) * other
    return axis / np.linalg.norm(axis)


@dataclass
class PairedTorso:
    hip: np.ndarray
    span: float
    angle: float
    axis: np.ndarray | None


class HumanHeading:
    def __init__(self, detector, pose):
        self.detector = detector
        self.pose = pose
        self.anchors = detector_anchors()

        self.rois = [None, None]
        self.last_seen = [-np.inf, -np.inf]

    def view(self, image, roi, k):
        pose = landmarks(image, roi, self.pose)
        if pose is None:
            return None
        pixels, body = pose
        hip, chest = pixels[2:].mean(axis=0), pixels[:2].mean(axis=0)
        span = np.linalg.norm(chest - hip)
        if np.linalg.norm(roi[0] - hip) > 0.75 * roi[1] or span < 0.14 * roi[1]:
            return None
        angle = pelvis_angle(pixels, body, k)
        return angle, hip, span, optical_hip_axis(pixels, body, k)

    def track_view(self, image, k, target, time, view, subject_span=None):
        height, width = image.shape[:2]
        side = min(height, width)
        prior = self.rois[view] if 0 <= time - self.last_seen[view] <= 0.36 else None
        if (
            subject_span is not None
            and prior is not None
            and np.linalg.norm(prior[0] - target) > subject_span
        ):
            prior = None
        search_at = prior[0] if prior is not None else target
        # Stable crop coordinates avoid resampling a small subject at a different
        # detector-grid phase on every frame. Shift for off-center subjects.
        middle = (np.array([width, height]) - side) // 2
        if np.max(abs(search_at - (middle + side / 2))) < 0.34 * side:
            origin = middle
        else:
            origin = np.clip(
                np.rint(search_at - side / 2), 0, [width - side, height - side]
            ).astype(int)
        x, y = origin
        detected = detect(
            image[y : y + side, x : x + side],
            origin,
            search_at,
            self.detector,
            self.anchors,
        )
        if detected is None and prior is None and width != height:
            detected = detect(image, (0, 0), target, self.detector, self.anchors)
        for roi in (detected, prior):
            if roi is None:
                continue
            result = self.view(image, roi, k)
            if result is None:
                continue
            angle, hip, span, _ = result
            if subject_span is not None and np.linalg.norm(hip - target) > subject_span:
                continue
            self.rois[view] = (
                hip,
                max(2.55 * span, 0.85 * roi[1]),
                np.array([0.0, -1.0]),
            )
            self.last_seen[view] = time
            if angle is not None:
                return result
        return None

    def paired_torso(self, image, k, target, time, subject_span=None):
        normal = self.track_view(image, k, target, time, 0, subject_span)
        if normal is None:
            return None
        edge = np.array([image.shape[1] - 1, 0])
        flip = np.array([-1, 1])
        mirrored_k = k.copy()
        mirrored_k[0, 2] = edge[0] - k[0, 2]
        mirrored = self.track_view(
            cv2.flip(image, 1), mirrored_k, target * flip + edge, time, 1, subject_span
        )
        if mirrored is None:
            return None
        angle, hip, span, hips = normal
        other, mirrored_hip, other_span, mirrored_hips = mirrored
        other_hip = mirrored_hip * flip + edge
        if np.linalg.norm(hip - other_hip) > 0.45 * span:
            return None
        axis = (
            paired_hip_axis(hips, mirrored_hips)
            if hips is not None and mirrored_hips is not None
            else None
        )
        facing = np.nan
        if abs(wrap(angle + other)) <= np.deg2rad(30):
            facing = angle + 0.5 * wrap(-other - angle)
        return PairedTorso((hip + other_hip) / 2, (span + other_span) / 2, facing, axis)

    def measure(self, image, k, target, time, subject_span=None):
        torso = self.paired_torso(image, k, target, time, subject_span)
        return (torso.angle, torso.axis) if torso is not None else (np.nan, None)
