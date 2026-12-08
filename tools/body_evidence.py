"""Decode supervised part locations and signed facing evidence from normalized body crops."""

from typing import NamedTuple

import numpy as np
from body_view import CV_AXES

# head, nose, hips, left foot and right foot in their respective crop coordinates
BODY_REGIONS = ((0.60, 0.58), (0.0, 0.73), (-0.69, 0.88), (0.01, 1.9))
PART_HEIGHT, PART_SPAN = np.asarray(BODY_REGIONS)[[0, 0, 1, 2, 2]].T
MAP = 14


class PartEvidence(NamedTuple):
    crop_xy: np.ndarray
    support: np.ndarray
    facing: np.ndarray
    depth_offsets: np.ndarray


def rays_to_crops(rays, root, up, axes):
    centers = root + PART_HEIGHT[:, None] * up
    xy = (rays - centers[:, :2] / centers[:, 2:]) @ axes
    return xy * centers[:, 2:] / PART_SPAN[:, None] + 0.5


def crops_to_rays(xy, root, up, axes):
    centers = root + PART_HEIGHT[:, None] * up
    return ((xy - 0.5) * PART_SPAN[:, None] / centers[:, 2:]) @ axes.T + centers[
        :, :2
    ] / centers[:, 2:]


def decode(outputs):
    maps, visible, facing, dz = outputs
    logits = maps.reshape(5, -1)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    # A normalized local mean avoids dragging occluded peaks toward far-away alternatives.
    y, x = np.divmod(np.arange(MAP * MAP), MAP)
    peak = weights.argmax(axis=1)
    near = (np.abs(x - x[peak, None]) <= 2) & (np.abs(y - y[peak, None]) <= 2)
    local = weights * near
    mass = local.sum(axis=1)
    xy = np.stack((local @ x, local @ y), axis=1) / mass[:, None]
    good = mass / (1 + np.exp(-np.clip(visible.ravel(), -20, 20)))
    return PartEvidence((xy + 0.5) / MAP, good, facing.ravel(), dz.ravel())


def metric_from_parts(evidence, root, up, axes, prior):
    xy, confidence, _, dz = evidence
    rays = crops_to_rays(xy, root, up, axes)
    root_ray = rays[2]
    # Fit optical depth using two long physical spans. The learned longitudinal
    # component accounts for chest flexion and gait without rigidity of the feet.
    pairs = [
        (rays[0], confidence[0], dz[0], 0.635),
        ((rays[3] + rays[4]) / 2, min(confidence[3:]), dz[1], 0.79),
    ]
    zs = [prior[2]]
    ws = [0.22]
    for ray, quality, offset_z, length in pairs:
        v = ray - root_ray
        b = ray * offset_z
        aa = v @ v
        bb = v @ b
        cc = b @ b + offset_z**2 - length**2
        disc = bb**2 - aa * cc
        if aa < 0.001 or disc <= 0 or min(quality, confidence[2]) < 0.45:
            continue
        z = (np.sqrt(disc) - bb) / aa
        if 0.65 * prior[2] < z < 1.45 * prior[2]:
            zs.append(z)
            ws.append(float(quality * confidence[2]))
    z = np.average(zs, weights=ws)
    w = np.clip((confidence[2] - 0.35) / 0.55, 0, 1)
    return np.r_[w * root_ray + (1 - w) * prior[:2] / prior[2], 1] * z


def tilt_correction(evidence, root, up, axes, metric_root, r):
    """Estimate a small rotation of the pelvis up axis when long body spans support it."""

    xy, quality, _, dz = evidence
    rays = crops_to_rays(xy, root, up, axes)
    z = metric_root[2]
    hips = np.r_[rays[2], 1.0] * z
    head = np.r_[rays[0], 1.0] * (z + dz[0]) - hips
    feet = np.r_[(rays[3] + rays[4]) / 2, 1.0] * (z + dz[1]) - hips
    # Foot centers lie slightly ahead of the ankles even in the bind pose.
    feet = -(feet - (np.array([0.0, -0.046, 0.0]) @ r) * CV_AXES)
    head /= max(np.linalg.norm(head), 1e-6)
    feet /= max(np.linalg.norm(feet), 1e-6)
    head_support = np.clip((min(quality[0], quality[2]) - 0.50) / 0.42, 0, 1)
    feet_support = np.clip((min(quality[2:]) - 0.50) / 0.42, 0, 1)
    agree = np.clip((head @ feet - 0.88) / 0.10, 0, 1)
    head_weight = head_support * (0.28 + 0.48 * agree * feet_support)
    feet_weight = 0.75 * feet_support
    prior = r[2] * CV_AXES
    target = prior + head_weight * (head - prior) + feet_weight * (feet - prior)
    target /= max(np.linalg.norm(target), 1e-6)
    cross = np.cross(prior, target)
    strength = np.linalg.norm(cross)
    if strength < 1e-7:
        return np.zeros(3)
    return cross * (
        min(0.30, np.arctan2(strength, np.clip(prior @ target, -1, 1))) / strength
    )
