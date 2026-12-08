"""Estimate a camera rotation only where distributed background tracks support it."""

import cv2
import numpy as np


def sample(image, k, pose):
    h, w = image.shape[:2]
    scale = min(1.0, 240 / w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    gray = cv2.cvtColor(
        cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    small_k = np.diag([size[0] / w, size[1] / h, 1.0]) @ k
    mask = np.full(gray.shape, 255, np.uint8)
    if pose is None:
        return gray, mask * 0, small_k
    p, r, _ = pose
    bounds = np.array(
        [[x, y, z] for x in (-0.40, 0.40) for y in (-0.25, 0.25) for z in (-0.92, 0.85)]
    )
    xyz = (bounds - p) @ r * [1, -1, -1]
    if np.any(xyz[:, 2] < 0.05):
        return gray, mask * 0, small_k
    xy = xyz[:, :2] / xyz[:, 2:] * small_k.diagonal()[:2] + small_k[:2, 2]
    lo = np.floor(xy.min(axis=0)).astype(int) - 2
    hi = np.ceil(xy.max(axis=0)).astype(int) + 2
    cv2.rectangle(mask, lo.tolist(), hi.tolist(), 0, -1)
    return gray, mask, small_k


def measure(previous, current):
    gray, mask, k = previous
    nxt, next_mask, _ = current
    pts = cv2.goodFeaturesToTrack(gray, 96, 0.015, 5, mask=mask)
    if pts is None or len(pts) < 10:
        return None
    flow, ok, _ = cv2.calcOpticalFlowPyrLK(
        gray, nxt, pts, None, winSize=(15, 15), maxLevel=2
    )
    back, reverse_ok, _ = cv2.calcOpticalFlowPyrLK(
        nxt, gray, flow, None, winSize=(15, 15), maxLevel=2
    )
    a, b = pts[:, 0], flow[:, 0]
    x, y = np.rint(b).astype(int).T
    h, w = mask.shape
    keep = (
        (ok[:, 0] != 0)
        & (reverse_ok[:, 0] != 0)
        & (np.linalg.norm(back[:, 0] - a, axis=1) < 0.8)
        & (x >= 0)
        & (x < w)
        & (y >= 0)
        & (y < h)
        & (next_mask[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] > 0)
    )
    a, b = a[keep], b[keep]
    if len(a) < 10 or min(np.ptp(a, axis=0) / [w, h]) < 0.23:
        return None

    def rays(p):
        vec = np.c_[(p - k[:2, 2]) / k.diagonal()[:2], np.ones(len(p))]
        return vec / np.linalg.norm(vec, axis=1, keepdims=True)

    first, last = rays(a), rays(b)
    good = np.ones(len(a), bool)
    for _ in range(2):
        u, _, v = np.linalg.svd(last[good].T @ first[good])
        u[:, -1] *= np.linalg.det(u @ v)
        r = u @ v
        projected = first @ r.T
        err = np.linalg.norm(
            (projected[:, :2] / projected[:, 2:]) * k.diagonal()[:2] + k[:2, 2] - b,
            axis=1,
        )
        good = err < 1.1
        if np.count_nonzero(good) < max(10, 0.7 * len(a)):
            return None
    axes = np.array([1.0, -1.0, -1.0])
    return axes[:, None] * r.T * axes, float(np.median(err[good]))
