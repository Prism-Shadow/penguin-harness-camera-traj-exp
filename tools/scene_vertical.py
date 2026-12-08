"""Estimate world vertical from mutually consistent background line segments."""

import cv2
import numpy as np


def vertical_lines(gray, k, detector):
    h, w = gray.shape
    scale = min(1.0, 320 / w)
    if scale < 1:
        gray = cv2.resize(
            gray, (320, max(1, round(h * scale))), interpolation=cv2.INTER_AREA
        )
    h, w = gray.shape
    if h < 16 or w < 16:
        return None
    lines = detector.detect(gray[: round(0.80 * h)])[0]
    if lines is None:
        return None
    lines = lines[:, 0].reshape(-1, 2, 2)
    delta = lines[:, 1] - lines[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    centers = lines.mean(axis=1)
    ids = np.flatnonzero(
        (abs(delta[:, 0]) < 0.64 * abs(delta[:, 1]))
        & (lengths >= 8)
        & (abs(centers[:, 0] - k[0, 2] * scale) > 0.11 * w)
    )
    if len(ids) < 3:
        return None
    ids = ids[np.argsort(lengths[ids])[-45:]]
    xy = (lines[ids] / scale - k[:2, 2]) / k.diagonal()[:2]
    rays = np.concatenate((xy, np.ones((*xy.shape[:2], 1))), axis=2)
    normals = np.cross(rays[:, 0], rays[:, 1])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return normals, centers[ids, 0] / w, lengths[ids]


def vertical_estimate(features, prior):
    if features is None:
        return None
    normals, horizontal, lengths = features
    a, b = np.triu_indices(len(normals), 1)
    valid = abs(horizontal[a] - horizontal[b]) > 0.25
    a, b = a[valid], b[valid]
    if not len(a):
        return None
    trial = np.cross(normals[a], normals[b])
    trial /= np.maximum(np.linalg.norm(trial, axis=1, keepdims=True), 1e-8)
    trial *= np.where(trial @ prior < 0, -1.0, 1.0)[:, None]
    trial = trial[trial @ prior > np.cos(0.35)]
    if not len(trial):
        return None
    # Bounded angular residual. A finite prior resolves near ties when long floor edges are present.
    res = abs(trial @ normals.T)
    weights = np.minimum(40.0, lengths)
    consensus = np.maximum(0.0, 1 - (res / 0.020) ** 2) @ weights
    winner = np.argmax(consensus * np.exp(-0.5 * ((1 - trial @ prior) / 0.035) ** 2))
    vertical = trial[winner]
    for _ in range(2):
        fit = np.maximum(0, 1 - (abs(normals @ vertical) / 0.027) ** 2) * weights
        if fit.sum() < 40 or (fit > 0).sum() < 3:
            return None
        _, eig = np.linalg.eigh((normals.T * fit) @ normals)
        vertical = eig[:, 0]
        if vertical @ prior < 0:
            vertical = -vertical
    inside = fit > 4
    if (
        inside.sum() < 3
        or np.ptp(horizontal[inside]) < 0.38
        or (np.unique(np.round(horizontal[inside] * 12))).size < 3
    ):
        return None
    return vertical
