"""Calibrated grayscale crops and metric pose decoding for the synthetic body model."""

import cv2
import numpy as np

CV_AXES = np.array([1.0, -1.0, -1.0])


def body_crop(image, k, detail=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    crops = []
    regions = (
        ((0.82, 0.10), (0.40, 0.09), (0.30, -0.065))
        if detail
        else ((0.82, 0.10), (0.40, 0.09))
    )
    size = 80 if detail else 64
    for span, center_y in regions:
        scale = size / span
        ax, ay = scale / k[0, 0], scale / k[1, 1]
        affine = np.array(
            [
                [ax, 0, (size - 1) / 2 - ax * k[0, 2]],
                [0, ay, (size - 1) / 2 - ay * k[1, 2] - center_y * scale],
            ]
        )
        crops.append(
            cv2.warpAffine(gray, affine, (size, size), borderMode=cv2.BORDER_REPLICATE)
        )
    return np.stack(crops)


def decode_view(output):
    """Predict pelvis origin in the optical frame and two columns of the pelvis orientation."""
    ray = output[:2] / 5
    depth = 3.5 * np.exp(np.clip(output[2], -1.6, 1.6))
    x, y = output[3:6].copy(), output[6:9].copy()
    x /= max(np.linalg.norm(x), 1e-8)
    y -= (y @ x) * x
    if np.linalg.norm(y) < 1e-5:
        return None
    y /= np.linalg.norm(y)
    rotation = np.stack((x, y, np.cross(x, y)), axis=1)
    translation = np.r_[ray, 1.0] * depth
    return -rotation.T @ translation, rotation.T * CV_AXES
