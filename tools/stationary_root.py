"""Verify that only the image of the head changes before holding a root-relative pose."""

import cv2
import numpy as np
from body_evidence import crops_to_rays
from heading import rotation


class HeadMotionIntervals:
    def __init__(self, fps):
        self.minimum_frames = max(4, round(0.4 * fps))
        self.start = 0
        self.reference = None
        self.changed_frames = 0
        self.intervals = []

    def finish(self, stop):
        if (
            self.reference is not None
            and stop - self.start >= self.minimum_frames
            and self.changed_frames >= 3
        ):
            self.intervals.append((self.start, stop))
        self.reference = None
        self.changed_frames = 0

    def observe(self, i, image, k, obs):
        if obs is None or min(obs.parts.support[[0, 2]]) < 0.65:
            self.finish(i)
            return
        rays = crops_to_rays(
            obs.parts.crop_xy, obs.optical_root, obs.optical_up, obs.crop_axes
        )
        scale = min(1.0, 240 / max(image.shape[:2]))
        centers = (rays[[0, 2]] * k.diagonal()[:2] + k[:2, 2]) * scale
        span = np.linalg.norm(centers[1] - centers[0])
        if span < 15 or centers[1, 1] - centers[0, 1] < 0.8 * span:
            self.finish(i)
            return
        small = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.reference is not None:
            fixed, changed = self.compare(gray, centers, span)
            if fixed:
                self.changed_frames += int(changed)
                return
            self.finish(i)
        # An untextured backdrop cannot confirm a fixed camera. Require contrast
        # away from the body as well as within the torso used for registration.
        outside = abs(np.arange(gray.shape[1]) - centers[1, 0]) > 0.75 * span
        if outside.sum() >= 8 and gray[:, outside].std() >= 8:
            self.reference = gray, centers, span
            self.start = i

    def compare(self, gray, centers, span):
        anchor, first, scale = self.reference
        if max(abs(first[0] - centers[0])) > 0.30 * scale:
            return False, False
        head, pelvis = (first + centers) / 2
        y, x = np.ogrid[: gray.shape[0], : gray.shape[1]]
        radius = 0.34 * max(scale, span)
        head_mask = (abs(x - head[0]) < radius) & (abs(y - head[1]) < radius)
        torso = (
            (abs(x - pelvis[0]) < 0.38 * scale)
            & (y > head[1] + radius)
            & (y < head[1] + 1.36 * scale)
        )
        if torso.sum() < 75 or head_mask.sum() < 50 or anchor[torso].std() < 8:
            return False, False
        changed = cv2.absdiff(gray, anchor) >= 8
        fixed = (
            np.count_nonzero(changed & torso) <= 0.002 * torso.sum()
            and np.count_nonzero(changed & ~head_mask) <= 0.00045 * gray.size
        )
        return fixed, np.count_nonzero(changed & head_mask) >= max(
            7, 0.006 * head_mask.sum()
        )


def hold_confirmed(frames, intervals, fps, body_poses=None):
    for start, stop in intervals:
        segment = frames[start:stop]
        qs = np.array([f["quaternion"] for f in segment])
        points = np.array([f["position"] for f in segment])
        samples = [
            body_poses[i]
            if body_poses
            and not frames[i].get("pose_source")
            and frames[i].get("anatomical_heading_weight", 0) < 0.65
            else (frames[i]["position"], frames[i]["quaternion"])
            for i in range(start, stop)
        ]
        body_positions, body_rotations = map(np.asarray, zip(*samples, strict=True))
        body_rotations[body_rotations @ body_rotations[0] < 0] *= -1
        qs[qs @ qs[0] < 0] *= -1
        # The median resists the short excursions caused by looking to one side.
        target = np.median(body_rotations, axis=0)
        norm = np.linalg.norm(target)
        if norm < 0.5:
            continue
        target /= norm
        centers = [
            rotation(q).T @ p
            for q, p in zip(body_rotations, body_positions, strict=True)
        ]
        target_p = rotation(target) @ np.median(centers, axis=0)
        ramp = max(1, round(0.16 * fps))
        for i in range(start, stop):
            w = min(
                1.0,
                (i - start) / ramp if start else 1.0,
                (stop - 1 - i) / ramp if stop < len(frames) else 1.0,
            )
            q = qs[i - start].copy()
            signed_target = target if target @ q >= 0 else -target
            q = (1 - w) * q + w * signed_target
            frames[i]["quaternion"] = (q / np.linalg.norm(q)).tolist()
            frames[i]["position"] = (
                (1 - w) * points[i - start] + w * target_p
            ).tolist()
            frames[i]["stationary_root_weight"] = float(w)
    if intervals:
        for i in range(1, len(frames)):
            if np.dot(frames[i]["quaternion"], frames[i - 1]["quaternion"]) < 0:
                frames[i]["quaternion"] = (
                    -np.asarray(frames[i]["quaternion"])
                ).tolist()
