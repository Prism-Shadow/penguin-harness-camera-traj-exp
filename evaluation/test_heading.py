import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import itertools

from heading import (
    ANCHORS,
    BINS,
    CV_AXES,
    STEP,
    HeadingObservation,
    camera_root,
    refine,
    rotate_heading,
    rotation,
    wrap,
    yaw_path,
)
from pelvis_solver import quaternion


class HeadingTest(unittest.TestCase):
    def test_yaw_preserves_range_height_and_optical_root(self):
        r = cv2.Rodrigues(np.array([1.1, -0.31, 0.23]))[0]
        p = np.array([0.42, -3.1, 0.8])
        for target in (0.84, -3.14, 3.1):
            frame = {"position": p.tolist(), "quaternion": quaternion(r).tolist()}
            rotate_heading(frame, target)
            x = np.array(frame["position"])
            np.testing.assert_allclose(
                rotation(frame["quaternion"]).T @ x, r.T @ p, atol=1e-10
            )
            self.assertAlmostEqual(np.linalg.norm(x), np.linalg.norm(p))
            self.assertAlmostEqual(x[2], p[2])
            self.assertAlmostEqual(wrap(np.arctan2(x[0], -x[1]) - target), 0)

    def test_wrap_and_ambiguous_short_observation(self):
        degrees = np.linspace(141, 220, 45)
        outputs = np.zeros((len(degrees), 2 * BINS + 13))
        expected = np.deg2rad(degrees)
        for i, angle in enumerate(expected):
            delta = wrap(angle - np.arange(BINS) * STEP)
            outputs[i, :BINS] = 16 * np.cos(delta)
            outputs[i, BINS : 2 * BINS] = np.arctanh(np.clip(delta / STEP, -0.99, 0.99))
        other = (round(expected[23] / STEP) + BINS // 2) % BINS
        outputs[22:25, other] = 17
        actual = yaw_path(outputs, np.arange(len(expected)), 25)
        self.assertLess(np.max(abs(wrap(actual - expected))), np.deg2rad(4))

    def test_known_metric_rays_with_rolled_camera(self):
        r = cv2.Rodrigues(np.array([1.21, -0.3, 0.45]))[0]
        initial = np.array([0.2, 0.1, 3.1])
        exact = np.array([0.23, -0.05, 3.35])
        axes = np.array([[0.8, -0.6], [0.6, 0.8]])
        xyz = ANCHORS @ r * CV_AXES + exact
        offsets = (
            (xyz[:, :2] / xyz[:, 2:] - initial[:2] / initial[2]) @ axes * initial[2]
        )
        output = np.r_[
            np.zeros(2 * BINS),
            np.log(exact[2] / initial[2]),
            offsets.ravel(),
            [-3.0] * 4,
        ]
        np.testing.assert_allclose(
            camera_root(output, initial, axes, r), exact, atol=1e-9
        )

    def test_missing_measurements_preserve_sequence_and_quaternion_hemisphere(self):
        p = [0.0, -3.0, 0.4]
        q = quaternion(cv2.Rodrigues(np.array([1.3, 0.0, 0.0]))[0]).tolist()
        frames = [{"position": list(p), "quaternion": list(q)} for _ in range(10)]
        obs = np.zeros(2 * BINS + 13)
        obs[5] = 9
        entries = [None] * 10
        entries[2] = entries[7] = HeadingObservation(
            obs, np.array([0.0, 0.0, 3.0]), np.eye(2)
        )
        refine(frames, entries, 25)
        self.assertEqual(sum("azimuth_support" in f for f in frames), 2)
        for a, b in itertools.pairwise(frames):
            self.assertGreater(np.dot(a["quaternion"], b["quaternion"]), 0.99999)


if __name__ == "__main__":
    unittest.main()
