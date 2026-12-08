import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from body_view import decode_view
from pelvis_solver import (
    COORDINATES,
    CV_FROM_BLENDER,
    calibration,
    fill_gaps,
    solve_landmarks,
)
from pose_crop import JOINTS
from score import score


class GeometryTest(unittest.TestCase):
    def test_projection_inverts_blender_axis_and_pose(self):
        k = np.array([[380.0, 0, 161.0], [0, 310.0, 88.0], [0, 0, 1.0]])
        rotation = cv2.Rodrigues(np.array([1.21, -0.35, 0.18]))[0]
        center = np.array([0.42, -3.1, 0.23])
        cv_from_root = CV_FROM_BLENDER @ rotation.T
        points = cv2.projectPoints(
            JOINTS, cv2.Rodrigues(cv_from_root)[0], -cv_from_root @ center, k, None
        )[0][:, 0]
        p, r, err = solve_landmarks(points, JOINTS, k)
        np.testing.assert_allclose(p, center, atol=1e-6)
        np.testing.assert_allclose(r, rotation, atol=1e-6)
        self.assertLess(err, 1e-6)

    def test_metric_scale_and_orientation_survive_ate_alignment(self):
        frames = [
            {"frame": i, "t": i / 25, "position": [i, 0, 0], "quaternion": [1, 0, 0, 0]}
            for i in range(4)
        ]
        truth = {"frames": frames, "fps": 25}
        pred = {
            "frames": [
                dict(f, position=[f["frame"] + 1, 0, 0], quaternion=[0, 1, 0, 0])
                for f in frames
            ],
            "fps": 25,
            "coordinate_system": COORDINATES,
        }
        result = score(truth, pred)
        self.assertAlmostEqual(result["ate_cm"], 0)
        self.assertAlmostEqual(result["raw_rmse_cm"], 100)
        self.assertAlmostEqual(result["rotation_deg"], 180)

    def test_gap_first_middle_last_and_sign(self):
        frames = [{"position": None, "quaternion": None} for _ in range(5)]
        frames[1].update(position=[0, 0, 0], quaternion=[1, 0, 0, 0])
        frames[3].update(position=[2, 0, 0], quaternion=[-1, 0, 0, 0])
        fill_gaps(frames)
        self.assertEqual([f["position"][0] for f in frames], [0, 0, 1, 2, 2])
        np.testing.assert_allclose([f["quaternion"][0] for f in frames], 1)

    def test_learned_encoding_preserves_translation_and_independent_roll(self):
        r = cv2.Rodrigues(np.array([0.44, -0.12, 0.29]))[0]
        t = np.array([0.11, -0.29, 3.2])
        encoding = np.r_[5 * t[:2] / t[2], np.log(t[2] / 3.5), r[:, 0], r[:, 1], 1]
        position, rotation = decode_view(encoding)
        np.testing.assert_allclose(position, -r.T @ t)
        np.testing.assert_allclose(rotation, r.T @ CV_FROM_BLENDER)

    def test_sequences_without_observations_fail(self):
        with self.assertRaisesRegex(ValueError, "No usable body"):
            fill_gaps([{"position": None, "quaternion": None}] * 4)

    def test_invalid_calibration(self):
        for fx in (-1, float("nan")):
            with self.assertRaises(ValueError):
                calibration(
                    {
                        "width": 320,
                        "height": 180,
                        "fx": fx,
                        "fy": 310,
                        "cx": 160,
                        "cy": 90,
                    }
                )


if __name__ == "__main__":
    unittest.main()
