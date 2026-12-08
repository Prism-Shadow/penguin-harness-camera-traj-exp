import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ground_camera as ground
from heading import rotation


class GroundCameraTests(unittest.TestCase):
    def test_background_mask_uses_measured_torso_at_tracking_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            cv2.imwrite(str(path), np.zeros((200, 320), np.uint8))
            k = np.array([[150., 0, 80], [0, 150., 50], [0, 0, 1.]])
            f = {"frame": 0, "position": [0, 0, 1], "quaternion": [1, 0, 0, 0]}
            prior = ground.view(path, f, k, (160, 100), 1.65)
            f.update(torso_span_px=30., pelvis_ray_weight=1.)
            measured = ground.view(path, f, k, (160, 100), 1.65)
            self.assertEqual(measured.mask[50, 80], 0)
            self.assertEqual(prior.mask[50, 105], 0)
            self.assertEqual(measured.mask[50, 105], 255)
            f["coarse_mask_center_cv"] = [0., 0., 1.]
            conservative = ground.view(path, f, k, (160, 100), 1.65, True)
            np.testing.assert_array_equal(conservative.mask, prior.mask & measured.mask)

    def test_contact_requires_two_stationary_feet_in_the_same_chart(self):
        poses = [(i, np.zeros(3), np.eye(3)) for i in range(0, 25, 4)]
        pair = np.array([[-0.12, 1.0, 0.0], [0.12, 1.0, 0.0]])
        sliding = {
            i: (pair + np.array([0.015 * i, 0.0, 0.0]), 1.0) for i, _, _ in poses
        }
        self.assertIsNone(ground.contact_window(poses, sliding, 25))
        fixed = {i: (pair[::-1] if i % 8 else pair, 1.0) for i, _, _ in poses}
        anchor, end, feet, scale = ground.contact_window(poses, fixed, 25)
        self.assertEqual((anchor, end), (0, 12))
        np.testing.assert_allclose(feet, pair)
        self.assertEqual(scale, 1.0)

    def test_unknown_camera_is_not_reported_as_stationary(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "plain.png"
            cv2.imwrite(str(source), np.full((64, 96), 128, np.uint8))
            frames = [
                {"frame": i, "position": None, "quaternion": None} for i in range(16)
            ]
            data = {"frames": frames, "subject_height_m": 1.65, "fps": 25}
            k = np.array([[75.0, 0, 48], [0, 75, 32], [0, 0, 1.0]])
            world = ground.solve([source] * 16, data, k)
            self.assertEqual(world["status"], "unobservable")
            self.assertIsNone(world["camera_positions"])
            self.assertFalse(any(world["camera_valid"]))
            json.dumps(world, allow_nan=False)

    def test_interpolation_retains_camera_orientation_and_gap(self):
        end = ground.LEVEL @ cv2.Rodrigues(np.array([0, 0.21, 0]))[0]
        p, q = ground.interpolate(
            [(4, np.zeros(3), ground.LEVEL), (8, np.ones(3), end)], 12
        )
        self.assertEqual(p[:4], [None] * 4)
        self.assertEqual(q[9:], [None] * 3)
        np.testing.assert_allclose(p[6], [0.5] * 3)
        np.testing.assert_allclose(rotation(q[8]), end @ ground.AXES, atol=1e-7)
