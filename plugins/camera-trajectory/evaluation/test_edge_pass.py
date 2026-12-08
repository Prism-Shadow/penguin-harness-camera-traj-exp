import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import edge_pass
from heading import CV_AXES, rotation
from pelvis_solver import calibration


class BorderReturnTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.params, self.k = calibration(
            {
                "width": 160,
                "height": 120,
                "fx": 135,
                "fy": 142,
                "cx": 75,
                "cy": 59,
                "fps": 10,
            }
        )
        grey = np.random.default_rng(72).integers(32, 125, (120, 160), dtype=np.uint8)
        self.background = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)

    def clip(self, different_person=False, moving_background=False):
        paths = []
        for i in range(55):
            image = self.background.copy()
            if moving_background:
                image = np.roll(image, i, axis=1)
            first = i < 20
            if first or i >= 32:
                x = round(42 + 6 * i) if first else round(156 - 5 * (i - 32))
                color = (
                    (20, 25, 210) if first or not different_person else (210, 25, 20)
                )
                cv2.rectangle(image, (x - 7, 30), (x + 7, 100), color, -1)
            path = Path(self.tmp.name) / f"{i:05}.png"
            self.assertTrue(cv2.imwrite(str(path), image))
            paths.append(path)
        return paths

    @staticmethod
    def visible_torso(image, roi, net):
        # Both passages have the same heading. Only screen travel reverses.
        _y, x = np.nonzero(image.max(axis=2) > 180)
        if len(x) == 0 or np.ptp(x) < 9:
            return None
        hip = np.array([np.mean(x), 72])
        pixels = hip + np.array([[5, -25], [-5, -25], [4, 0], [-4, 0]])
        body = np.array([[0.1, -0.4, 0], [-0.1, -0.4, 0], [0.08, 0, 0], [-0.08, 0, 0]])
        return pixels, body

    def test_return_preserves_border_ray_and_observation_status(self):
        with patch.object(edge_pass, "landmarks", self.visible_torso):
            frames, _, _ = edge_pass.solve(
                self.clip(), self.params, self.k, lambda: None
            )
        self.assertEqual(len(frames), 55)
        roots = []
        for row in frames:
            center = -CV_AXES * (rotation(row["quaternion"]).T @ row["position"])
            roots.append((self.k @ center)[0] / center[2])
        self.assertGreater(roots[18], roots[2] + 80)
        self.assertGreater(roots[34], roots[50] + 60)
        self.assertTrue(all(x > 150 for x in roots[21:31]))
        for row in frames[20:32]:
            self.assertEqual(row["occlusion_recovery"], "out_of_view")
            self.assertTrue(row["occlusion_bridged"])
            self.assertFalse(row["subject_root_observed"])
            self.assertEqual(row["observation"], "predicted")
        self.assertEqual(sum(row["observation"] == "recovered" for row in frames), 1)
        np.testing.assert_allclose(
            np.abs(
                np.asarray([row["quaternion"] for row in frames])
                @ frames[0]["quaternion"]
            ),
            1,
            atol=1e-6,
        )

    def test_other_subject_and_camera_pan_do_not_join(self):
        with patch.object(edge_pass, "landmarks", self.visible_torso):
            self.assertIsNone(
                edge_pass.solve(
                    self.clip(different_person=True), self.params, self.k, lambda: None
                )
            )
        with patch.object(
            edge_pass,
            "landmarks",
            side_effect=AssertionError("unexpected pose inference"),
        ):
            self.assertIsNone(
                edge_pass.solve(
                    self.clip(moving_background=True), self.params, self.k, lambda: None
                )
            )

    def test_interior_and_opposite_borders_do_not_join(self):
        size = np.array([200, 100])
        x = np.r_[np.linspace(40, 95, 12), np.full(6, np.nan), np.linspace(95, 45, 12)]

        def boxes(x):
            return np.column_stack(
                (x, np.full(len(x), 20), x + 10, np.full(len(x), 90))
            )

        self.assertFalse(edge_pass.passages(boxes(x), size, 10))
        x[:12] = np.linspace(40, 190, 12)
        x[18:] = np.linspace(0, 120, 12)
        self.assertFalse(edge_pass.passages(boxes(x), size, 10))
