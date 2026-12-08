import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ground_fusion
import heading


class GroundFusionTests(unittest.TestCase):
    def test_metric_sole_uses_measured_plane_and_rejects_hidden_feet(self):
        k = np.array([[200., 0, 100], [0, 200., 80], [0, 0, 1.]])
        camera = {"position": [0, 0, 3], "quaternion": [1., 0., 0., 0.]}
        body = np.array([[-.1, 0, 0], [.1, 0, 0], [-.12, 0, 1], [.12, 0, .60],
                         [-.12, -.1, 1], [.12, -.1, .60]])
        local = body + [0, 0, 2.]
        pixels = local[:, :2] / local[:, 2:] * 200 + [100, 80]
        confidence = np.ones(6)
        with patch("human_heading.detect", return_value=(np.array([100, 80]), 80., [0,-1])), patch(
            "human_heading.joint_observations", return_value=(pixels, body, confidence)
        ):
            def observe():
                return ground_fusion.metric_foot_observations(
                    np.zeros((160, 200, 3), np.uint8), k, camera, np.array([0, 0, 1.4]), None, None, None
                )
            observed = observe()
            self.assertEqual([v[0] for v in observed], [0])
            np.testing.assert_allclose(observed[0][2], [0, 0, -2.])
            self.assertAlmostEqual(observed[0][1][2], 0)
            confidence[[2, 4]] = 0
            self.assertEqual(observe(), [])

    def test_moving_soles_or_ground_gaps_do_not_establish_contact(self):
        frames = [{"position": [0., 0., 2.], "quaternion": [1., 0., 0., 0.]} for _ in range(25)]
        camera = {"position": [0, 0, 3], "quaternion": [1., 0., 0., 0.]}
        def run(cameras, feet):
            originals = copy.deepcopy(frames)
            with patch("cv2.imread"), patch("ground_fusion.metric_foot_observations", side_effect=feet):
                count = ground_fusion.refine_metric_feet(
                    list(range(25)), frames, cameras, np.eye(3), 25, 4, lambda _: None
                )
            self.assertEqual(count, 0)
            self.assertEqual(frames, originals)
        run([camera] * 25, [[(0, np.array([i*.1,0,0]), np.array([0,0,-3.]))] for i in range(7)])
        cameras = [camera if i % 8 < 5 else {"position": None} for i in range(25)]
        run(cameras, lambda *args: [(0, np.zeros(3), np.array([0,0,-3.]))])

    def test_camera_axes_smooth_jitter_without_losing_linear_relative_motion(self):
        frames = [
            {"position": [i * 0.2, 0.0, 3.0], "quaternion": [1.0, 0.0, 0.0, 0.0]}
            for i in range(25)
        ]
        frames[12]["position"][1] = 0.5
        frames[18]["stationary_root_weight"] = 1
        original = copy.deepcopy(frames)
        ground_fusion.stabilize(frames, cameras=None, fps=25)
        self.assertLess(frames[12]["position"][1], 0.2)
        self.assertEqual(frames[18], original[18])
        for i, frame in enumerate(frames):
            self.assertAlmostEqual(frame["position"][0], 0.2 * i)
            self.assertAlmostEqual(frame["position"][2], 3.0)
            np.testing.assert_allclose(frame["quaternion"], original[i]["quaternion"])

    def test_fading_opposite_heading_takes_a_consistent_arc(self):
        frames = [
            {"position": [0.0, -3.0, 0.0], "quaternion": [1.0, 0.0, 0.0, 0.0]}
            for _ in range(25)
        ]
        for i, frame in enumerate(frames):
            heading.rotate_heading(frame, np.deg2rad((-1) ** i))
        keys = np.arange(4, 21, 4)
        ground_fusion.correct_heading(frames, keys, np.full(len(keys), np.pi), 4)
        angles = np.unwrap(
            [np.arctan2(f["position"][0], -f["position"][1]) for f in frames]
        )
        self.assertLess(np.max(np.abs(np.diff(angles))), np.deg2rad(48))
        self.assertAlmostEqual(abs(np.cos(angles[12]) + 1), 0)

    def test_missing_heading_follows_camera_pan_and_preserves_range(self):
        frames, cameras = [], []
        # A steady body turn has bracketing observations in the middle.
        # Before and after them the only measured rotation comes from the camera.
        for i in range(31):
            camera = cv2.Rodrigues(np.array([0.0, 0.02 * i, 0.0]))[0]
            body = cv2.Rodrigues(np.array([0.0, 0.0, 0.05 * np.clip(i - 8, 0, 12)]))[0]
            relative = body.T @ camera if i in (8, 20) else np.eye(3)
            frames.append(
                {
                    "heading_source": "torso_temporal" if i in (8, 20) else "predicted",
                    "position": (-relative @ [0.1 * i, 0.2, -3.0]).tolist(),
                    "quaternion": heading.matrix_quaternion(relative).tolist(),
                }
            )
            cameras.append(heading.matrix_quaternion(camera))
        ground_fusion.fill_foreground_headings(frames, cameras)
        for i, f in enumerate(frames):
            body = cv2.Rodrigues(np.array([0.0, 0.0, 0.05 * np.clip(i - 8, 0, 12)]))[0]
            np.testing.assert_allclose(
                heading.rotation(f["quaternion"]),
                body.T @ heading.rotation(cameras[i]),
                atol=1e-7,
            )
            np.testing.assert_allclose(
                ground_fusion.hip_in_camera(f), [0.1 * i, 0.2, -3.0], atol=1e-7
            )

    def test_missing_scene_registration_keeps_camera_space_boundaries(self):
        frames = [
            {
                "heading_source": "predicted",
                "position": [1.0, 0.0, 3.0],
                "quaternion": [1.0, 0.0, 0.0, 0.0],
            }
            for _ in range(31)
        ]
        # Two disjoint world charts. The anchors at the far ends agree with
        # their local chart, while the camera-space estimate in the gap stands.
        for i in (0, 30):
            frames[i]["heading_source"] = "torso_multiview"
        cameras = [
            heading.matrix_quaternion(cv2.Rodrigues(np.array([0.0, 0.06 * i, 0.0]))[0])
            if i < 12 or i > 19
            else None
            for i in range(31)
        ]
        original = copy.deepcopy(frames)
        ground_fusion.fill_foreground_headings(frames, cameras)
        for i in range(11, 21):
            np.testing.assert_allclose(
                heading.rotation(frames[i]["quaternion"]),
                heading.rotation(original[i]["quaternion"]),
                atol=1e-7,
            )
            np.testing.assert_allclose(
                frames[i]["position"], original[i]["position"], atol=1e-7
            )
        self.assertEqual(frames[0], original[0])
        self.assertEqual(frames[30], original[30])

    def test_independent_camera_pan_and_moving_pelvis_survive_filter(self):
        frames, cameras = [], []
        for i in range(21):
            camera = cv2.Rodrigues(np.array([0.0, 0.18 * np.sin(i), 0.0]))[0]
            body = cv2.Rodrigues(np.array([0.0, 0.0, 0.04 * i]))[0]
            root = np.array([0.03 * i, 0, -3.0])
            frames.append(
                {
                    "position": (-body.T @ root).tolist(),
                    "quaternion": heading.matrix_quaternion(body.T @ camera).tolist(),
                }
            )
            cameras.append(heading.matrix_quaternion(camera))
        expected = copy.deepcopy(frames)
        self.assertEqual(ground_fusion.stabilize(frames, cameras, 25), 19)
        for original, result in zip(expected, frames):
            np.testing.assert_allclose(
                result["position"], original["position"], atol=1e-6
            )
            np.testing.assert_allclose(
                heading.rotation(result["quaternion"]),
                heading.rotation(original["quaternion"]),
                atol=1e-6,
            )

    def test_unknown_camera_and_occlusion_split_support(self):
        frames = [
            {"position": [0, float(i % 2), 3], "quaternion": [1, 0, 0, 0]}
            for i in range(16)
        ]
        cameras = [[1, 0, 0, 0]] * len(frames)
        cameras[4] = None
        frames[8]["occlusion_bridged"] = True
        frames[12]["stationary_root_weight"] = 1
        old = copy.deepcopy(frames)
        ground_fusion.stabilize(frames, cameras, 25)
        for i in (3, 4, 5, 7, 8, 9, 11, 12, 13):
            self.assertEqual(frames[i], old[i])
        self.assertNotEqual(frames[2], old[2])
