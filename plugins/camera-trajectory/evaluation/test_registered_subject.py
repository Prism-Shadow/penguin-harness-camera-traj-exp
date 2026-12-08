import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import registered_subject
from heading import CV_AXES, matrix_quaternion, rotation
from subject_track import Torso


class RegisteredSubjectTests(unittest.TestCase):
    def test_foreground_without_landmarks_cannot_observe_a_person(self):
        frames = np.arange(0, 31, 3)
        boxes = {i: (20, 10, 16, 48) for i in frames}
        image = np.zeros((80, 60, 3), np.uint8)
        with patch.object(registered_subject, "landmarks", return_value=None):
            track, _ = registered_subject.measure(
                lambda i: image, boxes, frames, np.eye(3), 25, None, np.zeros(31)
            )
        self.assertFalse(track)

    def test_disagreeing_facing_keeps_verified_hips(self):
        def torso(q):
            return Torso(np.array([30.0, 40.0]), 14.0, 3.0, np.array(q))

        obs = registered_subject.verify_views(
            torso([1, 0, 0, 0]), torso([0, 0, 1, 0]), [20, 10, 20, 60]
        )
        self.assertIsNone(obs.orientation)
        np.testing.assert_array_equal(obs.hip, [30, 40])

    def test_reappearance_requires_similar_appearance_on_both_sides(self):
        times = [0, 3, 6, 22, 25, 28]
        track = [(i, Torso(np.array([100 - i, 100.0]), 24.0, 3.0, None)) for i in times]
        same = [[1.0, 0.0]] * len(times)
        self.assertTrue(registered_subject.same_subject(track, same, 25))
        self.assertFalse(
            registered_subject.same_subject(track, same[:3] + [[0.0, 1.0]] * 3, 25)
        )

    def test_isolated_heading_cannot_rotate_a_verified_crossing(self):
        k = np.array([[300.0, 0, 160], [0, 300.0, 100], [0, 0, 1.0]])
        stable = np.array([1.0, 0.0, 0.0, 0.0])
        false_turn = matrix_quaternion(cv2.Rodrigues(np.array([0.0, 1.6, 0.0]))[0])
        times = [0, 1, 15, 18, 21, 24, 34, 45, 48, 51, 54, 68, 69]
        for bad_weight in (0.15, 1.0):
            with self.subTest(weight=bad_weight):
                frames = [
                    {"position": [0.0, 0.0, 3.0], "quaternion": stable.tolist()}
                    for _ in range(70)
                ]
                track = []
                unconfirmed = {0, 1, 34, 68, 69}
                for i in times:
                    angle = false_turn if i in unconfirmed else stable
                    quality = bad_weight if i in unconfirmed else 1.0
                    track.append(
                        (
                            i,
                            Torso(
                                np.array([250.0 - 2 * i, 100.0]),
                                20.0,
                                3.0,
                                angle,
                                quality,
                            ),
                        )
                    )
                registered_subject.refine(frames, track, k, np.array([320, 200]), 25)
                for i, frame in enumerate(frames):
                    np.testing.assert_allclose(
                        rotation(frame["quaternion"]), np.eye(3), atol=1e-7
                    )
                    ray = -CV_AXES * (
                        rotation(frame["quaternion"]).T @ frame["position"]
                    )
                    np.testing.assert_allclose(
                        (k @ ray)[:2] / ray[2], [250.0 - 2 * i, 100.0], atol=1e-7
                    )
                for i in unconfirmed:
                    self.assertTrue(frames[i]["subject_root_observed"])
                    self.assertEqual(frames[i]["heading_source"], "predicted")

    def test_repeated_single_view_measurements_support_a_genuine_quick_turn(self):
        track = []
        for i in range(0, 46, 3):
            yaw = np.deg2rad(np.clip((i - 9) * 9, 0, 162))
            q = matrix_quaternion(cv2.Rodrigues(np.array([0.0, yaw, 0.0]))[0])
            track.append(
                (i, Torso(np.array([145.0 + i, 100.0]), 20.0, 3.0, q * (-1) ** i, 0.15))
            )
        frames = [
            {"position": [0, 0, 3], "quaternion": [1.0, 0.0, 0.0, 0.0]}
            for _ in range(46)
        ]
        k = np.array([[300.0, 0, 160], [0, 300.0, 100], [0, 0, 1.0]])
        registered_subject.refine(frames, track, k, np.array([320, 200]), 25)
        q = np.array([f["quaternion"] for f in frames])
        net = np.degrees(2 * np.arccos(np.clip(abs(q[0] @ q[-1]), 0, 1)))
        self.assertGreater(net, 150)
        self.assertTrue(
            all(f["heading_source"] == "torso_temporal" for f in frames[::3])
        )
        self.assertTrue(np.all((q[1:] * q[:-1]).sum(axis=1) > 0))

    def test_interpolation_keeps_crossing_real_turn_and_visibility(self):
        k = np.array([[300.0, 0, 160], [0, 310, 100], [0, 0, 1]])
        frames = [
            {"quaternion": [1.0, 0.0, 0.0, 0.0], "position": [0.0, 0.0, 3.0]}
            for i in range(91)
        ]
        track = []
        for i in range(0, 91, 3):
            if 31 <= i <= 47:
                continue
            q = matrix_quaternion(
                cv2.Rodrigues(np.array([0.0, i * np.pi / 90, 0.0]))[0]
            )
            track.append(
                (i, Torso(np.array([230.0 - 1.5 * i, 100.0]), 24.0, 3.0, q, 1.0))
            )
        registered_subject.refine(frames, track, k, np.array([320, 200]), 25)
        self.assertLess(
            abs(np.dot(frames[0]["quaternion"], frames[-1]["quaternion"])), 0.3
        )
        self.assertEqual(frames[48]["observation"], "recovered")
        for i in range(31, 48):
            self.assertEqual(frames[i]["observation"], "predicted")
            self.assertFalse(frames[i]["subject_root_observed"])
            self.assertFalse(frames[i]["anatomical_heading_observed"])
            self.assertTrue(frames[i]["occlusion_bridged"])
        for i, f in enumerate(frames):
            ray = -CV_AXES * (rotation(f["quaternion"]).T @ f["position"])
            np.testing.assert_allclose(
                (k @ ray)[:2] / ray[2], [230 - 1.5 * i, 100.0], atol=1e-7
            )
