import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from body_view import CV_AXES
from heading import matrix_quaternion, rotation
from inclination import (
    align_up,
    clear_observations,
    constrain_by_hips,
    local_trend,
    normalize_rows,
    refine,
    supported_curve,
)
from occlusion_windows import COLUMN, covered
from scene_vertical import vertical_estimate


class InclinationTests(unittest.TestCase):
    def test_side_view_rejects_false_tilt_and_retains_a_real_camera_rise(self):
        for fps in (5, 25, 60):
            time = np.arange(3 * fps) / fps
            r = cv2.Rodrigues(np.array([np.pi / 2, 0.0, 0.0]))[0]
            q = matrix_quaternion(r)
            root = np.column_stack((0.1 * time, 0.5 + 0.4 * time, 2.5 + 0.1 * time))
            frames = [
                {"position": (-r @ (v * CV_AXES)).tolist(), "quaternion": q.tolist()}
                for v in root
            ]
            prior = np.radians(35 * np.sin(time * 1.5))
            outputs = np.zeros((len(time), 8))
            outputs[:, 1:3] = np.column_stack((-np.cos(prior), np.sin(prior)))
            outputs[:, 6:] = [-3, -8]
            hip = np.tile([0.0, 0.0, 1.0], (len(time), 1))
            hip[::2] *= -1
            refine(frames, outputs, fps, hip_axes=hip)
            p = np.array([f["position"] for f in frames])
            np.testing.assert_allclose(p[:, 2], root[:, 1], atol=1e-8)
            for frame, expected in zip(frames, root):
                optical = (
                    -(rotation(frame["quaternion"]).T @ frame["position"]) * CV_AXES
                )
                np.testing.assert_allclose(optical, expected, atol=1e-8)

    def test_changing_pelvis_bank_and_unobservable_pitch(self):
        t = np.arange(130) / 25
        bank = np.radians(22 * np.sin(t))
        hips = np.column_stack((np.zeros(len(t)), np.sin(bank), np.cos(bank)))
        expected = np.column_stack((np.zeros(len(t)), -np.cos(bank), np.sin(bank)))
        prior = np.tile([0.0, -1.0, 0.0], (len(t), 1))
        empty = np.zeros(len(t), bool)
        actual, w = constrain_by_hips(prior, hips, 25, empty)
        error = np.arccos(np.clip((actual * expected).sum(axis=1), -1, 1))
        self.assertLess(np.degrees(error[10:-10]).max(), 2)
        self.assertTrue(np.all(w > 0.99))
        # Forward bending of the torso does not fix tilt around a frontal hip line.
        frontal = np.tile([1.0, 0.0, 0.0], (len(t), 1))
        actual, _ = constrain_by_hips(expected, frontal, 25, empty)
        np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_unsupported_or_degenerate_hip_lines_leave_prior_intact(self):
        t = np.arange(100)
        prior = np.tile(normalize_rows(np.array([0.0, -1.0, 0.4])), (len(t), 1))
        measured = np.full_like(prior, np.nan)
        excluded = np.zeros(len(t), bool)
        measured[[10, 80]] = [0, 0, 1]
        actual, w = constrain_by_hips(prior, measured, 25, excluded)
        self.assertFalse(w.any())
        np.testing.assert_array_equal(actual, prior)
        measured[:20] = measured[-20:] = [0, 0, 1]
        measured[30:42] = [0, 0, 1]
        measured[4] = [1, 0, 0]
        excluded[9:13] = True
        actual, w = constrain_by_hips(prior, measured, 25, excluded)
        np.testing.assert_array_equal(actual[excluded], prior[excluded])
        self.assertEqual(w[24], 1)  # short gap bracketed by agreeing axes
        self.assertEqual(w[60], 0)
        self.assertEqual(w[85], 1)
        measured[4] = [0, 0, 1]
        clean, _ = constrain_by_hips(prior, measured, 25, excluded)
        np.testing.assert_allclose(actual[4], clean[4], atol=1e-8)
        actual, w = constrain_by_hips(prior, prior, 25, excluded)
        self.assertFalse(w.any())
        np.testing.assert_array_equal(actual, prior)

    def test_aligning_tilt_preserves_range_camera_root_and_azimuth(self):
        r = cv2.Rodrigues(np.array([1.2, -0.4, 0.2]))[0]
        p = np.array([-1.5, -3.2, 0.72])
        up = normalize_rows(r[2] * CV_AXES + np.array([0.05, -0.11, 0.15]))
        m, x = align_up(r, p, up, 0.46)
        np.testing.assert_allclose(m[2] * CV_AXES, up, atol=1e-8)
        np.testing.assert_allclose(m.T @ x, r.T @ p, atol=1e-8)
        self.assertAlmostEqual(np.arctan2(x[0], -x[1]), 0.46)
        self.assertAlmostEqual(np.linalg.det(m), 1.0)

    def test_same_up_can_still_restore_a_different_yaw(self):
        r = np.eye(3)
        p = np.array([0, -2, 1.0])
        m, x = align_up(r, p, r[2] * CV_AXES, -0.7)
        self.assertAlmostEqual(np.arctan2(x[0], -x[1]), -0.7)
        np.testing.assert_allclose(m.T @ x, p, atol=1e-8)

    def test_missing_samples_do_not_pull_local_trend(self):
        values = (np.arange(25) * 0.05)[:, None]
        weights = np.ones(25)
        weights[9:15] = 0
        noisy = values.copy()
        noisy[9:15] += 20
        np.testing.assert_allclose(local_trend(noisy, weights, 25), values, atol=1e-6)

    def test_sparse_tilt_anchors_bridge_a_long_gap_without_a_step(self):
        weights = np.zeros(140)
        weights[4:10] = 0.3
        weights[100:120] = 1
        values = np.full((len(weights), 1), 90.0)
        values[4:10] = -20
        values[100:120] = 30
        trend = local_trend(values, weights, 25)[:, 0]
        expected = np.interp(np.arange(len(weights)), [9, 100], [-20, 30])
        np.testing.assert_allclose(trend, expected, atol=1e-6)

    def test_blocked_middle_is_bridged_and_marks_provenance(self):
        r = cv2.Rodrigues(np.array([np.pi / 2, 0.0, 0.0]))[0]
        q = matrix_quaternion(r)
        frames = [
            {
                "position": [0, -2.0 if 8 <= i <= 20 else -4, 0.3],
                "quaternion": q.tolist(),
            }
            for i in range(31)
        ]
        out = np.tile(np.r_[r[2] * CV_AXES, [0, 0, 0], -2.4, -8.0], (31, 1))
        out[8:21, 7] = 8
        refine(frames, out, 25, recover=True)
        self.assertTrue(frames[14]["occlusion_bridged"])
        self.assertFalse(frames[0]["occlusion_bridged"])
        self.assertAlmostEqual(
            np.linalg.norm(frames[14]["position"]), np.hypot(4, 0.3), places=5
        )
        for f in frames:
            self.assertAlmostEqual(np.linalg.det(rotation(f["quaternion"])), 1.0)

    def test_supported_curve_keeps_endpoints_and_bounds_under_extreme_velocity(self):
        times = np.arange(22)
        good = np.array([0, 1, 2, 18, 19, 20, 21])
        anchors = np.array([-9, -5, 0, 3, 10, 13, 15])[:, None].astype(float)
        data = supported_curve(times, good, anchors)[:, 0]
        np.testing.assert_array_equal(data[good], anchors[:, 0])
        self.assertTrue(np.all(np.diff(data[2:19]) >= 0))

    def test_entirely_blocked_sequence_has_no_bracket(self):
        q = matrix_quaternion(cv2.Rodrigues(np.array([1.2, 0.0, 0.0]))[0])
        frames = [
            {"position": [0, -3.2, 0.2], "quaternion": q.tolist()} for _ in range(12)
        ]
        outputs = np.tile(
            np.r_[rotation(q)[2] * CV_AXES, [0, 0, 0], -2.0, 15.0], (12, 1)
        )
        refine(frames, outputs, 25, recover=True, guard=True)
        self.assertFalse(any(frame["occlusion_bridged"] for frame in frames))
        np.testing.assert_allclose(frames[4]["position"], [0, -3.2, 0.2], atol=1e-8)

    def test_hidden_revolution_does_not_choose_the_long_arc(self):
        yaw = np.r_[
            np.full(12, -0.7),
            np.linspace(-0.7, 0.8 - 2 * np.pi, 125),
            np.full(12, 0.8 - 2 * np.pi),
        ]
        r = cv2.Rodrigues(np.array([np.pi / 2, 0.0, 0.0]))[0]
        frames = []
        for a in yaw:
            rz = cv2.Rodrigues(np.array([0.0, 0.0, a]))[0]
            frames.append(
                {
                    "position": (rz @ np.array([0.0, -3.0, 0.3])).tolist(),
                    "quaternion": matrix_quaternion(rz @ r).tolist(),
                }
            )
        out = np.tile(np.r_[r[2] * CV_AXES, [0, 0, 0], -2.4, -8.0], (len(yaw), 1))
        out[12:-12, 7] = 8
        refine(frames, out, 25, recover=True, guard=True, visible_arcs=True)
        middle = frames[len(frames) // 2]
        self.assertGreater(middle["occlusion_bracket_s"], 4)
        self.assertEqual(middle["occlusion_recovery"], "interpolated")
        self.assertLess(
            abs(np.arctan2(middle["position"][0], -middle["position"][1])), 0.15
        )
        self.assertEqual(frames[0]["occlusion_recovery"], "observed")

    def test_unbracketed_sequence_end_and_missing_observations(self):
        outputs = np.zeros((30, 8))
        outputs[:, 1] = -1
        outputs[:12, 7] = 8
        outputs[12:, 7] = -8
        obs = list(range(30))
        clear = clear_observations(obs, outputs, 25)
        self.assertTrue(all(item is None for item in clear[:16]))
        self.assertEqual(clear[-1], 29)
        frames = [
            {"position": [0, -3.0, 0.2], "quaternion": [1.0, 0.0, 0.0, 0.0]}
            for _ in range(30)
        ]
        refine(frames, outputs, 25, recover=True, guard=True, visible_arcs=True)
        self.assertEqual(frames[0]["occlusion_recovery"], "unbracketed")
        self.assertFalse(frames[0]["occlusion_bridged"])

    def test_occluder_must_be_between_camera_and_subject(self):
        def frame(a, b):
            return {"world_camera": {"position": a}, "world_pelvis": {"position": b}}

        self.assertTrue(covered(frame([0, -4, 1], [0, 0, 1]), COLUMN))
        self.assertFalse(covered(frame([0, -4, 1], [0, -2, 1]), COLUMN))
        self.assertFalse(covered(frame([1, -4, 1], [1, 0, 1]), COLUMN))

    def test_parallel_image_lines_measure_gravity_at_infinity(self):
        xs = np.linspace(-0.45, 0.45, 9)
        n = normalize_rows(np.column_stack((np.ones(9), np.zeros(9), -xs)))
        v = vertical_estimate(
            (n, xs + 0.5, np.full(9, 24.0)), normalize_rows(np.array([0.01, -1, 0.08]))
        )
        np.testing.assert_allclose(v, [0, -1, 0], atol=1e-7)
