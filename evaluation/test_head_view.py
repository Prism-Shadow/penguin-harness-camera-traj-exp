import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from body_evidence import PartEvidence
from head_view import (
    ANGLES,
    BINS,
    CELLS,
    CENTER_Y,
    SPAN,
    anchored_head_track,
    angle_track,
    head_location,
    refine,
    sequence_track,
    signed_angle,
)
from heading import CENTERS, HeadingObservation, rotation, wrap


class HeadViewTests(unittest.TestCase):
    def test_head_revolution_between_agreeing_body_observations(self):
        body = np.deg2rad(np.linspace(120, -30, 51))
        extra = np.interp(np.arange(51), [0, 10, 40, 50], [0, 0, 2 * np.pi, 2 * np.pi])
        head = wrap(body + extra)
        parts = PartEvidence(None, np.ones(5), None, None)
        obs = [
            HeadingObservation(
                np.r_[25 * np.cos(CENTERS - angle), np.zeros(BINS)],
                None,
                None,
                None,
                parts,
            )
            for angle in body
        ]
        actual = anchored_head_track(body, head, obs, 25)
        self.assertAlmostEqual(
            np.rad2deg(np.unwrap(actual)[-1] - np.unwrap(actual)[0]), -150
        )
        self.assertLess(np.rad2deg(abs(wrap(np.diff(actual)))).max(), 20)
        np.testing.assert_array_equal(
            anchored_head_track(body, head, [None] * 51, 25), head
        )

    def test_heatmap_and_subcell_geometry(self):
        out = np.zeros((4, CELLS, CELLS))
        out[0, 7, 9] = 10
        out[1:, 7, 9] = [0.20, -0.25, np.log(4.1 / 3.4)]
        ray, depth, score = head_location(out)
        np.testing.assert_allclose(
            ray, ((np.array([9.7, 7.25]) / CELLS) - 0.5) * SPAN + [0, CENTER_Y]
        )
        self.assertAlmostEqual(depth, 4.1)
        self.assertGreater(score, 0.99)

    def test_ambiguous_front_back_evidence_has_low_support(self):
        x = np.full(2 * BINS, -30.0)
        x[BINS:] = 0
        x[0] = x[BINS // 2] = 20
        _, con = signed_angle(x)
        self.assertLess(con, 1e-6)
        x[0] = -30
        angle, con = signed_angle(x)
        self.assertLess(abs(wrap(angle - ANGLES[BINS // 2])), 1e-6)
        self.assertGreater(con, 0.99)

    def test_visible_back_and_front_can_cross_the_wrap(self):
        expected = np.deg2rad(np.linspace(165, 205, 80))
        wrong = wrap(expected + np.pi)
        evidence = np.column_stack([wrap(expected), np.ones(80), np.ones(80)])
        result, _ = angle_track(wrong, evidence, 25)
        np.testing.assert_allclose(wrap(result - expected), 0, atol=1e-5)
        self.assertLess(np.abs(wrap(np.diff(result))).max(), 0.02)

    def test_no_trusted_head_retains_parent_and_one_anchor_is_insufficient(self):
        base = np.linspace(-0.3, 1.0, 40)
        evidence = np.zeros((40, 3))
        evidence[10] = [2.4, 1, 1]
        result, _ = angle_track(base, evidence, 25)
        np.testing.assert_array_equal(result, base)

    def test_sequence_rejects_an_isolated_reversal_during_a_real_turn(self):
        expected = np.deg2rad(np.linspace(135, 225, 75))
        measurements = np.column_stack([wrap(expected), np.ones(75), np.ones(75)])
        measurements[34:40, 2] = 0
        measurements[44, 0] = wrap(expected[44] + np.pi)
        result, _ = sequence_track(wrap(expected), measurements, 25)
        self.assertLess(np.abs(wrap(result - expected)).max(), np.deg2rad(5))

    def test_yaw_only_update_keeps_optical_center_range_and_height(self):
        p = np.array([0.0, -3.3, 0.55])
        frames = [
            {"position": p.tolist(), "quaternion": [1.0, 0.0, 0.0, 0.0]}
            for _ in range(16)
        ]
        evidence = np.tile([0.8, 1.0, 1.0], (16, 1))
        refine(frames, evidence, 25)
        for row in frames:
            xyz = np.array(row["position"])
            m = rotation(row["quaternion"])
            np.testing.assert_allclose(m.T @ xyz, p, atol=1e-8)
            self.assertAlmostEqual(xyz[2], p[2])
            self.assertAlmostEqual(np.linalg.norm(xyz), np.linalg.norm(p))
