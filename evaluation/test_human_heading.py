import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from head_view import angle_track, check_head_motion, fit_anatomy, refine
from heading import BINS, motion_heading, wrap
from human_heading import HumanHeading, optical_hip_axis, paired_hip_axis, pelvis_angle


def solve(prior, measured, fps):
    frames = [
        {"position": [3 * np.sin(a), -3 * np.cos(a), 0.3], "quaternion": [1, 0, 0, 0]}
        for a in prior
    ]
    refine(frames, np.zeros((len(prior), 3)), fps, anatomy=measured)
    p = np.array([f["position"] for f in frames])
    return np.unwrap(np.arctan2(p[:, 0], -p[:, 1]))


class HumanHeadingTests(unittest.TestCase):
    def test_anatomical_convention_and_mirrored_principal_point(self):
        k = np.array([[550.0, 0, 300.0], [0, 520.0, 160.0], [0, 0, 1.0]])
        pixels = np.array(
            [[342.0, 105.0], [338.0, 105.0], [342.0, 155.0], [338.0, 155.0]]
        )
        up = np.array([0.0, -0.50, 0.0])
        for angle in [0, 90, -90, 170]:
            a = np.deg2rad(angle)
            lateral = np.array([np.cos(a), 0, -np.sin(a)])
            hips = np.stack([lateral, -lateral]) * 0.10
            body = np.concatenate([hips + up, hips])
            result = pelvis_angle(pixels, body, k)
            # Off-center hip modifies the physical ray in camera coordinates.
            self.assertAlmostEqual(wrap(result - (a - np.arctan2(40, 550))), 0)
            mirror = [1, 0, 3, 2]
            reflected = pixels[mirror].copy()
            reflected[:, 0] = 639 - reflected[:, 0]
            mk = k.copy()
            mk[0, 2] = 639 - k[0, 2]
            other = pelvis_angle(reflected, body[mirror] * [-1, 1, 1], mk)
            self.assertAlmostEqual(wrap(result + other), 0)

    def test_displaced_track_reacquires_same_hips_in_normal_and_mirrored_views(self):
        tracker = HumanHeading(None, None)
        img = np.zeros((360, 640, 3), np.uint8)
        k = np.array([[500.0, 0, 310], [0, 500.0, 180], [0, 0, 1.0]])
        target = np.array([535.0, 240.0])
        nearby_other = (np.array([305.0, 241.0]), 80.0, np.array([0.0, -1.0]))
        tracker.rois = [nearby_other, nearby_other]
        tracker.last_seen = [0.0, 0.0]
        searches = []

        def detector(img, origin, query, net, anchors):
            searches.append(query.copy())
            return query, 80.0, np.array([0.0, -1.0])

        def landmarks(img, roi, k):
            direction = 0.8 if roi[0][0] > 320 else -0.8
            return direction, roi[0], 40.0, None

        with (
            patch("human_heading.detect", side_effect=detector),
            patch.object(tracker, "view", side_effect=landmarks),
        ):
            angle, _ = tracker.measure(img, k, target, 0.04, 40.0)
        np.testing.assert_allclose(searches, [target, [104.0, 240.0]])
        self.assertAlmostEqual(angle, 0.8)
        with (
            patch("human_heading.detect", return_value=nearby_other),
            patch.object(tracker, "view", side_effect=landmarks),
        ):
            tracker.rois = [None, None]
            angle, _ = tracker.measure(img, k, target, 0.08, 40.0)
        self.assertTrue(np.isnan(angle))

    def test_lifting_visible_hip_rays_recovers_tilt_off_axis_and_under_reflection(self):
        k = np.array([[550.0, 0, 307.0], [0, 520.0, 170.0], [0, 0, 1.0]])
        direction = np.array([0.3, -0.2, 0.93])
        direction /= np.linalg.norm(direction)
        hips = np.array([1.0, -1.0])[:, None] * direction * 0.12
        body = np.concatenate([1.25 * hips + [0.11, -0.43, 0.18], hips])
        points = body + [0.76, 0.23, 3.1]
        pixels = points[:, :2] / points[:, 2:] * k.diagonal()[:2] + k[:2, 2]
        # Transverse depth-model errors at opposite hips need not rotate their
        # image-space line: the two labelled image rays give that information.
        body[2:, :2] += [[0.03, 0.04], [-0.03, -0.04]]
        axis = optical_hip_axis(pixels, body, k)
        mirror = [1, 0, 3, 2]
        mirrored_k = k.copy()
        mirrored_k[0, 2] = 639 - k[0, 2]
        mirrored = optical_hip_axis(
            pixels[mirror] * [-1, 1] + [639, 0], body[mirror] * [-1, 1, 1], mirrored_k
        )
        np.testing.assert_allclose(
            paired_hip_axis(axis, mirrored), direction, atol=1e-8
        )

    def test_orthogonal_hip_estimates_fail_the_mirror_check(self):
        self.assertIsNone(paired_hip_axis(np.array([1.0, 0, 0]), np.array([0.0, 0, 1])))

    def test_ambiguous_body_axis_cannot_create_a_half_turn_without_a_signed_observation(
        self,
    ):
        n = 100
        scores = np.zeros((n, 2 * BINS))
        scores[:, :BINS] = -8
        scores[:, [0, BINS // 2]] = 4
        facing = np.zeros((n, 2))
        facing[:, 1] = 0.9
        facing[55:, 1] *= -1
        args = (scores, np.arange(n), np.zeros(n), 25, facing, np.full(n, 0.4))
        old = motion_heading(*args)
        current = motion_heading(*args, head_support=np.zeros(n))
        self.assertGreater(abs(old[-1] - old[0]), np.deg2rad(150))
        self.assertLess(np.max(abs(current - current[0])), np.deg2rad(4))

    def test_stable_profile_with_a_false_half_turn_and_short_detection_gap(self):
        t = np.arange(131) / 25
        prior = np.deg2rad(80 + 175 * np.clip((t - 1.5) / 0.7, 0, 1))
        a = np.full(len(t), np.nan)
        a[::2] = np.deg2rad(80 + 5 * np.sin(10 * t[::2]))
        a[38:51] = np.nan
        a[60] += np.pi
        result = solve(prior, a, 25)
        self.assertLess(np.degrees(abs(wrap(result - np.deg2rad(80)))).max(), 9)

    def test_true_signed_orbit_crosses_wrap_at_several_frame_rates(self):
        for fps in (5, 25, 50):
            t = np.arange(3 * fps) / fps
            expected = np.deg2rad(135 + 76 * t)
            observed = wrap(expected)
            observed[round(fps) : round(1.35 * fps)] = np.nan
            result = solve(np.full(len(t), np.deg2rad(135)), observed, fps)
            self.assertLess(np.degrees(abs(wrap(result - expected))).max(), 12)
            self.assertGreater(np.degrees(result[-1] - result[0]), 190)

    def test_an_isolated_measurement_and_long_occlusion_are_unsupported(self):
        a = np.full(150, np.nan)
        a[20] = 0
        self.assertFalse(fit_anatomy(a, 25)[1].any())
        a[:12] = 0.8
        a[-12:] = 1.0
        _, weight = fit_anatomy(a, 25)
        self.assertEqual(weight[len(a) // 2], 0)
        self.assertEqual(weight[4], 1)

    def test_turning_head_does_not_move_camera_around_stationary_hips(self):
        fps = 25
        n = 65
        protected = np.arange(n) < 29
        head = np.deg2rad(np.interp(np.arange(n), [0, 14, 28], [-140, -12, -45]))
        measurements = np.column_stack([head, np.ones(n), np.ones(n)])
        anatomy = np.where(protected, np.nan, 0.0)
        frames = [
            {"position": [-2.0, -2.0, 0.3], "quaternion": [1, 0, 0, 0]} for _ in head
        ]
        refine(
            frames,
            measurements,
            fps,
            anatomy=anatomy,
            protected=protected,
            measure_torso=lambda i: np.deg2rad(-6 + min(i, 28) * 6 / 28),
        )
        pos = np.array([f["position"] for f in frames])
        az = np.unwrap(np.arctan2(pos[:, 0], -pos[:, 1]))
        self.assertLess(np.rad2deg(np.ptp(az[:15])), 12)
        self.assertLess(np.rad2deg(abs(np.diff(az[24:36])).max()), 4)
        self.assertTrue(frames[0]["anatomical_heading_observed"])
        self.assertFalse(frames[1]["anatomical_heading_observed"])

    def test_corroborated_fast_turn_is_preserved_across_angle_wrap(self):
        t = np.arange(31)
        head = wrap(np.deg2rad(140 + np.minimum(t, 18) * 7))
        base = np.full(len(t), head[0])
        samples = np.full(len(t), np.nan)
        checked, _ = check_head_motion(
            base, head, samples, np.ones(len(t), bool), 25, lambda i: head[i]
        )
        np.testing.assert_allclose(checked, head)
        self.assertGreater(np.rad2deg(np.unwrap(checked)[-1] - checked[0]), 110)

    def test_missing_opening_hips_uses_body_motion_and_supported_handoff(self):
        t = np.arange(55)
        base = np.deg2rad(-35 + 0.1 * t)
        head = np.deg2rad(np.interp(t, [0, 14, 28], [-140, -10, -45]))
        sample = np.where(t < 29, np.nan, 0.0)
        checked, verified = check_head_motion(
            base, head, sample, t < 29, 25, lambda _: np.nan
        )
        self.assertFalse(verified.any())
        self.assertLess(np.rad2deg(np.ptp(checked[:29])), 4)
        self.assertLess(abs(np.rad2deg(checked[28])), 1)
        self.assertFalse(np.isfinite(sample[:29]).any())

    def test_fractional_head_vote_at_antipode_has_no_branch_cut_jump(self):
        base = np.deg2rad(np.linspace(-8, 8, 61))
        head = np.full(len(base), np.pi)
        evidence = np.column_stack(
            [head, np.full(len(base), 0.75), np.full(len(base), 0.65)]
        )
        original, _ = angle_track(base, evidence, 25)
        result, _ = angle_track(base, evidence, 25, guard_wrap=True)
        self.assertGreater(np.rad2deg(abs(wrap(np.diff(original)))).max(), 60)
        self.assertLess(np.rad2deg(abs(wrap(np.diff(result)))).max(), 12)


if __name__ == "__main__":
    unittest.main()
