import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from body_evidence import (
    crops_to_rays,
    metric_from_parts,
    rays_to_crops,
    tilt_correction,
)
from heading import BINS, CENTERS, STEP, continuous_heading, motion_heading, wrap


class BodyEvidenceTest(unittest.TestCase):
    def test_ambiguous_axis_tracks_a_revolution_without_reversing_front(self):
        theta = np.linspace(-2.7, 5.1, 125)
        delta = wrap(theta[:, None] - CENTERS)
        out = np.zeros((125, 2 * BINS + 13))
        out[:, :BINS] = 13 * np.cos(2 * delta)
        local = 0.5 * wrap(2 * delta)
        out[:, BINS : 2 * BINS] = np.arctanh(np.clip(local / STEP, -0.98, 0.98))
        # Wrong fore/aft hints persist for a short stretch. The remainder sees the correct side.
        prior = theta.copy()
        prior[36:65] += np.pi
        measured = continuous_heading(out, np.arange(len(out)), wrap(prior), 25)
        self.assertLess(np.max(np.abs(wrap(measured - theta))), np.deg2rad(3))

    def test_velocity_decoder_crosses_wrap_and_a_short_gap(self):
        theta = np.deg2rad(np.linspace(152, 240, 45))
        observed = np.r_[np.arange(14), np.arange(23, 45)]
        d = wrap(theta[observed, None] - CENTERS)
        outputs = np.zeros((len(observed), 2 * BINS + 13))
        outputs[:, :BINS] = 12 * np.cos(2 * d)
        outputs[:, BINS : 2 * BINS] = np.arctanh(
            np.clip(0.5 * wrap(2 * d) / STEP, -0.98, 0.98)
        )
        direction = np.stack((np.sin(theta[observed]), np.cos(theta[observed])), axis=1)
        path = motion_heading(
            outputs, observed, theta[observed], 25, direction, np.ones(len(observed))
        )
        self.assertLess(np.max(abs(wrap(path - theta[observed]))), np.deg2rad(6))

    def test_part_coordinate_roundtrip_with_roll_and_offcenter_pelvis(self):
        root = np.array([-0.1, 0.2, 3.1])
        up = np.array([0.1, -0.9, 0.42])
        axes = np.array([[0.6, -0.8], [0.8, 0.6]])
        rays = np.array(
            [[0.04, -0.24], [-0.02, -0.23], [-0.12, 0.1], [-0.2, 0.25], [0.04, 0.26]]
        )
        xy = rays_to_crops(rays, root, up, axes)
        np.testing.assert_allclose(crops_to_rays(xy, root, up, axes), rays, atol=1e-12)

    def test_long_reprojected_spans_correct_a_biased_range(self):
        root = np.array([0.12, -0.05, 3.0])
        prior = root * 1.13
        up = np.array([0.0, -1.0, 0.0])
        points = np.array(
            [
                root + 0.635 * up,
                root + 0.635 * up + [0.0, 0.0, -0.1],
                root,
                root - 0.79 * up + [0.1, 0.0, 0.0],
                root - 0.79 * up + [-0.1, 0.0, 0.0],
            ]
        )
        rays = points[:, :2] / points[:, 2:]
        xy = rays_to_crops(rays, prior, up, np.eye(2))
        evidence = (xy, np.ones(5), np.zeros(2), np.zeros(2))
        corrected = metric_from_parts(evidence, prior, up, np.eye(2), prior)
        self.assertLess(np.linalg.norm(corrected - root), 0.05)
        # A hidden body contributes no tilt measurement.
        missing = (xy, np.zeros(5), np.zeros(2), np.zeros(2))
        np.testing.assert_allclose(
            tilt_correction(missing, prior, up, np.eye(2), corrected, np.eye(3)), 0
        )

    def test_unseen_landmarks_fall_back_to_the_prior(self):
        prior = np.array([0.1, -0.1, 3.2])
        root = np.array([0.3, 0.1, 3.1])
        evidence = (np.zeros((5, 2)), np.zeros(5), np.zeros(2), np.zeros(2))
        got = metric_from_parts(evidence, root, np.array([0, -1, 0]), np.eye(2), prior)
        np.testing.assert_allclose(got, prior)


if __name__ == "__main__":
    unittest.main()
