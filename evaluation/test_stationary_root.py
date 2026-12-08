import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import itertools

from body_evidence import PartEvidence
from heading import BINS, HeadingObservation, add_part_heading
from stationary_root import HeadMotionIntervals, hold_confirmed


class StationaryRootTests(unittest.TestCase):
    def test_visible_head_motion_and_camera_or_hip_motion(self):
        y, x = np.mgrid[:140, :240]
        image = np.repeat(
            (40 + 80 * ((x + y) % 3 == 0)).astype(np.uint8)[:, :, None], 3, axis=2
        )
        k = np.array([[150, 0, 120], [0, 150, 80], [0, 0, 1]])
        parts = PartEvidence(np.full((5, 2), 0.5), np.ones(5), np.zeros(2), np.zeros(2))
        obs = HeadingObservation(
            np.zeros(61), np.array([0, 0, 3]), np.eye(2), np.array([0, -1, 0]), parts
        )
        for moving in ("head", "hip", "background", "hidden"):
            tracker = HeadMotionIntervals(25)
            for i in range(16):
                frame = image.copy()
                frame[48:54, 117:124] += np.uint8(i * 4)
                if moving == "hip":
                    frame[74:82, 116:124] += np.uint8(i * 4)
                if moving == "background":
                    frame[105:118, 25:48] += np.uint8(i * 4)
                tracker.observe(
                    i, frame, k, None if moving == "hidden" and i % 6 == 0 else obs
                )
            tracker.finish(16)
            self.assertEqual(
                tracker.intervals, [(0, 16)] if moving == "head" else [], moving
            )

    def test_boundary_frames_preserve_incoming_and_outgoing_motion(self):
        frames = [
            {
                "position": [float(i), -3.0, 0.0],
                "quaternion": [(-1.0) ** i, 0.0, 0.0, 0.0],
            }
            for i in range(21)
        ]
        hold_confirmed(frames, [(3, 18)], 25)
        self.assertEqual(frames[3]["position"][0], 3.0)
        self.assertEqual(frames[17]["position"][0], 17.0)
        self.assertEqual(frames[8]["position"], frames[12]["position"])
        self.assertTrue(
            all(
                np.dot(a["quaternion"], b["quaternion"]) >= 0
                for a, b in itertools.pairwise(frames)
            )
        )

    def test_azimuth_readout_requires_a_lower_body_anchor(self):
        prior = np.arange(61, dtype=float)
        scores = prior.copy()
        add_part_heading(scores, np.ones(BINS), [1, 1, 0, 1, 0])
        np.testing.assert_array_equal(prior, scores)
        add_part_heading(scores, np.ones(BINS), [1, 1, 1, 0, 0])
        np.testing.assert_array_equal(prior[:BINS] + 1, scores[:BINS])
        np.testing.assert_array_equal(prior[BINS:], scores[BINS:])
