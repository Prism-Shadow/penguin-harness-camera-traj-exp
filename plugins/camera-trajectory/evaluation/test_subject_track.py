import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from heading import CV_AXES, matrix_quaternion, rotation
from human_heading import PairedTorso
from subject_track import (
    Torso,
    associate,
    displaced_track,
    heading_targets,
    reconnect_track,
    recover,
    torso_flow,
    verified_hip_track,
)


class CrossingTests(unittest.TestCase):
    def test_consistent_hip_offset_uses_visible_pairs_and_preserves_missing_observations(
        self,
    ):
        fps = 25
        t = np.arange(100)
        hips = np.column_stack((80 + 0.6 * t, 55 + 0.1 * t))
        pixels = hips + [2, 31]
        blocked = (t >= 43) & (t <= 51)

        def measure(i):
            self.assertFalse(blocked[i])
            if i == 20:
                return None
            return PairedTorso(hips[i], 30, np.nan, None)

        tracks = verified_hip_track(pixels, blocked, fps, measure, set(t))
        for i in (0, 15, 20, 75, 99):
            target, weight, direct = tracks[i]
            np.testing.assert_allclose(target, [*hips[i], 30])
            self.assertEqual(weight, 1)
            self.assertEqual(direct, i != 20)
        self.assertFalse(set(t[blocked]).intersection(tracks))
        self.assertFalse(verified_hip_track(hips, blocked, fps, measure, set(t)))

    def test_isolated_conflicting_hip_detections_do_not_relocate_root(self):
        pixels = np.zeros((80, 2))

        def measure(i):
            sign = (-1) ** (i // 9)
            return PairedTorso(np.array([sign * 30.0, 0.0]), 30, 0.0, None)

        self.assertFalse(
            verified_hip_track(pixels, np.zeros(80, bool), 25, measure, set())
        )

    def test_displaced_hips_reproject_and_keep_a_real_turn_without_texture(self):
        k = np.array([[270, 0, 143], [0, 320, 107], [0, 0, 1.0]])
        frames, samples = [], []
        for i in range(61):
            q = matrix_quaternion(cv2.Rodrigues(np.array([0.0, i * np.pi / 60, 0]))[0])
            frames.append(
                {
                    "position": (rotation(q) @ [0, 0, 3]).tolist(),
                    "quaternion": q.tolist(),
                }
            )
            if i % 4 == 0:
                obs = Torso(np.array([265 - 4 * i, 92]), 35.0, 2.3, q)
                samples.append((i, [obs]))
        track = displaced_track(frames, samples, k, 25)
        old = [f["quaternion"] for f in frames]
        recover(frames, track, k, 25, np.array([300, 216]), [], 0, 60)
        for i, f in enumerate(frames):
            r = rotation(f["quaternion"])
            np.testing.assert_allclose(r, rotation(old[i]), atol=1e-8)
            xyz = -CV_AXES * (r.T @ f["position"])
            np.testing.assert_allclose(xyz[2], 3)
            np.testing.assert_allclose(
                (k @ xyz)[:2] / xyz[2], [265 - 4 * i, 92], atol=1e-8
            )
            self.assertEqual(f["subject_root_observed"], i % 4 == 0)

    def test_aim_uses_original_pixels_only_across_supported_intervals(self):
        def obs(x, span):
            return Torso(np.array([x, 100.0]), span, 3.0, None)

        track = [(4, obs(520.0, 40.0)), (8, obs(500.0, 36.0)), (40, obs(350.0, 30.0))]
        hints = heading_targets(track, 25)
        np.testing.assert_allclose(hints[6], [510.0, 100.0, 38.0])
        self.assertEqual(set(hints), {4, 5, 6, 7, 8, 40})

    def test_association_ignores_isolated_detection_and_static_discrepancy(self):
        q = np.array([1.0, 0, 0, 0])

        def obs(x):
            return Torso(np.array([x, 70.0]), 30.0, 3.0, q)

        rows = [(i, [obs(180 - 2 * i)]) for i in range(0, 45, 4)]
        rows[5][1].insert(0, obs(290))
        self.assertEqual([i for i, _ in associate(rows, 25)], list(range(0, 45, 4)))
        self.assertEqual(associate(rows, 25)[5][1].hip[0], 140)
        frames = [{"position": [0, 0, 3], "quaternion": q} for _ in range(45)]
        k = np.array([[280, 0, 144], [0, 280, 80], [0, 0, 1.0]])
        self.assertFalse(
            displaced_track(frames, [(i, [obs(50)]) for i, _ in rows], k, 25)
        )

    def test_reconnect_requires_same_appearance_static_scene_and_two_sided_motion(self):
        fps = 25
        w, h = 240, 128
        rng = np.random.default_rng(2)
        background = rng.integers(30, 160, (h, w, 3), dtype=np.uint8)
        q = np.array([1.0, 0, 0, 0])
        sample_ids = [0, 4, 8, 12, 36, 40, 44, 48]
        samples = [
            (i, [Torso(np.array([184.0 - 2 * i, 75]), 25.0, 3.0, q)])
            for i in sample_ids
        ]
        primary = associate(samples, fps)
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.png" for i in range(49)]

            def render(color, moving=False):
                for i, path in enumerate(paths):
                    im = np.roll(background, i if moving else 0, axis=1).copy()
                    if i in sample_ids:
                        x = 184 - 2 * i
                        cv2.rectangle(
                            im,
                            (x - 7, 49),
                            (x + 7, 74),
                            color if i >= 36 else (25, 25, 215),
                            -1,
                        )
                    cv2.imwrite(str(path), im)

            render((25, 25, 215))
            track = reconnect_track(samples, primary, fps, paths)
            self.assertEqual([i for i, _ in track], sample_ids)
            k = np.array([[230.0, 0, 120], [0, 230.0, 64], [0, 0, 1.0]])
            frames = [
                {
                    "quaternion": q.tolist(),
                    "position": [0, 0, 3],
                    "observation": "observed",
                }
                for _ in paths
            ]
            recover(
                frames, track, k, fps, np.array([w, h]), [], 0, 48, reconnected=True
            )
            for i in range(13, 36):
                f = frames[i]
                self.assertEqual(f["observation"], "predicted")
                self.assertTrue(f["occlusion_bridged"])
                self.assertFalse(f["subject_root_observed"])
                center = -CV_AXES * (rotation(f["quaternion"]).T @ f["position"])
                np.testing.assert_allclose(
                    (k @ center)[:2] / center[2], [184 - 2 * i, 75]
                )
            self.assertEqual(frames[36]["observation"], "recovered")
            self.assertFalse(frames[36]["occlusion_bridged"])
            render((215, 25, 25))
            self.assertFalse(reconnect_track(samples, primary, fps, paths))
            render((25, 25, 215), moving=True)
            self.assertFalse(reconnect_track(samples, primary, fps, paths))
            render((25, 25, 215))
            self.assertFalse(reconnect_track(samples[:5], primary, fps, paths))
            self.assertFalse(reconnect_track(samples[:4], primary, fps, paths))
            reversed_after = samples[:4] + [
                (i, [Torso(np.array([112.0 + 2 * (i - 36), 75]), 25.0, 3.0, q)])
                for i in sample_ids[4:]
            ]
            self.assertFalse(reconnect_track(reversed_after, primary, fps, paths))

    def test_rigid_texture_translation_and_textureless_region(self):
        rng = np.random.default_rng(7)
        a = rng.integers(0, 256, (160, 240), np.uint8)
        delta = np.array([22, -3])
        b = cv2.warpAffine(
            a, np.float32([[1, 0, delta[0]], [0, 1, delta[1]]]), (240, 160)
        )
        first = Torso(np.array([106, 96]), 45, 3, None)
        second = Torso(first.hip + delta, 45, 3, None)
        self.assertLess(torso_flow(a, b, first, second), 0.04)
        self.assertIsNone(torso_flow(a * 0, b * 0, first, second))
