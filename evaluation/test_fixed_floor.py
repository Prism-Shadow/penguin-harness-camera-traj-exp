import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import floor_lattice
import ground_camera
import ground_solver
import verify_trajectory


class FixedGroundTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.size = (320, 220)
        self.params = dict(
            width=320, height=220, fx=205, fy=205, cx=160, cy=110, fps=25
        )
        self.k = np.array([[205.0, 0, 160], [0, 205.0, 110], [0, 0, 1]])
        self.attitude = (
            ground_camera.LEVEL @ cv2.Rodrigues(np.array([-0.34, 0.0, 0.0]))[0]
        )
        self.camera = np.array([0.0, -3.0, 1.45])
        rng = np.random.default_rng(64)
        self.texture = cv2.GaussianBlur(
            rng.integers(0, 255, (400, 640), dtype=np.uint8), (3, 3), 0
        )
        self.canvas_to_floor = np.array(
            [[0.012, 0, -3.84], [0, 0.016, -1], [0, 0, 1.0]]
        )
        self.region = np.float32(
            [[-1.6, -0.65], [1.6, -0.65], [1.6, 1.45], [-1.6, 1.45]]
        )
        corners = (
            floor_lattice.transform(self.hom(self.camera), self.region) / self.size
        )
        self.spec = {"corners": corners.tolist(), "width_m": 3.2, "depth_m": 2.1}

    def hom(self, position, attitude=None):
        r = (self.attitude if attitude is None else attitude).T
        return self.k @ np.column_stack((r[:, :2], -r @ position))

    def sequence(self, travel=0.0, actor=False, blank_from=None, yaw=0.0):
        paths = []
        for i in range(25):
            camera = self.camera + [travel * i / 24, 0.0, 0.0]
            att = cv2.Rodrigues(np.array([0, 0, yaw * i / 24]))[0] @ self.attitude
            view = cv2.warpPerspective(
                self.texture, self.hom(camera, att) @ self.canvas_to_floor, self.size
            )
            if actor:
                cv2.rectangle(view, (20 + 7 * i, 30), (32 + 7 * i, 132), 190, -1)
            if blank_from is not None and i >= blank_from:
                view[:] = 128
            path = self.folder / f"{i:03}.png"
            cv2.imwrite(str(path), view)
            paths.append(path)
        return paths

    def solve(self, paths):
        with (
            patch("fixed_floor.detect", return_value=None),
            patch("fixed_floor.load_model"),
        ):
            d = ground_solver.solve(paths, self.params, self.spec)
        file = self.folder / "result.json"
        file.write_text(json.dumps(d, allow_nan=False))
        verify_trajectory.verify(file)
        return d

    def test_crossing_and_empty_shot_share_stationary_camera(self):
        empty = self.solve(self.sequence())
        moving = self.solve(self.sequence(actor=True))
        for d in [empty, moving]:
            self.assertEqual(d["world"]["motion_state"], "stationary")
            self.assertEqual(d["world"]["camera_valid"], [True] * 25)
            np.testing.assert_allclose(
                d["frames"][0]["position"], [0, 0, 1.45], atol=1e-5
            )
        self.assertEqual(empty["frames"], moving["frames"])

    def test_translation_and_cut(self):
        d = self.solve(self.sequence(0.27, actor=True))
        self.assertTrue(all(d["world"]["camera_valid"]))
        np.testing.assert_allclose(
            d["frames"][-1]["position"], [0.27, 0, 1.45], atol=0.075
        )
        broken = self.solve(self.sequence(0.12, blank_from=12))
        self.assertTrue(
            all(p is None for p in broken["world"]["camera_positions"][12:])
        )

    def test_pan_around_fixed_camera(self):
        d = self.solve(self.sequence(yaw=0.10))
        self.assertTrue(all(d["world"]["camera_valid"]))
        np.testing.assert_allclose(d["frames"][-1]["position"], [0, 0, 1.45], atol=0.05)
        from heading import rotation

        delta = rotation(d["frames"][0]["quaternion"]).T @ rotation(
            d["frames"][-1]["quaternion"]
        )
        self.assertAlmostEqual(
            np.linalg.norm(cv2.Rodrigues(delta)[0]), 0.10, delta=0.02
        )

    def test_alternative_static_reference_must_match_both_ends(self):
        paths = self.sequence(travel=0.27)
        mid = 12

        def check_static(missing):
            with (
                patch("ground_camera.fixed_background", return_value=False),
                patch(
                    "fixed_floor.distributed_static_support",
                    side_effect=lambda ref, cur: ref.index == mid and cur.index != missing,
                ),
            ):
                return self.solve(paths)["world"]["motion_state"]

        self.assertEqual(check_static(None), "stationary")
        self.assertNotEqual(check_static(0), "stationary")
        self.assertNotEqual(check_static(24), "stationary")

    def test_no_ground_and_relative_scale(self):
        paths = self.sequence(blank_from=0)
        with (
            patch("fixed_floor.detect", return_value=None),
            patch("fixed_floor.load_model"),
        ):
            d = ground_solver.solve(paths, self.params)
        self.assertFalse(any(d["world"]["camera_valid"]))
        self.assertTrue(all(f["observation"] == "missing" for f in d["frames"]))

    def test_optional_subject_export_uses_common_units_and_preserves_camera(self):
        from copy import deepcopy

        identity = [1.0, 0.0, 0.0, 0.0]
        cameras = [
            {"position": [i * 0.1, 0.0, 1.5], "quaternion": identity} for i in range(5)
        ]
        primary = {
            "coordinate_system": ground_solver.COORDINATES,
            "fps": 25,
            "unit": "m",
            "frames": cameras,
        }
        relative = {
            "fps": 25,
            "frames": [
                {
                    "position": [i * 0.1 if i != 2 else 8.0, 0.0, 0.5],
                    "quaternion": identity,
                    "observation": "predicted" if i == 2 else "observed",
                    "occlusion_bridged": i == 2,
                }
                for i in range(5)
            ],
        }
        before = deepcopy(primary)
        for unit in ["m", "relative"]:
            primary["unit"] = unit
            with patch("ground_solver.track", return_value=deepcopy(relative)):
                result = ground_solver.subject_export(None, {}, primary, False)
            frame = result["frames"][2]
            if unit == "m":
                np.testing.assert_allclose(
                    frame["position"], [0.2, 0.0, 0.5], atol=1e-8
                )
                self.assertEqual(
                    frame["pelvis_in_ground"]["observation"], "interpolated"
                )
            else:
                self.assertIsNone(frame["pelvis_in_ground"])
                self.assertEqual(
                    frame["relative_pose_source"], "camera_space_subject_estimate"
                )
        self.assertEqual(primary["frames"], before["frames"])

    def test_stationary_evidence_with_large_moving_foreground(self):
        import fixed_floor

        rng = np.random.default_rng(73)
        image = rng.integers(0, 256, (200, 300), dtype=np.uint8)
        mask = np.full_like(image, 255)

        def view(gray):
            return ground_camera.View(
                0, gray, mask, ground_camera.distributed_corners(gray, mask), None
            )

        before = view(image)
        later = image.copy()
        later[:, 110:205] = 20
        self.assertTrue(fixed_floor.distributed_static_support(before, view(later)))
        shifted = np.roll(later, 3, axis=1)
        self.assertFalse(fixed_floor.distributed_static_support(before, view(shifted)))

    def test_exposure_changes_while_camera_is_fixed_or_pans_slowly(self):
        import fixed_floor

        rng = np.random.default_rng(724)
        image = cv2.GaussianBlur(rng.integers(30, 200, (180, 300), dtype=np.uint8), (3, 3), 0)
        mask = np.full_like(image, 255)
        def view(gray):
            return ground_camera.View(0, gray, mask, ground_camera.distributed_corners(gray, mask), None)
        reference = view(image)
        later = image + 8
        later[30:150, 110:170] = 60
        self.assertFalse(ground_camera.fixed_background(reference, view(later)))
        self.assertTrue(fixed_floor.distributed_static_support(reference, view(later)))
        shifted = cv2.warpAffine(later, np.float32([[1, 0, 1.3], [0, 1, 0.7]]), image.shape[::-1])
        self.assertFalse(fixed_floor.distributed_static_support(reference, view(shifted)))
