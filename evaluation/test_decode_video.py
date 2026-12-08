import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from decode_video import camera_parameters, decode


class VideoInput(unittest.TestCase):
    def test_calibration_uses_upright_pixels_and_scales_together(self):
        k = {"width": 720, "height": 1280, "fx": 900, "fy": 880, "cx": 360, "cy": 600}
        actual = camera_parameters((720, 1280), k)
        self.assertEqual((actual["width"], actual["height"]), (360, 640))
        self.assertEqual(
            [actual[x] for x in ("fx", "fy", "cx", "cy")], [450, 440, 180, 300]
        )
        self.assertFalse(actual["estimated"])
        with self.assertRaisesRegex(ValueError, "video_intrinsics_size"):
            camera_parameters((1280, 720), k)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required"
    )
    def test_rotated_variable_frame_rate_video_preserves_presentation_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, level in [("black", 0), ("white", 255)]:
                cv2.imwrite(
                    str(root / (name + ".png")), np.full((48, 64, 3), level, np.uint8)
                )
            (root / "frames.txt").write_text(
                "file black.png\nduration 0.24\nfile white.png\nduration 0.08\nfile white.png\n"
            )

            def run(*args):
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-v", "error", *args], cwd=root, check=True
                )

            run(
                "-f",
                "concat",
                "-i",
                "frames.txt",
                "-fps_mode",
                "vfr",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "source.mp4",
            )
            run(
                "-i",
                "source.mp4",
                "-c",
                "copy",
                "-metadata:s:v:0",
                "rotate=90",
                "upright.mov",
            )
            images = root / "images"
            images.mkdir()
            out = decode(root / "upright.mov", images, None, 20, 10**6)
            self.assertEqual(
                (out["intrinsics"]["width"], out["intrinsics"]["height"]), (48, 64)
            )
            self.assertTrue(out["intrinsics"]["estimated"])
            self.assertEqual(out["intrinsics"]["fps"], 25)
            self.assertEqual(out["frames"], 9)
            levels = [
                cv2.imread(str(f)).mean() > 127 for f in sorted(images.glob("*.png"))
            ]
            self.assertEqual(levels, [False] * 6 + [True] * 3)
