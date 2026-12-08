"""Resample a local video on its presentation timeline for the pelvis solver."""

import argparse
import json
import math
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

FPS = 25
LONG_EDGE = 640
INPUT_OPTIONS = [
    "-protocol_whitelist",
    "file,pipe",
    "-format_whitelist",
    "mov,matroska,webm",
]


def display_size(source):
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            *INPUT_OPTIONS,
            "-select_streams",
            "V:0",
            "-show_entries",
            "stream=width,height,sample_aspect_ratio:stream_side_data=rotation",
            "-of",
            "json",
            str(source),
        ],
        capture_output=True,
        check=True,
        timeout=20,
    )
    streams = json.loads(probe.stdout)["streams"]
    if not streams:
        raise ValueError("video_stream_missing")
    stream = streams[0]
    w, h = stream["width"], stream["height"]
    if min(w, h) < 1 or w * h > 8192 * 4320:
        raise ValueError("unsupported_video_dimensions")
    ratio = stream.get("sample_aspect_ratio", "1:1")
    sar = 1 if ratio in ("N/A", "0:1") else Fraction(ratio.replace(":", "/"))
    w = round(w * sar)
    rotation = next(
        (s["rotation"] for s in stream.get("side_data_list", []) if "rotation" in s), 0
    )
    if rotation % 90:
        raise ValueError("unsupported_video_rotation")
    return (h, w) if rotation % 180 else (w, h)


def camera_parameters(size, supplied):
    w, h = size
    if min(w, h) < 16:
        raise ValueError("unsupported_video_dimensions")
    scale = min(1, LONG_EDGE / max(size))
    width, height = round(w * scale), round(h * scale)
    if min(width, height) < 16:
        raise ValueError("unsupported_video_dimensions")
    if supplied is not None:
        if (supplied["width"], supplied["height"]) != size:
            raise ValueError("video_intrinsics_size")
        fx, fy, cx, cy = (supplied[k] for k in ("fx", "fy", "cx", "cy"))
    else:
        fx = fy = max(size) / (2 * math.tan(math.radians(30)))
        cx, cy = w / 2, h / 2
    return {
        "width": width,
        "height": height,
        "fx": fx * width / w,
        "fy": fy * height / h,
        "cx": cx * width / w,
        "cy": cy * height / h,
        "fps": FPS,
        "estimated": supplied is None,
    }


def decode(source, images, supplied, max_frames, max_bytes):
    cv2.setNumThreads(1)
    params = camera_parameters(display_size(source), supplied)
    w, h = params["width"], params["height"]
    filters = (
        f"setpts=PTS-STARTPTS,fps={FPS}:start_time=0,scale={w}:{h}:flags=area,setsar=1"
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        *INPUT_OPTIONS,
        "-threads",
        "2",
        "-i",
        str(source),
        "-map",
        "0:V:0",
        "-filter_threads",
        "1",
        "-vf",
        filters,
        "-frames:v",
        str(max_frames + 1),
        "-threads",
        "1",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    count = size = 0
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log) as worker,
    ):
        try:
            while data := worker.stdout.read(w * h * 3):
                if len(data) != w * h * 3:
                    raise ValueError("video_decode_failed")
                if count == max_frames:
                    raise ValueError("video_too_long")
                frame = np.frombuffer(data, np.uint8).reshape(h, w, 3)
                ok, png = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 2])
                if not ok:
                    raise ValueError("video_decode_failed")
                size += png.nbytes
                if size > max_bytes:
                    raise ValueError("sequence_too_large")
                (images / f"{count:05d}.png").write_bytes(png.tobytes())
                count += 1
            if worker.wait() != 0:
                raise ValueError("video_decode_failed")
        finally:
            if worker.poll() is None:
                worker.kill()
    if count < 2:
        raise ValueError("video_too_short")
    return {"frames": count, "intrinsics": params}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--intrinsics", type=Path)
    parser.add_argument("--max-frames", type=int, required=True)
    parser.add_argument("--max-bytes", type=int, required=True)
    args = parser.parse_args()
    try:
        supplied = json.loads(args.intrinsics.read_text()) if args.intrinsics else None
        print(
            json.dumps(
                decode(
                    args.source, args.images, supplied, args.max_frames, args.max_bytes
                )
            )
        )
    except FileNotFoundError as exc:
        raise SystemExit(
            "video_decoder_missing"
            if exc.filename in ("ffmpeg", "ffprobe")
            else "video_decode_failed"
        ) from exc
    except (subprocess.SubprocessError, ValueError, KeyError) as exc:
        raise SystemExit(
            str(exc) if isinstance(exc, ValueError) else "video_decode_failed"
        ) from exc
