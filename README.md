# Camera Trajectory

[简体中文](README.zh.md) · Camera Trajectory feature report (Chinese): [PDF](docs/report/相机轨迹反求功能报告（0.9.26）.pdf) · [Word](docs/report/相机轨迹反求功能报告（0.9.26）.docx?raw=true)

New jobs track the camera in a fixed ground frame from video or PNG sequences on a local CPU. The origin is the first supported camera projected onto the floor. Z points upward.

## Fixed-ground tracking (0.9.26)

Use automatic registration for square tiles, pavement directions or floor parallax verified against scene verticals. Ground distances in jobs submitted through the workbench use relative units. Unsupported frames carry null poses. The solver stores these ground poses for use in pelvis tracking. Distributed background tracks check for a stationary camera. On a registered floor, sustained foot contact can refine subject depth and, on a visible tile lattice, heading. The subject result reports the corrected frame counts in `diagnostics.floor_contact`.

**Track camera** generates both the fixed-ground JSON and the camera-in-pelvis JSON in one job. Under **Export**, select **Camera relative to hips (JSON)** or build the matching subject-relative Blender animation. Playback opens in the pelvis frame when the subject result is ready. A failed pelvis stage can be retried separately, and saved 0.9.0 jobs can add the pelvis result on request. It includes the pelvis in ground coordinates where metric support is available. Elsewhere the relative result uses a camera-space subject estimate. Existing jobs keep their original conventions. Playback and retries for saved 0.9.2 jobs use the pelvis frame.

Open **Evolution history** to see the overall scores for 26 algorithm stages evaluated on the same video dataset. Each of the ten samples earns ten points if it passes all applicable checks, for a maximum score of 100. Select or focus a point to see its score and sample results.

## Install

With Node.js 24 and the PenguinHarness CLI, run these commands from the repository root:

```sh
npm ci
npm run build
penguin plugin install ./dist/camera-trajectory
```

Add Camera Trajectory to your Agent from the plugin library, then open it in the App Center. To build a distributable tarball in `dist/`, run `npm run pack:plugin`.

Version 0.7.12 learns a signed pelvis azimuth from the existing head, hip and foot features. The anatomical solver checks the agreement of successive body observations and applies a stationary-pose constraint when image changes are confined to the head. Sustained occlusion uses the previous sequence decoder. The output records `diagnostics.part_heading_enabled` and per-frame `stationary_root_weight` when a hold is applied.

Expand **Environment check** under **New task** to inspect the server interpreter, packages, tracking scripts, CPU weights, video tools and Blender. Missing items offer installation of Python 3.11 and its tracking packages, FFmpeg and ffprobe, or Blender. Downloads go into the workbench data directory and become active only after verification, including after restart. Bundled scripts and weights can be restored offline. Failed installations show the cause and can be retried. Platforms without a compatible download show manual setup instructions. PNG input can run without the video decoder. Tracking and JSON downloads can run without Blender. Working versions that differ from the tested dependencies are flagged.

## Track a video

When a tracked person crosses the frame, version 0.7.5 uses full-image hip observations to recover the pelvis ray. It checks torso texture across frames before correcting the relative rotation. Frames between detections are marked as predicted. Since 0.7.6 the heading detector follows the same tracked hips in the original and mirrored views and uses the observed pelvis ray when fitting camera azimuth.

Since 0.7.4 the default solver reconstructs the hip line from hip pixels, torso scale and relative landmark depths in the original and mirrored views. Consistent nearby observations constrain the pelvis vertical to be perpendicular to that line while preserving the estimated tilt about it. Each frame records the constraint weight in `anatomical_tilt_weight`. At zero weight the earlier tilt estimate carries through. Z measures displacement along the pelvis vertical.

Select an MP4, MOV or WebM under **New tracking job** and click **Track camera**. The workbench assumes square pixels, a centered principal point and a 60° field of view along the longer edge. The output records this with `intrinsics.estimated`. FFmpeg and ffprobe must be on the server PATH. Video is resampled on its presentation timeline to 25 fps, with up to 640 pixels on the long edge. Limits are one shot, 120 seconds, 1 GiB uploaded and 1 GiB of extracted PNGs per job.

## Track a PNG sequence

Install `tools/requirements.txt` in a Python 3.11 environment and set `PENGUIN_CAMERA_PYTHON` to its interpreter before starting the server. In **New tracking job**, choose **PNG sequence** and select at least two same-size frames from one shot. The workbench estimates intrinsics from the first frame using a 60° long-edge field of view and processes the sequence at 25 fps. Use numerically ordered filenames. Failed or cancelled jobs can reuse their uploaded input.

A calibration file contains `width`, `height`, `fx`, `fy`, `cx`, `cy` in pixels, and optional `fps` (default 25). Run from the plugin directory:

```bash
python tools/ground_solver.py --images /data/shot/images \
  --intrinsics /data/shot/intrinsics.json --out output/trajectory.json
```

In the separately generated camera-in-pelvis JSON, each frame contains the camera center in meters and a unit quaternion in wxyz order in the moving pelvis frame. At rest +X points to the subject’s left, −Y forward and +Z upward. The camera looks along its own −Z. Scale uses a fixed 1.65 m anthropometric prior. The default solver `anatomical` estimates signed azimuth from hips, shoulders and the camera ray. It checks the same person in the original and mirrored image and fits repeated observations over time. Each frame records mirror agreement (`anatomical_heading_observed`), local support (`anatomical_heading_weight`) and the signed adjustment after the head stage (`anatomical_heading_adjustment_deg`). Short gaps can use nearby measurements. Long gaps lose anatomical support. Select `--variant headvote` to reproduce 0.7.1. It estimates pelvis tilt from calibrated images and uses visible poses around an occlusion. Each frame includes an occlusion score and a flag for interpolated occlusion recovery. The per-frame recovery status and anchor interval identify interpolated or unbracketed estimates. The output includes the image support for the head-based estimate and its signed adjustment in degrees. Select `--variant arcs` for 0.5.1, `--variant anchors` for 0.5.0, `--variant motion` for 0.4.0 or `--variant detail` for 0.3.0. See the [offline Docker example](README.zh.md) and [0.6.0 paired results after occlusion](docs/pelvis-reacquire.zh.md).

## Review and export

Open **Task history** and select a job. Source footage and the trajectory share one playback timeline. On narrow screens, switch between them at the same frame. Open **Trajectory curves and solver details** to see distance and elevation on separate plots sharing a timeline, with five solver metrics below. Zero degrees marks equal height. Click either plot to seek. For fixed-ground jobs, the 3D view, top view and curves show the camera relative to the subject’s hips, using the midpoint between the left and right hips. Space plays or pauses, arrow keys step frames, and R resets the view.

Download the trajectory JSON and the Blender script together, or build a subject-relative `.blend` in the workbench. Blender export uses `PENGUIN_CAMERA_BLENDER` or the server's Blender executable. The exporter supports Blender 4.2 LTS, 4.5 LTS and 5.3. JSON and script downloads are also available on hosts without Blender.

To validate an existing result and export it from the command line:

```bash
python3 tools/verify_trajectory.py /path/to/subject-trajectory.json
blender -b --python-exit-code 1 -P tools/blender_export.py -- \
  --mode subject --trajectory /path/to/subject-trajectory.json --blend /path/to/camera-subject.blend
```

Historical evaluation results are available in the [reference audit](docs/reference-audit.md).
