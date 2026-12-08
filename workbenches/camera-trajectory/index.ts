import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import { constants, existsSync } from "node:fs";
import {
  lstat,
  mkdir,
  open,
  readdir,
  rename,
  rm,
  writeFile,
} from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import type {
  WorkbenchPackage,
  WorkbenchRequest,
  WorkbenchResponse,
} from "@prismshadow/penguin-server/plugin";
type Command = [program: string, ...args: string[]];
import { cameraInstallation } from "./installation.js";
import { atomicJson, readJson } from "./storage.js";

const run = promisify(execFile);
const handlerDir = path.dirname(fileURLToPath(import.meta.url));
const sourceTools = path.join(handlerDir, "tools");
const bundledTools = existsSync(sourceTools)
  ? sourceTools
  : path.resolve(handlerDir, "..", "..", "tools");
const maxUpload = 48 * 1024 * 1024;
const maxFrames = 3000;
const maxSequenceBytes = 1024 * 1024 * 1024;
type Intrinsics = Record<
  "width" | "height" | "fx" | "fy" | "cx" | "cy" | "fps",
  number
> & { estimated?: boolean };
const pngSignature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
const idPattern = /^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/;
const media = {
  mp4: "video/mp4",
  mov: "video/quicktime",
  webm: "video/webm",
} as const;
type Container = keyof typeof media;
type Status =
  | "queued"
  | "decoding"
  | "tracking"
  | "checking"
  | "estimating_pelvis"
  | "exporting"
  | "completed"
  | "cancelled"
  | "failed";
type BlendStatus = "available" | "queued" | "failed" | "absent";
const blendModes = ["world", "subject"] as const;
type BlendMode = (typeof blendModes)[number];

function readBlendMode(value: string | undefined, summary?: Summary) {
  const mode =
    value ??
    (summary?.primary_output === "subject_relative" ? "subject" : "world");
  return blendModes.find((candidate) => candidate === mode);
}

function blendFile(mode: BlendMode) {
  return mode === "world" ? "camera-world.blend" : "camera.blend";
}

interface Summary {
  frames: number;
  primary_output?: "world" | "subject_relative" | "fixed_ground";
  world_status?: "observable" | "unobservable";
  fps: number;
  duration_s: number;
  latency_ms: number;
  wall_latency_ms: number;
  background_residual_px: number | null;
  background_coverage: number;
  subject_coverage: number;
  pose_coverage: number;
  rotation_high_frequency_deg2: number | null;
  shots: number;
  intrinsics: { estimated?: boolean; width: number; height: number };
  lens?: {
    source:
      | "ground-vanishing-points"
      | "square-tile-grid"
      | "default-35mm"
      | "supplied-focal";
    confidence: number | null;
    focal_mm_equivalent: number;
    principal_point_estimated: boolean;
    principal_x_px: number;
    principal_y_px: number;
  };
}

interface Job {
  id: string;
  name: string;
  createdAt: string;
  height: number;
  focalMm?: number;
  container: Container | "png";
  variant?: string;
  videoUpload?: boolean;
  frameCount?: number;
  status: Status;
  blends: Record<BlendMode, BlendStatus>;
  summary?: Summary;
  error?: string;
  blendError?: string;
  failure?: Failure;
  exportFailure?: Failure;
  subjectExport?: BlendStatus;
  subjectFailure?: Failure;
  canCancel?: boolean;
  canDelete?: boolean;
  progress?: Progress;
}

type Work = { job: Job; mode?: BlendMode; relativeOnly?: boolean };
type Progress = { export?: number | null; tracking?: number | null };

type Upload = {
  job: Job;
  intrinsics?: Intrinsics;
  expected: number;
  next: number;
  bytes: number;
  busy: boolean;
  touched: number;
};

function validDimensions(width: number, height: number, video: boolean) {
  return (
    Number.isInteger(width) &&
    Number.isInteger(height) &&
    width >= 16 &&
    height >= 16 &&
    width * height <= (video ? 8192 * 4320 : 3840 * 2160)
  );
}

function parseIntrinsics(
  request: WorkbenchRequest,
  video: boolean,
): Intrinsics | undefined {
  const { bytes, body } = request;
  if (bytes && bytes.length > 16384) return;
  const input: unknown = bytes?.length
    ? JSON.parse(new TextDecoder().decode(bytes))
    : body;
  if (!input || typeof input !== "object" || Array.isArray(input)) return;
  const parsed = { fps: 25, ...input } as Record<string, unknown>;
  const keys = ["width", "height", "fx", "fy", "cx", "cy", "fps"] as const;
  if (!parsed || keys.some((key) => !Number.isFinite(parsed[key]))) return;
  const result = Object.fromEntries(
    keys.map((key) => [key, parsed[key]]),
  ) as Intrinsics;
  const { width, height, fx, fy, cx, cy, fps } = result;
  if (
    !validDimensions(width, height, video) ||
    fx <= 0 ||
    fy <= 0 ||
    cx < 0 ||
    cy < 0 ||
    cx > width ||
    cy > height ||
    fps < 1 ||
    fps > 240
  )
    return;
  return result;
}

function frameName(index: number) {
  return String(index).padStart(5, "0") + ".png";
}

function pngDimensions(bytes: Uint8Array) {
  const header = Buffer.from(bytes.subarray(0, 24));
  if (
    header.length !== 24 ||
    !header.subarray(0, 8).equals(pngSignature) ||
    header.readUInt32BE(8) !== 13 ||
    header.toString("ascii", 12, 16) !== "IHDR"
  )
    return;
  const width = header.readUInt32BE(16),
    height = header.readUInt32BE(20);
  if (validDimensions(width, height, false)) return { width, height };
}

function estimatePngIntrinsics(width: number, height: number): Intrinsics {
  // Match the video decoder's 60° field of view on the long image edge.
  const focal = Math.max(width, height) / (2 * Math.tan(Math.PI / 6));
  return {
    width,
    height,
    fx: focal,
    fy: focal,
    cx: width / 2,
    cy: height / 2,
    fps: 25,
    estimated: true,
  };
}

async function sendFile(
  file: string,
  contentType: string,
  request: WorkbenchRequest,
  download?: string,
): Promise<WorkbenchResponse> {
  let handle;
  try {
    handle = await open(file, constants.O_RDONLY | constants.O_NOFOLLOW);
  } catch {
    return { status: 404, body: { error: "artifact_missing" } };
  }
  const info = await handle.stat();
  if (!info.isFile()) {
    await handle.close();
    return { status: 404, body: { error: "artifact_missing" } };
  }
  const headers: Record<string, string> = {
    "content-type": contentType,
    "content-length": String(info.size),
    "accept-ranges": "bytes",
    "cache-control": "private, no-store",
    "x-content-type-options": "nosniff",
  };
  if (download)
    headers["content-disposition"] = 'attachment; filename="' + download + '"';
  let start = 0;
  let end = info.size - 1;
  const range = request.headers.range;
  if (range) {
    const match = /^bytes=(\d*)-(\d*)$/.exec(range);
    if (match && (match[1] || match[2])) {
      start = match[1]
        ? Number(match[1])
        : Math.max(0, info.size - Number(match[2]));
      end = match[1] && match[2] ? Math.min(Number(match[2]), end) : end;
    } else {
      start = info.size;
    }
    if (start > end || !Number.isSafeInteger(start)) {
      await handle.close();
      return {
        status: 416,
        headers: { "content-range": "bytes */" + info.size },
      };
    }
    headers["content-range"] = "bytes " + start + "-" + end + "/" + info.size;
    headers["content-length"] = String(end - start + 1);
  }
  if (request.method === "HEAD" || info.size === 0) {
    await handle.close();
    return { status: range ? 206 : 200, headers, bytes: new Uint8Array() };
  }
  return {
    status: range ? 206 : 200,
    headers,
    stream: handle.createReadStream({ start, end }),
  };
}

type Failure = {
  stage:
    "environment" | "decoding" | "tracking" | "checking" | "export" | "pelvis";
  detail: string;
  exitCode?: number;
  signal?: string;
};

function failure(stage: Failure["stage"], error: unknown): Failure {
  const processError = error as { code?: unknown; signal?: unknown } | null;
  return {
    stage,
    detail: describe(error),
    exitCode:
      typeof processError?.code === "number" ? processError.code : undefined,
    signal:
      typeof processError?.signal === "string"
        ? processError.signal
        : undefined,
  };
}

function describe(reason: unknown) {
  if (!(reason instanceof Error)) return String(reason).slice(0, 450);
  const subprocess = reason as Error & {
    code?: string;
    stderr?: string;
    stdout?: string;
  };
  if (subprocess.code === "ENOENT") return "executable_missing";
  const detail = (subprocess.stderr?.trim() || subprocess.stdout || "")
    .trim()
    .split("\n")
    .filter((line) => line.trim() && !line.startsWith("CAMERA_PROGRESS "))
    .at(-1);
  return (detail || reason.message).slice(0, 450);
}

export default {
  modules: {
    Workbench: {
      create(ctx) {
        const host = ctx.use.host;
        const { dataDir } = host.dataPaths();
        const root = path.join(dataDir, "jobs");
        const installation = cameraInstallation(
          dataDir,
          bundledTools,
          process.env,
          handlerDir,
        );
        const runtime = installation.runtime;
        const queue: Work[] = [];
        const uploads = new Map<string, Upload>();
        const owned = new Set<string>();
        let active = false;
        let disposed = false;
        let controller: AbortController | undefined;
        let current: Work | undefined;
        let progress: Progress = {};

        function jobDir(id: string) {
          return path.join(root, id);
        }

        async function save(job: Job) {
          await atomicJson(path.join(jobDir(job.id), "job.json"), job);
        }

        // Rename first so readers see either the complete job or no job. The
        // reserved name also lets a later history read finish interrupted cleanup.
        const deletedPrefix = ".deleted-";
        async function purgeDeleted(id: string) {
          await rm(jobDir(deletedPrefix + id), {
            recursive: true,
            force: true,
          }).catch((error) =>
            host.log("Camera job cleanup: " + describe(error)),
          );
        }

        async function find(id: string): Promise<Job | undefined> {
          if (!idPattern.test(id)) return;
          const ownedBeforeRead = owned.has(id);
          try {
            if (!(await lstat(jobDir(id))).isDirectory()) return;
            const {
              blend,
              mode: _mode,
              agent: _agent,
              agentFallback: _fallback,
              ...stored
            } = (await readJson(path.join(jobDir(id), "job.json"))) as Job & {
              blend?: BlendStatus;
              mode?: unknown;
              agent?: unknown;
              agentFallback?: unknown;
            };
            const job: Job = {
              ...stored,
              blends: stored.blends ?? {
                world: "absent",
                subject: blend ?? "absent",
              },
            };
            // A worker can atomically replace job.json and finish while the old file is open.
            if (ownedBeforeRead && !owned.has(id)) return find(id);
            if (
              job.id !== id ||
              (job.container !== "png" && !Object.hasOwn(media, job.container))
            )
              return;
            if (
              !owned.has(id) &&
              !["completed", "failed", "cancelled"].includes(job.status)
            ) {
              if (job.status === "estimating_pelvis" && job.summary) {
                job.status = "completed";
              } else {
                job.status = "failed";
                job.error = "interrupted";
              }
            }
            const interrupted = blendModes.find(
              (mode) => job.blends[mode] === "queued",
            );
            if (!owned.has(id) && interrupted) {
              job.blends[interrupted] = "failed";
              job.blendError = "interrupted";
            }
            if (!owned.has(id) && job.subjectExport === "queued") {
              job.subjectExport = "failed";
              job.subjectFailure = { stage: "pelvis", detail: "interrupted" };
            }
            return {
              ...job,
              canDelete: !owned.has(id) && !uploads.has(id),
              canCancel:
                queue.some((work) => work.job.id === id) ||
                (current?.job.id === id && !controller?.signal.aborted),
              ...(current?.job.id === id ? { progress } : {}),
            };
          } catch {
            return;
          }
        }

        async function command(
          [program, ...args]: Command,
          cwd: string,
          timeout = 180_000,
        ) {
          const result = run(program, args, {
            cwd,
            // The host watches installed workbench sources and reloads on new files.
            env: { ...runtime.commandEnv(), PYTHONDONTWRITEBYTECODE: "1" },
            signal: controller?.signal,
            timeout,
            maxBuffer: 512 * 1024,
            encoding: "utf8",
          });
          for (const stream of [result.child.stderr, result.child.stdout]) {
            let pending = "";
            stream?.setEncoding("utf8").on("data", (chunk: string) => {
              const lines = (pending + chunk).split("\n");
              pending = lines.pop()!.slice(-4096);
              for (const line of lines) {
                if (!line.startsWith("CAMERA_PROGRESS ")) continue;
                try {
                  const { phase, percent } = JSON.parse(line.slice(16)) as {
                    phase: string;
                    percent: number | null;
                  };
                  if (
                    (phase === "export" || phase === "tracking") &&
                    (percent === null ||
                      (Number.isInteger(percent) &&
                        percent >= 0 &&
                        percent <= 100))
                  )
                    progress[phase] = percent;
                } catch {
                  /* Ignore incomplete or unrelated process output. */
                }
              }
            });
          }
          return result;
        }

        function cancelled() {
          return (
            controller?.signal.reason instanceof Error &&
            controller.signal.reason.message === "job_cancelled"
          );
        }

        function blendCommand(
          dir: string,
          mode: BlendMode,
          relativeFile: boolean,
        ): Command {
          return [
            runtime.blender(),
            "-b",
            "--threads",
            "2",
            "--python-exit-code",
            "1",
            "-P",
            path.join(runtime.tools(), "blender_export.py"),
            "--",
            "--trajectory",
            path.join(
              dir,
              relativeFile ? "subject-trajectory.json" : "trajectory.json",
            ),
            "--mode",
            mode,
            "--blend",
            path.join(dir, blendFile(mode)),
            "--progress",
          ];
        }

        async function localArtifact(file: string) {
          const parent = await lstat(path.dirname(file));
          const stat = await lstat(file).catch(() => undefined);
          if (!parent.isDirectory() || !stat?.isFile() || stat.size === 0)
            throw new Error(
              file.endsWith(".blend") ? "blend_missing" : "trajectory_missing",
            );
        }

        async function exportBlend(job: Job, mode: BlendMode) {
          const dir = jobDir(job.id);
          job.blends[mode] = "queued";
          delete job.blendError;
          delete job.exportFailure;
          await save(job);
          try {
            progress.export = 0;
            await command(
              blendCommand(
                dir,
                mode,
                mode === "subject" && job.variant === "fixed_ground",
              ),
              dir,
            );
            await localArtifact(path.join(dir, blendFile(mode)));
            job.blends[mode] = "available";
          } catch (error) {
            job.blends[mode] = "failed";
            job.exportFailure = failure("export", error);
            job.blendError = cancelled()
              ? "job_cancelled"
              : job.exportFailure.detail;
          }
          await save(job);
        }

        async function exportSubject(job: Job) {
          const dir = jobDir(job.id);
          const output = path.join(dir, "subject-trajectory.json");
          try {
            await command(
              [
                runtime.python(),
                path.join(runtime.tools(), "ground_solver.py"),
                "--images",
                path.join(dir, "images"),
                "--intrinsics",
                path.join(dir, "intrinsics.json"),
                "--subject-from",
                path.join(dir, "trajectory.json"),
                "--out",
                output,
                "--progress",
              ],
              dir,
              Math.max(180_000, 30_000 + (job.frameCount ?? maxFrames) * 1000),
            );
            await command(
              [
                runtime.python(),
                path.join(runtime.tools(), "verify_trajectory.py"),
                output,
              ],
              dir,
            );
            job.subjectExport = "available";
          } catch (error) {
            job.subjectExport = "failed";
            job.subjectFailure = cancelled()
              ? { stage: "pelvis", detail: "job_cancelled" }
              : failure("pelvis", error);
          }
          job.status = "completed";
          await save(job);
        }

        async function solve(job: Job) {
          const dir = jobDir(job.id);
          const python = runtime.python();
          let stage: Failure["stage"] = "tracking";
          try {
            if (job.videoUpload && !job.frameCount) {
              stage = "decoding";
              job.status = "decoding";
              await save(job);
              const images = path.join(dir, "images");
              await rm(images, { recursive: true, force: true });
              await mkdir(images, { recursive: true });
              try {
                const supplied = path.join(dir, "source-intrinsics.json");
                const result = await command(
                  [
                    python,
                    path.join(runtime.tools(), "decode_video.py"),
                    path.join(dir, "input." + job.container),
                    images,
                    "--max-frames",
                    String(maxFrames),
                    "--max-bytes",
                    String(maxSequenceBytes),
                    ...(existsSync(supplied) ? ["--intrinsics", supplied] : []),
                  ],
                  dir,
                );
                const decoded = JSON.parse(result.stdout);
                await atomicJson(
                  path.join(dir, "intrinsics.json"),
                  decoded.intrinsics,
                );
                job.frameCount = decoded.frames;
              } catch (error) {
                await rm(images, { recursive: true, force: true });
                throw error;
              }
            }
            stage = "tracking";
            job.status = "tracking";
            await save(job);
            const output = path.join(dir, "trajectory.json");
            const tracking = await command(
              [
                python,
                path.join(
                  runtime.tools(),
                  job.variant === "fixed_ground"
                    ? "ground_solver.py"
                    : "pelvis_solver.py",
                ),
                ...(job.variant === "subject_relative"
                  ? ["--subject-only"]
                  : []),
                ...(job.variant === "fixed_ground" &&
                existsSync(path.join(dir, "ground-calibration.json"))
                  ? [
                      "--ground-calibration",
                      path.join(dir, "ground-calibration.json"),
                    ]
                  : []),
                "--images",
                path.join(dir, "images"),
                "--intrinsics",
                path.join(dir, "intrinsics.json"),
                "--out",
                output,
                "--progress",
              ],
              dir,
              Math.max(180_000, 30_000 + (job.frameCount ?? maxFrames) * 1000),
            );
            const timing = JSON.parse(tracking.stdout);
            stage = "checking";
            job.status = "checking";
            await save(job);
            const validated = await command(
              [
                python,
                path.join(runtime.tools(), "verify_trajectory.py"),
                output,
              ],
              dir,
            );
            job.summary = {
              ...JSON.parse(validated.stdout),
              input_to_output_ms: timing.input_to_output_ms,
            };
            if (job.variant === "fixed_ground") {
              job.status = "estimating_pelvis";
              job.subjectExport = "queued";
              progress.tracking = null;
            } else {
              job.status = "completed";
            }
          } catch (error) {
            job.status = cancelled() ? "cancelled" : "failed";
            job.failure = failure(stage, error);
            job.error = cancelled() ? "job_cancelled" : job.failure.detail;
          }
          await save(job);
          if (job.status === "estimating_pelvis") await exportSubject(job);
        }

        async function work() {
          if (active || disposed) return;
          active = true;
          try {
            while (queue.length && !disposed) {
              const next = queue.shift()!;
              current = next;
              progress = {};
              controller = new AbortController();
              try {
                if (next.relativeOnly) await exportSubject(next.job);
                else if (next.mode) await exportBlend(next.job, next.mode);
                else await solve(next.job);
              } catch (error) {
                host.log("Camera trajectory worker: " + describe(error));
              } finally {
                owned.delete(next.job.id);
                controller = undefined;
                current = undefined;
              }
            }
          } finally {
            active = false;
          }
        }

        ctx.effect(() => {
          disposed = true;
          installation.dispose();
          controller?.abort();
          for (const [id, upload] of uploads) {
            if (!upload.busy)
              void rm(jobDir(id), { recursive: true, force: true }).catch(
                () => undefined,
              );
          }
          uploads.clear();
        });

        async function handleUpload(
          request: WorkbenchRequest,
        ): Promise<WorkbenchResponse> {
          const video =
            request.path === "/videos" || request.path.startsWith("/videos/");
          if (
            request.path === (video ? "/videos" : "/sequences") &&
            request.method === "POST"
          ) {
            for (const [id, upload] of uploads) {
              if (
                !upload.busy &&
                Date.now() - upload.touched > 30 * 60 * 1000
              ) {
                uploads.delete(id);
                await rm(jobDir(id), { recursive: true, force: true });
              }
            }
            if (uploads.size + owned.size >= 5 || disposed)
              return { status: 429, body: { error: "queue_full" } };
            const expected = Number(
              video ? request.query.size : request.query.count,
            );
            const hasCalibration =
              request.query.calibrated === "1" ||
              request.body != null ||
              Boolean(request.bytes?.length);
            let intrinsics: Intrinsics | undefined;
            if (hasCalibration) {
              try {
                intrinsics = parseIntrinsics(request, video);
              } catch {
                /* Invalid JSON. */
              }
              if (!intrinsics)
                return {
                  status: 400,
                  body: {
                    error: video ? "invalid_intrinsics" : "invalid_sequence",
                  },
                };
            }
            if (
              !Number.isSafeInteger(expected) ||
              expected < (video ? 1 : 2) ||
              expected > (video ? maxSequenceBytes : maxFrames)
            )
              return {
                status: 400,
                body: {
                  error: video ? "invalid_video_size" : "invalid_sequence",
                },
              };
            const name = (request.query.name ?? "")
              .replace(/[\x00-\x1f\x7f/\\]/g, " ")
              .trim()
              .slice(0, 140);
            const ext = path.extname(name).slice(1).toLowerCase();
            if (video && !Object.hasOwn(media, ext))
              return { status: 400, body: { error: "unsupported_video" } };
            const report = await runtime.check();
            if (!report.ready[video ? "video" : "png"])
              return {
                status: 503,
                body: { error: "tracking_environment_unavailable" },
              };
            if (uploads.size + owned.size >= 5 || disposed)
              return { status: 429, body: { error: "queue_full" } };
            const job: Job = {
              id: randomUUID(),
              createdAt: new Date().toISOString(),
              name: name || "PNG sequence",
              container: video ? (ext as Container) : "png",
              variant: "fixed_ground",
              subjectExport: "absent",
              ...(video ? { videoUpload: true } : { frameCount: expected }),
              height: 1.65,
              status: "queued",
              blends: { world: "absent", subject: "absent" },
            };
            const dir = jobDir(job.id);
            const upload = {
              job,
              intrinsics,
              expected,
              next: 0,
              bytes: 0,
              busy: true,
              touched: Date.now(),
            };
            uploads.set(job.id, upload);
            try {
              if (video) {
                await mkdir(dir, { recursive: true });
                await writeFile(
                  path.join(dir, "input." + job.container),
                  new Uint8Array(),
                  { flag: "wx" },
                );
                if (intrinsics)
                  await atomicJson(
                    path.join(dir, "source-intrinsics.json"),
                    intrinsics,
                  );
              } else {
                await mkdir(path.join(dir, "images"), { recursive: true });
              }
            } catch (error) {
              uploads.delete(job.id);
              await rm(dir, { recursive: true, force: true }).catch(
                () => undefined,
              );
              throw error;
            } finally {
              upload.busy = false;
            }
            return { status: 201, body: { id: job.id } };
          }
          const match =
            /^\/(?:sequences|videos)\/([a-f0-9-]+)(?:\/(\d+))?$/.exec(
              request.path,
            );
          const upload =
            match && idPattern.test(match[1])
              ? uploads.get(match[1])
              : undefined;
          if (!upload || Boolean(upload.job.videoUpload) !== video)
            return { status: 404, body: { error: "unknown_job" } };
          if (upload.busy) return { status: 409, body: { error: "job_busy" } };
          const { job, intrinsics } = upload;
          const dir = jobDir(job.id);
          if (request.method === "DELETE" && match?.[2] === undefined) {
            uploads.delete(job.id);
            await rm(dir, { recursive: true, force: true });
            return { status: 200, body: { cancelled: true } };
          }
          upload.busy = true;
          upload.touched = Date.now();
          try {
            if (request.method === "PUT" && match?.[2] !== undefined) {
              if (video) {
                const bytes = request.bytes;
                if (
                  !bytes?.length ||
                  Number(match[2]) !== upload.next ||
                  bytes.length > maxUpload ||
                  upload.next + bytes.length > upload.expected
                )
                  return {
                    status: 400,
                    body: { error: "invalid_video_chunk" },
                  };
                // Length is the acknowledged offset, including after a partial write or a retry.
                const file = await open(
                  path.join(dir, "input." + job.container),
                  "a",
                );
                try {
                  await file.truncate(upload.next);
                  await file.writeFile(bytes);
                } finally {
                  await file.close();
                }
                upload.next += bytes.length;
                return { status: 200, body: { uploaded: upload.next } };
              }
              const dimensions = request.bytes && pngDimensions(request.bytes);
              if (
                !request.bytes ||
                !dimensions ||
                Number(match[2]) !== upload.next ||
                upload.next >= job.frameCount! ||
                (intrinsics &&
                  (dimensions.width !== intrinsics.width ||
                    dimensions.height !== intrinsics.height))
              )
                return { status: 400, body: { error: "invalid_png" } };
              if (
                request.bytes.byteLength > maxUpload ||
                upload.bytes + request.bytes.byteLength > maxSequenceBytes
              )
                return { status: 413, body: { error: "sequence_too_large" } };
              const png = path.join(dir, "images", frameName(upload.next));
              await writeFile(png + ".part", request.bytes);
              await rename(png + ".part", png);
              upload.intrinsics ??= estimatePngIntrinsics(
                dimensions.width,
                dimensions.height,
              );
              upload.bytes += request.bytes.byteLength;
              upload.next += 1;
              return { status: 200, body: { uploaded: upload.next } };
            }
            if (request.method !== "POST" || match?.[2] !== undefined)
              return { status: 405, body: { error: "method_not_allowed" } };
            if (upload.next !== upload.expected)
              return { status: 400, body: { error: "invalid_sequence" } };
            if (request.body != null || request.bytes?.length) {
              try {
                if ((request.bytes?.length ?? 0) > 4096) throw new Error();
                const options = request.bytes?.length
                  ? JSON.parse(new TextDecoder().decode(request.bytes))
                  : request.body;
                if (options?.ground_calibration !== undefined) {
                  const spec = options.ground_calibration;
                  const positive = (n: unknown) =>
                    typeof n === "number" && Number.isFinite(n) && n > 0;
                  const rectangle =
                    Array.isArray(spec?.corners) &&
                    spec.corners.length === 4 &&
                    spec.corners.every(
                      (p: unknown) =>
                        Array.isArray(p) &&
                        p.length === 2 &&
                        p.every(
                          (n: unknown) =>
                            typeof n === "number" &&
                            Number.isFinite(n) &&
                            n >= 0 &&
                            n <= 1,
                        ),
                    ) &&
                    positive(spec.width_m) &&
                    positive(spec.depth_m);
                  if (
                    !(rectangle || positive(spec?.tile_size_m)) ||
                    (rectangle && spec.tile_size_m !== undefined)
                  )
                    throw new Error();
                  await atomicJson(
                    path.join(dir, "ground-calibration.json"),
                    rectangle
                      ? {
                          corners: spec.corners,
                          width_m: spec.width_m,
                          depth_m: spec.depth_m,
                        }
                      : { tile_size_m: spec.tile_size_m },
                  );
                }
              } catch {
                return {
                  status: 400,
                  body: { error: "invalid_ground_calibration" },
                };
              }
            }
            if (!video && intrinsics) {
              await atomicJson(path.join(dir, "intrinsics.json"), {
                estimated: false,
                ...intrinsics,
              });
            }
            owned.add(job.id);
            try {
              await save(job);
            } catch (error) {
              owned.delete(job.id);
              throw error;
            }
            uploads.delete(job.id);
            const answer = { ...job };
            queue.push({ job });
            void work();
            return { status: 202, body: answer };
          } finally {
            upload.busy = false;
          }
        }

        async function handle(
          request: WorkbenchRequest,
        ): Promise<WorkbenchResponse> {
          if (/^\/(?:sequences|videos)(?:\/|$)/.test(request.path))
            return handleUpload(request);
          if (
            (request.path === "/jobs" && request.method === "POST") ||
            request.path === "/environment/prepare"
          ) {
            return { status: 410, body: { error: "solver_removed" } };
          }
          const install = /^\/environment\/install\/([^/]+)$/.exec(
            request.path,
          );
          if (install && request.method === "POST")
            return installation.start(install[1]);
          if (
            request.path === "/environment/installation" &&
            request.method === "GET"
          )
            return {
              headers: { "cache-control": "no-store" },
              body: installation.status(),
            };
          if (request.path === "/environment" && request.method === "GET") {
            const report = await runtime.check(request.query.refresh === "1");
            return {
              headers: { "cache-control": "no-store" },
              body: {
                ...report,
                installable: installation.available(report),
                installation: installation.status(),
              },
            };
          }
          if (request.path === "/jobs" && request.method === "GET") {
            await mkdir(root, { recursive: true });
            const entries = await readdir(root, { withFileTypes: true });
            for (const entry of entries) {
              if (!entry.isDirectory() || !entry.name.startsWith(deletedPrefix))
                continue;
              const id = entry.name.slice(deletedPrefix.length);
              if (idPattern.test(id) && !owned.has(id)) {
                await purgeDeleted(id);
              }
            }
            const ids = entries
              .filter((entry) => entry.isDirectory())
              .map((entry) => entry.name);
            const records = (
              await Promise.all(
                ids.filter((id) => idPattern.test(id)).map(find),
              )
            )
              .filter((job): job is Job => job !== undefined)
              .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
              .slice(0, 50);
            return { body: { jobs: records } };
          }
          const [id, artifact, extra] = request.path
            .replace(/^\/jobs\//, "")
            .split("/");
          const job = extra ? undefined : await find(id);
          if (!job || !request.path.startsWith("/jobs/"))
            return { status: 404, body: { error: "unknown_job" } };
          const dir = jobDir(id);
          if (request.method === "DELETE" && request.path === "/jobs/" + id) {
            if (owned.has(id) || uploads.has(id))
              return { status: 409, body: { error: "job_busy" } };
            owned.add(id);
            try {
              await rename(dir, jobDir(deletedPrefix + id));
              await purgeDeleted(id);
              return { body: { deleted: true } };
            } finally {
              owned.delete(id);
            }
          }
          if (artifact === "cancel" && request.method === "POST") {
            const index = queue.findIndex((work) => work.job.id === id);
            if (index >= 0) {
              const [work] = queue.splice(index, 1);
              if (work.relativeOnly) {
                work.job.subjectExport = "failed";
                work.job.subjectFailure = {
                  stage: "pelvis",
                  detail: "job_cancelled",
                };
              } else if (work.mode) {
                work.job.blends[work.mode] = "failed";
                work.job.blendError = "job_cancelled";
              } else {
                work.job.status = "cancelled";
                work.job.error = "job_cancelled";
              }
              try {
                await save(work.job);
              } finally {
                owned.delete(id);
              }
            } else if (current?.job.id === id && controller) {
              controller.abort(new Error("job_cancelled"));
            } else {
              return { status: 409, body: { error: "cannot_cancel" } };
            }
            return { status: 202, body: { cancelled: true } };
          }
          if (artifact === "retry" && request.method === "POST") {
            if (
              !["pelvis", "fixed_ground", "subject_relative"].includes(
                job.variant ?? "",
              ) ||
              (job.container !== "png" && !job.videoUpload) ||
              !["cancelled", "failed"].includes(job.status) ||
              owned.has(id)
            )
              return { status: 409, body: { error: "job_busy" } };
            if (disposed || uploads.size + owned.size >= 5)
              return { status: 429, body: { error: "queue_full" } };
            owned.add(id);
            job.status = "queued";
            delete job.failure;
            delete job.error;
            try {
              await save(job);
            } catch (error) {
              owned.delete(id);
              throw error;
            }
            const answer = { ...job };
            queue.push({ job });
            void work();
            return { status: 202, body: answer };
          }
          if (
            artifact === "subject" &&
            request.method === "POST" &&
            (job.variant === "fixed_ground" ||
              job.variant === "subject_relative")
          ) {
            if (job.status !== "completed" || owned.has(id))
              return { status: 409, body: { error: "job_busy" } };
            if (
              job.variant === "subject_relative" ||
              job.subjectExport === "available"
            )
              return { body: job };
            if (disposed || uploads.size + owned.size >= 5)
              return { status: 429, body: { error: "queue_full" } };
            owned.add(id);
            job.subjectExport = "queued";
            delete job.subjectFailure;
            delete job.blendError;
            delete job.exportFailure;
            await save(job).catch((error) => {
              owned.delete(id);
              throw error;
            });
            queue.push({ job, relativeOnly: true });
            void work();
            return { status: 202, body: { ...job } };
          }
          if (artifact === "blend" && request.method === "POST") {
            const mode = readBlendMode(request.query.mode, job.summary);
            if (!mode)
              return { status: 400, body: { error: "invalid_blend_mode" } };
            const report = await runtime.check();
            if (!report.ready.blend && report.blender.version)
              return { status: 409, body: { error: "export_script_missing" } };
            if (!report.blender.version)
              return { status: 409, body: { error: "executable_missing" } };
            if (job.status !== "completed" || owned.has(id))
              return { status: 409, body: { error: "job_busy" } };
            if (
              mode === "subject" &&
              job.variant === "fixed_ground" &&
              job.subjectExport !== "available"
            )
              return {
                status: 409,
                body: { error: "subject_export_required" },
              };
            if (mode === "world") {
              let worldStatus = job.summary?.world_status;
              if (worldStatus === undefined) {
                const { world } = await readJson(
                  path.join(dir, "trajectory.json"),
                );
                worldStatus =
                  world?.camera_positions && world?.status !== "unobservable"
                    ? "observable"
                    : "unobservable";
              }
              if (worldStatus !== "observable")
                return { status: 409, body: { error: "world_unobservable" } };
            }
            const latest = await find(id);
            if (!latest || latest.status !== "completed" || owned.has(id))
              return { status: 409, body: { error: "job_busy" } };
            if (latest.blends[mode] === "available") return { body: latest };
            owned.add(id);
            latest.blends[mode] = "queued";
            delete latest.blendError;
            await save(latest).catch((error) => {
              owned.delete(id);
              throw error;
            });
            queue.push({ job: latest, mode });
            void work();
            return { status: 202, body: latest };
          }
          if (request.method !== "GET" && request.method !== "HEAD") {
            return { status: 405, body: { error: "method_not_allowed" } };
          }
          if (!artifact) return { body: job };
          if (artifact === "video" && job.container !== "png")
            return sendFile(
              path.join(dir, "input." + job.container),
              media[job.container],
              request,
            );
          if (
            artifact === "frame" &&
            (job.container === "png" || job.videoUpload)
          ) {
            const index = Number(request.query.index ?? 0);
            if (
              !Number.isInteger(index) ||
              index < 0 ||
              index >= (job.frameCount ?? 0)
            )
              return { status: 404, body: { error: "artifact_missing" } };
            return sendFile(
              path.join(dir, "images", frameName(index)),
              "image/png",
              request,
            );
          }
          if (!job.summary) return { status: 409, body: { error: "job_busy" } };
          if (
            artifact === "subject" &&
            job.variant === "fixed_ground" &&
            job.subjectExport === "available"
          ) {
            return sendFile(
              path.join(dir, "subject-trajectory.json"),
              "application/json",
              request,
              request.query.download === "1"
                ? "subject-trajectory.json"
                : undefined,
            );
          }
          if (
            artifact === "trajectory" ||
            (artifact === "subject" && job.variant === "subject_relative")
          ) {
            return sendFile(
              path.join(dir, "trajectory.json"),
              "application/json",
              request,
              request.query.download === "1" ? "trajectory.json" : undefined,
            );
          }
          if (artifact === "script") {
            return sendFile(
              path.join(runtime.tools(), "blender_export.py"),
              "text/plain; charset=utf-8",
              request,
              "build_camera_in_blender.py",
            );
          }
          if (artifact === "blend") {
            const mode = readBlendMode(request.query.mode, job.summary);
            if (mode && job.blends[mode] === "available")
              return sendFile(
                path.join(dir, blendFile(mode)),
                "application/octet-stream",
                request,
                `camera-${mode}.blend`,
              );
          }
          return { status: 404, body: { error: "artifact_missing" } };
        }

        return { api: { main: { handle } } };
      },
    },
  },
} satisfies WorkbenchPackage;
