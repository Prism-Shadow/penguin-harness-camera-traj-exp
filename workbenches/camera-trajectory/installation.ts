import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import {
  createReadStream,
  createWriteStream,
  existsSync,
  readFileSync,
} from "node:fs";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { Transform } from "node:stream";
import { pipeline } from "node:stream/promises";
import { promisify } from "node:util";
import { createGunzip, gunzipSync } from "node:zlib";
import { cameraEnvironment, type ManagedPaths } from "./environment.js";
import { assets, sources, type Artifact } from "./install-sources.js";
import { atomicJson } from "./storage.js";

const exec = promisify(execFile);
const components = ["tools", "python", "video", "blender"] as const;
type Component = (typeof components)[number];
type Report = Awaited<
  ReturnType<ReturnType<typeof cameraEnvironment>["check"]>
>;
type Status = {
  state: "idle" | "running" | "completed" | "failed";
  component?: Component;
  step?: string;
  detail?: string;
};
const affected = {
  python: ["python", "numpy", "opencv"],
  tools: ["solver", "models", "decoder", "exportScript"],
  video: ["ffmpeg", "ffprobe"],
  blender: ["blender"],
} as const;
const windows = process.platform === "win32";

async function download(
  base: string,
  artifact: Artifact,
  dest: string,
  signal: AbortSignal,
) {
  const timed = AbortSignal.any([signal, AbortSignal.timeout(12 * 60_000)]);
  const response = await fetch(base + artifact.file, { signal: timed });
  if (!response.ok || !response.body)
    throw new Error("Download " + artifact.file + " · HTTP " + response.status);
  const digest = createHash("sha256");
  await pipeline(
    response.body,
    new Transform({
      transform(chunk, _, done) {
        digest.update(chunk);
        done(null, chunk);
      },
    }),
    createWriteStream(dest, { flags: "wx" }),
    { signal: timed },
  );
  if (digest.digest("hex") !== artifact.sha256)
    throw new Error("SHA-256 mismatch · " + artifact.file);
}

export function cameraInstallation(
  dataDir: string,
  bundledTools: string,
  env: NodeJS.ProcessEnv,
  packageDir = path.dirname(bundledTools),
) {
  const root = path.join(dataDir, "runtime");
  const manifest = path.join(root, "active.json");
  const recoveryDir = path.join(packageDir, "runtime-recovery");
  const recoveryManifest = path.join(recoveryDir, "manifest.json");
  function recoveryInfo(): {
    parts: number;
    sha256: string;
    encoding?: "base64";
  } {
    const info = JSON.parse(readFileSync(recoveryManifest, "utf8"));
    if (
      !Number.isInteger(info.parts) ||
      info.parts < 1 ||
      info.parts > 8 ||
      (info.encoding !== undefined && info.encoding !== "base64") ||
      !/^[0-9a-f]{64}$/.test(info.sha256)
    )
      throw new Error("Invalid recovery manifest");
    return info;
  }
  let revision: string | undefined;
  try {
    revision = recoveryInfo().sha256;
  } catch {
    // A package without a valid recovery manifest still supports external dependencies.
  }
  const paths: ManagedPaths = {};
  type Entry = { relative: string; revision?: string };
  let entries: Partial<Record<Component, Entry>> = {};
  if (existsSync(manifest)) {
    try {
      entries = JSON.parse(readFileSync(manifest, "utf8")) ?? {};
    } catch {
      // Fall back to the configured server environment if its local selection was damaged.
    }
    for (const group of components) {
      const entry = entries[group];
      if (typeof entry?.relative !== "string") continue;
      const relative = path.normalize(entry.relative);
      if (
        path.isAbsolute(relative) ||
        !relative.startsWith(group + "-") ||
        relative.split(path.sep).includes("..")
      )
        continue;
      if (group !== "tools" || (revision && entry.revision === revision))
        paths[group] = path.join(root, relative);
    }
  }
  const runtime = cameraEnvironment(env, bundledTools, paths);
  let status: Status = { state: "idle" };
  let current: AbortController | undefined;
  let disposed = false;
  const supported = {
    tools: !!revision,
    video: !!assets.ffmpeg && !!assets.ffprobe,
    python: !!assets.uv,
    blender: !!assets.blender,
  };
  function available(report: Report) {
    return components.filter(
      (group) =>
        supported[group] &&
        affected[group].some((key) => report.checks[key].status === "error"),
    );
  }

  async function install(group: Component, abort: AbortController) {
    const signal = abort.signal;
    let stage: string | undefined;
    let published = false;
    const step = (value: string) => {
      status = { state: "running", component: group, step: value };
    };
    try {
      await mkdir(root, { recursive: true });
      stage = await mkdtemp(path.join(root, group + "-"));
      const scratch = path.join(stage, "download");
      await mkdir(scratch, { recursive: true });
      const envForInstall = {
        ...env,
        UV_PYTHON_INSTALL_DIR: path.join(stage, "interpreters"),
        UV_PYTHON_BIN_DIR: path.join(stage, "bin"),
        UV_CACHE_DIR: path.join(scratch, "cache"),
      };
      const run = (exe: string, args: string[]) =>
        exec(exe, args, {
          cwd: stage,
          env: envForInstall,
          signal,
          timeout: 600_000,
          maxBuffer: 1024 * 1024,
          windowsHide: true,
        });
      const tar = windows
        ? path.join(env.SystemRoot ?? "C:\\Windows", "System32", "tar.exe")
        : "/usr/bin/tar";
      let selected: string;
      if (group === "tools") {
        step("restore");
        const { parts, sha256, encoding } = recoveryInfo();
        const chunks = await Promise.all(
          Array.from({ length: parts }, (_, i) =>
            readFile(path.join(recoveryDir, i + ".part")),
          ),
        );
        const archive = Buffer.concat(chunks);
        const buffer =
          encoding === "base64"
            ? Buffer.from(archive.toString("ascii"), "base64")
            : archive;
        if (createHash("sha256").update(buffer).digest("hex") !== sha256)
          throw new Error("Damaged bundled recovery archive");
        const files: Record<string, string> = JSON.parse(
          gunzipSync(buffer, { maxOutputLength: 32 * 1024 * 1024 }).toString(
            "utf8",
          ),
        );
        selected = path.join(stage, "tools");
        await mkdir(path.join(selected, "weights"), { recursive: true });
        for (const [name, content] of Object.entries(files)) {
          if (
            !/^(?:weights\/)?[\w.-]+$/.test(name) ||
            name.split("/").some((p) => p === "." || p === "..")
          )
            throw new Error("Invalid recovery entry");
          await writeFile(path.join(selected, name), content, { flag: "wx" });
        }
      } else if (group === "video") {
        selected = path.join(stage, "bin");
        await mkdir(selected, { recursive: true });
        for (const name of ["ffmpeg", "ffprobe"] as const) {
          step(name);
          const file = path.join(scratch, name + ".gz");
          await download(sources.video, assets[name]!, file, signal);
          const binary = path.join(selected, name + (windows ? ".exe" : ""));
          await pipeline(
            createReadStream(file),
            createGunzip(),
            createWriteStream(binary, { mode: 0o755 }),
            { signal },
          );
        }
      } else if (group === "python") {
        step("python");
        let uv = "uv";
        try {
          await run(uv, ["--version"]);
        } catch {
          signal.throwIfAborted();
          const asset = assets.uv!;
          const file = path.join(scratch, asset.file);
          await download(sources.uv, asset, file, signal);
          await run(tar, ["-xf", file, "-C", scratch]);
          uv = windows
            ? path.join(scratch, "uv.exe")
            : path.join(scratch, asset.file.replace(/\.tar\.gz$/, ""), "uv");
        }
        const venv = path.join(stage, "venv");
        await run(uv, [
          "--no-config",
          "--no-progress",
          "venv",
          "--python",
          "3.11",
          venv,
        ]);
        selected = path.join(
          venv,
          windows ? "Scripts/python.exe" : "bin/python",
        );
        step("packages");
        const requirements = Buffer.from(
          await readFile(path.join(runtime.tools(), "requirements.txt")),
        )
          .toString("utf8")
          .trim()
          .split(/\r?\n/);
        if (
          requirements.length !== 2 ||
          !requirements.every((r) =>
            /^(numpy|opencv-python-headless)==[0-9.]+$/.test(r),
          )
        )
          throw new Error("Invalid bundled requirements.txt");
        await run(uv, [
          "--no-config",
          "--no-progress",
          "pip",
          "install",
          "--python",
          selected,
          "--only-binary",
          ":all:",
          "--index-url",
          "https://pypi.org/simple",
          ...requirements,
        ]);
      } else {
        step("blender");
        const asset = assets.blender!;
        const file = path.join(scratch, asset.file);
        await download(sources.blender, asset, file, signal);
        step("extract");
        if (process.platform === "darwin") {
          const mount = path.join(scratch, "volume");
          await mkdir(mount, { recursive: true });
          await run("/usr/bin/hdiutil", [
            "attach",
            "-readonly",
            "-nobrowse",
            "-mountpoint",
            mount,
            file,
          ]);
          try {
            await run("/usr/bin/ditto", [
              path.join(mount, "Blender.app"),
              path.join(stage, "Blender.app"),
            ]);
          } finally {
            await exec("/usr/bin/hdiutil", ["detach", mount, "-force"], {
              timeout: 30_000,
            });
          }
          selected = path.join(stage, "Blender.app/Contents/MacOS/Blender");
        } else {
          await run(tar, ["-xf", file, "-C", stage]);
          selected = path.join(
            stage,
            asset.file.replace(/\.(zip|tar\.xz)$/, ""),
            windows ? "blender.exe" : "blender",
          );
        }
      }

      step("verify");
      await rm(scratch, { recursive: true, force: true });
      const probe = cameraEnvironment(env, bundledTools, {
        ...paths,
        [group]: selected,
      });
      const checked = await probe.check();
      const failures = affected[group].filter(
        (key) =>
          checked.checks[key].status === "error" ||
          (group !== "tools" && checked.checks[key].status === "skipped"),
      );
      if (failures.length)
        throw new Error(
          "Verification failed · " +
            failures
              .map((key) =>
                [key, checked.checks[key].detail].filter(Boolean).join(" "),
              )
              .join(", "),
        );
      if (group === "blender")
        await run(selected, [
          "-b",
          "--factory-startup",
          "--threads",
          "1",
          "--python-exit-code",
          "1",
          "--python-expr",
          "import bpy",
        ]);
      signal.throwIfAborted();
      const next = {
        ...entries,
        [group]: {
          relative: path.relative(root, selected),
          ...(group === "tools" ? { revision: recoveryInfo().sha256 } : {}),
        },
      };
      await atomicJson(manifest, next);
      published = true;
      entries = next;
      paths[group] = selected;
      await runtime.check();
      await runtime.check(true);
      status = { state: "completed", component: group };
    } catch (err) {
      const error = err as Error & { stderr?: string };
      const detail =
        (error.stderr || error.message || "Installation failed")
          .trim()
          .split(/\r?\n/)
          .filter(Boolean)
          .at(-1) ?? "";
      if (stage && !published)
        await rm(stage, { recursive: true, force: true }).catch(() => {});
      status = {
        state: "failed",
        component: group,
        detail: detail
          .replace(/https?:\/\/\S+/g, "download source")
          .slice(0, 400),
      };
    } finally {
      current = undefined;
    }
  }

  async function start(name: string) {
    if (!components.includes(name as Component))
      return { status: 400, body: { error: "unknown_install_component" } };
    const group = name as Component;
    const report = await runtime.check(!current);
    if (disposed)
      return { status: 503, body: { error: "workbench_restarting" } };
    if (current)
      return status.component === group
        ? { status: 202, body: status }
        : { status: 409, body: { error: "install_busy" } };
    if (!available(report).includes(group))
      return { status: 409, body: { error: "install_not_needed" } };
    current = new AbortController();
    status = { state: "running", component: group, step: "prepare" };
    void install(group, current);
    return { status: 202, body: status };
  }
  return {
    runtime,
    available,
    start,
    status: () => status,
    dispose: () => {
      disposed = true;
      current?.abort();
    },
  };
}
