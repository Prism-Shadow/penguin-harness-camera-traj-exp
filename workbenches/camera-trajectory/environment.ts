import { execFile } from "node:child_process";
import { accessSync, constants, existsSync, statSync } from "node:fs";
import { access } from "node:fs/promises";
import path from "node:path";
import { promisify } from "node:util";
const run = promisify(execFile);

export function windowsBlenderCandidates(env: NodeJS.ProcessEnv) {
  const roots = new Set(
    [
      env.ProgramW6432,
      env.ProgramFiles,
      env["ProgramFiles(x86)"],
      "C:\\Program Files",
    ].filter((root): root is string => !!root && path.win32.isAbsolute(root)),
  );
  return ["5.3", "4.5", "4.2"].flatMap((version) =>
    [...roots].map((root) =>
      path.win32.join(
        root,
        "Blender Foundation",
        "Blender " + version,
        "blender.exe",
      ),
    ),
  );
}

function blenderExecutable(env: NodeJS.ProcessEnv) {
  if (env.PENGUIN_CAMERA_BLENDER) return env.PENGUIN_CAMERA_BLENDER;
  const candidates =
    process.platform === "win32"
      ? windowsBlenderCandidates(env)
      : (env.PATH ?? "")
          .split(path.delimiter)
          .filter((entry) => path.isAbsolute(entry))
          .map((entry) => path.join(entry, "blender-5.3"));
  if (env.PENGUIN_HOME)
    candidates.unshift(
      path.join(
        env.PENGUIN_HOME,
        "bin",
        process.platform === "win32" ? "blender.exe" : "blender",
      ),
    );
  for (const candidate of candidates) {
    try {
      if (!statSync(candidate).isFile()) continue;
      accessSync(candidate, constants.X_OK);
      return candidate;
    } catch {
      // Continue to the next installed version.
    }
  }
  return "blender";
}

type Check = {
  status: "ok" | "warning" | "skipped" | "error";
  detail?: string;
  expected?: string;
};

export type ManagedPaths = Partial<
  Record<"python" | "video" | "blender" | "tools", string>
>;

export function cameraEnvironment(
  env: NodeJS.ProcessEnv,
  bundledTools: string,
  paths: ManagedPaths = {},
) {
  const tools = () => paths.tools ?? bundledTools;
  const commandEnv = () =>
    paths.video
      ? {
          ...env,
          PATH: [paths.video, env.PATH].filter(Boolean).join(path.delimiter),
        }
      : env;
  const blender = () => paths.blender ?? blenderExecutable(env);
  function python() {
    if (paths.python) return paths.python;
    if (env.PENGUIN_CAMERA_PYTHON) return env.PENGUIN_CAMERA_PYTHON;
    if (env.PENGUIN_HOME) {
      const venv = path.join(
        env.PENGUIN_HOME,
        "camera-venv",
        process.platform === "win32" ? "Scripts/python.exe" : "bin/python",
      );
      try {
        accessSync(venv, constants.X_OK);
        return venv;
      } catch {
        // A server can also provide its camera dependencies on PATH.
      }
    }
    return process.platform === "win32" ? "python" : "python3";
  }

  async function version(executable: string, flag: string, pattern: RegExp) {
    try {
      const { stdout, stderr } = await run(executable, [flag], {
        env: commandEnv(),
        timeout: 10_000,
        maxBuffer: 128 * 1024,
        encoding: "utf8",
      });
      return (stdout + stderr).match(pattern)?.[1]?.trim();
    } catch {
      return undefined;
    }
  }

  async function inspectPython() {
    const executable = python();
    const detected = await version(
      executable,
      "--version",
      /^Python ([^\r\n]+)/m,
    );
    const checks: Record<
      "python" | "numpy" | "opencv" | "solver" | "models" | "decoder",
      Check
    > = {
      python: { status: detected ? "ok" : "error", detail: detected },
      numpy: { status: "skipped" },
      opencv: { status: "skipped" },
      solver: { status: "skipped" },
      models: { status: "skipped" },
      decoder: { status: "skipped" },
    };
    if (detected) {
      if (!detected.startsWith("3.11.")) {
        checks.python = {
          status: "warning",
          detail: detected,
          expected: "3.11",
        };
      }
      try {
        const { stdout } = await run(
          executable,
          ["-B", path.join(tools(), "check_environment.py")],
          {
            env: {
              ...commandEnv(),
              OPENBLAS_NUM_THREADS: "1",
              OMP_NUM_THREADS: "1",
            },
            timeout: 20_000,
            maxBuffer: 128 * 1024,
            encoding: "utf8",
          },
        );
        Object.assign(checks, JSON.parse(stdout));
      } catch (error) {
        const e = error as { stderr?: string; message?: string };
        checks.solver = {
          status: "error",
          detail: (e.stderr?.trim().split("\n").at(-1) || e.message)?.slice(
            0,
            350,
          ),
        };
      }
    }
    // These files can be repaired before an interpreter is available.
    const missing = [
      "check_environment.py",
      "requirements.txt",
      "ground_solver.py",
      "verify_trajectory.py",
    ].filter((file) => !existsSync(path.join(tools(), file)));
    if (missing.length)
      checks.solver = { status: "error", detail: missing.join(", ") };
    return { executable, checks };
  }

  async function inspect() {
    const executable = blender();
    const [py, ffmpeg, ffprobe, blenderVersion, exportScript] =
      await Promise.all([
        inspectPython(),
        version("ffmpeg", "-version", /^ffmpeg version (\S+)/m),
        version("ffprobe", "-version", /^ffprobe version (\S+)/m),
        version(executable, "--version", /^Blender ([^\r\n]+)/m),
        access(path.join(tools(), "blender_export.py"), constants.R_OK).then(
          () => true,
          () => false,
        ),
      ]);
    const binary = (detail?: string): Check => ({
      status: detail ? "ok" : "error",
      detail,
    });
    const checks = {
      ...py.checks,
      ffmpeg: binary(ffmpeg),
      ffprobe: binary(ffprobe),
      blender: binary(blenderVersion),
      exportScript: { status: exportScript ? "ok" : "error" } as Check,
    };
    const usable = (c: Check) => c.status === "ok" || c.status === "warning";
    const png = [
      checks.python,
      checks.numpy,
      checks.opencv,
      checks.solver,
      checks.models,
    ].every(usable);
    return {
      checks,
      python: { executable: py.executable },
      blender: { executable, version: blenderVersion },
      ready: {
        png,
        video: png && usable(checks.decoder) && !!ffmpeg && !!ffprobe,
        blend: !!blenderVersion && exportScript,
      },
    };
  }

  type Report = Awaited<ReturnType<typeof inspect>>;
  let cached: { report: Report; expires: number } | undefined;
  let pending: Promise<Report> | undefined;
  function check(force = false) {
    if (pending) return pending;
    if (!force && cached && cached.expires > Date.now())
      return Promise.resolve(cached.report);
    pending = inspect()
      .then((report) => {
        cached = { report, expires: Date.now() + 60_000 };
        return report;
      })
      .finally(() => {
        pending = undefined;
      });
    return pending;
  }
  return { blender, python, tools, commandEnv, check };
}
