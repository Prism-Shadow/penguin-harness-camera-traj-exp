import { describe, expect, it } from "vitest";
import {
  cameraEnvironment,
  windowsBlenderCandidates,
} from "../workbenches/camera-trajectory/environment.js";

describe("camera workbench Windows discovery", () => {
  it("checks the MSI install paths in descending version order", () => {
    const roots = windowsBlenderCandidates({
      ProgramW6432: "D:\\Program Files",
      ProgramFiles: "D:\\Program Files",
      "ProgramFiles(x86)": "relative",
    });
    expect(roots).toEqual(
      ["5.3", "4.5", "4.2"].flatMap((version) =>
        ["D", "C"].map(
          (drive) =>
            `${drive}:\\Program Files\\Blender Foundation\\Blender ${version}\\blender.exe`,
        ),
      ),
    );
  });
});

it("shares concurrent probes and refreshes a cached failure on demand", async () => {
  const missing = "__camera_environment_test_missing__";
  const runtime = cameraEnvironment(
    {
      PATH: "",
      PENGUIN_CAMERA_PYTHON: missing,
      PENGUIN_CAMERA_BLENDER: missing,
    },
    missing,
  );
  const first = runtime.check();
  expect(runtime.check(true)).toBe(first);
  const report = await first;
  expect(report.ready).toEqual({ png: false, video: false, blend: false });
  expect(report.checks.models.status).toBe("skipped");
  expect(await runtime.check()).toBe(report);
  expect(await runtime.check(true)).not.toBe(report);
});
