/** Install the shared desk sources beside each standalone workbench before it is packed. */
import {
  copyFile,
  cp,
  mkdir,
  readdir,
  readFile,
  rm,
  writeFile,
} from "node:fs/promises";

import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";

const shared = new URL("./", import.meta.url);
const camera = new URL("../../", shared);
const workbench = new URL("workbenches/camera-trajectory/", camera);
for (const file of ["desk-kit.ts", "ui/desk-kit.js", "ui/desk-kit.css"]) {
  await copyFile(
    new URL(file.split("/").at(-1), shared),
    new URL(file, workbench),
  );
}

const { realVideo } = JSON.parse(
  await readFile(new URL("docs/trajectory-reviews.json", camera), "utf8"),
);
await writeFile(
  new URL("workbenches/camera-trajectory/ui/evolution.json", camera),
  JSON.stringify({ reviews: { realVideo } }),
);
for (const file of [
  "pelvis-trials.json",
  "pelvis-convergence.svg",
  "pelvis-heading.json",
  "pelvis-inclination.json",
  "pelvis-recovery.json",
  "pelvis-reacquire.json",
]) {
  await copyFile(
    new URL("docs/" + file, camera),
    new URL("workbenches/camera-trajectory/ui/" + file, camera),
  );
}
// This directory is generated and older builds may still contain retired solvers.
const cameraTools = new URL("workbenches/camera-trajectory/tools/", camera);
await rm(cameraTools, { recursive: true, force: true });
await mkdir(cameraTools, { recursive: true });
for (const file of [
  "blender_export.py",
  "check_environment.py",
  "verify_trajectory.py",
  "decode_video.py",
  "pelvis_solver.py",
  "pose_crop.py",
  "body_view.py",
  "heading.py",
  "body_evidence.py",
  "inclination.py",
  "head_view.py",
  "human_heading.py",
  "subject_track.py",
  "stationary_root.py",
  "edge_pass.py",
  "scene_vertical.py",
  "background_motion.py",
  "ground_camera.py",
  "fixed_floor.py",
  "ground_solver.py",
  "ground_fusion.py",
  "registered_subject.py",
  "world_motion.py",
  "floor_lattice.py",
  "requirements.txt",
]) {
  await copyFile(new URL("tools/" + file, camera), new URL(file, cameraTools));
}
await cp(new URL("tools/weights/", camera), new URL("weights/", cameraTools), {
  recursive: true,
});

// A standalone workbench can restore its shipped scripts and weights offline.
const recoveryFiles = {};
for (const dir of ["", "weights/"]) {
  for (const entry of await readdir(new URL(dir, cameraTools), {
    withFileTypes: true,
  })) {
    if (entry.isFile())
      recoveryFiles[dir + entry.name] = await readFile(
        new URL(dir + entry.name, cameraTools),
        "utf8",
      );
  }
}
const recovery = gzipSync(JSON.stringify(recoveryFiles));
// The plugin library transfers text files and allows 5 MiB per entry.
const encoded = recovery.toString("base64");
const recoveryDir = new URL("../runtime-recovery/", cameraTools);
await rm(recoveryDir, { recursive: true, force: true });
await mkdir(recoveryDir, { recursive: true });
const chunkBytes = 4 * 1024 * 1024;
const parts = Math.ceil(encoded.length / chunkBytes);
for (let i = 0; i < parts; i++) {
  await writeFile(
    new URL(i + ".part", recoveryDir),
    encoded.slice(i * chunkBytes, (i + 1) * chunkBytes),
  );
}
await writeFile(
  new URL("manifest.json", recoveryDir),
  JSON.stringify({
    parts,
    encoding: "base64",
    sha256: createHash("sha256").update(recovery).digest("hex"),
  }),
);

// The CLI uploads the entire selected directory, including files outside npm's "files" list.
const installDir = new URL("dist/camera-trajectory/", camera);
await rm(installDir, { recursive: true, force: true });
await mkdir(installDir, { recursive: true });
for (const entry of [
  "package.json",
  "ifaces.json",
  "icon.svg",
  "LICENSE",
  "skills",
  "workbenches",
]) {
  await cp(new URL(entry, camera), new URL(entry, installDir), {
    recursive: true,
  });
}
