import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rename, rm } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import "./workbench-desk/build.mjs";

const root = fileURLToPath(new URL("../", import.meta.url));
const destination = path.join(root, "dist");
await mkdir(destination, { recursive: true });
const temporary = await mkdtemp(path.join(destination, ".pack-"));
const npmCli =
  process.env.npm_execpath ??
  (process.platform === "win32"
    ? path.join(
        path.dirname(process.execPath),
        "node_modules/npm/bin/npm-cli.js",
      )
    : undefined);
try {
  const [pack] = JSON.parse(
    execFileSync(
      npmCli ? process.execPath : "npm",
      [
        ...(npmCli ? [npmCli] : []),
        "pack",
        "--ignore-scripts",
        "--json",
        "--pack-destination",
        temporary,
      ],
      { cwd: root, encoding: "utf8" },
    ),
  );
  const files = new Set(pack.files.map((file) => file.path));
  if (!files.has("ifaces.json")) throw new Error("Missing ifaces.json");
  const table = JSON.parse(
    await readFile(path.join(root, "ifaces.json"), "utf8"),
  );
  for (const module of Object.values(table.modules)) {
    for (const workbench of module.contributes?.[
      "PluginLibraryModule.workbenches"
    ] ?? []) {
      for (const entry of ["package.json", "index.ts"]) {
        if (!files.has(workbench.path + "/" + entry))
          throw new Error("Missing " + workbench.path + "/" + entry);
      }
    }
  }
  const tarball = path.join(temporary, pack.filename);
  const integrity =
    "sha512-" +
    createHash("sha512")
      .update(await readFile(tarball))
      .digest("base64");
  if (pack.integrity !== integrity) throw new Error("Package digest mismatch");
  const file = path.join(destination, `camera-trajectory-${pack.version}.tgz`);
  await rename(tarball, file);
  console.log(
    JSON.stringify({ name: pack.name, version: pack.version, file, integrity }),
  );
} finally {
  await rm(temporary, { recursive: true, force: true });
}
