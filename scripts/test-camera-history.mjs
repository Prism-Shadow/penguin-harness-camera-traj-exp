import assert from "node:assert/strict";
import { createServer } from "node:http";
import {
  cp,
  mkdir,
  mkdtemp,
  readFile,
  readdir,
  rm,
  writeFile,
} from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, extname, isAbsolute, join } from "node:path";
import { once } from "node:events";
import { fileURLToPath, pathToFileURL } from "node:url";
import { pipeline } from "node:stream/promises";
import { chromium } from "playwright-core";
import { rolldown } from "rolldown";

const source = process.env.CAMERA_TEST_PACKAGE
  ? join(process.env.CAMERA_TEST_PACKAGE, "workbenches", "camera-trajectory")
  : fileURLToPath(
      new URL(
        "../plugins/camera-trajectory/workbenches/camera-trajectory/",
        import.meta.url,
      ),
    );
const temp = await mkdtemp(join(tmpdir(), "camera-history-"));
const entry = join(temp, "entry.mjs");
const bundle = await rolldown({
  input: join(source, "index.ts"),
  platform: "node",
});
await bundle.write({ file: entry, format: "esm" });
await bundle.close();
await cp(join(source, "tools"), join(temp, "tools"), { recursive: true });
await cp(join(source, "runtime-recovery"), join(temp, "runtime-recovery"), {
  recursive: true,
});
const { default: plugin } = await import(pathToFileURL(entry));
let dispose;
const logs = [];
const storage = join(temp, "data");
const { api } = plugin.modules.Workbench.create({
  use: {
    host: {
      dataPaths: () => ({
        dataDir: storage,
        cacheDir: storage,
        stateDir: storage,
      }),
      log: (message) => logs.push(message),
    },
  },
  effect: (callback) => {
    dispose = callback;
  },
});

const mime = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".css": "text/css",
  ".json": "application/json",
  ".svg": "image/svg+xml",
};
const server = createServer(async (request, response) => {
  try {
    const url = new URL(request.url, "http://localhost");
    if (url.pathname.startsWith("/api/")) {
      const chunks = [];
      for await (const chunk of request) chunks.push(chunk);
      const bytes = Buffer.concat(chunks);
      const json =
        request.headers["content-type"]?.includes("application/json");
      const result = await api.main.handle({
        method: request.method,
        path: url.pathname.slice(4),
        query: Object.fromEntries(url.searchParams),
        headers: request.headers,
        body: json && bytes.length ? JSON.parse(bytes.toString("utf8")) : null,
        bytes: json ? undefined : bytes,
      });
      response.writeHead(
        result.status ?? 200,
        result.headers ?? { "content-type": "application/json" },
      );
      if (result.stream) await pipeline(result.stream, response);
      else
        response.end(
          result.bytes ??
            (typeof result.body === "string"
              ? result.body
              : JSON.stringify(result.body)),
        );
    } else if (url.pathname.startsWith("/ui/")) {
      const file = basename(url.pathname);
      response.setHeader("content-type", mime[extname(file)] ?? "text/plain");
      response.end(await readFile(join(source, "ui", file)));
    } else {
      response.writeHead(404).end();
    }
  } catch (error) {
    if (!response.headersSent)
      response.writeHead(500, { "content-type": "text/plain" });
    response.end(String(error));
  }
});
server.listen(0, "127.0.0.1");
await once(server, "listening");
const origin = "http://127.0.0.1:" + server.address().port;
let browser;
try {
  browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({
    locale: "zh-CN",
    acceptDownloads: true,
  });
  const page = await context.newPage();
  const crashes = [];
  page.on("pageerror", (error) => {
    crashes.push(error.message);
    console.error(error.message);
  });
  await page.goto(origin + "/ui/index.html");
  assert.equal(await page.getByLabel("地面标定").count(), 0);
  assert.equal(await page.getByLabel("相机内参 JSON").count(), 0);
  const id = "00000000-0000-4000-8000-000000000001";
  const dir = join(storage, "jobs", id);
  const intrinsics = {
    width: 16,
    height: 16,
    fx: 16,
    fy: 16,
    cx: 8,
    cy: 8,
    fps: 25,
  };
  const frames = [0, 1].map((frame) => ({
    frame,
    t: frame / 25,
    shot: 0,
    position: [0, -3, 1 + frame / 10],
    quaternion: [1, 0, 0, 0],
  }));
  const trajectory = {
    version: 1,
    fps: 25,
    subject_height_m: 1.74,
    intrinsics,
    coordinate_system: "blender_z_up_camera_to_subject_root_quaternion_wxyz",
    frames,
    diagnostics: {},
    primary_output: "world",
    world: {
      coordinate_system: "blender_z_up_camera_to_world_quaternion_wxyz",
      status: "observable",
      motion_state: "relative_scale",
      unit: "relative",
      scale_s: null,
      frame0_anchor: { frame: 0, origin: "initial_camera" },
      camera_valid: [true, true],
      camera_positions: [
        [0, 0, 0],
        [1, 0, 0],
      ],
      camera_quaternions: frames.map((f) => f.quaternion),
      subject_positions: null,
      diagnostics: {
        warnings: [],
        feature_band_counts: { upper: 10, middle: 10, lower: 10 },
        background_reprojection_px: {},
      },
    },
  };
  const job = {
    id,
    name: "Saved sequence",
    container: "png",
    frameCount: 2,
    createdAt: "2026-01-01T00:00:00Z",
    status: "completed",
    blends: { world: "absent", subject: "absent" },
    summary: {
      fps: 25,
      frames: 2,
      intrinsics,
      world_status: "observable",
      world_unit: "relative",
      subject_coverage: 0.75,
      background_residual_px: 0,
      rotation_high_frequency_deg2: 1.125,
    },
  };
  const historyButton = page.getByRole("button", {
    name: "历史任务",
    exact: true,
  });
  const drawer = page.getByRole("dialog", { name: "历史任务" });
  const showHistory = async () => {
    if (!(await drawer.isVisible())) await historyButton.click();
  };
  const selectJob = async (jobId) => {
    await showHistory();
    await drawer.locator(`[data-job-id="${jobId}"]`).click();
    await drawer.waitFor({ state: "hidden" });
  };
  const showExports = async () => {
    if (!(await page.locator(".camera-export[open]").count()))
      await page.locator(".camera-export > summary").click();
  };
  const showForm = async () => {
    if (!(await page.getByLabel("输入类型").isVisible()))
      await page.getByRole("button", { name: /新建任务/ }).click();
  };
  await page.getByLabel("输入类型").waitFor();
  const environment = page.locator(".camera-environment");
  const submit = page.getByRole("button", { name: "反求轨迹", exact: true });
  const recheck = environment.getByRole("button", { name: "重新检查" });
  const initial = await (
    await context.request.get(origin + "/api/environment")
  ).json();
  await environment.locator("li").first().waitFor({ state: "attached" });
  if (!(await recheck.isVisible()))
    await environment.locator("summary").click();
  async function checkAgain() {
    const result = page.waitForResponse((r) =>
      r.url().endsWith("/api/environment?refresh=1"),
    );
    await recheck.click();
    const report = await (await result).json();
    await page.waitForFunction(
      () =>
        !document.querySelector(
          ".camera-environment .camera-card-body > button",
        ).disabled,
    );
    return report;
  }
  assert.equal(
    (
      await context.request.post(origin + "/api/environment/install/unknown")
    ).status(),
    400,
  );
  assert.equal(
    (
      await context.request.post(origin + "/api/environment/install/tools")
    ).status(),
    409,
  );
  await rm(join(temp, "tools", "blender_export.py"));
  await writeFile(
    join(temp, "tools", "weights", "pelvis-heading.onnx.b64"),
    "damaged test weight",
  );
  const incomplete = await checkAgain();
  if (initial.checks.models.status === "ok")
    assert.equal(incomplete.checks.models.status, "error");
  assert.ok(incomplete.installable.includes("tools"));
  const recovery = join(temp, "runtime-recovery/0.part");
  await writeFile(recovery, "damaged test archive");
  await environment.getByRole("button", { name: "修复脚本和模型权重" }).click();
  await environment
    .getByText(/失败.*Damaged bundled recovery archive/)
    .waitFor();
  assert.equal(
    (await (await context.request.get(origin + "/api/environment")).json())
      .checks.exportScript.status,
    "error",
  );
  await cp(join(source, "runtime-recovery/0.part"), recovery);
  await environment.getByRole("button", { name: "修复脚本和模型权重" }).click();
  await environment
    .getByText("修复脚本和模型权重 · 已通过验证", { exact: true })
    .waitFor();
  const restored = await (
    await context.request.get(origin + "/api/environment")
  ).json();
  assert.equal(restored.checks.exportScript.status, "ok");
  assert.equal(restored.checks.models.status, initial.checks.models.status);
  assert.ok(!restored.installable.includes("tools"));
  const original = {
    PATH: process.env.PATH,
    PENGUIN_CAMERA_PYTHON: process.env.PENGUIN_CAMERA_PYTHON,
    PENGUIN_CAMERA_BLENDER: process.env.PENGUIN_CAMERA_BLENDER,
  };
  const missing = join(temp, "missing-executable");
  try {
    process.env.PENGUIN_CAMERA_PYTHON = missing;
    const noPython = await checkAgain();
    assert.equal(noPython.checks.python.status, "error");
    assert.equal(noPython.checks.models.status, "skipped");
    assert.equal(noPython.ready.blend, initial.ready.blend);
    assert.ok(await submit.isDisabled());
    assert.ok(
      await environment
        .getByRole("button", { name: "安装 Python 和反求依赖" })
        .isVisible(),
    );
    for (const route of ["videos?size=10&name=test.mp4", "sequences?count=2"]) {
      const refused = await context.request.post(origin + "/api/" + route);
      assert.equal(refused.status(), 503);
      assert.equal(
        (await refused.json()).error,
        "tracking_environment_unavailable",
      );
    }
    if (initial.ready.png && isAbsolute(initial.python.executable)) {
      process.env.PENGUIN_CAMERA_PYTHON = initial.python.executable;
      process.env.PENGUIN_CAMERA_BLENDER = missing;
      const noBlender = await checkAgain();
      assert.deepEqual(noBlender.ready, { ...initial.ready, blend: false });
      process.env.PATH = temp;
      const pngOnly = await checkAgain();
      assert.deepEqual(pngOnly.ready, {
        png: true,
        video: false,
        blend: false,
      });
      assert.equal(pngOnly.checks.ffprobe.status, "error");
      assert.ok(await submit.isDisabled());
      const refused = await context.request.post(
        origin + "/api/videos?size=10&name=test.mp4",
      );
      assert.equal(refused.status(), 503);
      await page.getByLabel("输入类型").selectOption("png");
      assert.ok(await submit.isEnabled());
      const allowed = await context.request.post(
        origin + "/api/sequences?count=2",
      );
      assert.equal(allowed.status(), 201);
      await context.request.delete(
        origin + "/api/sequences/" + (await allowed.json()).id,
      );
      await page.getByLabel("输入类型").selectOption("video");
    }
  } finally {
    for (const [key, value] of Object.entries(original)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
  const repaired = await checkAgain();
  assert.deepEqual(repaired.ready, initial.ready);
  assert.equal(await submit.isEnabled(), initial.ready.video);
  await environment.locator("summary").click();
  await showHistory();
  await drawer.getByText("暂无任务。", { exact: true }).waitFor();
  await page.keyboard.press("Escape");
  await page.getByText("进化记录", { exact: true }).click();
  const experiments = page.locator(".camera-evolution");
  const realChart = experiments.getByRole("group", {
    name: "各阶段综合分数",
  });
  await realChart.waitFor();
  const values = (plot) =>
    plot
      .locator("[data-score]")
      .evaluateAll((els) => els.map((el) => Number(el.dataset.score)));
  assert.deepEqual(
    await values(realChart),
    [
      0, 0, 0, 0, 0, 10, 10, 10, 10, 0, 0, 0, 0, 20, 30, 30, 40, 50, 60, 60, 60,
      60, 70, 80, 80, 80,
    ],
  );
  assert.equal(await experiments.getByRole("button").count(), 0);
  assert.equal(
    await realChart.locator(".evolution-chart-title").textContent(),
    "综合分数",
  );
  assert.match(
    await experiments.locator(".hint").innerText(),
    /26 个算法阶段.*10 个样本.*计 10 分，满分 100 分.*空心节点/,
  );
  assert.equal(
    await realChart.locator(".evolution-gain").last().textContent(),
    "80 分",
  );
  const line = realChart.locator("polyline");
  assert.equal(await line.count(), 1);
  assert.equal(
    await line.evaluate((el) => getComputedStyle(el).stroke),
    "rgb(17, 24, 39)",
  );
  assert.match(
    await experiments.getByRole("status").innerText(),
    /综合分数 80 \/ 100[\s\S]*8\/10[\s\S]*滑冰、弧坡/,
  );
  assert.deepEqual(
    await realChart
      .locator(".evolution-point.rejected")
      .evaluateAll((points) =>
        points.map((point) => Number(point.dataset.index) + 1),
      ),
    [2, 4, 10, 11],
  );
  await realChart.locator("[data-index='1']").focus();
  assert.match(
    await experiments.getByRole("status").innerText(),
    /未纳入默认求解器/,
  );
  await realChart.locator("[data-index='9']").focus();
  assert.match(
    await experiments.getByRole("status").innerText(),
    /综合分数 0 \/ 100[\s\S]*综合分数低于上一阶段/,
  );
  await page.setViewportSize({ width: 375, height: 850 });
  const scroll = experiments.locator(".evolution-scroll");
  assert.ok(
    await scroll.evaluate(
      (el) =>
        el.scrollWidth > el.clientWidth &&
        document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  assert.equal(await experiments.locator("img, select, details").count(), 0);
  assert.doesNotMatch(
    await experiments.textContent(),
    /历史 CPU 实验|真实用例重评|通过率|[%％]/,
  );
  assert.ok(
    await page.evaluate(() =>
      performance
        .getEntriesByType("resource")
        .every(
          (r) => !/evolution-replay\.json|pelvis-convergence\.svg/.test(r.name),
        ),
    ),
  );
  await page.setViewportSize({ width: 1180, height: 850 });
  await realChart.locator("[data-index]").last().click();
  assert.match(
    await experiments.getByRole("status").innerText(),
    /跟拍漂移修正/,
  );
  await page.getByText("进化记录", { exact: true }).click();
  for (const [method, route, status, error] of [
    ["POST", "jobs", 410, "solver_removed"],
    ["POST", "sequences", 400, "invalid_sequence"],
    ["PUT", "sequences/" + id + "/0", 404, "unknown_job"],
    ["POST", "sequences/" + id, 404, "unknown_job"],
  ]) {
    const result = await context.request.fetch(origin + "/api/" + route, {
      method,
    });
    assert.equal(result.status(), status);
    assert.equal((await result.json()).error, error);
  }
  assert.deepEqual(
    (await (await context.request.get(origin + "/api/jobs")).json()).jobs,
    [],
  );
  await mkdir(join(dir, "images"), { recursive: true });
  const png = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/1ZkAAAAASUVORK5CYII=",
    "base64",
  );
  for (const name of ["00000.png", "00001.png"])
    await writeFile(join(dir, "images", name), png);
  await writeFile(join(dir, "trajectory.json"), JSON.stringify(trajectory));
  await writeFile(join(dir, "job.json"), JSON.stringify(job));
  await selectJob(id);
  await page.getByRole("button", { name: "世界系", exact: true }).click();
  await page.getByRole("heading", { name: "相机在场景中的轨迹" }).waitFor();
  await page.locator(".camera-frame[data-frame='0']").waitFor();
  await page.getByRole("button", { name: "相机相对人物", exact: true }).click();
  const hipHeading = page.getByRole("heading", {
    name: "相机相对人物腰部的轨迹",
  });
  await hipHeading.waitFor();
  assert.match(await hipHeading.getAttribute("title"), /左右胯部的中点/);
  await page.locator("canvas.camera-3d").focus();
  await page.keyboard.press("ArrowRight");
  await page.locator(".camera-frame[data-frame='1']").waitFor();
  // Sequence playback is available by pointer as well as keyboard and restarts at the end.
  await page.getByRole("button", { name: "播放", exact: true }).click();
  await page.getByRole("button", { name: "播放", exact: true }).waitFor();
  assert.equal(
    await page.getByRole("slider", { name: "回放帧" }).inputValue(),
    "1",
  );
  for (const width of [1180, 851, 768, 375]) {
    await page.setViewportSize({ width, height: 850 });
    const boxes = await page.evaluate(() => {
      const rect = (selector) =>
        document.querySelector(selector).getBoundingClientRect();
      const player = rect(".camera-player"),
        graph = rect(".camera-3d");
      return {
        overflow: document.documentElement.scrollWidth - innerWidth,
        playerTop: player.top,
        graphTop: graph.top,
        graphLeft: graph.left,
        playerRight: player.right,
      };
    });
    assert.equal(boxes.overflow, 0);
    assert.ok(await page.getByRole("button", { name: /新建任务/ }).isVisible());
    if (width > 850) {
      assert.ok(Math.abs(boxes.playerTop - boxes.graphTop) <= 1);
      assert.ok(boxes.graphLeft - boxes.playerRight >= 16);
    } else {
      assert.ok(await page.locator(".camera-player").isVisible());
      assert.ok(await page.locator("canvas.camera-3d").isHidden());
      await page.getByRole("button", { name: "轨迹", exact: true }).click();
      assert.ok(await page.locator(".camera-player").isHidden());
      assert.ok(await page.locator("canvas.camera-3d").isVisible());
      await page.getByRole("button", { name: "俯视图", exact: true }).click();
      assert.equal(
        await page.locator(".camera-frame").getAttribute("data-frame"),
        "1",
      );
      await page.getByRole("button", { name: "上一帧" }).click();
      await page.locator('.camera-frame[data-frame="0"]').waitFor();
      await page.getByRole("button", { name: "3D 视图", exact: true }).click();
      await page.getByRole("button", { name: "原片", exact: true }).click();
      await page.getByRole("button", { name: "下一帧" }).click();
      await page.locator('.camera-frame[data-frame="1"]').waitFor();
      assert.ok(
        (await page.locator(".camera-player img").getAttribute("src")).endsWith(
          "index=1",
        ),
      );
    }
  }
  await page.setViewportSize({ width: 1280, height: 850 });
  const resultPanel = page.locator(".camera-result");
  const resultToggle = resultPanel.getByText("轨迹曲线与求解详情", {
    exact: true,
  });
  await resultToggle.click();
  const plot = resultPanel.getByRole("img", { name: "相机离人物腰部多远" });
  const elevationPlot = resultPanel.getByRole("img", {
    name: "机位在腰部上方还是下方",
  });
  const readings = resultPanel.locator(".camera-curve-reading");
  const metricCells = resultPanel.locator(".camera-metrics");
  assert.deepEqual(await metricCells.locator("dd").allTextContents(), [
    "—",
    "—",
    "0.00 px",
    "75%",
    "1.125 °²",
  ]);
  assert.ok(await resultPanel.locator(".camera-3d-help").isHidden());
  assert.equal(await page.locator(".camera-inspection > details").count(), 2);
  await plot.click({ position: { x: 8, y: 12 } });
  await page.locator('.camera-frame[data-frame="0"]').waitFor();
  await page
    .locator(".camera-3d-distance")
    .filter({ hasText: "3.16 m" })
    .waitFor();
  assert.deepEqual(await readings.allTextContents(), ["3.16 m", "上方 18.4°"]);
  await page.setViewportSize({ width: 375, height: 850 });
  const distanceBox = await plot.boundingBox();
  const elevationBox = await elevationPlot.boundingBox();
  assert.ok(elevationBox.y >= distanceBox.y + distanceBox.height);
  assert.equal(distanceBox.x, elevationBox.x);
  assert.equal(distanceBox.width, elevationBox.width);
  assert.equal(
    await page.evaluate(
      () => document.documentElement.scrollWidth - innerWidth,
    ),
    0,
  );
  await elevationPlot.click({
    position: { x: elevationBox.width - 30, y: 22 },
  });
  await page.locator('.camera-frame[data-frame="1"]').waitFor();
  assert.deepEqual(await readings.allTextContents(), ["3.20 m", "上方 20.1°"]);
  await elevationPlot.focus();
  await page.keyboard.press("ArrowLeft");
  await page.locator('.camera-frame[data-frame="0"]').waitFor();
  await page.setViewportSize({ width: 1280, height: 850 });
  await page.getByRole("button", { name: "世界系", exact: true }).click();
  await resultPanel.getByRole("img", { name: "机位距起点多远" }).waitFor();
  assert.deepEqual(await readings.allTextContents(), ["0.00 相对单位", "—"]);
  await page.getByRole("button", { name: "相机相对人物", exact: true }).click();
  await resultToggle.click();
  assert.ok(await plot.isHidden());
  await showExports();
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.locator('a[href$="/trajectory?download=1"]').click(),
  ]);
  assert.deepEqual(
    JSON.parse(await readFile(await download.path(), "utf8")),
    trajectory,
  );
  const script = await context.request.get(
    origin + "/api/jobs/" + id + "/script",
  );
  assert.equal(script.status(), 200);
  assert.equal(
    await script.text(),
    await readFile(join(source, "tools/blender_export.py"), "utf8"),
  );
  const env = await (
    await context.request.get(origin + "/api/environment")
  ).json();
  if (env.ready.blend) {
    for (const mode of ["world", "subject"]) {
      const path = "/api/jobs/" + id + "/blend?mode=" + mode;
      assert.equal((await context.request.post(origin + path)).status(), 202);
      const link = page.locator('a[href$="/blend?mode=' + mode + '"]');
      await link.waitFor({ timeout: 45000 });
      const blend = await context.request.get(origin + path);
      assert.equal(blend.status(), 200);
      assert.ok((await blend.body()).length > 0);
    }
  }
  // Ground-only history can receive a pelvis result while the user keeps the job open.
  const fixedId = "00000000-0000-4000-8000-000000000004";
  const fixedDir = join(storage, "jobs", fixedId);
  await mkdir(join(fixedDir, "images"), { recursive: true });
  for (const name of ["00000.png", "00001.png"])
    await writeFile(join(fixedDir, "images", name), png);
  const fixedJob = {
    ...job,
    id: fixedId,
    name: "Saved floor",
    variant: "fixed_ground",
    summary: {
      ...job.summary,
      primary_output: "fixed_ground",
      pose_coverage: 0,
      background_residual_px: null,
      rotation_high_frequency_deg2: null,
    },
    subjectExport: "absent",
  };
  await writeFile(join(fixedDir, "job.json"), JSON.stringify(fixedJob));
  const floorRequests = [];
  const recordFloorRequests = (req) => {
    if (
      req.url().includes(fixedId) &&
      /\/(subject|trajectory)$/.test(req.url())
    )
      floorRequests.push(req.url().split("/").pop());
  };
  page.on("request", recordFloorRequests);
  await selectJob(fixedId);
  await page
    .getByText("在文件名旁补算相机相对腰部的轨迹后即可回放。")
    .waitFor();
  await showExports();
  const exportControls = page
    .locator(".camera-export-menu")
    .locator("a, button");
  assert.deepEqual(await exportControls.allTextContents(), ["Blender 脚本"]);
  assert.ok(await page.getByRole("group", { name: "坐标系" }).isHidden());
  assert.ok(await page.locator("canvas.camera-3d").isHidden());
  assert.deepEqual(floorRequests, []);
  await resultToggle.click();
  assert.ok(await plot.isHidden());
  assert.deepEqual(await metricCells.locator("dt").allTextContents(), [
    "地面求解每帧 CPU",
    "PNG 到地面 JSON 每帧耗时",
    "背景模型残差",
    "地面位姿覆盖",
    "旋转高频能量",
  ]);
  assert.deepEqual(await metricCells.locator("dd").allTextContents(), [
    "—",
    "—",
    "—",
    "0%",
    "—",
  ]);
  await resultToggle.click();
  await writeFile(
    join(fixedDir, "subject-trajectory.json"),
    JSON.stringify({
      frames: [frames[0], { ...frames[1], position: null, quaternion: null }],
      fps: 25,
      primary_output: "subject_relative",
    }),
  );
  await writeFile(
    join(fixedDir, "job.json"),
    JSON.stringify({
      ...fixedJob,
      subjectExport: "available",
      blends: { ...fixedJob.blends, world: "available" },
    }),
  );
  await page.getByRole("heading", { name: "相机相对人物腰部的轨迹" }).waitFor();
  await showExports();
  await page.getByRole("link", { name: "相机相对人物腰部 JSON" }).waitFor();
  assert.deepEqual(await exportControls.allTextContents(), [
    "相机相对人物腰部 JSON",
    "生成相机相对人物 .blend",
    "Blender 脚本",
  ]);
  await page
    .locator(".camera-3d-distance")
    .filter({ hasText: "3.16 m" })
    .waitFor();
  await page.getByRole("button", { name: "俯视图", exact: true }).click();
  assert.ok(await page.getByLabel("相机轨迹俯视图").isVisible());
  await page.getByRole("button", { name: "3D 视图", exact: true }).click();
  assert.ok(await page.locator(".camera-world-check").isHidden());
  assert.ok(
    await page
      .getByRole("button", { name: "固定地面系", exact: true })
      .isHidden(),
  );
  await resultToggle.click();
  await elevationPlot.click({
    position: { x: (await elevationPlot.boundingBox()).width - 24, y: 22 },
  });
  await page.locator('.camera-frame[data-frame="1"]').waitFor();
  assert.deepEqual(await readings.allTextContents(), [
    "本帧位姿缺测",
    "本帧位姿缺测",
  ]);
  await resultToggle.click();
  assert.deepEqual(floorRequests, ["subject"]);
  page.off("request", recordFloorRequests);
  await selectJob(id);
  assert.equal(
    (await context.request.delete(origin + "/api/jobs/" + fixedId)).status(),
    200,
  );
  if (process.env.CAMERA_TEST_SEQUENCE) {
    const sequence = process.env.CAMERA_TEST_SEQUENCE;
    const images = join(sequence, "images");
    const paths = (await readdir(images))
      .filter((name) => name.endsWith(".png"))
      .map((name) => join(images, name));
    const params = JSON.parse(
      await readFile(join(sequence, "intrinsics.json"), "utf8"),
    );
    const frame = await readFile(paths[0]);
    const client = context.request;
    async function uploadPair(name, data) {
      const result = await client.post(
        origin + "/api/sequences?count=2&name=" + name,
        { data: params },
      );
      assert.equal(result.status(), 201);
      const { id } = await result.json();
      const endpoint = origin + "/api/sequences/" + id;
      assert.equal((await client.post(endpoint)).status(), 400);
      for (let i = 0; i < 2; i++) {
        assert.equal(
          (
            await client.put(endpoint + "/" + i, {
              headers: { "content-type": "image/png" },
              data,
            })
          ).status(),
          200,
        );
      }
      assert.equal((await client.post(endpoint)).status(), 202);
      return origin + "/api/jobs/" + id;
    }
    async function waitStatus(endpoint, expected) {
      const deadline = Date.now() + 15000;
      while (Date.now() < deadline) {
        const job = await (await client.get(endpoint)).json();
        if (job.status === expected) return job;
        await new Promise((resolve) => setTimeout(resolve, 75));
      }
      throw new Error("Missing job status " + expected);
    }
    const cancelled = await uploadPair("cancel-retry", frame);
    assert.equal((await client.delete(cancelled)).status(), 409);
    assert.equal((await client.post(cancelled + "/cancel")).status(), 202);
    await waitStatus(cancelled, "cancelled");
    assert.equal((await client.post(cancelled + "/retry")).status(), 202);
    const completed = await waitStatus(cancelled, "completed");
    assert.equal(completed.variant, "fixed_ground");
    assert.equal(completed.summary.intrinsics.estimated, false);
    assert.equal(completed.summary.intrinsics.fx, params.fx);
    assert.equal(completed.subjectExport, "available");

    // Saved 0.9.2 jobs still retry in their original pelvis-only frame.
    const pelvisId = "00000000-0000-4000-8000-000000000003";
    const pelvisDir = join(storage, "jobs", pelvisId);
    await mkdir(join(pelvisDir, "images"), { recursive: true });
    for (const name of ["00000.png", "00001.png"]) {
      await writeFile(join(pelvisDir, "images", name), frame);
    }
    await writeFile(join(pelvisDir, "intrinsics.json"), JSON.stringify(params));
    await writeFile(
      join(pelvisDir, "job.json"),
      JSON.stringify({
        ...completed,
        id: pelvisId,
        name: "Saved pelvis-only job",
        variant: "subject_relative",
        status: "cancelled",
        summary: undefined,
        subjectExport: undefined,
      }),
    );
    const pelvisJob = origin + "/api/jobs/" + pelvisId;
    assert.equal((await client.post(pelvisJob + "/retry")).status(), 202);
    const retried = await waitStatus(pelvisJob, "completed");
    assert.equal(retried.summary.primary_output, "subject_relative");
    assert.equal(retried.subjectExport, undefined);
    assert.deepEqual(
      await (await client.get(pelvisJob + "/subject")).body(),
      await (await client.get(pelvisJob + "/trajectory")).body(),
    );

    const partial = await uploadPair("cancel-pelvis", frame);
    await waitStatus(partial, "estimating_pelvis");
    const groundResponse = await client.get(partial + "/trajectory");
    assert.equal(groundResponse.status(), 200);
    const groundBytes = await groundResponse.body();
    assert.equal((await client.post(partial + "/cancel")).status(), 202);
    const retained = await waitStatus(partial, "completed");
    assert.equal(retained.subjectExport, "failed");
    assert.equal(retained.subjectFailure.detail, "job_cancelled");
    assert.deepEqual(
      await (await client.get(partial + "/trajectory")).body(),
      groundBytes,
    );
    const broken = await uploadPair("damaged-png", frame.subarray(0, 24));
    const failed = await waitStatus(broken, "failed");
    assert.equal(failed.failure.stage, "tracking");
    const uncalibrated = await client.post(origin + "/api/sequences?count=2");
    assert.equal(uncalibrated.status(), 201);
    const inferredUrl =
      origin + "/api/sequences/" + (await uncalibrated.json()).id;
    const putFrame = (i, data) =>
      client.put(inferredUrl + "/" + i, {
        headers: { "content-type": "image/png" },
        data,
      });
    const invalidSize = Buffer.from(frame);
    invalidSize.writeUInt32BE(0, 16);
    assert.equal((await putFrame(0, invalidSize)).status(), 400);
    assert.equal((await putFrame(0, frame)).status(), 200);
    const mismatched = Buffer.from(frame);
    mismatched.writeUInt32BE(params.width + 1, 16);
    assert.equal((await putFrame(1, mismatched)).status(), 400);
    assert.equal((await putFrame(1, frame)).status(), 200);
    assert.equal((await client.delete(inferredUrl)).status(), 200);
    await showForm();
    await page.getByLabel("输入类型").selectOption("png");
    assert.equal(await page.getByLabel("地面标定").count(), 0);
    assert.equal(await page.getByLabel("相机内参 JSON").count(), 0);
    await page.getByLabel("PNG 序列帧").setInputFiles(paths);
    await page.getByRole("button", { name: "反求轨迹", exact: true }).click();
    await page.waitForFunction(
      () =>
        document.querySelector(".camera-status")?.textContent === "已完成" &&
        document
          .querySelector(".camera-caption")
          ?.textContent.includes("00000.png"),
      undefined,
      { timeout: 180_000 },
    );
    await showExports();
    const relative = page.locator('a[href$="/subject?download=1"]');
    await relative.waitFor({ timeout: 60000 });
    const pelvisUrl = await relative.evaluate((a) => a.href);
    const actual = await (
      await client.get(new URL("trajectory", pelvisUrl).href)
    ).json();
    assert.equal(actual.frames.length, paths.length);
    const focal =
      Math.max(params.width, params.height) / (2 * Math.tan(Math.PI / 6));
    assert.deepEqual(actual.intrinsics, {
      ...params,
      fx: focal,
      fy: focal,
      cx: params.width / 2,
      cy: params.height / 2,
      fps: 25,
      estimated: true,
    });
    assert.equal(actual.primary_output, "fixed_ground");
    assert.equal(
      actual.coordinate_system,
      "blender_z_up_camera_to_ground_quaternion_wxyz",
    );
    assert.equal(actual.world.camera_valid.length, paths.length);
    assert.equal(
      await page
        .getByRole("button", {
          name: /生成相机相对人物腰部 JSON|补算相机相对腰部的轨迹/,
        })
        .count(),
      0,
    );
    const subject = await (await client.get(pelvisUrl)).json();
    assert.equal(subject.diagnostics.variant, "anatomical");
    await page
      .getByRole("heading", { name: "相机相对人物腰部的轨迹" })
      .waitFor();
    const distance =
      Math.hypot(...subject.frames[0].position).toFixed(2) + " m";
    await page
      .locator(".camera-3d-distance")
      .filter({ hasText: distance })
      .waitFor();
    assert.ok(await page.getByRole("group", { name: "坐标系" }).isHidden());
    assert.ok(
      subject.frames.every(
        (frame) =>
          Number.isFinite(frame.head_heading_support) &&
          Number.isFinite(frame.head_heading_adjustment_deg),
      ),
    );
    assert.ok(
      subject.frames.every(
        (frame) => typeof frame.occlusion_recovery === "string",
      ),
    );
    assert.ok(
      subject.frames.every(
        (frame) => typeof frame.occlusion_bridged === "boolean",
      ),
    );
    assert.equal(
      subject.coordinate_system,
      "blender_z_up_camera_to_subject_root_quaternion_wxyz",
    );
    if (env.ready.blend) {
      await page
        .getByRole("button", { name: "生成相机相对人物 .blend" })
        .click();
      await page
        .locator('a[href$="/blend?mode=subject"]')
        .waitFor({ timeout: 45000 });
    }
  }
  if (process.env.CAMERA_TEST_VIDEO) {
    const video = process.env.CAMERA_TEST_VIDEO;
    await showForm();
    await page.getByLabel("输入类型").selectOption("video");
    await page.getByLabel("视频文件").setInputFiles(video);
    await page.getByRole("button", { name: "反求轨迹", exact: true }).click();
    await page.waitForFunction(
      (name) =>
        document.querySelector(".camera-caption")?.textContent.includes(name) &&
        document.querySelector(".camera-status")?.textContent === "已完成" &&
        document.querySelector('a[href$="/subject?download=1"]') != null,
      basename(video),
      { timeout: 180_000 },
    );
    await showExports();
    const pelvisLink = page.locator('a[href$="/subject?download=1"]');
    await pelvisLink.waitFor();
    const pelvisUrl = await pelvisLink.evaluate((a) => a.href);
    const pelvis = await (await context.request.get(pelvisUrl)).json();
    const data = await (
      await context.request.get(new URL("trajectory", pelvisUrl).href)
    ).json();
    assert.equal(pelvis.primary_output, "subject_relative");
    assert.equal(pelvis.frames.length, data.frames.length);
    assert.equal(data.diagnostics.variant, "fixed_ground");
    assert.equal(data.fps, 25);
    assert.equal(data.intrinsics.estimated, true);
    assert.ok(data.frames.length >= 2);
    const videoPlayer = page.locator("video");
    assert.ok(await videoPlayer.isVisible());
    assert.ok(await page.getByRole("slider", { name: "回放帧" }).isVisible());
    await page.getByRole("button", { name: "下一帧" }).click();
    await page.locator('.camera-frame[data-frame="1"]').waitFor();
    assert.ok(
      Math.abs(
        (await videoPlayer.evaluate((v) => v.currentTime)) - 1 / data.fps,
      ) < 0.001,
    );
    await page.getByRole("button", { name: "播放", exact: true }).click();
    await page.waitForFunction(
      () =>
        document.querySelector("video").currentTime > 0 &&
        Number(document.querySelector(".camera-frame").dataset.frame) > 0,
    );
    await videoPlayer.evaluate((v) => {
      v.pause();
      v.currentTime = 0;
    });
    await page.locator(".camera-frame[data-frame='0']").waitFor();
    // Simulate a source that the browser cannot decode. The job already has extracted frames.
    const videoUrl = await videoPlayer.evaluate((v) => v.src);
    const videoJob = page.locator(
      ".camera-history button[aria-pressed='true']",
    );
    const videoId = await videoJob.getAttribute("data-job-id");
    await page.route(videoUrl, (route) =>
      route.fulfill({ contentType: "video/mp4", body: "unsupported media" }),
    );
    await selectJob(id);
    await selectJob(videoId);
    const slider = page.getByRole("slider", { name: "回放帧" });
    await page.locator(".camera-player img").waitFor();
    await slider.waitFor();
    assert.equal(
      await slider.getAttribute("max"),
      String(data.frames.length - 1),
    );
    await page.getByRole("button", { name: "播放", exact: true }).click();
    await page.waitForFunction(
      () => Number(document.querySelector(".camera-frame").dataset.frame) > 0,
    );
    if (data.frames.length > 10)
      await page.getByRole("button", { name: "暂停", exact: true }).click();
    assert.ok(await videoPlayer.isHidden());
    await resultToggle.click();
    await plot.waitFor();
    await resultPanel
      .getByText(
        data.world.status === "observable"
          ? "地面已定位（相对单位） · 估计内参"
          : "地面未定位 · 估计内参",
        { exact: true },
      )
      .waitFor();
  }
  // All tasks in this test live under the temporary workbench data root.
  const otherId = "00000000-0000-4000-8000-000000000002";
  const otherDir = join(storage, "jobs", otherId);
  await mkdir(otherDir);
  await writeFile(
    join(otherDir, "job.json"),
    JSON.stringify({
      ...job,
      id: otherId,
      name: "Failed test",
      status: "failed",
      summary: undefined,
    }),
  );
  await writeFile(join(otherDir, "input.mp4"), "fixture");
  const openJob = page.locator(`[data-job-id="${id}"]`);
  const rowFor = (jobId) =>
    page.locator(".camera-history li").filter({
      has: page.locator(`[data-job-id="${jobId}"]`),
    });
  await selectJob(id);
  await showHistory();
  await rowFor(otherId).locator("summary").click();
  const removeOther = rowFor(otherId).getByRole("button", {
    name: "删除",
    exact: true,
  });
  await removeOther.click();
  const dialog = page.locator("dialog.confirm");
  await dialog.getByText(/Failed test/).waitFor();
  await dialog.getByRole("button", { name: "取消", exact: true }).click();
  assert.equal(
    (await context.request.get(origin + "/api/jobs/" + otherId)).status(),
    200,
  );
  await removeOther.click();
  await dialog.getByRole("button", { name: "删除任务", exact: true }).click();
  await rowFor(otherId).waitFor({ state: "detached" });
  assert.equal(await openJob.getAttribute("aria-pressed"), "true");
  assert.ok(!(await readdir(join(storage, "jobs"))).includes(otherId));
  assert.equal(
    (await context.request.get(origin + "/api/jobs/" + otherId)).status(),
    404,
  );
  assert.equal(
    (
      await context.request.delete(origin + "/api/jobs/" + id + "/trajectory")
    ).status(),
    405,
  );
  await rowFor(id).locator("summary").click();
  await rowFor(id).getByRole("button", { name: "删除", exact: true }).click();
  await dialog.getByRole("button", { name: "删除任务", exact: true }).click();
  await openJob.waitFor({ state: "detached" });
  assert.equal(
    (
      await context.request.get(origin + "/api/jobs/" + id + "/trajectory")
    ).status(),
    404,
  );
  assert.ok(!(await readdir(join(storage, "jobs"))).includes(id));
  const remaining = (
    await (await context.request.get(origin + "/api/jobs")).json()
  ).jobs;
  await page.reload();
  await showHistory();
  if (remaining.length) {
    await page
      .locator(`[data-job-id="${remaining[0].id}"][aria-pressed="true"]`)
      .waitFor();
  } else {
    await page.getByText("暂无任务。", { exact: true }).waitFor();
    await page.keyboard.press("Escape");
    await page.getByLabel("输入类型").waitFor();
    assert.equal(
      await page.locator('a[href$="/trajectory?download=1"]').count(),
      0,
    );
  }
  assert.deepEqual(crashes, []);
  console.log(
    "Camera job routes, history playback and export downloads verified.",
  );
} catch (error) {
  console.error(logs.join("\n"));
  throw error;
} finally {
  await browser?.close();
  dispose?.();
  await new Promise((resolve) => server.close(resolve));
  await rm(temp, { recursive: true, force: true });
}
