import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";

const components = ["A", "W", "R", "E"] as const;
type Component = (typeof components)[number];
type Levels = Record<Component, number>;
type Point = {
  kind: "round" | "world" | "robustness" | "product";
  date: string;
  total: number | null;
  measured?: Partial<Levels>;
  capability?: Levels;
  retreat_reason?: string | null;
};
type Round = Point & {
  round: number;
  label: string;
  hypothesis: string;
  phase: "m4" | "precision" | "generalization" | "frozen";
  method: string;
  reason: string;
  change: string;
  fold: string;
  relative_baseline: number;
  relative_score: number | null;
  parent_variant: string | null;
  parent_commit: string | null;
  candidate_variant: string;
  parent_score: number | null;
  parent_metrics: Record<"ATE" | "RotErr" | "RPE" | "latency", number> | null;
  candidate_score: number;
  ATE: number;
  RotErr: number;
  RPE: number;
  latency: number;
  decision: "保留" | "淘汰" | "验收";
  commit: string;
  split: string;
  clips: number;
};

const local = (path: string) =>
  fileURLToPath(new URL(path, import.meta.url).href);

const history = JSON.parse(
  readFileSync(local("../docs/evolution.json"), "utf8"),
) as {
  weights: Levels;
  timeline: Array<Point | Round>;
};

it("matches every evolution number to the parent and candidate scoreboard records", () => {
  const snapshot = readFileSync(local("./fixtures/scoreboard.csv"), "utf8");
  const workspace = local("../../../../runs/scoreboard.csv");
  if (existsSync(workspace)) {
    expect(readFileSync(workspace, "utf8").replaceAll("\r\n", "\n")).toBe(
      snapshot.replaceAll("\r\n", "\n"),
    );
  }
  const [header, ...lines] = snapshot.trimEnd().split(/\r?\n/);
  const fields = header.split(",");
  const scores = lines.map((line) =>
    Object.fromEntries(
      line.split(",").map((value, index) => [fields[index], value]),
    ),
  );
  const rounds = history.timeline
    .filter((point): point is Round => point.kind === "round")
    .sort((a, b) => a.round - b.round);
  expect(rounds.filter(({ phase }) => phase === "m4")).toHaveLength(5);
  expect(rounds.filter(({ phase }) => phase === "precision")).toHaveLength(5);
  expect(
    rounds.filter(({ phase }) => phase === "generalization").length,
  ).toBeGreaterThanOrEqual(5);
  expect(
    rounds.filter(
      ({ phase, split }) => phase === "frozen" && split === "holdout-v4",
    ),
  ).toHaveLength(2);
  expect(
    rounds
      .filter(({ phase }) => phase === "frozen")
      .every(
        ({ split, decision }) =>
          split.startsWith("holdout") && decision === "验收",
      ),
  ).toBe(true);

  expect(
    rounds
      .filter(
        ({ phase, split }) => phase === "frozen" && split === "holdout-v5",
      )
      .map(({ candidate_variant }) => candidate_variant),
  ).toEqual(["candidate/views-review", "candidate/movie"]);

  const baselines = new Map<string, number>();
  for (const [index, round] of rounds.entries()) {
    expect(round.round).toBe(index + 1);
    expect(round.hypothesis).not.toBe("");
    const lookup = (variant: string, commit: string) => {
      const matches = scores.filter(
        (row) =>
          row.variant === variant &&
          row.git_sha === commit &&
          row.split === round.split &&
          Number(row.clips) === round.clips,
      );
      expect(matches, round.label).toHaveLength(1);
      return matches[0];
    };
    const candidate = lookup(round.candidate_variant, round.commit);
    expect(round.date).toBe(candidate.date);
    expect(round.candidate_score).toBeCloseTo(Number(candidate.score), 10);
    const score =
      100 / (round.ATE + 0.001) +
      10 / (round.RotErr + 0.001) +
      10 / (round.RPE + 0.001) -
      Math.log(round.latency);
    expect(round.candidate_score).toBeCloseTo(score, 10);
    expect(round.method).not.toBe("");
    expect(round.change).not.toBe("");
    const entry =
      round.phase === "frozen"
        ? round.candidate_variant.split("/").at(-1)
        : null;
    const fold = [round.split, round.clips, entry].filter(Boolean).join("/");
    expect(round.fold).toBe(fold);
    if (!baselines.has(fold)) {
      baselines.set(fold, round.parent_score ?? Number(candidate.score));
    }
    const baseline = baselines.get(fold)!;
    expect(round.relative_baseline).toBeCloseTo(baseline, 10);
    if (baseline !== 0) {
      expect(round.relative_score).toBeCloseTo(
        1 + (Number(candidate.score) - baseline) / Math.abs(baseline),
        10,
      );
    } else {
      expect(round.relative_score).toBe(
        Number(candidate.score) === 0 ? 1 : null,
      );
    }
    if (round.parent_variant && round.parent_commit) {
      const parent = lookup(round.parent_variant, round.parent_commit);
      expect(round.parent_score).toBeCloseTo(Number(parent.score), 10);
      for (const key of ["ATE", "RotErr", "RPE", "latency"] as const)
        expect(round.parent_metrics?.[key]).toBe(Number(parent[key]));
    } else expect(round.phase).toBe("frozen");
    for (const key of ["ATE", "RotErr", "RPE", "latency"] as const) {
      expect(round[key], `${round.label} ${key}`).toBe(Number(candidate[key]));
    }
    if (round.decision === "淘汰") expect(round.reason).not.toBe("");
  }
});

it("combines evidenced components in order and explains discarded regressions", () => {
  const checks = JSON.parse(
    readFileSync(local("./fixtures/capability-evidence.json"), "utf8"),
  );
  const workspace = local("../../../../runs/capability-evidence.json");
  if (existsSync(workspace))
    expect(JSON.parse(readFileSync(workspace, "utf8"))).toEqual(checks);
  expect(history.weights).toEqual({ A: 45, W: 20, R: 20, E: 15 });
  const baselines = new Map<string, NonNullable<Round["parent_metrics"]>>();
  const kept = { A: 0, W: 0, R: 0, E: 0 };
  let previous = 0;
  let time = 0;
  for (const point of history.timeline) {
    const date = Date.parse(point.date);
    expect(date).toBeGreaterThanOrEqual(time);
    time = date;
    if (point.kind === "product") {
      expect(point.total).toBeNull();
      expect(point.measured).toBeUndefined();
      continue;
    }
    let rejected = false;
    const measured: Partial<Levels> = {};
    if (point.kind === "round") {
      const row = point as Round;
      rejected = row.decision === "淘汰";
      if (rejected) expect(point.retreat_reason).toBeTruthy();
      measured.E = Math.min(1, 20 / row.latency);
      if (row.parent_metrics) {
        if (!baselines.has(row.fold))
          baselines.set(row.fold, row.parent_metrics);
        const baseline = baselines.get(row.fold)!;
        measured.A = Math.min(
          1,
          Math.max(
            0,
            (["ATE", "RotErr", "RPE"] as const)
              .map(
                (key) =>
                  (baseline[key] - row[key]) / Math.max(0.001, baseline[key]),
              )
              .reduce((sum, value) => sum + value, 0) / 3,
          ),
        );
      }
    } else if (point.kind === "world") {
      const w = checks.world;
      // The frozen fixture records the report's path at evaluation time.
      const evidence = w.evidence.replace(
        "docs/",
        "docs/archive/legacy-solver/",
      );
      expect(point).toMatchObject({ ...w, evidence });
      expect(existsSync(local(`../${evidence}`))).toBe(true);
      measured.W =
        w.output && w.confidence_levels && w.film_comparison
          ? 1
          : w.output && w.synthetic
            ? 0.5
            : 0;
    } else {
      expect(point).toMatchObject(checks.robustness);
      const { gray, occlusion, low_texture } = checks.robustness;
      const passed = low_texture.clips.filter(
        (clip: { frames: number; ATE: number; RotErr: number }) =>
          clip.frames >= 2 &&
          clip.ATE <= low_texture.max_ate_cm &&
          clip.RotErr <= low_texture.max_rotation_deg,
      ).length;
      measured.R =
        (1 -
          gray.missed / gray.total +
          1 -
          occlusion.false_visible / occlusion.total +
          passed / low_texture.clips.length) /
        3;
    }
    expect(Object.keys(point.measured ?? {}).sort()).toEqual(
      Object.keys(measured).sort(),
    );
    for (const k of components)
      if (measured[k] !== undefined)
        expect(point.measured?.[k]).toBeCloseTo(measured[k], 10);
    if (!rejected)
      for (const k of components) kept[k] = Math.max(kept[k], measured[k] ?? 0);
    for (const k of components)
      expect(point.capability?.[k]).toBeCloseTo(kept[k], 10);
    const total = components.reduce(
      (sum, k) => sum + history.weights[k] * kept[k],
      0,
    );
    expect(point.total).toBeCloseTo(total, 10);
    expect(total).toBeLessThanOrEqual(100);
    expect(total >= previous || Boolean(point.retreat_reason)).toBe(true);
    previous = total;
  }
  expect(
    history.timeline.filter((point) => point.kind === "product"),
  ).toHaveLength(3);
});
