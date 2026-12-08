import { node, t } from "./desk-kit.js";

const svg = (tag, props, ...children) => {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(props)) el.setAttribute(key, value);
  el.append(...children);
  return el;
};
function chartAxes({
  width,
  height,
  left,
  right,
  top,
  bottom,
  maximum,
  name,
  title,
}) {
  const y = (score) => bottom - (score / maximum) * (bottom - top);
  const chart = svg("svg", {
    viewBox: [0, 0, width, height].join(" "),
    width,
    height,
    class: "evolution-chart",
    role: "group",
    "aria-label": name,
  });
  chart.append(
    svg("text", { x: left, y: 20, class: "evolution-chart-title" }, title),
  );
  for (let mark = 0; mark <= maximum; mark += 20) {
    chart.append(
      svg("line", {
        x1: left,
        x2: right,
        y1: y(mark),
        y2: y(mark),
        class: "evolution-grid",
      }),
      svg(
        "text",
        { x: left - 7, y: y(mark) + 4, "text-anchor": "end" },
        String(mark),
      ),
    );
  }
  return { chart, y };
}

function chartPoint(cx, cy, value, parts, status, radius, detail) {
  const group = svg(
    "g",
    {
      class: "evolution-point " + status,
      tabindex: 0,
      role: "img",
      "aria-label": parts,
      "data-score": value,
    },
    svg("title", {}, parts),
    svg("circle", { cx, cy, r: 13, class: "evolution-hit" }),
    svg("circle", { cx, cy, r: radius, class: "evolution-marker" }),
  );
  for (const event of ["pointerenter", "focus", "click"])
    group.addEventListener(event, () => {
      detail.textContent = parts;
    });
  return group;
}

const clipNames = {
  skate: "滑板",
  parkour: "跑酷",
  ice: "滑冰",
  bowl: "弧坡",
  stairs: "楼梯",
  pillar: "立柱",
  forest: "森林",
  plaza: "广场",
  swing: "秋千",
  pier: "码头",
};

function realReview({ clips, stages }) {
  const total = clips.length;
  const maximum = 100;
  const scoreTitle = t("Overall score", "综合分数");
  const points = stages.map((stage, index) => {
    const passed = total - stage.missed.length;
    const value = (maximum * passed) / total;
    const label = t(stage.labelEn, stage.label);
    const drop =
      index > 0 && stage.missed.length > stages[index - 1].missed.length;
    const detail = [
      t("Stage ", "阶段 ") + (index + 1) + " · " + label,
      scoreTitle + " " + value + " / " + maximum,
      t("Samples passing all applicable checks", "通过全部适用检查的样本") +
        " " +
        passed +
        "/" +
        total,
      stage.missed.length &&
        t("Samples below threshold · ", "未通过样本 · ") +
          stage.missed
            .map((id) => t(id, clipNames[id] ?? id))
            .join(t(", ", "、")),
      stage.rejected &&
        t(
          "Historical trial left out of the default solver",
          "该候选在当时未纳入默认求解器",
        ),
      drop && t("Score below the previous stage", "综合分数低于上一阶段"),
    ]
      .filter(Boolean)
      .join("\n");
    return { value, label, detail, rejected: stage.rejected || drop };
  });
  return {
    name: t("Overall score by stage", "各阶段综合分数"),
    title: scoreTitle,
    scope: t(
      `The curve shows overall scores for ${stages.length} algorithm stages evaluated on the same video dataset. Each of the ${total} samples earns ${maximum / total} points if it passes all applicable checks, for a maximum score of ${maximum}. An open circle marks a candidate that was not adopted at the time or a stage that scored lower than the previous one.`,
      `折线呈现 ${stages.length} 个算法阶段在同一视频评测数据集上的综合分数。数据集包含 ${total} 个样本，每个样本通过全部适用检查计 ${maximum / total} 分，满分 ${maximum} 分。空心节点表示该阶段的候选方案未被采纳，或得分较上一阶段下降。`,
    ),
    minWidth: points.length * 37 + 82,
    maximum,
    points,
  };
}

function reviewChart(review, width, detail) {
  const { points, maximum, name, title } = review;
  const left = 43,
    right = width - 25,
    top = 49,
    bottom = 211;
  const { chart, y } = chartAxes({
    width,
    height: 320,
    left,
    right,
    top,
    bottom,
    maximum,
    name,
    title,
  });
  const x = (i) => left + ((right - left) * (i + 0.5)) / points.length;
  chart.append(
    svg("polyline", {
      points: points
        .map((point, i) => [x(i), y(point.value)].join(","))
        .join(" "),
      class: "evolution-curve",
    }),
  );
  points.forEach((point, i) => {
    const cx = x(i),
      cy = y(point.value);
    const group = chartPoint(
      cx,
      cy,
      point.value,
      point.detail,
      point.rejected ? "rejected" : "kept",
      5,
      detail,
    );
    group.dataset.index = i;
    if (
      i === points.length - 1 ||
      (i > 0 && point.value !== points[i - 1].value)
    ) {
      group.append(
        svg(
          "text",
          {
            x: cx,
            y: cy - 11,
            "text-anchor": "middle",
            class: "evolution-gain",
          },
          t(point.value + " pts", point.value + " 分"),
        ),
      );
    }
    chart.append(group);
    if (i % 4 === 0 || i === points.length - 1) {
      chart.append(
        svg(
          "text",
          { x: cx, y: bottom + 24, "text-anchor": "middle" },
          String(i + 1),
        ),
      );
    }
    if ((i % 4 === 0 && i < points.length - 3) || i === points.length - 1) {
      const last = i === points.length - 1;
      const ty = bottom + (last ? 55 : 42);
      chart.append(
        svg(
          "text",
          {
            x: cx,
            y: ty,
            transform: `rotate(24 ${cx} ${ty})`,
            "text-anchor": last ? "end" : "start",
            class: "evolution-split",
          },
          point.label,
        ),
      );
    }
  });
  return chart;
}

export function evolutionPanel() {
  const body = node(
    "div",
    { className: "evolution-content" },
    hintText(t("Loading evolution history…", "正在读取进化记录…")),
  );
  const panel = node("section", { className: "camera-evolution" }, body);
  void fetch("./evolution.json")
    .then(async (response) => {
      if (!response.ok) throw new Error("evolution_missing");
      const { reviews } = await response.json();
      const review = realReview(reviews.realVideo);
      const scroll = node("div", { className: "evolution-scroll" });
      const detail = node(
        "p",
        { className: "evolution-detail", role: "status" },
        review.points.at(-1).detail,
      );
      body.replaceChildren(hintText(review.scope), scroll, detail);
      let lastWidth;
      const draw = () => {
        const width = Math.max(review.minWidth, scroll.clientWidth);
        if (width === lastWidth) return;
        lastWidth = width;
        const selected =
          scroll.contains(document.activeElement) &&
          document.activeElement.getAttribute("data-index");
        scroll.replaceChildren(reviewChart(review, width, detail));
        if (selected)
          scroll
            .querySelector('[data-index="' + selected + '"]')
            ?.focus({ preventScroll: true });
      };
      draw();
      new ResizeObserver(draw).observe(scroll);
    })
    .catch(() => {
      body.textContent = t(
        "Could not load evolution history.",
        "无法读取进化记录。",
      );
    });
  return panel;
}

function hintText(text) {
  return node("p", { className: "hint" }, text);
}
