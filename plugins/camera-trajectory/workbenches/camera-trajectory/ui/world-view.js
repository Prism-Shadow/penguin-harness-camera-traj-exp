import { button, node, t } from "./desk-kit.js";

export function worldPreview(data) {
  const world = data?.world;
  if (!world?.camera_positions || world.status === "unobservable") return null;
  const pathLength = (points) =>
    points
      ?.slice(1)
      .reduce(
        (total, point, i) =>
          total +
          (point && points[i]
            ? Math.hypot(...point.map((v, j) => v - points[i][j]))
            : 0),
        0,
      );
  const { diagnostics: d } = world;
  const cameraTravel =
    d.integrated_camera_travel ??
    d.integrated_camera_travel_m ??
    pathLength(world.camera_positions);
  const subjectTravel =
    d.integrated_subject_travel ??
    d.integrated_subject_travel_m ??
    pathLength(world.subject_positions);
  const net = (points) => {
    const known = points?.filter(Boolean);
    return known?.length
      ? Math.hypot(...known.at(-1).map((v, j) => v - known[0][j]))
      : null;
  };
  return {
    frames: data.frames.map((frame, i) => ({
      frame: frame.frame,
      shot: frame.shot,
      position: world.camera_positions[i],
      quaternion: world.camera_quaternions[i],
      subjectPosition: world.subject_positions?.[i],
    })),
    isWorld: true,
    standingGround: world.frame0_anchor?.origin === "ground_contact_pair",
    hasSubject: Boolean(world.subject_positions),
    relativeScale: world.unit === "relative",
    lengthUnit:
      world.unit === "relative" ? t("relative units", "相对单位") : "m",
    cameraTravel,
    subjectTravel,
    cameraNet:
      d.camera_net_displacement ??
      d.camera_net_displacement_m ??
      net(world.camera_positions),
    subjectNet:
      d.subject_net_displacement ??
      d.subject_net_displacement_m ??
      net(world.subject_positions),
    jumps: (world.diagnostics.world_jumps ?? []).concat(
      world.diagnostics.world_subject_jumps ?? [],
    ),
    ground:
      world.frame0_anchor?.origin === "ground_contact_pair" ||
      world.unit === "relative" ||
      !world.subject_positions
        ? 0
        : -0.53 * data.subject_height_m,
  };
}

const warnings = {
  standing_contact_unavailable: t(
    "No verified standing contact. The origin is the first supported camera position.",
    "未确认站立接触，原点取首个可跟踪的机位。",
  ),
  relative_scale: t(
    "Camera translation is in relative units. Motion across unsupported intervals is unresolved.",
    "机位平移使用相对单位。缺少约束的区间位移未知。",
  ),
  translation_chain_disconnected: t(
    "Translation was detected, but too few background tracks connect its scale across intervals.",
    "检出了平移，但跨区间共享的背景特征不足以连接尺度。",
  ),
  subject_scale_unresolved: t(
    "The subject path has no demonstrated common scale with the camera.",
    "人物轨迹和机位尚无可验证的共同尺度。",
  ),

  weak_background: t(
    "The background offers too few reliable ground features. Sky, water and haze can weaken monocular tracking.",
    "地面参考不足。天空、水面或雾气会降低单目反求的可信度。",
  ),
  metric_unobservable: t(
    "Metric camera motion cannot be determined from this background.",
    "这段背景无法确定米制机位运动。",
  ),
  stationary_background_drift: t(
    "Estimated translation exceeds the drift allowance for a stationary camera.",
    "静止背景下的估计位移超过漂移阈值。",
  ),
  world_high_frequency: t(
    "World motion still has high-frequency variation. The foreground mask may be leaking or the rig may be shaking.",
    "世界系仍有高频波动。人物可能混入背景特征，也可能是机架抖动。",
  ),
  shot_cut: t(
    "A cut breaks the shared world reference.",
    "镜头切换会中断世界坐标参考。",
  ),
  estimated_intrinsics: t(
    "The focal length comes from the video estimate or its default.",
    "焦距来自视频估计或默认值。",
  ),
  background_gaps: t(
    "Too many consecutive intervals lack usable background.",
    "连续多帧缺少可用背景。",
  ),
  interpolated_motion: t(
    "Short gaps in background tracking are interpolated.",
    "背景跟踪的短时空缺由插值补齐。",
  ),
  insufficient_static_features: t(
    "Too few verified static features, or limited distribution across the frame.",
    "有效静态特征不足，或在画面中分布过窄。",
  ),
  ground_support_insufficient: t(
    "Too few intervals have reliable ground constraints.",
    "具备可靠地面约束的区间太少。",
  ),
  scale_unresolved: t(
    "The subject observations could not establish metric scale.",
    "人体观测不足以确定米制尺度。",
  ),
  subject_anchor_missing: t(
    "The subject’s hips could not be located reliably enough to anchor the world origin.",
    "未能可靠定位人物腰部，无法确定世界坐标的原点。",
  ),
};

const confidence = {
  trusted: t("Trusted", "可信"),
  general: t("Moderate", "一般"),
  low: t("Low confidence", "低可信"),
};
const states = {
  stationary: t("Stationary camera", "静止机位"),
  pure_rotation: t("Rotation in place", "原地摇摄"),
  metric_translation: t("Metric translation", "米制平移"),
  relative_scale: t("Relative-scale translation", "相对尺度平移"),
  unobservable: t("World motion unobservable", "世界系不可解"),
  stationary_or_pan: t("Stationary or pan in place", "近似固定机位／原地摇摄"),
  translation_supported: t(
    "Background supports translation",
    "背景支持机位平移",
  ),
  translation_unresolved: t("Translation unresolved", "平移未确定"),
};

const fixed = (value, digits = 2) =>
  value == null ? "—" : value.toFixed(digits);
const percent = (value) =>
  value == null ? "—" : (100 * value).toFixed(0) + "%";

export function unavailableWorld(data) {
  return data.world
    ? t("Scene trajectory unavailable", "场景轨迹不可解")
    : t(
        "Only hip-relative camera poses are available",
        "仅有相机相对人物腰部的位置和朝向",
      );
}

export function worldDiagnostics(seek) {
  const element = node("section", {
    className: "camera-world-check",
    hidden: true,
  });
  const title = node("strong");
  const summary = node("summary");
  const notices = node("ul");
  const values = node("dl");
  const markers = node("div", { className: "camera-jumps" });
  const diagnostics = node("details", {}, summary, notices, values);
  element.append(diagnostics, markers);

  function update(data) {
    const d = data?.world?.diagnostics;
    element.hidden = !d;
    if (!d) return;
    title.textContent = confidence[d.confidence] ?? "";
    title.dataset.confidence = d.confidence;
    summary.replaceChildren(
      t("Scene diagnostics", "场景诊断"),
      title.textContent ? " · " : "",
      title,
      states[d.camera_state] ? " · " + states[d.camera_state] : "",
    );
    notices.replaceChildren(
      ...[
        ...new Set([...(d.warnings ?? []), ...(data.world.reason_codes ?? [])]),
      ].map((key) => node("li", {}, warnings[key] ?? key)),
    );
    notices.hidden = !notices.children.length;
    if (typeof d.ground_registered === "boolean") {
      const support = data.world.metric_reference?.ground_contact_pair?.frames;
      const rows = [
        [
          t("Supported camera frames", "有背景支持的机位帧"),
          percent(d.pose_coverage ?? d.metric_coverage),
        ],
        [
          t("Registered floor keyframes", "成功定位地面的关键帧"),
          percent(d.ground_coverage),
        ],
        [
          t("Standing contact interval", "站立原点观测区间"),
          support ? support.join(" – ") : "—",
        ],
        [
          t("Background residual P90", "背景残差 P90"),
          fixed(d.background_reprojection_px?.p90) + " px",
        ],
      ];
      values.replaceChildren(
        ...rows.flatMap(([label, value]) => [
          node("dt", {}, label),
          node("dd", {}, value),
        ]),
      );
      markers.replaceChildren();
      return;
    }
    const distribution = d.feature_band_counts ?? {};
    const total = distribution.upper + distribution.middle + distribution.lower;
    const models = d.model_counts;
    const intervals = models
      ? Object.values(models).reduce((sum, count) => sum + count, 0)
      : 0;
    const modelShare =
      models &&
      ["stationary", "rotation", "translation", "unobservable"]
        .map((key) => percent(models[key] / Math.max(1, intervals)))
        .join(" / ");
    const root = d.same_cadence_high_frequency?.root;
    const world = d.same_cadence_high_frequency?.world;
    values.replaceChildren(
      ...[
        ...(models
          ? [
              [
                t("Connected pose coverage", "可连接位姿覆盖"),
                percent(d.pose_coverage ?? d.metric_coverage),
              ],
            ]
          : []),
        ...(modelShare
          ? [
              [
                t(
                  "Intervals · fixed / rotation / translation / unknown",
                  "区间占比 · 静止／旋转／平移／未知",
                ),
                modelShare,
              ],
            ]
          : []),
        [
          t("Camera extent · world / hips", "机位幅度 · 世界／人物腰部"),
          `${fixed(d.world_excursion_m)} / ${fixed(d.root_excursion_m)} m · ${percent(d.world_to_root_excursion_ratio)}`,
        ],
        [
          t(
            "Translation / camera height · near-zero intervals",
            "背景平移／机高 · 近零区间",
          ),
          `${fixed(d.translation_per_camera_height_p50, 4)} · ${percent(d.rotation_only_fraction)}`,
        ],
        [
          t("Directional speed / stationary drift", "单向速度／静止漂移"),
          `${fixed(d.trend_speed_mps, 3)} / ${fixed(d.drift_speed_mps, 3)} m/s`,
        ],
        [
          t(
            "Background inliers · median / interval",
            "有效背景点 · 每区间中位数",
          ),
          fixed(d.static_feature_count_p50, 0),
        ],
        [
          t("Image bands · upper / middle / lower", "有效点区域 · 上／中／下"),
          [distribution.upper, distribution.middle, distribution.lower]
            .map((value) => percent(total ? value / total : null))
            .join(" / "),
        ],
        [
          t("Weak detail / ground support", "低纹理面积／地面约束覆盖"),
          `${percent(d.weak_texture_fraction)} / ${percent(d.ground_coverage)}`,
        ],
        [
          t("Subject mask / end-point rejection", "人物遮罩面积／终点剔除"),
          `${percent(d.foreground_mask_fraction)} / ${percent(d.foreground_endpoint_rejected_fraction)}`,
        ],
        [
          t("Background residual P50/P90", "背景残差 P50/P90"),
          `${fixed(d.background_reprojection_px?.p50)} / ${fixed(d.background_reprojection_px?.p90)} px`,
        ],
        [
          t("High freq. motion · world / hips", "位移高频 · 世界／人物腰部"),
          `${fixed(world?.translation_m2_s2, 3)} / ${fixed(root?.translation_m2_s2, 3)} m²/s²`,
        ],
        [
          t("High freq. rotation · world / hips", "旋转高频 · 世界／人物腰部"),
          `${fixed(world?.rotation_deg2_s2, 2)} / ${fixed(root?.rotation_deg2_s2, 2)} deg²/s²`,
        ],
      ].flatMap(([label, value]) => [
        node("dt", {}, label),
        node("dd", {}, value),
      ]),
    );
    const jumps = [];
    for (const [list, label] of [
      [d.world_jumps, t("World camera", "世界机位")],
      [d.world_subject_jumps, t("World subject", "世界人物")],
      [d.root_jumps, t("Hips", "腰部坐标系")],
    ]) {
      if (!list) continue;
      const frames = [...new Set(list.map((item) => item.frame))];
      for (const frame of frames)
        jumps.push(button(`${label} #${frame}`, () => seek(frame)));
    }
    markers.replaceChildren(
      ...(jumps.length
        ? [
            node("span", {}, t("Jump frames (from 0)", "跳变帧（从 0 编号）")),
            ...jumps,
          ]
        : []),
    );
  }
  return { element, update };
}
