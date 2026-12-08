---
name: camera-trajectory
description: 从单目视频或 PNG 恢复场景机位和相机相对人物腰部的轨迹，复核地面参考并导出 Blender 动画。
version: 2026.12.07.1
---

# 相机轨迹反求与导出

点击顶部「新建任务」，选择单镜头 MP4、MOV 或 WebM 后点击「反求轨迹」。视频自动按 25 fps 转为 PNG。已有 PNG 可切换「输入类型」到「PNG 序列」，选择同一镜头中至少两张尺寸一致的帧。两种输入均按 25 fps 处理，并根据画面长边 60° 视角估算相机内参。服务端通过 `PENGUIN_CAMERA_PYTHON` 选择装有 `tools/requirements.txt` 的解释器。新任务的主 JSON 使用固定地面系，`frames` 记录相机中心与 wxyz 四元数。工作台自动定位地面。按 `unit` 区分米制与相对尺度。位姿缺测帧为 null。

固定地面任务的回放显示相机相对人物腰部（左右胯部的中点）的位置和朝向。新任务点击一次「反求轨迹」会依次计算相机相对地面和人物腰部的轨迹。在顶部「导出」可下载「相机相对人物腰部 JSON」，也可生成相机相对人物的 Blender 动画。

工作台也提供 Blender 脚本。命令行使用插件中的校验和导出工具：

```bash
python3 tools/verify_trajectory.py /path/to/subject-trajectory.json
blender -b --python-exit-code 1 -P tools/blender_export.py -- \
  --mode subject --trajectory /path/to/subject-trajectory.json --blend /path/to/camera-subject.blend
```

服务端通过 `PENGUIN_CAMERA_BLENDER` 或系统安装路径定位 Blender。
