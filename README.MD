# PenguinHarness 相机轨迹反求

给定一段单镜头视频，工作台逐帧估计摄影机相对人物腰部的位置和朝向。以滑板横穿为例，拖动时间线，可以在左侧看到滑手从涂鸦墙前经过，同时在右侧查看这一帧的机位、拍摄方向和整段三维轨迹。结果可以导入 Blender，继续调整摄影机关键帧。

![滑板横穿案例。左侧是原片，右侧青线为摄影机相对滑手腰部的轨迹，浅黄色视锥标出当前机位。](docs/report/skate-workbench.png)

**相机轨迹反求功能报告**（6 页）　[在线阅读 PDF](docs/report/相机轨迹反求功能报告（0.9.26）.pdf) · [下载可编辑 Word 版](docs/report/相机轨迹反求功能报告（0.9.26）.docx?raw=true)

## 安装工作台

在能连接 PenguinHarness 服务端的环境中，用 Node.js 24 和 npm 从仓库根目录执行以下命令。构建会将离线模型、求解脚本和回放界面装配到插件目录。

```bash
npm ci
npm run build
penguin plugin install ./plugins/camera-trajectory
```

在 PenguinHarness 的插件库里将「相机轨迹反求」添加到目标 Agent，再从应用中心打开工作台。展开「环境自检」可以检查服务端依赖。求解使用 Python 3.11、NumPy 和 OpenCV，视频解码使用 FFmpeg 和 ffprobe，生成 `.blend` 工程还需要 Blender。使用自建 Python 环境时，请安装插件的 [Python 依赖](plugins/camera-trajectory/tools/requirements.txt)，并将服务端的 `PENGUIN_CAMERA_PYTHON` 指向该环境的解释器。

需要分发安装包时，运行 `npm run pack:plugin`。生成的 `dist/camera-trajectory-0.9.26.tgz` 包含工作台及其运行资源，命令会输出 SHA-512 校验值。

## 从视频到三维轨迹

1. **提交镜头。** 在「新建轨迹反求任务」中选择 MP4、MOV、WebM 视频或同一镜头的 PNG 序列，点击「反求轨迹」。视频按每秒 25 帧采样，单段最长 120 秒。
2. **查看机位。** 工作台根据肩部和髋部的位置、躯干朝向及相邻帧的运动估计机位。拖动时间线或点击轨迹节点，可以对照原片查看相机相对腰部的位置和朝向。「轨迹曲线与求解详情」给出距离和仰角随时间的变化。地面可定位时，求解器也会记录固定地面参考系下的轨迹。缺少实测尺度时，地面位移使用相对单位。
3. **导出与复用。** 在「导出」中下载相机相对人物腰部的轨迹 JSON，或生成带有摄影机关键帧的 Blender 工程。之后可在「历史任务」中重新打开同一素材的结果。

PNG 输入、相机内参、地面标定及命令行求解示例见[插件使用指南](plugins/camera-trajectory/README.zh.md)。

## RSI 自进化与评分

PenguinHarness 基于递归自我改进（RSI）研究求解方法、编写代码并迭代算法。工作台的「进化记录」展示 26 个阶段在同一视频数据集上的表现。10 个样本等权，每个样本通过全部适用检查计 10 分，满分 100 分。

单帧定位基线为 0 分。第 14 阶段引入肩髋的跨帧匹配，改善了人物横穿画面时的定位，评分升至 20 分。第 19 阶段用肩髋朝向核对头部转动，减少了把人物转头识别为镜头转向的情况，评分升至 60 分。第 23、24 阶段先用前后帧校验朝向，再用镜像图核对躯干方向，评分升至 80 分，并保持到第 26 阶段。各阶段得分与未通过样本可在工作台中点选查看。[阶段数据](plugins/camera-trajectory/docs/trajectory-reviews.json)

## 开发与验证

插件位于 [plugins/camera-trajectory](plugins/camera-trajectory/)。其中 [workbenches](plugins/camera-trajectory/workbenches/camera-trajectory/) 包含工作台界面和任务接口，[tools](plugins/camera-trajectory/tools/) 包含求解器、模型权重与 Blender 导出脚本，[evaluation](plugins/camera-trajectory/evaluation/) 包含评测脚本与算法测试。

完成上述构建后，在仓库根目录执行以下命令：

```bash
npm run typecheck
npm test
npx playwright-core install chromium
npm run test:browser
```

在已安装插件 Python 依赖的环境中，可运行算法测试：

```bash
python -m unittest discover -s plugins/camera-trajectory/evaluation -p 'test_*.py'
```

代码采用 Apache-2.0 许可证。随包模型的来源和许可见[模型说明](plugins/camera-trajectory/tools/weights/NOTICE.md)。[许可证全文](LICENSE)
