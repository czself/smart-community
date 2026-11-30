# sc_vision — 巡检视觉节点（人物 / 车牌 / 红绿灯）

- 引擎（从初赛工程移植，去掉协议层）：`people_engine.py`（YOLO11n + 18 张官方参考图 SIFT 匹配，区分社区 / 非社区）、
  `plate_engine.py`（RapidOCR PP-OCRv6 ONNX + 中国车牌正则）、`traffic_engine.py`（HSV 三灯组）。
- `core.py`：事件处理、多帧融合、编号记录（终端行 `[NN]` ↔ 图片 `NN_*.jpg`）、去重、汇总；不依赖 ROS。
  人物"置信度"（终端、图上标签、records 的 `confidence`）= YOLO 检测置信度（多帧平均）；参考图匹配分数单列为
  `match_score`，终端写成"参考图3（匹配度 0.36）"，图上不写；身份判定只看匹配结果，与显示的数值无关。
- `patrol_vision.py`：ROS 2 节点，订阅 `/camera/image_raw`、`/patrol/event`，发布 `/vision/observe_done`、
  `/vision/status`（latched：loading → ready / failed，巡检节点据此等视觉就绪再出发；可选 `/vision/light_state`）；
  人偶地面投影用 TF `map → camera_optical_frame`；被画面左右边缘截断的人偶框不计数（它在本组观察站完整可见）。
- `camera.py`（针孔相机，URDF 内外参）、`regions.py`（各观测点的地面条带）、`fusion.py`、`annotate.py`。

## 运行（必须用视觉 venv 的 python）
```bash
source /opt/ros/jazzy/setup.bash && source <ws>/install/setup.bash
ros2 launch sc_vision vision.launch.py                 # ExecuteProcess: <venv python> -m sc_vision.patrol_vision
ros2 run sc_vision patrol_vision --ros-args -p use_sim_time:=true   # 入口脚本自动切换到 venv
```
venv 路径默认 `/home/community/smart-community/vision-env/bin/python`，可用 launch 参数 `vision_python:=` 或环境变量
`SC_VISION_PYTHON` 改。输出目录默认 `~/sc_vision_out/<时间戳>/`（`images/` 标注图、`raw/` 原图、`terminal.log`、
`records.jsonl`、`summary.txt|json`）。

## 整圈巡检（第 4b 阶段）
`ros2 launch sc_nav patrol.launch.py [vision_out:=~/sc_vision_out/demo]` 默认带本节点（`vision:=false` 为第 3 阶段的圈）。
一键验收 `scripts/p4_patrol.sh`（构建 → 无头整圈 → 真值核对 → `tools/check_run.py` 对比汇总与 layout.py / plates.json）。
录屏时视觉输出可单开终端：`tail -n +1 -F ~/sc_vision_out/demo/terminal.log`。

## 离线测试（不需要仿真）
`scripts/p4_offline.sh [engine|ros|install|all]`：`tools/offline_test.py`（第 1 阶段渲染图 → 与 `sc_sim/layout.py`
逐项对比，含相机俯仰拟合）、`tools/replay_patrol.py`（ROS_DOMAIN_ID=77 下回放图片 + 事件，验证完整节点逻辑）。
`P4_OFFLINE_OUT=<目录>` 可改 p4_offline.sh 的输出位置。`scripts/p5_conf_check.sh`：置信度改动的验收（新旧代码逐条
对比身份，终端、记录、图上标签数值一致）。

许可：YOLO11n / Ultralytics AGPL-3.0，RapidOCR / PaddleOCR Apache-2.0，Noto Sans SC OFL（见 `licenses/`）。
