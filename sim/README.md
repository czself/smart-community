# 省赛仿真

仿真脚本使用 ROS Noetic、Gazebo Classic、Docker 和 X11。运行前核对 `scripts/start_sim.sh` 的宿主工作空间、Gazebo 资源目录与显示配置。为巡检脚本提供自己的九类检测权重，车牌 OCR 依赖可通过 `scripts/setup_paddle_ocr.sh` 安装。

在本目录运行以下命令：

```bash
bash scripts/start_sim.sh
YOLO_CHECKPOINT=/path/to/best.pt bash scripts/start_standee_photo_route.sh /root/ros1_ws/maps/current_slam_preview_white_lines.yaml
```

离线几何、轨迹审计和人物统计只需要 Python、NumPy、OpenCV 与 PyYAML：

```bash
python -m pip install numpy opencv-python-headless PyYAML
python -m unittest discover -s tests -p test_calibrated_route.py -v
python -m unittest discover -s tests -p test_person_reporting.py -v
```

红绿灯和白线门控测试依赖 ROS Noetic 的消息包。另见 [2026 年 9 月 28 日技术方案草稿](docs/technical_solution_20260928.md)。
