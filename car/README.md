# 国赛实车

- [sc_finals](sc/finals_ws/src/sc_finals/) 负责任务配置、站点编排、移动、识别确认和裁判上报。
- [sc_vision](sc/sc_ws/src/sc_vision/) 提供相机、图像处理与识别接口。
- [任务配置](sc/finals_ws/src/sc_finals/config/) 记录站点与任务规则。现场部署前请替换其中的地图与设备参数。

原工程使用 MO-ASSEMBOTS-X、ROS Noetic 和 Python 3.8。实车运行还需要厂家底盘与相机驱动、现场地图与标定、模型和测试素材。以下离线测试覆盖任务计划、用时预算与热像算法，使用合成输入，无需启动 ROS 或连接设备。

在本目录执行：

```bash
python -m pip install numpy opencv-python-headless PyYAML pytest
export PYTHONPATH="$PWD/sc/finals_ws/src/sc_finals/src:$PWD/sc/sc_ws/src/sc_vision"
python -m pytest -q sc/finals_ws/src/sc_finals/test/test_plan.py sc/finals_ws/src/sc_finals/test/test_budget.py sc/finals_ws/src/sc_finals/test/test_thermal.py
```

[技术附录与核心代码](../docs/参考文献与核心代码.md)
