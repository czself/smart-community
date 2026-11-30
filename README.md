# 智慧社区巡检机器人

智算三行队的智慧社区项目，包含同一个巡检任务在省赛仿真和国赛实车上的两套实现。省赛在 Gazebo 中完成建图、导航和十点巡检。国赛在 MO-ASSEMBOTS-X 上接入实体传感器，执行站点任务并生成结构化识别结果。

## 技术栈

| 层级 | 省赛仿真 | 国赛实车 |
| --- | --- | --- |
| 平台与任务 | ROS Noetic、Gazebo Classic、Python 路线执行与速度门控 | ROS Noetic、MO-ASSEMBOTS-X、Python 站点调度与裁判上报 |
| 运动 | GMapping、AMCL、Navfn、C++ ForwardPathFollower，接入激光、深度相机与轮式里程计 | 对接车载移动接口，按站点配置组织到点、取图和重试 |
| 视觉 | YOLO 人物检测、PaddleOCR 车牌识别 | 相机与红外图像处理，覆盖亮灯、停车区计数、热异常等站点 |
| 验证 | 路线执行、速度门控和视觉数据的离线检查 | 原图与位姿留存、离线重放和任务逻辑测试 |

## 项目结构

| 目录 | 内容 |
| --- | --- |
| [sim](sim/) | 省赛 ROS Noetic / Gazebo Classic 工程，包括场景、地图、导航插件、视觉节点和离线测试 |
| [car](car/) | 国赛 ROS Noetic 实车任务与视觉源码，包括路线编排、移动接口、站点识别和裁判上报 |
| [docs](docs/) | 参考文献、核心代码索引与团队技术附录 |

## 省赛仿真

机器人使用 GMapping 构建地图，使用 AMCL 和轮编码器里程计定位。Navfn 负责全局规划，ForwardPathFollower 跟踪路径，激光和深度相机为避障提供输入。任务执行器从 HOME 出发，依次到达十个站点并返回 HOME。速度门控根据车道白线和红绿灯条件限制通行，视觉链路处理人物统计和车牌 OCR。

- [仿真场景](sim/worlds/)与[导航配置](sim/navigation/)
- [路线执行器](sim/scripts/route_executor.py)与[速度门控](sim/scripts/cmd_vel_watchdog.py)
- [人物统计](sim/scripts/person_reporting.py)与[PaddleOCR 工作进程](sim/scripts/paddle_plate_worker.py)
- [运行与离线验证](sim/README.md)

## 国赛实车

实车沿配置的站点路线执行任务。任务包负责导航与识别时序、用时预算、重试与结果上报，视觉包提供相机和识别接口。比赛模式和练习模式共用识别逻辑，练习时可按拍摄顺序保存源帧和位姿，用于离线重放。

| 核心实现 | 对应代码 |
| --- | --- |
| 原图异步留存与重放索引 | [raw_frames.py](car/sc/finals_ws/src/sc_finals/src/sc_finals/raw_frames.py) |
| 亮灯饱和中心判据 | [light_white.py](car/sc/finals_ws/src/sc_finals/src/sc_finals/vision/light_white.py) |
| 停车区双视角按方位去重 | [bikes.py](car/sc/finals_ws/src/sc_finals/src/sc_finals/vision/bikes.py) |
| 红外图像逐层检测热点 | [thermal.py](car/sc/finals_ws/src/sc_finals/src/sc_finals/vision/thermal.py) |

[实车源码与离线验证](car/README.md)

## 验证记录

首次公开版本离线验证通过 **19 项省赛仿真相关测试**和 **57 项国赛实车源码测试**。在 [sim/README.md](sim/README.md) 查看仿真启动与离线验证入口，在 [car/README.md](car/README.md) 查看实车源码测试与部署依赖。离线记录的范围是发布时的仿真相关逻辑与国赛源码。

## 技术资料

[参考文献与核心代码索引](docs/参考文献与核心代码.md) · [技术附录（Word）](docs/智算三行队-参考文献与核心代码附录.docx)

## 发布范围

本仓库收录仿真工程和国赛任务与视觉源码。原始比赛记录、车载部署包、厂家二进制、离线依赖包及国赛模型权重保存在原工程。实车部署需要另行配置设备驱动、现场地图与标定、识别资源和裁判系统地址。各第三方组件保留随附的许可证与声明。
