# 非机动车：实拍 → 标注 → 重训 → 换模型（现场用法）

二期培训说唐山现场会加新样式的非机动车，看场地约半小时，要当场拍、比赛前训好。下面是一整套做法。
命令都在 WSL（SmartCommunity-ROS2）里跑，脚本是 `scripts/finals_bikes_real.sh`，工具是 `tools/bikes_label.py`（标注）
和 `tools/bikes_real.py`（训练、测试、换模型）。

## 0. 时间（11-15 在这台笔记本上实测，RTX 5070）

| 步骤 | 用时 |
|---|---|
| 车上拍 | 每组摆好后连拍约 10 秒；每个点 4–6 组 |
| 拷回、出候选框（`propose`） | 1 分钟以内 |
| 网页里标注、确认 | 每张约 0.5–1 分钟（模型框得好时只用改几个框） |
| 训一个模型（`train`，30 轮，约 1500 张合成图 + 实拍） | 约 5 分钟（11-14 的 37 张：294 s） |
| 只测新拍的组（`BIKE_GROUPS=… cv`，每组训一次） | 每组约 4–6 分钟 |
| 全部组都测（`cv`，11-14 的照片分 10 组） | 约 45 分钟（2687 s） |
| 车上环境检查（`check`，Python 3.8 + onnxruntime 1.19） | 约 1 分钟；新模型每帧 1920×1080 约 19 ms（旧模型 17 ms）（4 线程） |

## 1. 拍（车上）

- 车停在**比赛用的点位**（bike_park、A_street、B_street、B_street_w），用和比赛一样的分辨率（1920×1080）。
  拍照用打点时的连拍工具：`python3 ~/sc_field/20261113/burst.py LABEL 10 1`（每秒一张、拍 10 秒，存到
  `~/sc_field/20261113/pts/burst_LABEL/`）。**每种摆法一组**，LABEL 写清点和摆法，例如 `park_new_down2`、`A_new_bike_up`。
- 停车区（从左到右、车头朝外，只有立、左倒、右倒）：
  1. 全站着；2. 倒 1 辆（换位置、换左倒右倒，拍 2 组）；3. 倒 2–3 辆；
  4. **新样式的车**放进去：站着、左倒、右倒各至少一次，放在行首、中间、行尾不同位置。
- 街区（每个人偶面最多一辆，没有半倒）：新样式的车站着、倒着各拍一组，放在不同人偶前；原来的电动车也拍一组。
- **空的也要拍**：拿走车拍 1–2 组（雷达罩、人偶、垃圾桶、楼都不是车，11-14 旧模型在没车的照片上报了很多）。
- 每组拍完换摆法时人要走出画面，不然连拍里有人。
- 拷回笔记本：`scp -F ~/.ssh/sc_car_config -r sccar:~/sc_field/20261113/pts/burst_park_new_* 目标文件夹/`。
  建议一个比赛日一个文件夹，例如主仓库 `runs/finals/bikes_tangshan/`，每组一个子文件夹（**子文件夹名就是组名**，
  留一组测试时整组一起留出：同一组的几张几乎一样，拆开测会虚高）。

## 2. 标（笔记本）

```bash
bash scripts/finals_bikes_real.sh propose runs/finals/bikes_tangshan
bash scripts/finals_bikes_real.sh serve runs/finals/bikes_tangshan
```

- `propose`：现在装着的模型 + 清理规则给每张新照片出候选框（去掉车自己的雷达罩、车把车筐这种"框中框"、
  把两辆并排车框成一个的大框），状态记成 auto。已确认的照片不会被改。
- `serve` 之后在 Windows 浏览器开 **http://localhost:8765**（WSL 里起的服务 Windows 能直接打开；不想用 WSL 也可以在
  Windows 上 `python finals_ws/src/sc_finals/tools/bikes_label.py serve 文件夹`，只用标准库）。
- 网页操作：左边是照片列表（✓ 已确认，· 模型给的，○ 没标）。拖空白处画新框；点框选中，拖框移动，拖边角改大小；
  **1 站立、2 倒伏、3 忽略**（选中框时改它的类别，没选中时改下一个新框的类别）；Del 删框；Z 撤销；
  滚轮放大、右键拖动、0 复原；**Enter 确认本张并到下一张**。每改一下就存进文件夹里的 `labels.json`，关掉网页不会丢。
- 标注规矩：
  - 每辆能看清的车一个框，框住整辆车（车把、车筐、掉下的头盔都在框里）；挨着的车各画各的，可以重叠。
  - 倒在地上的是"倒伏"，其余是"站立"（组委会答复 11）。
  - 远处、比约 70 像素矮、看不清站着倒着的车，以及挡板上的倒影，画"忽略"：训练时这块涂灰，测试时这里的框不算。
  - 只露出一条边的车：能认出是车就标；拿不准就标"忽略"。
- 计数方式（页面顶上）：文件名或文件夹名里有 bike_park / bikes / parking 的按停车区数（站立、倒伏分开），其余按街区（都算违停）；
  不对就在下拉框里改。组名也能在顶上改。
- 不开网页也行：`python bikes_label.py import 文件夹 --yolo YOLO标签目录`（YOLO txt：0 站立、1 倒伏）导入；
  `export 文件夹 --yolo 输出目录` 导出；`status 文件夹` 看每张的状态和计数；`group 文件夹 --set 'burst_A*=A_new'` 批量改组。

## 3. 训、测、换

```bash
bash scripts/finals_bikes_real.sh all runs/finals/bikes_real_1115/photos runs/finals/bikes_tangshan
```

`all` 一条命令依次做：
1. **cv 留一组测试**：每一组用"没见过这一组"训出来的新模型数，旧模型数同样的照片，按比赛程序的数法（`tasks._bikes`，
   停车区站立、倒伏都对才算对，街区总数对就算对）比谁数对的多。现场时间紧可以只测新拍的组：
   `BIKE_GROUPS="park_new_down2 A_new_bike_up" bash scripts/finals_bikes_real.sh all …`（每组训一次）。
2. **train**：用全部已确认的照片（各文件夹一起）训最终模型，`~/sc_bikes/real_train/bikes_yolo11n.onnx`。
3. **check**：在车上同版本的 Python 3.8 + onnxruntime 1.19 里加载新模型、跑测试、量每帧耗时。
4. **install**：只有 cv 判"明显更好"（同一批照片，新模型多数对至少 2 张且至少 20 %，数错的车总数也更少）才把模型
   换进 `finals_ws/src/sc_finals/data/bikes/`，旧的备份到 `runs/finals/bikes_backup/`；不够好就不换，并写明原因。
   确实要换（比如新样式的车旧模型根本不认识）：`FORCE=1 bash scripts/finals_bikes_real.sh install`。

结果在主仓库 `runs/finals/bikes_real/`：`cv.md`（每张照片新旧模型各数成多少、对错）、`times.txt`（每步用时）、
`check_*.txt`。也可以分步跑：`cv`、`train`、`check`、`install`。还有没确认的照片（new / auto）时脚本会停下来列出来；
确实要直接用模型给的框，加 `USE_AUTO=1`。可调：`EPOCHS`（默认 30）、`REPEAT`（实拍照片在训练集里重复几次，默认 10）、
`N_SYNTH`（混多少张合成图，默认 1500）。**不要为了测试好看去调检测阈值**（车上是 0.35）。

## 4. 换到车上

- 只换模型、不重打包：
  ```bash
  ssh -F ~/.ssh/sc_car_config sccar 'cd ~/sc/finals_ws/src/sc_finals/data/bikes && cp bikes_yolo11n.onnx bikes_yolo11n.onnx.bak && cp bikes_yolo11n.json bikes_yolo11n.json.bak'
  ```
  ```bash
  scp -F ~/.ssh/sc_car_config finals_ws/src/sc_finals/data/bikes/bikes_yolo11n.onnx finals_ws/src/sc_finals/data/bikes/bikes_yolo11n.json sccar:~/sc/finals_ws/src/sc_finals/data/bikes/
  ```
  然后在车上对着停车区拍一张，用 `try_task.py bikes '{"area": "parking"}' 照片` 看数得对不对（比赛程序启动时才读模型，
  改完重启比赛程序）。也可以不覆盖，启动前 `export SC_BIKES_MODEL=新模型路径`。
- 要进安装包：换进 `data/bikes/` 后提交，再按平常的做法 `scripts/finals_bundle.sh` 重打包、装车。

## 5. 11-14 的照片（第一次用这套流程）

- 照片和标注：主仓库 `runs/finals/bikes_real_1115/photos/`（37 张：停车区 4 张、A 街 2 张、B 街 1 张、红绿灯 1 处远处有车，
  另 29 张没有能数的车），`labels.json` 是 Claude 按放大网格图标的，带"！"的几张写了要用户看的地方。
- 留一组测试结果：`runs/finals/bikes_real_1115/cv.md`。按比赛程序的数法：旧模型数对 1/37 张，
  新模型（留一组）34/37 张；其中有车的 8 张，旧模型 0/8，新模型 5/8。新模型错的 3 张：倒伏 2 辆那张（报 8 站 0 倒：
  它那一组留出去后，训练里一张实拍的倒伏车都没有）、B 街被人偶挡住的倒伏车（没找到）、红绿灯 1 远处约 100 像素高的车（没找到）。
  照片太少，尤其倒伏的实拍只有 1 张，这个数只说明"不再乱报"，**倒伏还要多拍**。按规则已换进 `data/bikes/`，
  旧模型备份在 `runs/finals/bikes_backup/`。
- 一条命令实际用时：cv 2687 s + train 294 s + check 16 s，约 50 分钟（`times.txt`）。现场只测新拍的几组能省下大半。

## 6. 11-17：停车区倒伏认成正常（第二次用这套流程）

- 问题：停车区 8 辆（用户 11-17 报的真值：北边 4 辆倒伏、南边 4 辆站着），四轮车上的结果是 正常 4 倒伏 2、6/1、5/0、5/1。
  旧模型把倒着的车认成正常（20:53 框 24-5 正常 0.83，倒伏分只有 0.04），倒着叠在一起的 4 辆只出 2 个框；
  11-15 23:51、11-16 09:09 两轮中间各有 2 辆倒着的，也全认成正常。
- 照片和标注：主仓库 `runs/finals/bikes_real_1117/photos/`（22 张：停车区 10 张、街区 12 张；车上只存了画框结果图的那几轮，
  用工作树 `runs/people_1117/deannotate.py` 去掉了框）。`labels.json` 是 Claude 按放大网格图标的，等用户在标注网页里看一遍。
  左边那堆倒着的按 4 辆标（A1 前轮在最左、A2 黑色车尾和头盔、B 带车筐和头盔、C）。
- 留一组测试（`runs/finals/bikes_real_1117/cv.md`，10 组新照片各留出一次）：
  新模型数对 21/22 张、数错的车 1 辆；旧模型 6/22、37 辆。停车区 10 张全对（旧 1 张）。
  错的 1 张是 A 街西面 20:53：多认出一辆远处别的街区的车。`tasks._bikes` 加了"街区站的车要站在本街人偶中间"
  （`STREET_DEPTH`），这辆就不算了。
- 最终模型训练时留出 20:53、09:25、09:37 三张停车区图，当 `test_street_real.py` 的测试用。
  09:37 那张 8 辆都在画面里，新模型数成 4 立 4 倒；另两张最南那辆站着的在画面外，数成 3 立 4 倒。
  旧模型备份在工作树 `runs/finals/bikes_backup/bikes_yolo11n_20261117_124434.*`。
- 用时：cv 2893 s（10 组），最终训练 304 s；车上环境（Python 3.8 + onnxruntime 1.19）每帧 17 ms，和旧模型一样。

## 7. 11-20：停车区整排拍全时多一辆倒伏、A 街多一辆（第三次用这套流程）

- 问题：
  - 停车区改成在 fire_B 原地转到 −149° 斜着看以后，整排 8 辆都拍进来了（1628L、2127R、2245L）。
    三轮都报正常 4、倒伏 5；用户的真值是 4、4（11-19 20:3x，22:4x 又确认）。最远那辆倒着的车，车头一半、车尾一半各出了一个框。
  - A 街 A_street_s：那辆车在人偶后面，两轮多框出一辆，A 街报 2 辆。
    - 1158B：人偶左边露出的那一截另算了一辆；
    - 1936R：两个人偶之间的地面和阴影被框成一辆倒着的。
- 照片：22 轮练习轮存的原图（`raw_frames:=true`），所有数非机动车的站，462 帧。
  在工作树 `runs/people_1117/bikes_1120/`，`make_labels.py` 生成 `labels.json`，原则写在脚本开头。
  - 先用旧模型在 0.10 门槛下出框，按站做裁图逐框核对；漏的车补框（B_street_e、B_street_ws 多数轮，1348R B_street_w 背光）。
  - 街区：每帧 1 辆，一律站立。
  - 停车区：
    - 最远那辆倒着的车，车头一半和车尾一半按一辆标。用户说倒伏是 4 辆，哪两段是同一辆交给 Claude 判断。
    - 车头 −157° 到 −160° 那 12 轮，最远那辆被画面左边切掉，各轮切到的位置不一样，不训。
    - 11-18 下午以前是别的摆法，真值不明，也不训。
    - 1628L 整排的 3 帧、11-17 朝东那堆倒车的 4 张，各复制两份加权。
  - 2127R、2245L 两轮整轮留出，只用来验收（`test_bikes_1120.py`）；11-17 的三张测试图照旧留出（`test_street_real.py`）。
- 训练：照 `bikes_real.py train` 的设置：合成 1500 张 + 实拍重复 4 次，30 轮，640；起点仍是 11-02 的合成模型。
  - 这一晚 WSL 一直崩，是在 Windows 上训的：ultralytics 和 WSL 同版本 8.4.157，torch 2.9.1+cu128，批 16。
  - 合成集用 `bikes_data.py synth` 按原参数重做，张数、框数和 11-02 一样。
  - 导出仍是 opset 17、输入尺寸可变，onnx 和 ultralytics 出的框一致。
- `vision/bikes.py` 的 `one_per_bike` 加了一条：两个框里，一个有 85 % 以上落在另一个里面，就是同一辆车，留分高的。
  - 治的是同一辆车的一截另出一个框：2127R 最远那辆的车尾、1158B 人偶左边露出的那一截。
  - 标注里两辆真车互相盖住最多一半，所以留了余量。
- 结果和改前改后对照表：交付说明（工作树 `runs/people_1117/DELIVERY_1120.md`）。
