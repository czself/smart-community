#!/usr/bin/env bash
# 决赛车一键检查 / 安装（Ubuntu 20.04 + ROS Noetic + 系统 Python 3.8；AMD R2314 只有 CPU，没有 NVIDIA）
#
#   bash car_setup.sh check                     只检查、列出缺什么，不改任何东西（默认）
#   bash car_setup.sh install [--wheels DIR]    建 Python 环境 ~/sc_finals_venv、装 requirements-car.txt 和（不带依赖）
#                                               requirements-car-nodeps.txt（给了 DIR 就离线装），
#                                               再编译 finals_ws（catkin_make），最后再检查一遍
#   bash car_setup.sh wheels DIR --python PY38  （开发机上、能上网）把 Python 3.8 / x86_64 的离线包下载到 DIR；PY38 必须是 3.8
#   bash car_setup.sh bundle OUT.tar.gz [--wheels DIR]   （开发机上）把 sc_finals、sc_vision（和离线包）打成一个包
#   bash car_setup.sh vendor                    只打印会叠加在哪个厂家工作空间上、怎么找到的
# 选项：--venv DIR（默认 ~/sc_finals_venv）  --python PY（建环境的解释器，默认 /usr/bin/python3）
#       --index URL（在线装的镜像，默认阿里云）  --no-build（install 不编译）  --no-smoke（check 不跑识别冒烟测试）
#       --vendor-ws DIR（直接指定厂家工作空间，也可以设环境变量 SC_VENDOR_WS）
# 厂家工作空间：车上 ~/BOT/ 下有 6 种车型的，这台车用的是 ~/robot_ws（符号链接，指向 ~/BOT/MO-ASSEMBOTS-X/robot_ws，
#   厂家的 ~/.bashrc 也 source 它）。按 --vendor-ws → ~/robot_ws → ~/BOT/$MOBOT_MODEL/robot_ws（~/.mobot_model_env）
#   → 全盘找（找到几个时优先 MO-ASSEMBOTS-X，并提示）的顺序定。
#
# 到货当天：开发机上 bundle → U 盘拷到车上 → mkdir -p ~/sc && tar xzf sc_car.tar.gz -C ~/sc
#           → bash ~/sc/finals_ws/src/sc_finals/tools/car_setup.sh install --wheels ~/sc/wheelhouse
# 不用 sudo：Python 包都装在 ~/sc_finals_venv（--system-site-packages，能 import rospy 等 ROS 包），删掉这个目录就恢复原样；
# 用系统 python3 启动的 finals_node、fake_nav.py 会自己换到这个环境的解释器（src/sc_finals/venv.py）。
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
PKG=$(dirname "$HERE")                          # finals_ws/src/sc_finals
REPO=$(cd "$PKG/../../.." && pwd)
WS=$REPO/finals_ws
VISION=$REPO/sc_ws/src/sc_vision
REQ=$HERE/requirements-car.txt
REQ_NODEPS=$HERE/requirements-car-nodeps.txt     # 不带依赖装的包
VENV=$HOME/sc_finals_venv
PY=/usr/bin/python3
INDEX=https://mirrors.aliyun.com/pypi/simple/
PIP_PIN=pip==24.3.1                             # 系统的 pip 20.0 认不得 manylinux_2_28（onnxruntime 1.19 要），环境里装新的
WHEELS=""; BUILD=1; SMOKE=1
TMPD=${TMPDIR:-/tmp}/sc_finals_$(id -u)            # 草稿文件（编译日志、冒烟测试）：每个用户一个目录，别的用户留下的挡不住
VENDOR_WS=${SC_VENDOR_WS:+$(readlink -f "$SC_VENDOR_WS")}
MODEL=MO-ASSEMBOTS-X                             # 这台车的型号（保修卡）：全盘找到几个厂家工作空间时优先它
CMD=${1:-check}; [ $# -gt 0 ] && shift
POS=()
while [ $# -gt 0 ]; do
  case $1 in
    --venv) VENV=$2; shift ;;
    --python) PY=$2; shift ;;
    --index) INDEX=$2; shift ;;
    --wheels) WHEELS=$(readlink -f "$2"); shift ;;
    --vendor-ws) VENDOR_WS=$(readlink -f "$2"); shift ;;
    --no-build) BUILD=0 ;;
    --no-smoke) SMOKE=0 ;;
    *) POS+=("$1") ;;
  esac
  shift
done
# 车上的 glibc 是 2.31：离线包只收 manylinux_2_31 及更老的 wheel（顺序 = 优先级，和 pip 在 20.04 上自己选的一样）
PLATFORMS=()
for v in $(seq 31 -1 17); do PLATFORMS+=(--platform "manylinux_2_${v}_x86_64"); done
PLATFORMS+=(--platform manylinux2014_x86_64 --platform manylinux2010_x86_64 --platform manylinux1_x86_64 --platform any)

MISSING=(); WARNS=()
ok()   { printf '[ OK ] %s\n' "$1"; }
info() { printf '[信息] %s\n' "$1"; }
miss() { printf '[缺少] %s\n' "$1"; [ -n "$2" ] && printf '       → %s\n' "$2"; MISSING+=("$1${2:+（$2）}"); }
warn() { printf '[注意] %s\n' "$1"; [ -n "$2" ] && printf '       → %s\n' "$2"; WARNS+=("$1"); }
ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]; }      # $1 >= $2
has_mobot_nav() { [ -n "$(find -L "$1/src" -maxdepth 4 -type f -path '*/mobot_nav/package.xml' 2>/dev/null | head -n1)" ]; }
vendor_ws() {                                   # 厂家工作空间（有 mobot_nav 的那个）：打印"根目录<Tab>怎么找到的"，找不到不打印
  local model ws cands=() c
  if [ -n "$VENDOR_WS" ]; then printf '%s\t%s\n' "$VENDOR_WS" "--vendor-ws / SC_VENDOR_WS 指定"; return; fi
  if has_mobot_nav "$HOME/robot_ws"; then
    printf '%s\t%s\n' "$(readlink -f "$HOME/robot_ws")" "~/robot_ws（厂家 ~/.bashrc 用的那个）"; return
  fi
  model=${MOBOT_MODEL:-$(grep -oE 'MOBOT_MODEL=[^[:space:];]+' "$HOME/.mobot_model_env" 2>/dev/null | tail -n1 | cut -d= -f2 | tr -d "\"'")}
  if [ -n "$model" ] && has_mobot_nav "$HOME/BOT/$model/robot_ws"; then
    printf '%s\t%s\n' "$(readlink -f "$HOME/BOT/$model/robot_ws")" "~/BOT/\$MOBOT_MODEL（$model）"; return
  fi
  while IFS= read -r c; do cands+=("$c"); done < <(find "$HOME" /opt -maxdepth 7 -type f -path '*/mobot_nav/package.xml' 2>/dev/null \
    | grep -v "^$REPO/" | sed 's,/src/.*,,' | sort -u)
  [ ${#cands[@]} = 0 ] && return
  ws=${cands[0]}
  for c in "${cands[@]}"; do case $c in */$MODEL/*) ws=$c; break ;; esac; done
  ws=$(readlink -f "$ws")
  if [ ${#cands[@]} = 1 ]; then printf '%s\t%s\n' "$ws" "全盘找到"
  else printf '%s\t%s\n' "$ws" "全盘找到 ${#cands[@]} 个（${cands[*]}），用了这个；不对就加 --vendor-ws DIR"; fi
}

do_check() {
  echo "== 系统"
  local os cpu simd mem disk glibc
  os=$(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME")
  case $os in *20.04*) ok "系统 $os（$(uname -m)）" ;; *) warn "系统是 ${os:-未知}，比赛车应为 Ubuntu 20.04" ;; esac
  [ "$(uname -m)" = x86_64 ] || miss "CPU 架构 $(uname -m)：离线包和 onnxruntime 都是 x86_64 的"
  cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')
  grep -qw avx2 /proc/cpuinfo && simd=AVX2 || simd=""
  ok "CPU $cpu，$(nproc) 个逻辑核${simd:+，有 $simd}"
  [ -n "$simd" ] || warn "CPU 没有 AVX2，onnxruntime 会慢很多"
  mem=$(awk '/MemTotal/{printf "%.1f", $2/1048576}' /proc/meminfo)
  disk=$(df -Pm "$HOME" | awk 'NR==2{printf "%.1f", $4/1024}')
  ok "内存 $mem GB，$HOME 剩余 $disk GB"
  awk "BEGIN{exit !($disk < 3)}" && miss "磁盘剩余不到 3 GB（Python 依赖约 0.6 GB，每轮输出图另算）"
  glibc=$(ldd --version 2>/dev/null | head -n1 | grep -oE '[0-9]+\.[0-9]+$')
  if ver_ge "${glibc:-0}" 2.28; then ok "glibc $glibc（onnxruntime 1.19 要 >= 2.28）"
  else miss "glibc ${glibc:-未知} < 2.28，装不了 onnxruntime 1.19" "requirements-car.txt 改用 onnxruntime==1.16.3"; fi

  echo "== ROS"
  if [ -f /opt/ros/noetic/setup.bash ]; then
    source /opt/ros/noetic/setup.bash
    ok "ROS $ROS_DISTRO（/opt/ros/noetic）"
    command -v catkin_make >/dev/null && ok "catkin_make" || miss "catkin_make" "sudo apt install ros-noetic-catkin"
    local m bad=()
    for m in rospy actionlib actionlib_msgs tf2_ros geometry_msgs sensor_msgs std_msgs nav_msgs move_base_msgs; do
      /usr/bin/python3 -c "import $m" 2>/dev/null || bad+=("$m")
    done
    if [ ${#bad[@]} = 0 ]; then ok "ROS 的 Python 包齐全（rospy actionlib tf2_ros move_base_msgs 等）"
    else for m in "${bad[@]}"; do miss "ROS 的 Python 包 $m" "sudo apt install ros-noetic-${m//_/-}"; done; fi
  else
    miss "没有 /opt/ros/noetic" "比赛车出厂应已装好 ROS Noetic；按厂家说明书检查"
  fi
  local ws how
  IFS=$'\t' read -r ws how < <(vendor_ws)
  if [ -z "$ws" ]; then warn "找不到厂家包 mobot_nav（finals.launch 要 include 它的 bringup_robot.launch、nav.launch）"
  elif [ ! -f "$ws/devel/setup.bash" ]; then miss "厂家工作空间 $ws 没有 devel/setup.bash（没编译过？）" "按厂家说明书编译，或 --vendor-ws 指定别的"
  else ok "厂家工作空间 $ws（$how）"; fi
  if [ -f "$WS/devel/setup.bash" ]; then
    source "$WS/devel/setup.bash"
    local p mn; p=$(rospack find sc_finals 2>/dev/null); mn=$(rospack find mobot_nav 2>/dev/null)
    [ -n "$p" ] && ok "finals_ws 已编译，sc_finals 在 $p" || miss "finals_ws/devel 在，但找不到 sc_finals" "bash $0 install"
    if [ -z "$mn" ]; then
      miss "finals_ws 没有叠在厂家工作空间上（找不到 mobot_nav）" "bash $0 install（会叠加在厂家工作空间上重新编译）"
    elif [ -n "$ws" ]; then                      # built on the right vendor workspace? (a wrong one: another car model's launch files)
      case $(readlink -f "$mn") in
        "$ws"/*) ok "finals_ws 叠在这个厂家工作空间上（mobot_nav 在 $mn）" ;;
        *) miss "finals_ws 叠在了别的厂家工作空间上：mobot_nav 在 $mn，应该是 $ws" "bash $0 install（重新配置并编译）" ;;
      esac
    fi
  else
    miss "finals_ws 还没编译" "bash $0 install"
  fi

  echo "== Python 环境 $VENV"
  if [ -x "$VENV/bin/python" ]; then
    local line kind text fix
    while IFS=$'\t' read -r kind text fix; do
      case $kind in OK) ok "$text" ;; MISS) miss "$text" "$fix" ;; WARN) warn "$text" "$fix" ;; *) echo "       $kind $text" ;; esac
    done < <("$VENV/bin/python" - 2>&1 <<'PYEOF'
import importlib, os, sys
def say(kind, text, fix=''):
    print('%s\t%s\t%s' % (kind, text, fix))
v = sys.version_info
say('OK' if v[:2] == (3, 8) else 'WARN', 'Python %d.%d.%d（%s）' % (v[0], v[1], v[2], sys.prefix),
    '' if v[:2] == (3, 8) else '车上应为 3.8')
def num(s):
    out = []
    for part in s.split('.')[:3]:
        digits = ''.join(c for c in part if c.isdigit())
        out.append(int(digits or 0))
    return tuple(out)
import subprocess
fix = 'bash car_setup.sh install'
# one interpreter per module: a failed `import cv2` leaves its package directory on sys.path
# (cv2/typing/ then shadows the typing module), and every later import in that process fails too
PROBE = r'''
import importlib, os, sys
name = sys.argv[1]
m = importlib.import_module(name)
ver = str(getattr(m, '__version__', ''))
if not ver:
    from importlib.metadata import version
    ver = version({'cv2': 'opencv-python-headless', 'yaml': 'PyYAML', 'PIL': 'Pillow'}.get(name, name))
extra = ''
if name == 'cv2':
    extra = 'sift' if hasattr(m, 'SIFT_create') else 'nosift'
elif name == 'onnxruntime':
    extra = 'cpu' if 'CPUExecutionProvider' in m.get_available_providers() else 'nocpu'
where = 'venv' if os.path.realpath(m.__file__).startswith(os.path.realpath(sys.prefix)) else os.path.dirname(os.path.dirname(m.__file__))
print('%s\t%s\t%s' % (ver, where, extra))
'''
for name, minimum in (('numpy', '1.21.6'), ('cv2', '4.4'), ('onnxruntime', '1.16'), ('rapidocr', ''), ('yaml', ''),
                      ('PIL', ''), ('shapely', ''), ('pyclipper', ''), ('omegaconf', ''), ('pytest', '')):
    r = subprocess.run([sys.executable, '-c', PROBE, name], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    if r.returncode:
        err = (r.stderr.strip().splitlines() or ['?'])[-1]
        hint = '车上装 libgl1，或重装成 opencv-python-headless（requirements-car.txt）' if 'libGL' in err else fix
        say('WARN' if name == 'pytest' else 'MISS', 'Python 包 %s（%s）' % (name, err[:100]), hint)
        continue
    ver, where, extra = (r.stdout.rstrip('\n').splitlines() or ['?\t?\t'])[-1].split('\t')[:3]   # last line: imports may print
    if minimum and num(ver) < num(minimum):
        say('MISS', '%s %s 太旧（要 >= %s，来自 %s）' % (name, ver, minimum, where), fix)
    elif extra == 'nosift':
        say('MISS', 'OpenCV %s 没有 SIFT（来自 %s）' % (ver, where), fix)
    elif extra == 'nocpu':
        say('MISS', 'onnxruntime %s 没有 CPUExecutionProvider' % ver, fix)
    else:
        say('OK', '%s %s（%s）' % (name, ver, where))
try:
    import rospy  # noqa: F401
    say('OK', '环境里能 import rospy（--system-site-packages + ROS 的 PYTHONPATH）')
except ImportError as e:
    say('MISS', '环境里 import 不了 rospy（%s）' % e, '先 source /opt/ros/noetic/setup.bash；环境要用 --system-site-packages 建')
PYEOF
)
  else
    miss "没有 Python 环境 $VENV" "bash $0 install"
  fi

  echo "== 模型和数据"
  local f=() x nt ng nf
  for x in models/yolo11n.onnx models/ocr/PP-OCRv6_det_small.onnx models/ocr/PP-OCRv6_rec_small.onnx \
           models/ocr/ch_ppocr_mobile_v2.0_cls_mobile.onnx models/traffic_parameters.json fonts/NotoSansSC.otf; do
    [ -s "$VISION/$x" ] || f+=("sc_vision/$x")
  done
  nt=$(ls "$VISION"/templates/*.png 2>/dev/null | wc -l); [ "$nt" = 18 ] || f+=("参考图 $nt/18 张")
  ng=$(ls "$PKG"/data/garbage/*.png 2>/dev/null | wc -l); [ "$ng" = 24 ] || f+=("垃圾贴纸 $ng/24 张")
  nf=$(ls "$PKG"/data/flame/*.png 2>/dev/null | wc -l); [ "$nf" -ge 1 ] || f+=("火焰参考图")
  [ -s "$PKG/data/bikes/bikes_yolo11n.onnx" ] || f+=("电动车模型 data/bikes/bikes_yolo11n.onnx")
  [ -s "$PKG/data/bins/lid_model.npz" ] || f+=("桶盖模型 data/bins/lid_model.npz")
  [ -f "$PKG/config/mission.yaml" ] || f+=("config/mission.yaml")
  if [ ${#f[@]} = 0 ]; then ok "齐全：YOLO11n ONNX、OCR 模型 3 个、人物参考图 18 张、字体、垃圾贴纸 24 张、火焰 $nf 张、电动车模型、桶盖模型、mission.yaml"
  else miss "缺文件：${f[*]}" "重新拷 bundle（开发机上 bash car_setup.sh bundle）"; fi

  echo "== 设备（只列出来，对照说明书）"
  local vids s="" d
  vids=$(ls /dev/video* 2>/dev/null | tr '\n' ' ')
  info "相机设备：${vids:-没有 /dev/video*}（Dabai 彩色 + 深度；插上单目 JR DF500 后多出来的给 mono_device）"
  command -v v4l2-ctl >/dev/null && v4l2-ctl --list-devices 2>/dev/null | sed 's/^/       /' | head -n 20
  if [ -x "$VENV/bin/python" ]; then              # by USB port, with the USB ids: the JR DF500 in its fallback mode?
    local kind text fix
    while IFS=$'\t' read -r kind text fix; do
      case $kind in INFO) info "$text" ;; WARN) warn "$text" "$fix" ;; esac
    done < <(PYTHONPATH="$PKG/src" "$VENV/bin/python" -m sc_finals.backends.mono --check 2>/dev/null)
  fi
  for d in /dev/video*; do                       # mowen is not in the video group: the desktop login gives the ACL
    [ -e "$d" ] || continue
    [ -r "$d" ] || { warn "打不开 $d（没有权限）" "在车的桌面上登录 mowen 后从桌面的终端运行（不在 video 组，SSH 里打不开相机）"; break; }
  done
  d=$(ls /dev/serial/by-id/*0416* /dev/ttyACM* 2>/dev/null | head -n1)
  info "红外 LSM8062（USB 串口 CDC，0416:b020）：${d:-没插或没认出来}${d:+ → thermal_serial:=$d}"
  for d in /dev/car_bringup /dev/imu /dev/ydlidar; do [ -e "$d" ] && s+="$d ✓  " || s+="$d ✗  "; done
  info "串口绑定（桌面上的 USB 端口绑定工具）：$s"

  if [ $SMOKE = 1 ] && [ -x "$VENV/bin/python" ]; then
    echo "== 识别冒烟测试（bench.py --quick，每项跑 1 次）"
    local log=$TMPD/bench_quick
    mkdir -p "$TMPD"
    if "$VENV/bin/python" "$HERE/bench.py" --quick --threads 4 --out $log.txt > $log.log 2>&1; then
      ok "10 项识别都能加载、结果对（$log.txt）"
    else
      miss "冒烟测试有错（$log.log）"; tail -n 14 $log.log | sed 's/^/       /'
    fi
  fi

  echo
  if [ ${#MISSING[@]} = 0 ]; then echo "结论：齐了（注意 ${#WARNS[@]} 条）"
  else echo "结论：缺 ${#MISSING[@]} 项"; for x in "${MISSING[@]}"; do echo "  - $x"; done; fi
  return ${#MISSING[@]}
}

ensure_pip() {                                  # 环境里要有自己的新 pip（不能用系统的 20.0）
  "$VENV/bin/python" -c 'import os, sys, pip; sys.exit(not os.path.realpath(pip.__file__).startswith(os.path.realpath(sys.prefix)))' \
    2>/dev/null && return 0
  local whl
  whl=$(ls "${WHEELS:-/nonexistent}"/pip-*.whl 2>/dev/null | head -n1)
  if [ -n "$whl" ]; then
    "$VENV/bin/python" "$whl/pip" install -q --ignore-installed --no-index --find-links "$WHEELS" pip
  elif "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    "$VENV/bin/python" -m pip install -q --ignore-installed -i "$INDEX" "$PIP_PIN"
  else
    mkdir -p "$TMPD" && curl -fsSL https://bootstrap.pypa.io/pip/3.8/get-pip.py -o "$TMPD/get-pip.py" && "$VENV/bin/python" "$TMPD/get-pip.py" -q -i "$INDEX" "$PIP_PIN"
  fi
  # 必须是环境自己的 pip：--system-site-packages 下系统的 pip 也 import 得到，但车上那是 20.0
  "$VENV/bin/python" -c 'import os, sys, pip; sys.exit(not os.path.realpath(pip.__file__).startswith(os.path.realpath(sys.prefix)))'
}

do_install() {
  local pv ws how log=$TMPD/catkin_make.log
  mkdir -p "$TMPD"
  [ -x "$PY" ] || { echo "没有解释器 $PY"; exit 1; }
  pv=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
  [ "$pv" = 3.8 ] || echo "[注意] $PY 是 Python $pv；requirements-car.txt 是按车上的 3.8 选的版本"
  if [ ! -x "$VENV/bin/python" ]; then
    echo "== 建 Python 环境 $VENV（--system-site-packages：环境里也能 import rospy 等 ROS 包）"
    "$PY" -m venv --system-site-packages --without-pip "$VENV" || exit 1
  fi
  echo "== 环境里的 pip"
  ensure_pip || { echo "装不上 pip：给 --wheels 离线包，或 sudo apt install python3-pip 后重试"; exit 1; }
  "$VENV/bin/python" -m pip --version
  echo "== 装 Python 依赖（$( [ -n "$WHEELS" ] && echo "离线：$WHEELS" || echo "在线：$INDEX")）"
  local src
  [ -n "$WHEELS" ] && src=(--no-index --find-links "$WHEELS") || src=(-i "$INDEX")
  "$VENV/bin/python" -m pip install --ignore-installed "${src[@]}" -r "$REQ" || exit 1
  # rapidocr 3.9.2 declares opencv_python (needs libGL); its other dependencies are in requirements-car.txt
  "$VENV/bin/python" -m pip install --ignore-installed --no-deps "${src[@]}" -r "$REQ_NODEPS" || exit 1
  local conflicts
  conflicts=$("$VENV/bin/python" -m pip check 2>&1 | grep -v -i -E '^rapidocr [0-9.]+ requires opencv[-_]python|^No broken requirements')
  [ -z "$conflicts" ] && echo "pip check：没有冲突（rapidocr 要的 opencv_python 由 headless 版代替）" || echo "[注意] pip check：$conflicts"
  if [ $BUILD = 1 ]; then
    echo "== 编译 finals_ws（catkin_make，日志 $log）"
    [ -f /opt/ros/noetic/setup.bash ] || { echo "没有 /opt/ros/noetic，不能编译"; exit 1; }
    source /opt/ros/noetic/setup.bash             # (this drops any workspace the calling shell had sourced)
    IFS=$'\t' read -r ws how < <(vendor_ws)
    if [ -n "$ws" ] && [ -f "$ws/devel/setup.bash" ]; then echo "叠加在厂家工作空间 $ws 上（$how）"; source "$ws/devel/setup.bash"
    else echo "[注意] 没找到厂家工作空间（mobot_nav）：先只编译 sc_finals；以后 --vendor-ws 指定后再 install 一次"; fi
    # --force-cmake: an earlier build on another workspace keeps its underlay until cmake runs again
    (cd "$WS" && catkin_make --force-cmake > $log 2>&1) || { tail -n 30 $log; echo "catkin_make 失败"; exit 1; }
    echo "编译完成：$WS/devel"
  fi
  echo
  do_check
  local n=$?
  cat <<EOF

以后每个终端（或写进 ~/.bashrc）：source $WS/devel/setup.bash（它已经带上了厂家工作空间 ${ws:-（没找到）}）
建图、打点（rosrun sc_finals record_points.py）后，比赛时在车的桌面上开终端（mission:= 一定要给：不给就用包里
config/mission.yaml 的占位坐标；导航参数不用写，一键启动默认用 11-17 实车定的一组，写了反而会盖掉它）：
  rosrun sc_finals finals_start.py map:=<地图名> mission:=\$HOME/sc_site/mission.yaml judge_host:=<裁判机地址>
  # 先录屏，再开底盘、导航、RViz、识别四个窗口
出发：rosrun sc_finals go.sh；停录屏：rosrun sc_finals finals_start.py stop
测速：$VENV/bin/python $HERE/bench.py
EOF
  return $n
}

do_wheels() {
  local W=${POS[0]} pv
  [ -n "$W" ] || { echo "用法：bash $0 wheels DIR --python <Python 3.8>"; exit 1; }
  pv=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])') || exit 1
  [ "$pv" = 3.8 ] || { echo "--python 要给 Python 3.8（现在是 $pv）：环境标记（python_version<...）要按 3.8 算"; exit 1; }
  mkdir -p "$W"
  "$PY" -m pip download -q --dest "$W" -i "$INDEX" "$PIP_PIN" || exit 1
  "$PY" -m pip wheel -q --no-deps --wheel-dir "$W" -i "$INDEX" antlr4-python3-runtime==4.9.3 || exit 1
  local target=(--only-binary=:all: --python-version 3.8 --implementation cp --abi cp38 --abi abi3 --abi none "${PLATFORMS[@]}")
  "$PY" -m pip download -q --dest "$W" --find-links "$W" -i "$INDEX" "${target[@]}" -r "$REQ" || exit 1
  "$PY" -m pip download -q --dest "$W" --no-deps -i "$INDEX" "${target[@]}" -r "$REQ_NODEPS" || exit 1
  # 只用 DIR 能不能装齐（和车上 install --wheels 一样的解析）
  rm -rf "$TMPD/wheels_check"
  "$PY" -m pip download -q --no-index --find-links "$W" --dest "$TMPD/wheels_check" "${target[@]}" -r "$REQ" pip \
    && "$PY" -m pip download -q --no-index --find-links "$W" --dest "$TMPD/wheels_check" --no-deps "${target[@]}" -r "$REQ_NODEPS" \
    || { echo "离线包不全"; exit 1; }
  echo "离线包：$W（$(ls "$W" | wc -l) 个文件，$(du -sh "$W" | cut -f1)）"
}

do_bundle() {
  local OUT=${POS[0]} files=()
  [ -n "$OUT" ] || { echo "用法：bash $0 bundle OUT.tar.gz [--wheels DIR]"; exit 1; }
  command -v git >/dev/null || { echo "bundle 要用 git 列文件"; exit 1; }
  OUT=$(readlink -f "$OUT")
  while IFS= read -r -d '' x; do [ -f "$REPO/$x" ] && files+=("$x"); done < \
    <(git -C "$REPO" -c core.quotepath=off ls-files -z --cached --others --exclude-standard -- finals_ws/src/sc_finals sc_ws/src/sc_vision)
  if [ -n "$WHEELS" ]; then
    tar czf "$OUT" --owner=0 --group=0 -C "$REPO" "${files[@]}" \
        -C "$(dirname "$WHEELS")" --transform "s,^$(basename "$WHEELS"),wheelhouse," "$(basename "$WHEELS")" || exit 1
  else
    tar czf "$OUT" --owner=0 --group=0 -C "$REPO" "${files[@]}" || exit 1
  fi
  echo "打包：$OUT（${#files[@]} 个源文件${WHEELS:+ + 离线包}，$(du -h "$OUT" | cut -f1)）"
  echo "车上：mkdir -p ~/sc && tar xzf $(basename "$OUT") -C ~/sc && bash ~/sc/finals_ws/src/sc_finals/tools/car_setup.sh install${WHEELS:+ --wheels ~/sc/wheelhouse}"
}

case $CMD in
  check) do_check ;;
  install) do_install ;;
  wheels) do_wheels ;;
  bundle) do_bundle ;;
  vendor) IFS=$'\t' read -r ws how < <(vendor_ws); [ -n "$ws" ] || { echo "找不到厂家工作空间（mobot_nav）"; exit 1; }
          printf '%s\n（%s）\n' "$ws" "$how" ;;
  *) sed -n '2,18p' "$0"; exit 1 ;;
esac
