#!/usr/bin/env python3
"""比赛一键启动：先开始录屏，再按屏幕摆好底盘、导航、RViz、识别四个窗口（11-09 培训：比赛时从一键启动起录屏，画面里要有
底盘终端、导航终端、RViz、识别终端，前三个可以小，识别放右边；禁止用 rosbag）。在车的桌面上（或 NoMachine 里）的终端运行：

  rosrun sc_finals finals_start.py [map:=地图名] [judge_host:=http://…] [其他 finals.launch 参数 …]
                                   [--no-record] [--fps 10] [--crf 30] [--screen 1280x720] [--dry-run]
  rosrun sc_finals finals_start.py stop       停止录屏（等 ffmpeg 收好尾）；status：看录屏还在不在

窗口：左上 RViz（厂家导航的 RViz 配置，复制一份改了窗口位置，厂家文件不动），左下"底盘"（finals_chassis.launch：厂家
bringup_robot.launch + Dabai 彩色相机）和"导航"（finals_nav.launch：厂家 nav.launch，地图 + AMCL + move_base，不开厂家的
RViz），右半边"识别"（finals.launch vendor:=false camera:=false：只有 finals_node；一轮完了或救援时在识别窗口 Ctrl-C，
再按它问的回车：开下一轮或接着续跑，src/sc_finals/rounds.py）。参数按名字分给各终端：
color_width / color_height / color_fps 和 camera 给底盘，map 给导航，其余给识别（color_exposure、color_gain 也给识别：
识别程序出发前用驱动的服务设曝光）。底盘终端先起（它带起 roscore），roscore 通了再起其他三个。
导航参数没给的，用比赛定的那组（screen.NAV_DEFAULTS：11-17 实车定的 V4，11-18 起换成 W10，起步加速度 acc_lim_x 2.0、
acc_lim_theta 5.0），给了的以给的为准。
录屏：ffmpeg 录整个桌面（x11grab，$DISPLAY），H.264 ultrafast、1 个线程、nice 10（把 CPU 留给识别），存
~/sc_finals_out/screen/screen_<时间>.mkv（mkv：断电或被杀也能播；要 mp4 用 ffmpeg -i x.mkv -c copy x.mp4 转）。一直录到
运行 stop。识别终端出现"准备就绪"后，裁判示意开始时运行 go.sh 出发。
  rosrun sc_finals finals_start.py rounds [finals.launch 参数 …]   识别窗口里跑的就是这个（finals.launch 一轮接一轮）
--dry-run：只打印要执行的命令，什么都不启动。
"""
import argparse
import datetime
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, 'src'))

from sc_finals import screen  # noqa: E402

OUT = os.path.expanduser('~/sc_finals_out/screen')
PID_FILE = os.path.join(OUT, 'recording.json')
VENDOR_RVIZ = ('mobot_nav', 'rviz/nav_single_rviz.rviz')


def workspace_setup():
    """devel/setup.bash of the finals workspace this package sits in (it overlays the vendor's), or None."""
    path = os.path.normpath(os.path.join(PKG, '..', '..', 'devel', 'setup.bash'))
    return path if os.path.isfile(path) else None


def in_terminal(title, rect, command, setup, zoom=1.0, rc=None):
    """gnome-terminal at rect running `command` in bash (the workspace sourced); the shell stays open afterwards, with
    rc as its startup file (~/.bashrc, then the workspace: the car's ~/.bashrc sources only the vendor's workspaces and
    a catkin setup.bash drops the others, so a command typed there afterwards would not find sc_finals)."""
    script = 'echo "==== %s ===="; %s%s; echo; echo "[%s 已结束：Ctrl-C 后可以在这里重新运行]"; exec bash%s' % (
        title, 'source %s; ' % shlex.quote(setup) if setup else '', command, title,
        ' --rcfile %s' % shlex.quote(rc) if rc else '')
    return ['gnome-terminal', '--title', title, '--geometry', screen.terminal_geometry(rect, zoom=zoom),
            '--zoom', '%.2f' % zoom, '--', 'bash', '-c', script]


def find_vendor_rviz(given=None):
    if given:
        return given if os.path.isfile(given) else None
    try:
        base = subprocess.run(['rospack', 'find', VENDOR_RVIZ[0]], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              universal_newlines=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    path = os.path.join(base, VENDOR_RVIZ[1]) if base else ''
    return path if os.path.isfile(path) else None


def master_up(timeout_s):
    """True once something answers on the ROS master's port (ROS_MASTER_URI, default localhost:11311)."""
    uri = os.environ.get('ROS_MASTER_URI', 'http://localhost:11311')
    host, _, port = uri.split('//')[-1].rstrip('/').partition(':')
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        try:
            with socket.create_connection((host or 'localhost', int(port or 11311)), 1.0):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def screen_size(given):
    if given:
        w, h = (int(v) for v in given.lower().split('x'))
        return w, h, '--screen'
    try:
        text = subprocess.run(['xrandr', '--current'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              universal_newlines=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        text = ''
    got = screen.screen_size(text)
    return (got[0], got[1], 'xrandr') if got else (1280, 720, '猜的（xrandr 读不到），用 --screen 指定')


def start(a, launch_args):
    try:
        parts = screen.split_args(screen.with_nav_defaults(launch_args))
    except ValueError as e:
        raise SystemExit(str(e))
    display = os.environ.get('DISPLAY', '')
    if not display and not a.dry_run:
        raise SystemExit('没有图形桌面（DISPLAY 为空）：要在车的桌面上或 NoMachine 里打开的终端运行')
    W, H, how = screen_size(a.screen)
    rects = screen.layout(W, H)
    setup = workspace_setup()
    rc = os.path.join(OUT, 'windows.bashrc') if setup else None
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    plan = []                                          # (what, command, log file or None)
    video = os.path.join(OUT, 'screen_%s.mkv' % stamp)
    if not a.no_record:
        plan.append(('录屏', screen.ffmpeg_cmd(video, (W, H), display or ':0', a.fps, a.crf), video + '.log'))
    plan.append(('底盘', in_terminal('底盘', rects['chassis'], 'roslaunch sc_finals finals_chassis.launch %s'
                                     % ' '.join(map(shlex.quote, parts['chassis'])), setup, zoom=0.8, rc=rc), None))
    plan.append(('导航', in_terminal('导航', rects['nav'], 'roslaunch sc_finals finals_nav.launch %s'
                                     % ' '.join(map(shlex.quote, parts['nav'])), setup, zoom=0.8, rc=rc), None))
    vendor = find_vendor_rviz(a.rviz_config)
    rviz_cfg = os.path.join(OUT, 'finals_rviz_%s.rviz' % stamp)
    rviz = ['rviz'] + (['-d', rviz_cfg] if vendor else [])
    plan.append(('RViz', ['bash', '-c', ('source %s; ' % shlex.quote(setup) if setup else '') + 'exec ' +
                          ' '.join(map(shlex.quote, rviz))], os.path.join(OUT, 'rviz_%s.log' % stamp)))
    plan.append(('识别', in_terminal('识别', rects['vision'], rounds_command(parts['vision']), setup, rc=rc), None))
    print('屏幕 %dx%d（%s），窗口：%s' % (W, H, how, '，'.join('%s %dx%d+%d+%d' % (screen.TITLES[k], r[2], r[3], r[0], r[1])
                                                         for k, r in rects.items())))
    print('RViz 配置：%s' % ('由 %s 改了窗口位置' % vendor if vendor else '没找到厂家的，用 RViz 默认'))
    if not setup:
        print('注意：没找到 finals_ws/devel/setup.bash，各终端只用 ~/.bashrc 里的环境')
    if a.dry_run:
        for what, cmd, log in plan:
            print('[%s] %s%s' % (what, ' '.join(map(shlex.quote, cmd)), '  > ' + log if log else ''))
        return 0
    os.makedirs(OUT, exist_ok=True)
    if rc:
        with open(rc, 'w', encoding='utf-8') as f:
            f.write('[ -f ~/.bashrc ] && . ~/.bashrc\n. %s\n' % shlex.quote(setup))
    if vendor:
        with open(vendor, encoding='utf-8') as f:
            text = f.read()
        with open(rviz_cfg, 'w', encoding='utf-8') as f:
            f.write(screen.rviz_config(text, rects['rviz']))
    for what, cmd, log in plan:
        if what == '录屏':
            rec = background(cmd, log, nice=10)
            time.sleep(1.5)
            if rec.poll() is not None:
                raise SystemExit('录屏没起来（ffmpeg 退出码 %s），看 %s；不录屏就加 --no-record' % (rec.returncode, log))
            with open(PID_FILE, 'w', encoding='utf-8') as f:
                json.dump({'pid': rec.pid, 'file': video, 'log': log, 'start': stamp}, f, ensure_ascii=False)
            print('录屏开始：%s（停止：rosrun sc_finals finals_start.py stop）' % video)
        elif what == 'RViz':
            background(cmd, log)
        else:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if what == '底盘' and not master_up(20.0):
            print('注意：20 s 内 roscore 没起来，其余窗口照样打开（会自己等 roscore）')
        time.sleep(0.5)
    print('窗口都开了。识别终端出现"准备就绪"后，裁判示意开始时运行：rosrun sc_finals go.sh；'
          '一轮完了或救援时在识别窗口 Ctrl-C，再按它问的回车')
    return 0


def background(cmd, log, nice=0):
    with open(log, 'ab') as f:
        return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                                preexec_fn=(lambda: os.nice(nice)) if nice else None)


def recording():
    try:
        with open(PID_FILE, encoding='utf-8') as f:
            rec = json.load(f)
        os.kill(rec['pid'], 0)
        return rec
    except (OSError, ValueError, KeyError):
        return None


def stop():
    rec = recording()
    if rec is None:
        print('没有在录屏')
        return 0
    os.kill(rec['pid'], signal.SIGINT)                    # ffmpeg finishes the file on SIGINT
    for _ in range(100):
        time.sleep(0.1)
        if recording() is None:
            break
    else:
        os.kill(rec['pid'], signal.SIGTERM)
    os.remove(PID_FILE)
    size = os.path.getsize(rec['file']) / 1e6 if os.path.isfile(rec['file']) else 0.0
    print('录屏已停止：%s（%.1f MB）' % (rec['file'], size))
    return 0


def status():
    rec = recording()
    if rec is None:
        print('没有在录屏')
        return 1
    size = os.path.getsize(rec['file']) / 1e6 if os.path.isfile(rec['file']) else 0.0
    print('正在录屏：%s（%.1f MB，%s 开始）' % (rec['file'], size, rec['start']))
    return 0


def rounds_command(args):
    """The 识别 window's command: finals.launch one round after another (rounds.py)."""
    return '%s %s rounds %s' % (shlex.quote(sys.executable), shlex.quote(os.path.join(HERE, 'finals_start.py')),
                                ' '.join(map(shlex.quote, args)))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['rounds']:
        from sc_finals import rounds
        setup = workspace_setup()
        again = ('source %s; ' % shlex.quote(setup) if setup else '') + rounds_command(argv[1:])
        return rounds.main(argv[1:], again=again)
    if argv[:1] == ['stop']:
        return stop()
    if argv[:1] == ['status']:
        return status()
    ap = argparse.ArgumentParser(description='比赛一键启动：录屏 + 底盘、导航、RViz、识别四个窗口')
    ap.add_argument('--no-record', action='store_true')
    ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--crf', type=int, default=30)
    ap.add_argument('--screen', help='WxH，默认用 xrandr 读')
    ap.add_argument('--rviz-config', help='改用这个 RViz 配置（默认厂家导航的 %s）' % '/'.join(VENDOR_RVIZ))
    ap.add_argument('--dry-run', action='store_true')
    a, rest = ap.parse_known_args(argv)
    return start(a, rest)


if __name__ == '__main__':
    sys.exit(main())
