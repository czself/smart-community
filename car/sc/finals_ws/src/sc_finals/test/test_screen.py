"""The round's windows and screen recording on the car (src/sc_finals/screen.py, scripts/finals_start.py --dry-run):
four windows inside the screen, recognition on the right, the launch arguments to the right terminals, the vendor's
RViz configuration only moved (the vendor file untouched), the ffmpeg command, nothing started by a dry run."""
import os
import subprocess
import sys

import pytest

from sc_finals import screen

HERE = os.path.dirname(os.path.abspath(__file__))
START = os.path.join(HERE, '..', 'scripts', 'finals_start.py')
RVIZ = """Panels:
  - Class: rviz/Displays
    Help Height: 78
Visualization Manager:
  Class: ""
  Displays:
    - Class: rviz/Map
      Name: Map
Window Geometry:
  Displays:
    collapsed: false
  Height: 1016
  Hide Left Dock: false
  Hide Right Dock: false
  QMainWindow State: 000000ff00000000fd
  Width: 1848
  X: 72
  Y: 27
"""


@pytest.mark.parametrize('W,H', [(1280, 720), (1920, 1080), (1024, 600)])
def test_layout_fills_the_screen_without_overlap(W, H):
    r = screen.layout(W, H)
    assert set(r) == set(screen.WINDOWS)
    for x, y, w, h in r.values():
        assert 0 <= x and 0 <= y and x + w <= W and y + h <= H and w >= W // 3 and h >= H // 6
    boxes = list(r.values())
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1], (a, b)
    vx, vy, vw, vh = r['vision']
    assert vx >= W // 2 - 1 and vh >= 0.9 * (H - screen.TOP_BAR)            # recognition: the whole right half
    assert sum(w * h for w, h in ((b[2], b[3]) for b in boxes)) >= 0.9 * W * (H - screen.TOP_BAR)


def test_terminal_geometry():
    assert screen.terminal_geometry((640, 28, 640, 692)) == '79x37+640+28'
    small = screen.terminal_geometry((0, 374, 640, 173), zoom=0.8)
    cols, rest = small.split('x')
    assert int(cols) > 79 and rest.endswith('+0+374')


def test_launch_arguments_go_to_their_terminals():
    got = screen.split_args(['map:=sandbox', 'color_width:=1280', 'color_height:=720', 'judge_host:=http://192.0.2.10:8080',
                             'team:=神临', 'thermal_serial:=/dev/ttyACM0', 'mono_device:=/dev/video4'])
    assert got == {'chassis': ['color_width:=1280', 'color_height:=720'], 'nav': ['map:=sandbox'],
                   'vision': ['judge_host:=http://192.0.2.10:8080', 'team:=神临', 'thermal_serial:=/dev/ttyACM0',
                              'mono_device:=/dev/video4']}
    for bad in (['--map', 'x'], ['map=x'], ['speed:=1']):
        with pytest.raises(ValueError):
            screen.split_args(bad)


def test_rviz_configuration_is_only_moved():
    out = screen.rviz_config(RVIZ, (0, 28, 640, 346))
    assert '  Height: 346\n' in out and '  Width: 640\n' in out and '  X: 0\n' in out and '  Y: 28\n' in out
    assert '  Hide Left Dock: true\n' in out and '  Hide Right Dock: true\n' in out
    assert '    Help Height: 78\n' in out                       # the same key elsewhere stays
    changed = [(a, b) for a, b in zip(RVIZ.splitlines(), out.splitlines()) if a != b]
    assert len(changed) == 6 and len(out.splitlines()) == len(RVIZ.splitlines())


def test_ffmpeg_records_the_whole_display_into_mkv():
    cmd = screen.ffmpeg_cmd('/tmp/s.mkv', (1280, 720), ':0', fps=10, crf=30, threads=1)
    s = ' '.join(cmd)
    assert cmd[0] == 'ffmpeg' and cmd[-1] == '/tmp/s.mkv' and '-nostdin' in cmd
    for part in ('-f x11grab', '-framerate 10', '-video_size 1280x720', '-i :0+0,0', '-c:v libx264', '-preset ultrafast',
                 '-threads 1', '-pix_fmt yuv420p'):
        assert part in s, part
    assert 'rosbag' not in s


def test_screen_size_from_xrandr():
    text = 'Screen 0: minimum 320 x 200, current 1280 x 720, maximum 8192 x 8192\nHDMI-1 connected primary 1280x720+0+0'
    assert screen.screen_size(text) == (1280, 720) and screen.screen_size('') is None


def test_dry_run_starts_nothing(tmp_path):
    cfg = tmp_path / 'nav.rviz'
    cfg.write_text(RVIZ, encoding='utf-8')
    env = dict(os.environ, HOME=str(tmp_path), DISPLAY=':7', PYTHONIOENCODING='utf-8')
    out = subprocess.run([sys.executable, START, '--dry-run', '--screen', '1280x720', '--rviz-config', str(cfg),
                          'map:=sandbox', 'judge_host:=http://192.0.2.10:8080', 'color_width:=1280'],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, universal_newlines=True, timeout=60)
    assert out.returncode == 0, out.stdout
    lines = out.stdout.splitlines()
    order = [l.split(']')[0][1:] for l in lines if l.startswith('[')]
    assert order == ['录屏', '底盘', '导航', 'RViz', '识别']             # recording first: from the one-key start
    text = out.stdout
    assert 'x11grab' in text and '-i :7+0,0' in text and '.mkv' in text
    assert 'roslaunch sc_finals finals_chassis.launch color_width:=1280' in text
    assert 'roslaunch sc_finals finals_nav.launch map:=sandbox' in text
    assert 'roslaunch sc_finals finals.launch vendor:=false camera:=false judge_host:=http://192.0.2.10:8080' in text
    assert '--geometry' in text and '识别' in text
    assert not os.path.exists(tmp_path / 'sc_finals_out')                 # nothing written, nothing started
    bad = subprocess.run([sys.executable, START, '--dry-run', '--screen', '1280x720', 'speed:=2'],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, universal_newlines=True, timeout=60)
    assert bad.returncode != 0 and '不认识的参数' in bad.stdout


def test_stop_without_a_recording(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), PYTHONIOENCODING='utf-8')
    out = subprocess.run([sys.executable, START, 'stop'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                         universal_newlines=True, timeout=60)
    assert out.returncode == 0 and '没有在录屏' in out.stdout
