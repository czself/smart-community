"""The windows of a round on the car's desktop and its screen recording (training 2026-11-09: record the screen from
the one-key start; the chassis terminal, the navigation terminal, RViz and the recognition terminal must be in the
picture, the first three may be small, recognition on the right; no rosbag).

Pure Python 3.8 (no ROS): scripts/finals_start.py uses it on the car (Ubuntu 20.04, GNOME on Xorg, gnome-terminal,
ffmpeg 4.2 with libx264: dpkg list of the car, 2026-11-07). Layout on a W x H screen: RViz top left (half the width,
half the height), the chassis terminal (vendor bringup + the Dabai camera) and the navigation terminal (vendor
map_server + AMCL + move_base) under it, the recognition terminal (finals_node) the whole right half.
"""
import re

WINDOWS = ('rviz', 'chassis', 'nav', 'vision')
TITLES = {'rviz': 'RViz', 'chassis': '底盘', 'nav': '导航', 'vision': '识别'}
TOP_BAR = 28                       # GNOME's top bar
# finals.launch arguments by the terminal that takes them (the rest of finals.launch's go to the recognition one)
CHASSIS_ARGS = ('color_width', 'color_height', 'color_fps', 'camera', 'guard', 'cmd_timeout')
NAV_ARGS = ('map', 'costmap_map', 'dwa_max_vel_x', 'dwa_min_vel_x', 'dwa_min_vel_theta', 'dwa_max_vel_theta', 'dwa_acc_lim_x', 'dwa_acc_lim_y', 'dwa_acc_lim_theta',
            'dwa_xy_goal_tolerance', 'dwa_yaw_goal_tolerance', 'dwa_forward_point_distance', 'dwa_sim_time',
            'dwa_trans_stopped_vel', 'dwa_theta_stopped_vel', 'nav_controller_frequency', 'nav_oscillation_timeout')
# The race's navigation (school mat, runs/finals/nav_tune_1116/NOTES.md). "V4", 11-17: the base starts 0.7 s after a
# 0.3 m/s command but 1.8 s after 0.12 m/s, what DWA may give first from rest at acc_lim_x 0.6, so 1.2; sim_time 1.0
# (vendor 1.8) brakes later before a goal; a goal counts as reached below 0.15 m/s / 0.3 rad/s (DWA default 0.1 / 0.1).
# The rest as tested since 11-16 (0.3 m/s, 0.6-1.2 rad/s, 7 cm / 0.1 rad). Whole route L 387 s (506 s with the
# vendor-based values of 11-16). "W10", 11-18 (user: the default): DWA asks at most odom's speed + acc_lim x 0.2 s,
# and odom says 0 for the 0.7-1.6 s the base takes to start, so a turn from rest was asked 0.64 rad/s all that time
# (acc_lim_theta 3.2, DWA's default) and a start ahead 0.24 m/s: acc_lim_theta 5.0 asks 1.0 rad/s, acc_lim_x 2.0
# 0.3 m/s; the end of a turn stays at min_vel_theta 0.6 (raising that made turns overshoot 5-9 deg). Driving on route
# L 275.6 -> 227.0 s, route R 266.0 -> 237.6 s, no more line presses, arrival heading within 6.5 deg.
# The one-key start puts them in unless given (with_nav_defaults).
NAV_DEFAULTS = {'dwa_max_vel_x': '0.3', 'dwa_min_vel_theta': '0.6', 'dwa_max_vel_theta': '1.2', 'dwa_acc_lim_x': '2.0',
                'dwa_acc_lim_theta': '5.0', 'dwa_xy_goal_tolerance': '0.07', 'dwa_yaw_goal_tolerance': '0.1',
                'dwa_sim_time': '1.0', 'dwa_trans_stopped_vel': '0.15', 'dwa_theta_stopped_vel': '0.3'}
VISION_ARGS = ('mission', 'out', 'resume', 'background', 'background_tasks', 'raw_frames', 'thermal_device', 'thermal_topic', 'thermal_serial', 'mono_device',
               'mono_width', 'mono_height', 'mono_fps', 'mono_controls', 'vision_threads', 'judge_host', 'team',
               'color_exposure', 'color_gain')      # set by finals_node through the driver's services


def layout(W, H):
    """Window name -> (x, y, w, h) in pixels of a W x H screen."""
    top = TOP_BAR if H > 400 else 0
    h = H - top
    half, left = W // 2, W - W // 2
    return {'rviz': (0, top, half, h // 2),
            'chassis': (0, top + h // 2, half, h // 4),
            'nav': (0, top + h // 2 + h // 4, half, h - h // 2 - h // 4),
            'vision': (half, top, left, h)}


CHAR = (8, 17)          # px of one character of gnome-terminal's default monospace font at zoom 1 (about)
CHROME = (4, 56)        # px of the window border, title bar and menu bar


def terminal_geometry(rect, zoom=1.0):
    """gnome-terminal --geometry COLSxROWS+X+Y filling a rectangle at that text zoom (sizes are in characters)."""
    x, y, w, h = rect
    cols = max(20, int((w - CHROME[0]) / (CHAR[0] * zoom)))
    rows = max(4, int((h - CHROME[1]) / (CHAR[1] * zoom)))
    return '%dx%d+%d+%d' % (cols, rows, x, y)


def with_nav_defaults(args):
    """'name:=value' arguments with NAV_DEFAULTS added for the names not given (a given value wins)."""
    given = {a.partition(':=')[0] for a in args}
    return list(args) + ['%s:=%s' % (k, v) for k, v in NAV_DEFAULTS.items() if k not in given]


def split_args(args):
    """'name:=value' arguments of finals.launch -> {'chassis': [...], 'nav': [...], 'vision': [...]};
    ValueError for anything else."""
    out = {'chassis': [], 'nav': [], 'vision': []}
    for a in args:
        name, sep, _ = a.partition(':=')
        if not sep or not name:
            raise ValueError('参数要写成 名字:=值，这个不对：%r' % a)
        if name in CHASSIS_ARGS:
            out['chassis'].append(a)
        elif name in NAV_ARGS:
            out['nav'].append(a)
        elif name in VISION_ARGS:
            out['vision'].append(a)
        else:
            raise ValueError('不认识的参数 %r（可用：%s）' % (name, ', '.join(CHASSIS_ARGS + NAV_ARGS + VISION_ARGS)))
    return out


def rviz_config(text, rect):
    """The vendor's RViz configuration with the window put at rect (x, y, w, h) and the side docks hidden, so a
    small window is mostly the map view. Everything else stays."""
    x, y, w, h = rect
    lines, inside = [], False
    for line in text.splitlines():
        if line.startswith('Window Geometry:'):
            inside = True
        elif inside and line and not line.startswith(' '):
            inside = False
        if inside:
            for key, value in (('Height', h), ('Width', w), ('X', x), ('Y', y),
                               ('Hide Left Dock', 'true'), ('Hide Right Dock', 'true')):
                if re.match(r'^  %s: ' % re.escape(key), line):
                    line = '  %s: %s' % (key, value)
        lines.append(line)
    return '\n'.join(lines) + '\n'


def ffmpeg_cmd(out, size, display=':0.0', fps=10, crf=30, threads=1):
    """Screen recording of the whole X display (x11grab) into a Matroska file (still playable when the recording is
    cut off), H.264 ultrafast on `threads` threads to leave the CPU to recognition."""
    W, H = size
    return ['ffmpeg', '-hide_banner', '-loglevel', 'warning', '-nostdin',
            '-f', 'x11grab', '-draw_mouse', '1', '-framerate', str(fps), '-video_size', '%dx%d' % (W, H),
            '-i', '%s+0,0' % display,
            '-c:v', 'libx264', '-preset', 'ultrafast', '-tune', 'zerolatency', '-crf', str(crf),
            '-pix_fmt', 'yuv420p', '-threads', str(threads), '-g', str(2 * fps), '-y', out]


def screen_size(xrandr_text):
    """(W, H) from `xrandr --current` ("Screen 0: minimum ..., current 1280 x 720, ..."), or None."""
    m = re.search(r'current (\d+) x (\d+)', xrandr_text or '')
    return (int(m.group(1)), int(m.group(2))) if m else None
