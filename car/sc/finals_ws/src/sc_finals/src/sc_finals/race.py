"""The race-day start (scripts/race_start.py; 11-21, user: "照这样做"): the practice script records a navigation bag
(rosbag: training 11-09, "查到了就是直接算你作弊") and keeps the raw pictures, so the race starts through this one,
which checks first and then hands over to finals_start.py (screen recording + the four windows):
- judge_host is required (the referee machine, announced on the field: the line at the top of the big screen); with
  it finals_node reports to the referee system and keeps no raw pictures. An address without a port gets the
  接入说明's 8080.
- raw_frames is always false; no bag (finals_start.py never records one: only the practice script did).
- two maps (launch/finals_nav.launch): map for AMCL, the boards where they stand; costmap_map for the planner, its
  walls on the white lines.
- the rest from ~/sc_site/race.env (KEY=VALUE, one a line; written once on the field), else the school's values.
Checks: ROS not running yet, no bag being recorded, both maps and the mission there, the infrared device there, the
referee machine answering /api/hello (does not start the clock), disk space."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request

from . import screen

DEFAULTS = (('map', 'sc_school_1121_b42'), ('costmap_map', 'sc_school_1113_nosign'),
            ('mission', '~/sc_site/mission_school_lanes.yaml'),
            ('thermal_serial', '/dev/serial/by-id/usb-Nuvoton_USB_Virtual_COM-if00'), ('team', '神临'),
            ('judge_host', ''))
ENV_FILE = '~/sc_site/race.env'
JUDGE_PORT = 8080
MIN_FREE_GB = 3.0                     # the screen recording takes 45-115 MB a round; the pictures a few MB
KNOWN = set(screen.CHASSIS_ARGS) | set(screen.NAV_ARGS) | set(screen.VISION_ARGS)
OK, WARN, FAIL = 'ok', 'warn', 'fail'


def read_env(path):
    """KEY=VALUE lines of race.env (keys as the launch arguments: map, costmap_map, mission, thermal_serial, team,
    judge_host); '#' comments and blank lines skipped, quotes round a value dropped. {} when there is no file."""
    out = {}
    if not path or not os.path.isfile(path):
        return out
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            if '=' not in line:
                continue
            key, value = (s.strip() for s in line.split('=', 1))
            if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
                value = value[1:-1]
            out[key.lower()] = value
    return out


def judge_url(host):
    """The referee machine's address as finals_node is to use it: http:// and port 8080 added when not given."""
    host = (host or '').strip().rstrip('/')
    if not host:
        return ''
    if '://' not in host:
        host = 'http://' + host
    if not re.search(r'://[^/]+:\d+', host):
        scheme, rest = host.split('://', 1)
        name, _, path = rest.partition('/')
        host = '%s://%s:%d%s' % (scheme, name, JUDGE_PORT, '/' + path if path else '')
    return host


def race_args(argv, env):
    """(settings, the other launch arguments, errors) from name:=value arguments over race.env over the defaults."""
    settings, extra, errors = dict(DEFAULTS), [], []
    for key, value in env.items():
        if key in settings:
            settings[key] = value
        else:
            errors.append('%s 里的 %s 不认识（可写：%s）' % (ENV_FILE, key, '、'.join(k for k, _ in DEFAULTS)))
    for arg in argv:
        if ':=' not in arg:
            errors.append('参数 %r 不是 名字:=值 的写法' % arg)
            continue
        key, value = arg.split(':=', 1)
        if key in settings:
            settings[key] = value
        elif key == 'raw_frames':
            if value.strip().lower() not in ('false', '0', 'no', ''):
                errors.append('比赛不存原图：raw_frames 只能是 false')
        elif key in KNOWN:
            extra.append(arg)
        else:
            errors.append('不认识的参数 %r' % key)
    settings['judge_host'] = judge_url(settings['judge_host'])
    if not settings['judge_host']:
        errors.append('没给裁判机地址：比赛要上报裁判系统，加 judge_host:=<大屏顶部那行，如 192.0.2.10:8080>')
    if not settings['team'].strip():
        errors.append('队名 team 是空的')
    for key in ('map', 'costmap_map', 'mission'):
        if not settings[key].strip():
            errors.append('%s 是空的' % key)
    return settings, extra, errors


def launch_args(settings, extra=()):
    """The arguments for finals_start.py: both maps, the mission, the infrared, the referee machine, no raw pictures."""
    return (['map:=' + settings['map'], 'costmap_map:=' + settings['costmap_map'],
             'mission:=' + os.path.expanduser(settings['mission']), 'thermal_serial:=' + settings['thermal_serial'],
             'judge_host:=' + settings['judge_host'], 'team:=' + settings['team'], 'raw_frames:=false'] + list(extra))


def device_path(value):
    """The file of an infrared argument: '/dev/ttyACM0' or 'serial:/dev/ttyACM0:921600'."""
    if value.startswith('serial:'):
        return value.split(':')[1]
    return value


def checks(settings, probe, skip_hello=False):
    """[(OK | WARN | FAIL, what)]: a FAIL and the race is not started."""
    rows = []
    rows.append((FAIL, 'ROS 已经开着（多半是练习时开的）：先停掉再开') if probe.ros_running()
                else (OK, 'ROS 还没开'))
    rows.append((FAIL, '有 rosbag 在录包：比赛禁止，先停掉') if probe.bag_running()
                else (OK, '没有在录包'))
    if probe.recording():
        rows.append((WARN, '上一次的录屏还在录（finals_start.py stop 能停）'))
    for key, what in (('map', '定位用的图'), ('costmap_map', '规划用的图')):
        found, text = probe.map_files(settings[key])
        rows.append((OK if found else FAIL, '%s %s：%s' % (what, settings[key], text)))
    ok, text = probe.mission(os.path.expanduser(settings['mission']))
    rows.append((OK if ok else FAIL, '比赛配置 %s：%s' % (settings['mission'], text)))
    dev = device_path(settings['thermal_serial'])
    rows.append((OK, '红外模块 %s 在' % dev) if probe.exists(dev)
                else (WARN, '红外模块 %s 不在：D 楼会读不到（插好再开）' % dev))
    if skip_hello:
        rows.append((WARN, '没有自检裁判机（--skip-hello）'))
    else:
        ok, text = probe.hello(settings['judge_host'], settings['team'])
        rows.append((OK if ok else FAIL, '裁判机 %s 自检（不触发计时）：%s' % (settings['judge_host'], text)))
    free = probe.free_gb()
    rows.append((OK, '磁盘剩 %.1f GB' % free) if free >= MIN_FREE_GB
                else (WARN, '磁盘只剩 %.1f GB：录屏可能录不完' % free))
    return rows


class Probe:
    """What checks() asks, on the car."""

    def _pgrep(self, *args):
        try:
            return subprocess.run(['pgrep'] + list(args), stdout=subprocess.DEVNULL).returncode == 0
        except OSError:
            return False

    def ros_running(self):
        return self._pgrep('-x', 'rosmaster') or self._pgrep('-f', 'roslaunch')

    def bag_running(self):
        return self._pgrep('-x', 'record')           # rosbag's recorder (lib/rosbag/record)

    def recording(self):
        path = os.path.expanduser('~/sc_finals_out/screen/recording.json')
        try:
            with open(path, encoding='utf-8') as f:
                pid = int(json.load(f)['pid'])
            os.kill(pid, 0)
            return True
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def map_files(self, name):
        try:
            pkg = subprocess.run(['rospack', 'find', 'mobot_nav'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 universal_newlines=True).stdout.strip()
        except OSError:
            pkg = ''
        if not pkg:
            return False, '找不到厂家的 mobot_nav 包（rospack find mobot_nav）'
        yaml_path = os.path.join(pkg, 'maps', name + '.yaml')
        if not os.path.isfile(yaml_path):
            return False, '没有 %s' % yaml_path
        image = ''
        with open(yaml_path, encoding='utf-8') as f:
            for line in f:
                if line.strip().startswith('image:'):
                    image = line.split(':', 1)[1].strip().strip('"\'')
        image_path = image if os.path.isabs(image) else os.path.join(os.path.dirname(yaml_path), image)
        if not image or not os.path.isfile(image_path):
            return False, '%s 写的图片 %s 不在' % (yaml_path, image or '（没写）')
        return True, '%s（图片 md5 %s）' % (yaml_path, md5(image_path)[:8])

    def mission(self, path):
        if not os.path.isfile(path):
            return False, '文件不在'
        try:
            from .plan import load
            m = load(path)
        except ImportError as e:                        # the check needs PyYAML: say so, do not stop the race
            return True, 'md5 %s（没检查内容：%s）' % (md5(path)[:8], e)
        except Exception as e:
            return False, '读不了：%s: %s' % (type(e).__name__, e)
        return True, 'md5 %s，%d 个点，路线 %s' % (md5(path)[:8], len(m.points), '、'.join(sorted(m.routes)))

    def exists(self, path):
        return os.path.exists(path)

    def hello(self, host, team):
        data = json.dumps({'team': team}).encode('utf-8')
        req = urllib.request.Request(host + '/api/hello', data=data, headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=3) as r:
                body = r.read().decode('utf-8', 'replace')
        except urllib.error.HTTPError as e:            # 403: the desk is locked to another team (接入说明)
            try:
                said = json.loads(e.read().decode('utf-8', 'replace')).get('message', '')
            except Exception:
                said = ''
            return False, 'HTTP %d %s%s' % (e.code, said, '（请裁判切到本队，或核对 team）' if e.code == 403 else '')
        except Exception as e:                         # no network, timeout
            return False, '%s: %s' % (type(e).__name__, e)
        try:
            said = json.loads(body)
        except ValueError:
            return True, body[:120]
        if isinstance(said, dict) and said.get('ok') is False:
            return False, str(said.get('message') or body[:120])
        return True, str(said.get('message', body[:120]) if isinstance(said, dict) else body[:120])

    def free_gb(self):
        path = os.path.expanduser('~/sc_finals_out')
        while not os.path.isdir(path):
            path = os.path.dirname(path)
        return shutil.disk_usage(path).free / 1e9


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
