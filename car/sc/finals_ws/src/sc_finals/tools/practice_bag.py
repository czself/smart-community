#!/usr/bin/env python3
"""练习时录导航数据（rosbag），分析完删掉（11-16 用户："每次小车运行的时候记录好rosbag用于做行为路径的数据样本……分析完
就删除就好"）。

**比赛时绝对不用**：组委会禁止 rosbag，查到算作弊（二期培训 11-09，0:58:16）。所以这个工具不在一键启动和 go.sh 里，
只在练习脚本里单独调用；节点 finals_node 设了裁判机地址（judge_host 不空，就是比赛）时拒绝录；不录相机和红外。

  python3 practice_bag.py start [--out ~/sc_practice_bags]   开始录（后台），打印包的路径
  python3 practice_bag.py stop [--out ~/sc_practice_bags]    停止录，等 rosbag 收好尾，打印包的路径
  python3 practice_bag.py analyse BAG [--mission M] [--keep] 读包：每个目标的开车 / 停站时间、压线次数、轨迹，
                                                             写 BAG 同名的 _summary.txt 和 _summary.csv，然后删掉包
                                                             （--keep 不删）

在车上用系统的 python3（source /opt/ros/noetic/setup.bash 之后，要 rosbag 库）。车道中线是按地图墙推的估计值
（ROADS，交接文档第 11 节"11-15 晚"那条），量过以后改这里。
"""
import argparse
import bisect
import json
import math
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))

OUT = os.path.expanduser('~/sc_practice_bags')
DEFAULT_MISSION = os.path.expanduser('~/sc_site/mission_school_lanes_full.yaml')
# where the car is and what move_base does: no camera, no thermal (small: ~10 MB for a 10 min round)
TOPICS = ['/amcl_pose', '/odom', '/tf', '/cmd_vel', '/cmd_vel_safe', '/scan', '/initialpose',
          '/move_base/goal', '/move_base/result', '/move_base/status', '/move_base/cancel',
          '/move_base/GlobalPlanner/plan', '/move_base/DWAPlannerROS/local_plan', '/rosout_agg']
# lane centres (x0, y0, x1, y1), metres, map frame: +x west, +y south; estimates from the map's walls
ROADS = {'north': (0.00, -0.06, 3.46, -0.06), 'left': (3.46, -0.06, 3.46, 3.32), 'branch': (1.87, 1.10, 3.46, 1.10),
         'middle': (1.87, 1.10, 1.87, 3.32), 'bottom': (0.68, 3.32, 3.46, 3.32), 'right': (0.68, -0.06, 0.68, 3.32)}
HALF = 0.30                                   # half a road (60 cm)
CAR_L, CAR_W = 0.35, 0.30
SAMPLES = [(sx * CAR_L / 2, sy * CAR_W / 2) for sx in (-1, 0, 1) for sy in (-1, 0, 1) if (sx, sy) != (0, 0)]


def pid_file(out):
    return os.path.join(out, 'recording.json')


def refuse_reason(judge_host):
    """Why not to record (a referee machine is set: this is the competition), or None."""
    if judge_host and str(judge_host).strip():
        return '设了裁判机地址 %s，这是比赛：比赛禁止 rosbag（查到算作弊），不录' % str(judge_host).strip()
    return None


def record_cmd(path):
    return ['rosbag', 'record', '-O', path, '--lz4', '--buffsize', '64'] + TOPICS


def point_of(pose, mission, near=0.10, turn=0.35):
    """The mission point a move_base goal was sent for: the nearest one within `near` m and `turn` rad. The junction
    turned to its params yaw_2 (no sign at the first place, looking at the second) is '<name>@2'."""
    best, key = None, None
    for name, p in mission.points.items():
        for label, yaw in ((name, p.pose[2]), (name + '@2', p.params.get('yaw_2'))):
            if yaw is None:
                continue
            d = math.hypot(p.pose[0] - pose[0], p.pose[1] - pose[1])
            dyaw = abs(math.atan2(math.sin(yaw - pose[2]), math.cos(yaw - pose[2])))
            if d <= near and dyaw <= turn and (key is None or (d + 0.1 * dyaw) < key):
                best, key = label, d + 0.1 * dyaw
    return best


def _close(pose, p, near=0.10, turn=0.35):
    dyaw = abs(math.atan2(math.sin(p[2] - pose[2]), math.cos(p[2] - pose[2])))
    return math.hypot(p[0] - pose[0], p[1] - pose[1]) <= near and dyaw <= turn


RESENT = '再发一次同一目标'      # ros1.py's warning before it sends a goal again (false arrival, or ABORTED + clear)


def stamp_of(msg, bag_t):
    """A message's own header stamp (s), else its bag time. The rosout warnings reach the bag through the rosout node,
    so their bag time can be after the goal sent right after them; the stamps keep the order."""
    try:
        s = msg.header.stamp.to_sec()
    except AttributeError:
        return bag_t
    return s if s > 0 else bag_t


def resent_flags(goal_times, rosout):
    """Per goal: is it the same goal sent again? ros1.py warns '…再发一次同一目标' between the two (after a false
    arrival, or after an ABORTED goal and clearing the costmaps)."""
    return [i > 0 and any(goal_times[i - 1] <= t <= goal_times[i] and RESENT in text for t, text in rosout)
            for i in range(len(goal_times))]


def name_goals(poses, mission, resent=None):
    """Names for move_base goal poses in the order sent. Several points can share a pose (a split turn's via point,
    vR_j_s = junction): matched along main + each route in order, the route that matches most goals wins. A goal
    flagged in `resent` (resent_flags: ros1.py sent the same goal again) keeps the name before it; one off
    the sequence (a manual one) gets the nearest point or None. Two different points at one pose can come back to back
    (a station between them skipped: v_a_in, v_a_w), so without the flag a same pose is the next point."""
    best = None
    for route in (mission.routes or {'': []}).values():
        seq, k, names, hits = list(mission.main) + list(route), 0, [], 0
        for i, pose in enumerate(poses):
            if resent and resent[i] and names:
                names.append(names[-1])                     # the same goal sent again (ros1.py after a false arrival)
                continue
            j = next((j for j in range(k, len(seq)) if _close(pose, mission.points[seq[j]].pose)), None)
            if j is None:
                names.append(point_of(pose, mission))
            else:
                names.append(seq[j])
                k, hits = j + 1, hits + 1
        if best is None or hits > best[0]:
            best = (hits, names)
    return best[1]


PREEMPTED, SUCCEEDED = 2, 3
PREEMPT_S = 0.5             # a PREEMPTED this soon after a goal was sent ends the goal before it


def legs(goals, results):
    """goals [(t, name)], results [(t, status)] in time order -> per goal: drive_s (goal sent -> result), stop_s
    (result -> next goal: the station's work, a light's wait), ok (status 3 = SUCCEEDED), passed (a via passed
    through, 11-18: its goal PREEMPTED by the next one, which the round sent while the car drove on; drive_s up to
    the next goal, stop_s 0). A result belongs to the last goal sent before it, a PREEMPTED within PREEMPT_S of a goal
    to the one before that."""
    mine = [[] for _ in goals]
    starts = [t for t, _ in goals]
    for rt, st in results:
        j = bisect.bisect_right(starts, rt) - 1
        if st == PREEMPTED and j >= 1 and rt - starts[j] <= PREEMPT_S:
            j -= 1
        if j >= 0:
            mine[j].append((rt, st))
    out = []
    for i, (t, name) in enumerate(goals):
        nxt = goals[i + 1][0] if i + 1 < len(goals) else None
        res = mine[i][0] if mine[i] else None
        passed = bool(res and res[1] == PREEMPTED and nxt is not None)
        end = nxt if passed else res[0] if res else (nxt if nxt is not None else t)
        out.append({'name': name, 't': round(t, 1), 'drive_s': round(end - t, 1),
                    'stop_s': round(nxt - end, 1) if nxt is not None else 0.0,
                    'ok': bool(res and res[1] == SUCCEEDED), 'passed': passed})
    return out


def _inside(x, y, roads, half):
    for x0, y0, x1, y1 in roads.values():
        if min(x0, x1) - half <= x <= max(x0, x1) + half and min(y0, y1) - half <= y <= max(y0, y1) + half:
            return True
    return x <= 0.38 and y <= 0.40                     # the start box east of the right road


def presses(track, roads=ROADS, half=HALF):
    """track [(t, x, y, yaw)] -> [(t0, t1, x, y)]: stretches with a footprint corner or edge middle off every road."""
    out, cur = [], None
    for t, x, y, th in track:
        off = any(not _inside(x + a * math.cos(th) - b * math.sin(th), y + a * math.sin(th) + b * math.cos(th),
                              roads, half) for a, b in SAMPLES)
        if off and cur is None:
            cur = [t, t, x, y]
        elif off:
            cur[1] = t
        elif cur is not None:
            out.append(tuple(cur))
            cur = None
    if cur is not None:
        out.append(tuple(cur))
    return out


def finish(bag, data, mission, delete=True):
    """Write <bag>_summary.txt (legs, presses, totals) and _summary.csv (the track at 5 Hz), then delete the bag."""
    base = os.path.splitext(bag)[0]
    rows = legs(data['goals'], data['results'])
    track = data['track']
    lines = ['# %s' % os.path.basename(bag),
             '目标 %d 个，开车 %.1f s，停站 %.1f s，没到 %d 个，途经不停 %d 个' % (
                 len(rows), sum(r['drive_s'] for r in rows), sum(r['stop_s'] for r in rows),
                 sum(not r['ok'] and not r['passed'] for r in rows), sum(r['passed'] for r in rows))]
    for h in (HALF - 0.05, HALF, HALF + 0.05):
        lines.append('压线（路宽 %.0f cm 算）：%d 次' % (200 * h, len(presses(track, ROADS, h))))
    for t0, t1, x, y in presses(track):
        lines.append('  压线 +%.1f–%.1f s 在 (%.2f, %.2f)' % (t0, t1, x, y))
    lines.append('每个目标（发出时刻 s、开车 s、停站 s）：')
    for r in rows:
        lines.append('  %-13s %6.1f  开 %5.1f  停 %5.1f%s' % (r['name'] or '?', r['t'], r['drive_s'], r['stop_s'],
                                                             '' if r['ok'] else '  过' if r['passed'] else '  没到'))
    with open(base + '_summary.csv', 'w', encoding='utf-8') as f:
        f.write('t,x,y,yaw\n')
        last = -1.0
        for t, x, y, th in track:
            if t - last >= 0.2:
                f.write('%.2f,%.3f,%.3f,%.3f\n' % (t, x, y, th))
                last = t
    if delete and os.path.isfile(bag):
        size = os.path.getsize(bag) / 1e6
        os.remove(bag)
        if os.path.isfile(bag + '.log'):
            os.remove(bag + '.log')
        lines.append('包已删除（%.1f MB）：%s' % (size, bag))
    summary = base + '_summary.txt'
    with open(summary, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return summary


def read_bag(bag, mission):
    import rosbag
    goals, results, track, rosout, t0 = [], [], [], [], None
    with rosbag.Bag(bag) as b:
        for topic, msg, t in b.read_messages(topics=['/move_base/goal', '/move_base/result', '/amcl_pose',
                                                     '/rosout_agg']):
            t = t.to_sec()
            t0 = t if t0 is None else t0
            if topic == '/rosout_agg':
                rosout.append((stamp_of(msg, t) - t0, msg.msg))
            elif topic == '/amcl_pose' or topic == '/move_base/goal':
                pose = msg.pose.pose if topic == '/amcl_pose' else msg.goal.target_pose.pose
                q = pose.orientation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                p = (pose.position.x, pose.position.y, yaw)
                if topic == '/amcl_pose':
                    track.append((t - t0, p[0], p[1], p[2]))
                else:
                    goals.append((stamp_of(msg, t) - t0, p))
            else:
                results.append((t - t0, msg.status.status))
    names = name_goals([p for _, p in goals], mission, resent_flags([t for t, _ in goals], rosout))
    return {'goals': [(t, n) for (t, _), n in zip(goals, names)], 'results': results, 'track': track}


def judge_host_now():
    try:
        return subprocess.run(['rosparam', 'get', '/finals_node/judge_host'], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=10).stdout.decode().strip().strip("'\"")
    except (OSError, subprocess.SubprocessError):
        return ''


def start(out):
    why = refuse_reason(judge_host_now())
    if why:
        raise SystemExit(why)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, 'run_%s.bag' % time.strftime('%Y%m%d-%H%M%S'))
    with open(path + '.log', 'ab') as log:
        p = subprocess.Popen(record_cmd(path), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
    time.sleep(2.0)
    if p.poll() is not None:
        raise SystemExit('rosbag 没起来（退出码 %s），看 %s.log' % (p.returncode, path))
    with open(pid_file(out), 'w', encoding='utf-8') as f:
        json.dump({'pid': p.pid, 'bag': path}, f)
    print(path)


def stop(out=OUT):
    try:
        with open(pid_file(out), encoding='utf-8') as f:
            rec = json.load(f)
    except (OSError, ValueError):
        print('没有在录（%s）' % out, file=sys.stderr)
        return
    try:
        os.killpg(rec['pid'], signal.SIGINT)              # rosbag closes the file (.bag.active -> .bag) on SIGINT
    except OSError:
        pass
    for _ in range(150):
        if os.path.isfile(rec['bag']) and not os.path.isfile(rec['bag'] + '.active'):
            break
        time.sleep(0.2)
    os.remove(pid_file(out))
    print(rec['bag'])


def main(argv=None):
    ap = argparse.ArgumentParser(description='练习时录导航数据，分析完删掉（比赛禁止 rosbag）')
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('start')
    s.add_argument('--out', default=OUT)
    s = sub.add_parser('stop')
    s.add_argument('--out', default=OUT)
    s = sub.add_parser('analyse')
    s.add_argument('bag')
    s.add_argument('--mission', default=DEFAULT_MISSION)
    s.add_argument('--keep', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd == 'start':
        start(a.out)
    elif a.cmd == 'stop':
        stop(a.out)
    else:
        from sc_finals.plan import load
        m = load(a.mission)
        print(finish(a.bag, read_bag(a.bag, m), m, delete=not a.keep))


if __name__ == '__main__':
    main()
