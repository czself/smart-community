#!/usr/bin/env python3
"""练习时记导航，不用 rosbag（11-22 用户："开始做"：唐山现场调试时也不出现 rosbag；二期培训 11-09：比赛禁止
rosbag，查到算作弊）。只记 practice_bag.py 分析要用的：AMCL 位姿、move_base 的目标和结果、rosout 里的警告（ros1.py 的
"再发一次同一目标"在里面），每条一行 JSON，存 ~/sc_practice_logs/run_<时间>.jsonl（一轮约 1 MB）。分析和 practice_bag.py
一样：每个目标的开车 / 停站时间、压线次数、5 Hz 轨迹，写成同名的 _summary.txt、_summary.csv；记录文件不删。

  python3 practice_log.py start [--out ~/sc_practice_logs]     后台开始记，打印记录文件的路径
  python3 practice_log.py stop [--out ~/sc_practice_logs]      停止记（等它写完），打印记录文件的路径
  python3 practice_log.py analyse LOG [--mission M]           读 LOG，出 _summary.txt、_summary.csv

**比赛时不用**：不在一键启动和 go.sh 里，只在练习脚本里调用；设了裁判机地址（judge_host 不空，就是比赛）时不记。
车上用系统的 python3（source /opt/ros/noetic/setup.bash 之后，要 rospy）。
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'src'))

import practice_bag as PB  # noqa: E402

OUT = os.path.expanduser('~/sc_practice_logs')
WARN = 4                                    # rosgraph_msgs/Log.WARN: warnings and worse go in


def pid_file(out):
    return os.path.join(out, 'logging.json')


def refuse_reason(judge_host):
    """Why not to log (a referee machine is set: this is the competition), or None."""
    if judge_host and str(judge_host).strip():
        return '设了裁判机地址 %s，这是比赛：比赛时什么都不另外记，不记' % str(judge_host).strip()
    return None


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stamp_or_none(header):
    s = header.stamp.to_sec()
    return s if s > 0 else None


def records_of(kind, msg, t):
    """The JSON record of one message (t: when it came, s); None for one not kept."""
    if kind == 'pose':
        p = msg.pose.pose
        return {'k': 'pose', 't': t, 'x': p.position.x, 'y': p.position.y, 'yaw': yaw_of(p.orientation)}
    if kind == 'goal':
        p = msg.goal.target_pose.pose
        return {'k': 'goal', 't': t, 's': stamp_or_none(msg.header), 'x': p.position.x, 'y': p.position.y,
                'yaw': yaw_of(p.orientation)}
    if kind == 'result':
        return {'k': 'result', 't': t, 'status': int(msg.status.status)}
    if msg.level < WARN:
        return None
    return {'k': 'rosout', 't': t, 's': stamp_or_none(msg.header), 'name': msg.name, 'level': int(msg.level),
            'msg': msg.msg}


def record(path):
    """The logging node, until SIGINT / SIGTERM (practice_log.py stop)."""
    import rospy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from move_base_msgs.msg import MoveBaseActionGoal, MoveBaseActionResult
    from rosgraph_msgs.msg import Log
    done = threading.Event()
    signal.signal(signal.SIGINT, lambda *a: done.set())
    signal.signal(signal.SIGTERM, lambda *a: done.set())
    rospy.init_node('practice_log', anonymous=True, disable_signals=True)
    lock = threading.Lock()
    f = open(path, 'a', encoding='utf-8', buffering=1)

    def on(kind):
        def cb(msg):
            rec = records_of(kind, msg, rospy.get_time())
            if rec is not None:
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        return cb
    subs = [rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, on('pose'), queue_size=50),
            rospy.Subscriber('/move_base/goal', MoveBaseActionGoal, on('goal'), queue_size=50),
            rospy.Subscriber('/move_base/result', MoveBaseActionResult, on('result'), queue_size=50),
            rospy.Subscriber('/rosout_agg', Log, on('rosout'), queue_size=200)]
    while not done.is_set() and not rospy.is_shutdown():
        done.wait(0.2)
    for s in subs:
        s.unregister()
    rospy.signal_shutdown('practice_log stop')
    with lock:
        f.close()


def read_log(path, mission):
    """The log as practice_bag.read_bag gives a bag: {'goals': [(t, name)], 'results': [(t, status)], 'track':
    [(t, x, y, yaw)]}, times from the first record. A goal's and a warning's time is its own stamp (practice_bag.stamp_of:
    the warnings come through the rosout node, later than the goal sent right after them); a line cut off by a stop is
    skipped."""
    goals, results, track, rosout, t0 = [], [], [], [], None
    with open(path, encoding='utf-8') as f:
        for line in f:
            try:
                r = json.loads(line)
                t = float(r['t'])
            except (ValueError, KeyError, TypeError):
                continue
            t0 = t if t0 is None else t0
            k = r.get('k')
            if k == 'pose':
                track.append((t - t0, r['x'], r['y'], r['yaw']))
            elif k == 'goal':
                goals.append(((r.get('s') or t) - t0, (r['x'], r['y'], r['yaw'])))
            elif k == 'result':
                results.append((t - t0, int(r['status'])))
            elif k == 'rosout':
                rosout.append(((r.get('s') or t) - t0, r.get('msg', '')))
    names = PB.name_goals([p for _, p in goals], mission, PB.resent_flags([t for t, _ in goals], rosout))
    return {'goals': [(t, n) for (t, _), n in zip(goals, names)], 'results': results, 'track': track}


def start(out):
    why = refuse_reason(PB.judge_host_now())
    if why:
        raise SystemExit(why)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, 'run_%s.jsonl' % time.strftime('%Y%m%d-%H%M%S'))
    with open(path + '.err', 'ab') as err:
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), 'record', path], stdin=subprocess.DEVNULL,
                             stdout=err, stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(2.0)
    if p.poll() is not None:
        raise SystemExit('导航记录没起来（退出码 %s），看 %s.err' % (p.returncode, path))
    with open(pid_file(out), 'w', encoding='utf-8') as f:
        json.dump({'pid': p.pid, 'log': path}, f)
    print(path)


def stop(out=OUT):
    try:
        with open(pid_file(out), encoding='utf-8') as f:
            rec = json.load(f)
    except (OSError, ValueError):
        print('没有在记（%s）' % out, file=sys.stderr)
        return
    try:
        os.killpg(rec['pid'], signal.SIGINT)
    except OSError:
        pass
    for _ in range(50):
        try:
            os.kill(rec['pid'], 0)
        except OSError:
            break
        time.sleep(0.2)
    os.remove(pid_file(out))
    print(rec['log'])


def main(argv=None):
    ap = argparse.ArgumentParser(description='练习时记导航（不用 rosbag），出每段用时和压线')
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('start')
    s.add_argument('--out', default=OUT)
    s = sub.add_parser('stop')
    s.add_argument('--out', default=OUT)
    s = sub.add_parser('record')
    s.add_argument('path')
    s = sub.add_parser('analyse')
    s.add_argument('log')
    s.add_argument('--mission', default=PB.DEFAULT_MISSION)
    a = ap.parse_args(argv)
    if a.cmd == 'start':
        start(a.out)
    elif a.cmd == 'stop':
        stop(a.out)
    elif a.cmd == 'record':
        record(a.path)
    else:
        from sc_finals.plan import load
        m = load(a.mission)
        print(PB.finish(a.log, read_log(a.log, m), m, delete=False))


if __name__ == '__main__':
    main()
