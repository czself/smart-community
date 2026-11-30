"""How long a round of a mission takes by the program's own budget, and what the budget skips.

  python3 budget_round.py [--mission ../config/mission.yaml] [--slow 1.0] [--stay 1.0] [--out <file>]
                          [--background-tasks all|counts]

Plays both routes (sign at its first place -> branch present, at its second -> absent) with the mission flow
(mission.Runner) on a fake robot whose stops last exactly what the budget plans for them: every point its work_s
(stations, the junction, the lights as their waiting reserve, the parking), driving distance x path_factor / speed
(--slow: the car drives at that share of speed_mps; the pace correction learns it after 20 s). --stay: the stations
and the junction last that share of their work_s (the recognisers are faster than the reserve; the budget still
plans the stations ahead with their full work_s), the lights and the parking always their full reserve.
--background-tasks: as finals_node's background_tasks (default all, as on the car since 11-19: every station only
takes its pictures, mission.stop_s); counts: the 11-17 split. So the
skips are those the budget decides on the car when the driving and the stops take that long. Per route: the planned time of the
whole round (budget.need, nothing skipped), the points skipped and when, the time at the parking, and each stop.
"""
import argparse
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'src'), HERE]

from sc_finals.backends.fake import FakeRobot  # noqa: E402
from sc_finals.budget import Budget, Step, travel_s  # noqa: E402
from sc_finals.mission import Runner, stop_s  # noqa: E402
from sc_finals.plan import load  # noqa: E402
from sc_finals.report import Reporter  # noqa: E402
from offline_run import truth_for  # noqa: E402  (the known answers: only the timing matters here)

DEFAULT_MISSION = os.path.join(HERE, '..', 'config', 'mission.yaml')
FRAME_DT = 0.1


class TimedRobot(FakeRobot):
    """FakeRobot that stays at every point what the budget plans for it (mission.stop_s: its work_s, a station of
    counts recognised in the background only its pictures; stations, the junction, the lights: counted from the arrival,
    at the first picture there, so the budget sees it before the next point and the pace correction does not take it
    for driving: the runner's wait for the car to rest before it, Runner.rest_s, is part of the stay; the parking: on
    arrival) and whose lights are always green (their wait is the work_s)."""

    def __init__(self, *args, **kw):
        self.stay = kw.pop('stay', 1.0)
        self.tasks = kw.pop('tasks', 'counts')
        FakeRobot.__init__(self, *args, **kw)
        self.stayed, self.at_t = set(), 0.0

    def frames(self, source='color', n=1):
        p = self.mission.points.get(self.at) if self.at else None
        if p is not None and p.name not in self.stayed:
            self.stayed.add(p.name)
            pictures = 0 if p.kind == 'light' else 3 * (2 if 'thermal' in p.tasks else 1)
            share = 1.0 if p.kind == 'light' else self.stay
            self.t += max(0.0, stop_s(p, tasks=self.tasks) * share - pictures * self.frame_dt - (self.t - self.at_t))
        return FakeRobot.frames(self, source, n)

    def goto(self, pose, timeout_s=60.0, name=None, early=None):
        if self.at in self.stayed and name != self.at:
            self.log.append((self.t, 'left', self.at))
        ok = FakeRobot.goto(self, pose, timeout_s, name)
        if name not in self.stayed:                           # a turn there after its stay was counted: no new arrival
            self.at_t = self.t
        p = self.mission.points.get(name)
        if ok and p is not None and p.kind == 'park':
            self.t += p.work_s
            self.log.append((self.t, 'left', name))
        return ok

    def light_state(self, name):
        return 'green'


def planned(mission, route, tasks='counts'):
    """budget.need of the whole round on `route` from the start, nothing skipped (s)."""
    steps, prev = [], mission.start
    for n in list(mission.main) + list(mission.routes[route]):
        p = mission.points[n]
        steps.append(Step(n, travel_s(prev, p.pose, mission.speed_mps, mission.path_factor), stop_s(p, tasks=tasks), p.value,
                          p.required, pose=p.pose))
        prev = p.pose
    return Budget(mission.limit_s, mission.margin_s).need(steps)


def play(mission_path, sign, slow=1.0, stay=1.0, out=None, tasks='counts'):
    """(result, robot, lines) of one round, the sign 'ahead' (first place) or 'side' (second); its output in `out`
    (default a new temporary directory)."""
    mission = load(mission_path)
    robot = TimedRobot(mission, slow=slow, frame_dt=FRAME_DT, stay=stay, tasks=tasks)
    lines = []
    reporter = Reporter(emit=lines.append)
    out = out or tempfile.mkdtemp(prefix='budget_round_')
    start = reporter.start
    reporter.start = lambda out_dir=None, note='': start(out, note)
    robot.truth = truth_for(mission, sign)
    result = Runner(mission, robot, reporter, goto_timeout_s=60.0, background_tasks=tasks).run()
    return result, robot, lines


def report(mission_path, slow=1.0, stay=1.0, tasks='counts'):
    mission = load(mission_path)
    b = mission.branch
    out = ['# %s：按程序预算估的整轮用时（tools/budget_round.py%s%s%s）' % (
        os.path.basename(mission_path), '，车速 ×%.2f' % slow if slow != 1.0 else '',
        '，每站实际停 work_s ×%.2f' % stay if stay != 1.0 else '', '，站上全部拍完就走' if tasks == 'all' else ''),
        '', '限时 %.0f − 余量 %.0f = %.0f s；速度 %.2f m/s × 路程系数 %.1f，原地转 0.5 rad/s；每点停满 work_s（红绿灯 = 等灯预留，'
        '终点 = 泊车预留）。' % (mission.limit_s, mission.margin_s, mission.limit_s - mission.margin_s,
                          mission.speed_mps, mission.path_factor), '']
    for sign, route in (('ahead', b.present), ('side', b.absent)):
        result, robot, lines = play(mission_path, sign, slow, stay, tasks=tasks)
        skips = [l for l in lines if l.startswith('[时间]')]
        out += ['## %s（牌在第 %d 个位置）' % (route, 1 if sign == 'ahead' else 2), '',
                '- 全走不跳：计划 %.1f s' % planned(mission, route, tasks),
                '- 实际按预算跑：%s，用时 %.1f s，完成 %d 站，跳过 %s' % (
                    '已泊车' if result['parked'] else '未泊车', result['elapsed_s'], len(result['done']),
                    '、'.join(result['skipped']) or '无')]
        out += ['  - %s' % l for l in skips]
        out += ['', '| 点 | 到达 s | 离开 s |', '|---|---|---|']
        arrive = {}
        for t, what, name in robot.log:
            if what == 'at' and name not in arrive:
                arrive[name] = t
            elif what == 'left':
                out.append('| %s | %.1f | %.1f |' % (name, arrive.get(name, t), t))
        out.append('')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mission', default=DEFAULT_MISSION)
    ap.add_argument('--slow', type=float, default=1.0)
    ap.add_argument('--stay', type=float, default=1.0)
    ap.add_argument('--out')
    ap.add_argument('--background-tasks', choices=('all', 'counts'), default='all')
    a = ap.parse_args()
    text = report(a.mission, a.slow, a.stay, a.background_tasks)
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            f.write(text + '\n')
    else:
        print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
