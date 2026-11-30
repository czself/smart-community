"""Play one round offline: fake robot, virtual clock, known answers at every station.

  python3 offline_run.py [--mission ../config/mission.yaml] [--sign ahead|side|none] [--slow 1.0]
                         [--out <dir>] [--stuck <point>] [--resume <dir>] [--synth [--size 1280x720]]
                         [--judge http://127.0.0.1:8080 [--team 神临]]
--sign: where the no-entry sign stands: ahead = its first place (seen from the junction looking ahead), side = the
second (seen after turning to yaw_2), none = at neither (the fallback route).
Prints the round as the robot would and leaves terminal.log, records.jsonl, images/,
summary.txt and progress.json in the output directory (with --judge also judge.jsonl: the results go to
that referee machine, e.g. tools/fake_judge.py). Default: every task returns the known
answer (tests the mission flow). --synth: the real recognisers on synthetic pictures
(tools/fake_scenes.py: figures and e-bikes, plates, the dials, flames and name plates, bins with
lids, the sign, the lights, fake P2 Pro frames), then the ten scoring items are checked against
the answers in the pictures (check.txt).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))

from sc_finals.backends.fake import FakeRobot  # noqa: E402
from sc_finals.mission import Runner  # noqa: E402
from sc_finals.plan import load  # noqa: E402
from sc_finals.report import Reporter  # noqa: E402

DEFAULT_MISSION = os.path.join(HERE, '..', 'config', 'mission.yaml')
BOX = [(120, 140, 220, 330), '人物', 'community']
TRUTH = {
    'people': {'A': {'total': 8, 'non_community': 1}, 'B': {'total': 10, 'non_community': 1}},
    'bikes': {'A': {'illegal': 2}, 'B': {'illegal': 0}, 'parking': {'normal': 5, 'fallen': 2}},
    'fire': {'楼宇A': 2, '楼宇B': 0, '楼宇C': 3},
    'garbage': [{'bin': 'recyclable', 'open': True, 'item': '塑料瓶'}, {'bin': 'other', 'open': False, 'item': '烟头'},
                {'bin': 'kitchen', 'open': True, 'item': '药片'}, {'bin': 'hazardous', 'open': False, 'item': '油漆'}],
    'thermal': {'building': 'D', 'floor': 2},
    'gauge': {'temperature': 26, 'humidity': 54},
    'meter': {'reading': '235.1'},
    'plate': {1: '苏AN325J', 2: '苏E7K29B', 3: '豫A3C77D'},
}
# what each look at a street sees (the figures stand back to back, 11-14 on the mat): (people counted, reference
# figures recognised); merged (sentences.merge_people) they give TRUTH['people']. A point not listed sees its whole street.
VIEWS = {'A_street': (8, ('1', '2', '3')), 'A_street_s': (6, ('4', '5', '6', '7', 'F1')),
         'B_street': (10, ('8', '9', 'F2')), 'B_street_w': (3, ('10', '11', '12'))}


def truth_for(mission, sign='ahead'):
    """Ground truth facts per point and task, in the format each task returns (the branch point turned to its second
    place of the sign: '<point>@2'). sign: 'ahead', 'side' or 'none' (True / False as 'ahead' / 'side')."""
    sign = {True: 'ahead', False: 'side'}.get(sign, sign)
    out = {}
    for name, p in mission.points.items():
        t = {}
        for task in p.tasks:
            prm = p.params
            if task == 'people' and name in VIEWS:
                total, figures = VIEWS[name]
                figures = {k: 'non_community' if k.startswith('F') else 'community' for k in figures}
                f = {'street': prm['street'], 'total': total, 'figures': figures,
                     'non_community': sum(c == 'non_community' for c in figures.values())}
            elif task == 'people':
                f = dict(TRUTH['people'][prm['street']], street=prm['street'])
            elif task == 'bikes':
                f = dict(TRUTH['bikes']['parking'], area='parking') if prm.get('area') == 'parking' else \
                    dict(TRUTH['bikes'][prm['street']], street=prm['street'])
            elif task == 'fire':
                f = {'building': prm['building'], 'count': TRUTH['fire'][prm['building']]}
            elif task == 'garbage':
                f = {'bins': [dict(b) for b in TRUTH['garbage']]}
            elif task == 'plate':
                f = {'slot': prm['slot'], 'plate': TRUTH['plate'][prm['slot']]}
            elif task == 'noentry':
                f = {'present': sign == 'ahead', 'faint': False, 'place': 1}
            else:
                f = dict(TRUTH[task])
            f['_marks'] = [BOX]
            t[task] = f
        if p.params.get('names'):                  # the roof plates read here: the configured names
            t['names'] = {k: mission.points[k].params.get('building', '楼宇') for k in p.params['names']}
        out[name] = t
    b = mission.branch
    if b is not None and 'yaw_2' in mission.points[b.point].params:
        out[b.point + '@2'] = {'noentry': {'present': sign == 'side', 'faint': False, 'place': 2, '_marks': [BOX]}}
    return out


def run(mission_path=DEFAULT_MISSION, sign='ahead', slow=1.0, out=None, stuck=(), resume=None, emit=print, crash=(),
        phases=None, scenes=None, mono=True, judge=None, background_tasks='counts'):
    mission = load(mission_path)
    robot = FakeRobot(mission, None if scenes else truth_for(mission, sign), slow=slow, fail_at=stuck,
                      crash_at=crash, phases=phases or {'light_1': 3.0, 'light_2': 20.0}, scenes=scenes, mono=mono)
    reporter = Reporter(emit=emit)
    runner = Runner(mission, robot, reporter, goto_timeout_s=20.0, resume_dir=resume,
                    resume_offset_s=60.0 if resume else None, judge=judge, background_tasks=background_tasks)
    if out and not resume:
        reporter.out_dir = out
        os.makedirs(out, exist_ok=True)
        start = reporter.start
        reporter.start = lambda out_dir=None, note='': start(out, note)
    result = runner.run()
    return result, robot, reporter.out_dir


def _same(task, got, want):
    if task == 'garbage':                      # bin (told by its colour), lid and garbage of each place, in order
        return [(b.get('bin'), b.get('open'), b.get('item')) for b in got.get('bins', [])] == [
            (b['bin'], b['open'], b['item']) for b in want['bins']]
    if task == 'gauge':
        return (got.get('temperature') is not None and got.get('humidity') is not None and
                abs(got['temperature'] - want['temperature']) <= 1 and abs(got['humidity'] - want['humidity']) <= 2)
    if task == 'thermal':
        return got.get('floor') == want['floor']
    return all(got.get(k) == v for k, v in want.items())


def check(result, robot, records, truth, sign='ahead'):
    """The ten scoring items of the rules (p25-27) against the answers in the pictures: [(item, ok, note)]. The sign
    item: the route of the sign's place (`sign`, see fake_scenes.Scenes), and the sign seen there when it stands."""
    rows = {}
    for r in records:
        if not r.get('error'):
            rows.setdefault(r['task'], []).append(r)
    items = []

    def item(name, task, points=None):
        want = [(pt, t[task]) for pt, t in truth.items() if task in t and (points is None or pt in points)]
        got = {r['point']: r['facts'] for r in rows.get(task, [])}
        seen = [(pt, w) for pt, w in want if pt in got]
        bad = [pt for pt, w in seen if not _same(task, got[pt], w)]
        items.append((name, bool(seen) and not bad, '%d/%d 站一致%s' % (len(seen) - len(bad), len(seen),
                                                                     ('，不对：' + '、'.join(bad)) if bad else '')))
    lights = [n for n, p in robot.mission.points.items() if p.kind == 'light']
    passed = [t for t, what, name in robot.log if what == 'at' and name in lights]
    items.append(('红绿灯', bool(passed) and not robot.violations, '经过 %d 处，非绿灯出发 %d 次' % (len(passed), len(robot.violations))))
    item('人群数量', 'people')
    item('垃圾桶', 'garbage')
    item('楼宇火灾', 'fire')
    item('车牌', 'plate')
    item('异常温度', 'thermal')
    item('站房仪表', 'gauge')
    items[-1] = (items[-1][0], items[-1][1] and all(_same('meter', r['facts'], truth[r['point']]['meter'])
                                                  for r in rows.get('meter', [])), items[-1][2])
    item('非机动车', 'bikes')
    items.append(('泊车', bool(result['parked']), '已泊车' if result['parked'] else '未泊车'))
    b = robot.mission.branch
    route = {'ahead': b.present, 'side': b.absent, 'none': b.unseen}[sign] if b else None
    looks = rows.get('noentry', [])
    seen = [r['facts'].get('place') for r in looks if r['facts'].get('present')]
    items.append(('标识（禁止直行牌）', result['route'] == route and bool(seen) == (sign != 'none'),
                  '看了 %d 次，%s，走 %s' % (len(looks), '第%s个位置看到牌' % seen[0] if seen else '没看到牌', result['route'])))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mission', default=DEFAULT_MISSION)
    ap.add_argument('--sign', choices=('ahead', 'side', 'none'), default='ahead')
    ap.add_argument('--slow', type=float, default=1.0)
    ap.add_argument('--out')
    ap.add_argument('--stuck', action='append', default=[])
    ap.add_argument('--resume')
    ap.add_argument('--synth', action='store_true', help='real recognisers on synthetic pictures, then check')
    ap.add_argument('--size', default='1280x720')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--judge', help='referee machine to upload to, e.g. tools/fake_judge.py at http://127.0.0.1:8080')
    ap.add_argument('--team', default='神临')
    ap.add_argument('--background-tasks', choices=('counts', 'all'), default='counts',
                    help="as finals_node's background_tasks: all = every station only takes its pictures (the car)")
    a = ap.parse_args()
    judge = None
    if a.judge:
        from sc_finals.judge import Judge
        judge = Judge(a.judge, a.team)
        print('[裁判] 自检：%s %s' % judge.hello())
    scenes = None
    if a.synth:
        sys.path.insert(0, HERE)
        from fake_scenes import Scenes
        W, H = (int(v) for v in a.size.lower().split('x'))
        scenes = Scenes(load(a.mission), W, H, a.seed, sign=a.sign)
    result, robot, out = run(a.mission, a.sign, a.slow, a.out, a.stuck, a.resume, scenes=scenes, judge=judge,
                             background_tasks=a.background_tasks)
    print('route %s, %d stations, skipped %s, parked %s, %.1f s, light violations %s, out %s' % (
        result['route'], len(result['done']), result['skipped'], result['parked'], result['elapsed_s'],
        robot.violations, out))
    if scenes is not None:
        import json
        with open(os.path.join(out, 'records.jsonl'), encoding='utf-8') as f:
            records = [json.loads(line) for line in f if line.strip()]
        items = check(result, robot, records, scenes.truth, a.sign)
        lines = ['%-10s %s  %s' % (name, '对' if ok else '错', note) for name, ok, note in items]
        lines.append('合成画面整轮：%d/%d 项对' % (sum(ok for _, ok, _ in items), len(items)))
        with open(os.path.join(out, 'check.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        print('\n'.join(lines))
        return 0 if all(ok for _, ok, _ in items) else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
