"""One target seen from several points: a street's figures from both sides (people and e-bikes merged before the
total is said and sent, once), a building's name read at another point than its flames (before or after it), and
both across the time budget's skips and a rescue (progress.json, records.jsonl)."""
import json
import os

import pytest

pytest.importorskip('yaml')
from sc_finals import sentences as S, tasks as T  # noqa: E402
from sc_finals.backends.fake import FakeRobot  # noqa: E402
from sc_finals.budget import Budget  # noqa: E402
from sc_finals.judge import Feed  # noqa: E402
from sc_finals.mission import Runner  # noqa: E402
from sc_finals.plan import build, load  # noqa: E402
from sc_finals.report import Reporter  # noqa: E402

MISSION = """
start: [0.0, 0.0, 0.0]
budget: {limit_s: 300, margin_s: 15, speed_mps: 0.2, path_factor: 1.3}
points:
  A_street:   {kind: station, pose: [0.5, 0.0, 0.0], tasks: [people], params: {street: A}, work_s: 8, value: 8}
  fire_A:     {kind: station, pose: [1.0, 0.0, 0.0], tasks: [fire], params: {building: 楼宇A}, work_s: 5, value: 4}
  B_street:   {kind: station, pose: [1.5, 0.0, 0.0], tasks: [people, bikes], params: {street: B}, work_s: 8, value: 8}
  B_street_w: {kind: station, pose: [2.0, 0.0, 0.0], tasks: [people, bikes],
               params: {street: B, names: {fire_A: [0.1, 0.1, 0.4, 0.6]}}, work_s: 6, value: 4}
  A_street_s: {kind: station, pose: [2.5, 0.0, 0.0], tasks: [people], params: {street: A}, work_s: 6, value: 4}
  bike_park:  {kind: station, pose: [3.0, 0.0, 0.0], tasks: [bikes], params: {area: parking}, work_s: 6, value: 6}
  park:       {kind: park, pose: [0.0, 0.0, 0.0], work_s: 5}
main: [A_street, fire_A, B_street, B_street_w, A_street_s, bike_park, park]
"""
BOX = [(10, 10, 50, 90), '人物', 'community']


def people(street, total, figures=None, **kw):
    """Facts of one look at a street: `figures` the reference figures recognised there (id -> category)."""
    figures = figures or {}
    f = dict(street=street, total=total, non_community=sum(c == 'non_community' for c in figures.values()), _marks=[BOX])
    if figures:
        f['figures'] = dict(figures)
    f.update(kw)
    return f


def fig(*ids):
    return {i: 'non_community' if i.startswith('F') else 'community' for i in ids}


def truth(**over):
    """Known answers per point. A street: 8 people, 3 faces seen from the north (A_street), the other 5 (one of them
    the outsider F1) from the south (A_street_s, which misses 2 seen edge-on). B street: 10 people, the north side
    (B_street) sees all 10 with 3 faces (one outsider F2), the west side (B_street_w) the 3 standing nearest it."""
    t = {'A_street': {'people': people('A', 8, fig('1', '2', '3'))},
         'fire_A': {'fire': {'building': '楼宇A', 'count': 2, '_marks': [BOX]}},
         'B_street': {'people': people('B', 10, fig('8', '9', 'F2')), 'bikes': {'street': 'B', 'illegal': 1}},
         'B_street_w': {'people': people('B', 3, fig('10', '11', '12')), 'bikes': {'street': 'B', 'illegal': 2},
                        'names': {'fire_A': '和平公寓'}},
         'A_street_s': {'people': people('A', 6, fig('4', '5', '6', '7', 'F1'))},
         'bike_park': {'bikes': {'area': 'parking', 'normal': 5, 'fallen': 0}}}
    for k, v in over.items():
        t[k] = dict(t.get(k, {}), **v)
    return t


def mission_file(tmp_path, text=MISSION):
    path = str(tmp_path / 'mission.yaml')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    return path


def play(tmp_path, answers=None, text=MISSION, name='r', resume=None, crash=(), stuck=(), feed=None):
    mission = load(mission_file(tmp_path, text))
    robot = FakeRobot(mission, answers or truth(), crash_at=crash, fail_at=stuck)
    out = str(tmp_path / name) if resume is None else resume
    rep = Reporter(emit=lambda s: None)
    runner = Runner(mission, robot, rep, goto_timeout_s=20.0, resume_dir=resume, resume_offset_s=30.0 if resume else None)
    if feed is not None:
        runner.feed = feed
    if resume is None:
        start = rep.start
        rep.start = lambda out_dir=None, note='': start(out, note)
    try:
        result = runner.run()
    finally:
        log = open(os.path.join(out, 'terminal.log'), encoding='utf-8').read() if os.path.isdir(out) else ''
    rows = [json.loads(x) for x in open(os.path.join(out, 'records.jsonl'), encoding='utf-8')]
    return result, robot, out, log, rows


def record_index(log, rows, point, task):
    (r,) = [r for r in rows if r['point'] == point and r['task'] == task]
    return log.index('[%02d] ' % r['record'])


CROWD = '社区内共有18人，其中A街人数8人，B街人数10人，发现1名非社区人员在A街，1名非社区人员在B街'


# ------------------------------------------------------------------ the merge itself (sentences.Summary)
def views():
    return {'people': {'A': ['A_street', 'A_street_s'], 'B': ['B_street', 'B_street_w']}}


def test_merge_waits_for_every_look_at_a_street():
    s = S.Summary(views=views())
    assert s.add('people', people('A', 8, fig('1', '2', '3')), 'A_street') == []
    assert s.add('people', people('B', 10, fig('8', '9', 'F2')), 'B_street') == []       # B's west side still to come
    assert s.add('people', people('B', 3, fig('10', '11', '12')), 'B_street_w') == []    # A's south side still to come
    assert s.add('people', people('A', 6, fig('4', '5', '6', '7', 'F1')), 'A_street_s') == [CROWD]
    assert s.flush() == []


def test_two_sides_see_different_people():
    """Each side sees only the 4 standing nearest it, all with their faces: the 8 different figures are 8 people."""
    s = S.Summary(streets=('A',), views={'people': {'A': ['n', 's']}})
    s.add('people', people('A', 4, fig('1', '2', '3', '4')), 'n')
    assert s.add('people', people('A', 4, fig('5', '6', '7', 'F1')), 's') == ['社区内共有8人，其中A街人数8人，发现1名非社区人员在A街']


def test_the_same_person_seen_from_both_sides_counts_once():
    s = S.Summary(streets=('B',), views={'people': {'B': ['n', 'w']}})
    s.add('people', people('B', 10, fig('8', 'F2')), 'n')
    assert s.add('people', people('B', 4, fig('F2', '8', '10')), 'w') == ['社区内共有10人，其中B街人数10人，发现1名非社区人员在B街']
    merged = s.street('people', 'B')
    assert merged['total'] == 10 and merged['non_community'] == 1


def test_one_side_dropped_says_the_other():
    """B's west side skipped (time budget) or not reached: the north side alone decides, said at once."""
    s = S.Summary(views=views())
    s.add('people', people('A', 8, fig('1')), 'A_street')
    s.add('people', people('A', 6, fig('F1')), 'A_street_s')
    assert s.add('people', people('B', 10, fig('F2')), 'B_street') == []
    assert s.drop('B_street_w', '没到') == [('people', CROWD)]
    assert s.notes('people') == ['A街两个观察点合并：A_street 8人（认出1人），A_street_s 6人（认出1人，非社区1名）；'
                                 '共认出2个不同的人 → A街人数8人，非社区人员1名（人数取各点人数和认出人数中最大的，非社区人员按身份去重）',
                                 'B街只看了 B_street（B_street_w 没看：没到）']
    assert s.drop('B_street_w') == []                                                    # never twice


def test_bikes_of_two_sides_take_the_larger_count():
    s = S.Summary(views={'bikes': {'A': ['A_street'], 'B': ['B_street', 'B_street_w']}})
    s.add('bikes', {'street': 'A', 'illegal': 2}, 'A_street')
    s.add('bikes', {'area': 'parking', 'normal': 5, 'fallen': 2}, 'bike_park')
    assert s.add('bikes', {'street': 'B', 'illegal': 1}, 'B_street') == []
    assert s.add('bikes', {'street': 'B', 'illegal': 2}, 'B_street_w') == [
        'A街区有2辆非机动车违停，B街区有2辆非机动车违停，停车区内非机动车正常5辆，倒伏2辆']


def test_flush_uses_what_was_seen():
    s = S.Summary(views=views())
    s.add('people', people('A', 8, fig('1')), 'A_street')
    s.add('people', people('B', 9, fig('F2')), 'B_street')
    assert s.flush() == ['社区内共有17人，其中A街人数8人，B街人数9人，发现1名非社区人员在B街']


def test_feed_sends_the_pictures_of_every_side():
    class Stub:
        def __init__(self):
            self.calls = []

        def report(self, task, result, images=(), sub_id='', extra=''):
            self.calls.append((task, list(images)))
    stub = Stub()
    feed = Feed(stub)
    feed.remember('people', {'street': 'B'}, 'bn.jpg', 'B_street')
    feed.remember('people', {'street': 'A'}, 'an.jpg', 'A_street')
    feed.remember('people', {'street': 'B'}, 'bw.jpg', 'B_street_w')
    feed.remember('people', {'street': 'A'}, 'as.jpg', 'A_street_s')
    feed.total('people', CROWD)
    assert stub.calls == [('crowd', ['an.jpg', 'as.jpg', 'bn.jpg', 'bw.jpg'])]


# ------------------------------------------------------------------ the time budget: a skipped detour is not driven
def test_skipping_a_detour_saves_its_legs_too():
    """On a line x = 0..3 with a second look W 2 m off the way: skipping W saves its work and its 4 m there and back,
    so W alone goes (the old count, work only: W, the street look S and the D tower)."""
    from sc_finals.budget import Step, travel_s

    def leg(a, b):
        return travel_s(a, b, 0.2)
    poses = {'S': (1.0, 0.0, 0.0), 'W': (1.0, 2.0, 0.0), 'D': (2.0, 0.0, 0.0), 'P': (3.0, 0.0, 0.0)}
    work = {'S': 8, 'W': 9, 'D': 6, 'P': 15}
    value = {'S': 8, 'W': 6, 'D': 10, 'P': 10}
    start, prev, steps = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), []
    for n in 'SWDP':
        steps.append(Step(n, leg(prev, poses[n]), work[n], value[n], n == 'P', pose=poses[n]))
        prev = poses[n]
    b = Budget(300, 15)
    full = b.need(steps, (), leg, start)
    assert full == pytest.approx(5 + 10 + 5 * 5 ** 0.5 + 5 + 38) and b.need(steps) == pytest.approx(full)   # as planned
    assert b.need(steps, ['W'], leg, start) == pytest.approx(full - 9 - (10 + 5 * 5 ** 0.5 - 5))
    left = full - 20                                    # 20 s short: W alone saves 25.2 s
    assert b.plan(285 - left, steps, travel=leg, start=start) == ['W']
    assert b.plan(285 - left, steps) == ['S', 'W', 'D']  # without the poses: work only, 9 + 8 s short of 20, D too


# ------------------------------------------------------------------ the configuration (plan.py)
def cfg_of(text=MISSION):
    import yaml
    return yaml.safe_load(text)


@pytest.mark.parametrize('change,words', [
    (lambda c: c['points']['B_street_w']['params'].update(names={'fire_X': [0.1, 0.1, 0.4, 0.6]}), 'unknown point'),
    (lambda c: c['points']['B_street_w']['params'].update(names={'B_street': [0.1, 0.1, 0.4, 0.6]}), "task 'fire'"),
    (lambda c: c['points']['B_street_w']['params'].update(names={'fire_A': [0.4, 0.1, 0.1, 0.6]}), 'x1 < x2'),
    (lambda c: c['points']['B_street_w']['params'].update(names={'fire_A': [0.1, 0.1, 1.4, 0.6]}), 'fractions'),
    (lambda c: c['points']['B_street_w']['params'].update(names=['fire_A']), 'names must be'),
    (lambda c: c['points']['park'].update(params={'names': {'fire_A': [0.1, 0.1, 0.4, 0.6]}}), 'station or light'),
    (lambda c: c['points']['A_street_s'].update(params={}), "params 'street'"),
    (lambda c: c['points']['bike_park'].update(params={}), "'street' or area: parking"),
])
def test_config_mistakes_are_named(change, words):
    cfg = cfg_of()
    change(cfg)
    with pytest.raises(ValueError) as e:
        build(cfg)
    assert words in str(e.value), str(e.value)


def test_a_point_only_for_the_names():
    """A station may have no task of its own when it reads names."""
    cfg = cfg_of()
    cfg['points']['look'] = {'kind': 'station', 'pose': [1, 1, 0], 'params': {'names': {'fire_A': [0.1, 0.1, 0.4, 0.6]}},
                             'work_s': 3, 'value': 1}
    m = build(cfg)
    assert m.points['look'].tasks == [] and m.points['look'].params['names'] == {'fire_A': [0.1, 0.1, 0.4, 0.6]}
    del cfg['points']['look']['params']
    with pytest.raises(ValueError, match='at least one task'):
        build(cfg)


# ------------------------------------------------------------------ whole rounds on the fake robot
def test_both_sides_merged_said_and_sent_once(tmp_path):
    sent = []

    class Stub:
        def report(self, task, result, images=(), sub_id='', extra=''):
            sent.append((task, result, len(images)))
    result, robot, out, log, rows = play(tmp_path, feed=Feed(Stub()))
    assert result['parked'] and result['skipped'] == []
    assert log.count(CROWD) == 1 and result['aggregates'].count(CROWD) == 1
    assert log.index('汇总：' + CROWD) > record_index(log, rows, 'A_street_s', 'people')     # after the last look at A
    assert [s for s in sent if s[0] == 'crowd'] == [('crowd', CROWD, 4)]
    assert ('ebike', 'B街区有2辆非机动车违停，停车区内非机动车正常5辆，未发现倒伏', 3) in sent
    assert 'A街两个观察点合并' in log and 'B街两个观察点合并' in log
    assert '（本点所见，A街共 2 个观察点，合并见汇总）' in log


def test_a_side_skipped_by_the_budget(tmp_path, monkeypatch):
    """A's south side does not fit into the time left: A's total from the north side alone, said when skipped."""
    real = Budget.plan

    def plan(self, elapsed, steps, **kw):
        return ['A_street_s'] if steps and steps[0].name == 'A_street_s' else real(self, elapsed, steps, **kw)
    monkeypatch.setattr(Budget, 'plan', plan)
    result, robot, out, log, rows = play(tmp_path)
    assert result['skipped'] == ['A_street_s'] and result['parked']
    line = '社区内共有18人，其中A街人数8人，B街人数10人，发现1名非社区人员在B街'
    assert log.count(line) == 1 and log.index('跳过 A_street_s') < log.index('汇总：' + line)
    assert log.index('汇总：' + line) < record_index(log, rows, 'bike_park', 'bikes')
    assert 'A街只看了 A_street（A_street_s 没看：时间不够跳过）' in log


def test_name_read_at_a_later_point(tmp_path):
    """fire_A's own plate is cut off: its flames are counted there, the name read at B_street_w afterwards, and only
    then the sentence (once)."""
    result, robot, out, log, rows = play(tmp_path)
    fire = [r for r in rows if r['task'] == 'fire']
    assert [r['lines'][0] for r in fire] == ['和平公寓发现火灾隐患2个']
    assert '（楼名在 B_street_w 读到）' in fire[0]['lines'] and fire[0]['image']
    assert os.path.isfile(os.path.join(out, fire[0]['image']))
    assert record_index(log, rows, 'B_street_w', 'bikes') < record_index(log, rows, 'fire_A', 'fire')
    assert 'fire_A：火焰已数好，楼名等 B_street_w 读' in log


def test_name_read_at_an_earlier_point(tmp_path):
    text = MISSION.replace('main: [A_street, fire_A, B_street, B_street_w,', 'main: [A_street, B_street, B_street_w, fire_A,')
    result, robot, out, log, rows = play(tmp_path, text=text)
    (fire,) = [r for r in rows if r['task'] == 'fire']
    assert fire['lines'][0] == '和平公寓发现火灾隐患2个' and '（楼名在 B_street_w 读到）' in fire['lines']
    assert record_index(log, rows, 'B_street_w', 'bikes') < record_index(log, rows, 'fire_A', 'fire')
    assert '楼名等' not in log


def test_name_not_read_uses_the_spare_name_and_says_so(tmp_path):
    result, robot, out, log, rows = play(tmp_path, truth(B_street_w={'names': {'fire_A': None}}))
    (fire,) = [r for r in rows if r['task'] == 'fire']
    assert fire['lines'] == ['楼宇A发现火灾隐患2个', '（楼名未读到，用备用名“楼宇A”）']
    assert 'B_street_w：没读到 fire_A 的楼名' in log


def test_name_point_not_reached(tmp_path):
    """B_street_w never reached: fire_A's sentence with the spare name at once, B street from its north side."""
    result, robot, out, log, rows = play(tmp_path, stuck=['B_street_w'])
    (fire,) = [r for r in rows if r['task'] == 'fire']
    assert fire['lines'] == ['楼宇A发现火灾隐患2个', '（楼名未读到，用备用名“楼宇A”）']
    assert log.index('未能到达 B_street_w') < record_index(log, rows, 'fire_A', 'fire')
    assert 'B街只看了 B_street（B_street_w 没看：没到）' in log and log.count('社区内共有') == 1


def test_a_held_fire_result_survives_the_rescue(tmp_path):
    """Rescued on the way to B_street_w: fire_A (counted, waiting for its name) and the north sides are not looked at
    again; after the restart the name and the second sides complete them, each sentence said and saved once."""
    out = str(tmp_path / 'r')
    with pytest.raises(RuntimeError):
        play(tmp_path, crash=['B_street_w'])
    progress = json.load(open(os.path.join(out, 'progress.json'), encoding='utf-8'))
    assert progress['done'] == ['A_street', 'fire_A', 'B_street'] and 'fire_A' in progress['held']
    assert os.path.isfile(os.path.join(out, progress['held']['fire_A']['image']))
    result, robot, out2, log, rows = play(tmp_path, resume=out)
    assert [n for n, _ in robot.trail if n in ('A_street', 'fire_A', 'B_street')] == []       # not looked at again
    assert [r['lines'][0] for r in rows if r['task'] == 'fire'] == ['和平公寓发现火灾隐患2个']
    assert [r['record'] for r in rows] == list(range(1, len(rows) + 1))
    assert log.count('汇总：' + CROWD) == 1 and json.load(open(os.path.join(out, 'progress.json'), encoding='utf-8'))['held'] == {}


def test_a_total_said_before_the_rescue_is_not_said_again(tmp_path, monkeypatch):
    """A's south side skipped, so the crowd total was said with A's north side alone; rescued afterwards. The resumed
    round has the time for A_street_s after all: looked at, but the total is not said (or sent) a second time."""
    real = Budget.plan

    def plan(self, elapsed, steps, **kw):
        return ['A_street_s'] if steps and steps[0].name == 'A_street_s' else real(self, elapsed, steps, **kw)
    monkeypatch.setattr(Budget, 'plan', plan)
    out = str(tmp_path / 'r')
    with pytest.raises(RuntimeError):
        play(tmp_path, crash=['bike_park'])
    monkeypatch.setattr(Budget, 'plan', real)
    result, robot, out2, log, rows = play(tmp_path, resume=out)
    assert [n for n, _ in robot.trail][:1] == ['A_street_s']
    assert log.count('汇总：社区内共有') == 1 and result['aggregates'].count(
        '社区内共有18人，其中A街人数8人，B街人数10人，发现1名非社区人员在B街') == 1


def test_names_at_a_light_point(tmp_path):
    """A traffic light may read names too while the robot stands at it."""
    text = MISSION.replace('params: {street: B, names: {fire_A: [0.1, 0.1, 0.4, 0.6]}}', 'params: {street: B}') \
        .replace('  park:', '  light_2:    {kind: light, pose: [2.2, 0.0, 0.0], work_s: 13, params: {names: {fire_A: [0.1, 0.1, 0.4, 0.6]}}}\n  park:') \
        .replace('A_street_s, bike_park', 'light_2, A_street_s, bike_park')
    answers = truth(light_2={'names': {'fire_A': '和平公寓'}})
    result, robot, out, log, rows = play(tmp_path, answers, text=text)
    (fire,) = [r for r in rows if r['task'] == 'fire']
    assert fire['lines'][0] == '和平公寓发现火灾隐患2个' and '（楼名在 light_2 读到）' in fire['lines']


def test_building_names_task_reads_each_area(monkeypatch):
    from sc_finals.types import Frame, Point
    from sc_finals.vision import building as B
    import numpy as np
    seen = []

    def read(frames, roi, **kw):
        seen.append(roi)
        return ('和平公寓', (roi[0], roi[1], roi[0] + 5, roi[1] + 5), 0.9) if roi[0] < 100 else None
    monkeypatch.setattr(B, 'read_name', read)
    p = Point('B_street_w', 'station', (0, 0, 0), ['people'], {'street': 'B', 'names': {'fire_A': [0.1, 0.1, 0.4, 0.6],
                                                                                      'fire_C': [0.5, 0.1, 0.8, 0.6]}})
    got = T.building_names([Frame(np.zeros((100, 200, 3), np.uint8), 0, 'color')] * 3, p)
    assert seen == [(20, 10, 80, 60), (100, 10, 160, 60)]
    assert got['fire_A'][0] == '和平公寓' and got['fire_C'] is None


def test_the_right_road_example_loads():
    """config/mission_draft_right_1114.yaml (the 11-14 points in the new writing) stays a valid mission: both streets
    seen from two points on both routes, B_street_w reading the names of the buildings A and C."""
    here = os.path.dirname(os.path.abspath(__file__))
    m = load(os.path.join(here, '..', 'config', 'mission_draft_right_1114.yaml'))
    for route in m.routes.values():
        seen = [n for n in m.main + route if 'people' in m.points[n].tasks]
        assert sorted(m.points[n].params['street'] for n in seen) == ['A', 'A', 'B', 'B']
        assert route.index('B_street_w') >= 0 and {'fire_A', 'fire_C'} <= set(route)
    assert sorted(m.points['B_street_w'].params['names']) == ['fire_A', 'fire_C']
