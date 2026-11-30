"""A whole round on the fake robot (tools/offline_run.py): routes, lights, time budget, output, rescue."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
pytest.importorskip('yaml')
import offline_run as R  # noqa: E402
from sc_finals import tasks as T  # noqa: E402
from sc_finals.plan import load  # noqa: E402

M = load(R.DEFAULT_MISSION)


def play(tmp_path, name='r', **kw):
    out = str(tmp_path / name)
    result, robot, out = R.run(out=out, emit=lambda s: None, **kw)
    log = open(os.path.join(out, 'terminal.log'), encoding='utf-8').read()
    rows = [json.loads(line) for line in open(os.path.join(out, 'records.jsonl'), encoding='utf-8')]
    return result, robot, out, log, rows


def stations(route):
    return [n for n in M.main + M.routes[route] if M.points[n].kind == 'station']


@pytest.mark.parametrize('sign,route', [('ahead', 'via_middle'), ('side', 'via_left')])
def test_routes(tmp_path, sign, route):
    result, robot, out, log, rows = play(tmp_path, sign=sign)
    assert result['route'] == route and result['done'] == stations(route)
    assert result['parked'] and result['skipped'] == [] and robot.violations == []
    assert result['elapsed_s'] < M.limit_s - M.margin_s
    assert [r['record'] for r in rows] == list(range(1, len(rows) + 1)) and len(rows) == 19 + (sign == 'side')
    for r in rows:
        assert r['image'] and os.path.isfile(os.path.join(out, r['image'])) and not r['error']
        assert '[%02d] %s' % (r['record'], r['lines'][0]) in log
    assert '前方是禁止直行指示牌' in log and ('前方未发现禁止通行指示牌' in log) == (sign == 'side')
    summary = open(os.path.join(out, 'summary.txt'), encoding='utf-8').read().split('\n')
    assert summary[:2] == ['社区内共有18人，其中A街人数8人，B街人数10人，发现1名非社区人员在A街，1名非社区人员在B街',
                           'A街区有2辆非机动车违停，B街区未发现非机动车违停，停车区内非机动车正常5辆，倒伏2辆']


@pytest.mark.parametrize('phase,first', [(20.0, '红灯'), (17.0, '黄灯')])
def test_red_and_yellow_light_wait(tmp_path, phase, first):
    result, robot, out, log, rows = play(tmp_path, phases={'light_1': phase, 'light_2': phase})
    assert robot.violations == []
    i = log.index('第1处红绿灯为%s，停车等待' % first)
    assert log.index('第1处红绿灯为绿灯，通行') > i
    assert result['parked']


def test_slow_robot_skips_low_value_and_still_parks(tmp_path):
    result, robot, out, log, rows = play(tmp_path, slow=0.45)
    assert result['skipped'] and result['parked'] and robot.violations == []
    assert all(not M.points[n].required for n in result['skipped'])
    assert 'fire_B' in result['skipped'] and 'D_tower' not in result['skipped']
    assert result['elapsed_s'] <= M.limit_s
    assert all(r['elapsed_s'] <= M.limit_s for r in rows)


def test_broken_recogniser_does_not_stop_the_round(tmp_path, monkeypatch):
    real = T.run

    def broken(task, frames, point):
        if task == 'fire':
            raise RuntimeError('boom')
        return real(task, frames, point)
    monkeypatch.setattr(T, 'run', broken)
    result, robot, out, log, rows = play(tmp_path)
    assert result['parked'] and len(result['done']) == 15
    bad = [r for r in rows if r['task'] == 'fire']
    assert len(bad) == 3 and all('RuntimeError: boom' in r['error'] and r['image'] for r in bad)
    assert '楼宇火灾识别失败' in log


def test_broken_camera_does_not_stop_the_round(tmp_path, monkeypatch):
    from sc_finals.backends.fake import FakeRobot
    real = FakeRobot.frames

    def frames(self, source='color', n=1):
        if source == 'thermal':
            raise ValueError('raw must contain 196608 uint8 elements')
        return real(self, source, n)
    monkeypatch.setattr(FakeRobot, 'frames', frames)
    result, robot, out, log, rows = play(tmp_path)
    assert result['parked'] and len(result['done']) == 15
    assert 'D_tower：红外相机取图出错（ValueError' in log
    thermal = [r for r in rows if r['task'] == 'thermal']
    assert len(thermal) == 1 and thermal[0]['error'] == '没有红外图像' and thermal[0]['image'] is None
    assert '图片：无（没有图像' in log


MONO = ('car_1', 'car_2', 'car_3', 'bins')


def mono_mission(tmp_path):
    """The default mission with the plate and bin stations on the mono camera."""
    from sc_finals.yaml_params import set_params
    text = open(R.DEFAULT_MISSION, encoding='utf-8').read()
    for name in MONO:
        text = set_params(text, name, {'camera': 'mono'})
    path = str(tmp_path / 'mono.yaml')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    return path


def spy_frames(monkeypatch):
    """Records (point, source asked, frames got, cameras of the frames) of every frames() call at a station."""
    from sc_finals.backends.fake import FakeRobot
    real, calls = FakeRobot.frames, []

    def frames(self, source='color', n=1):
        got = real(self, source, n)
        if self.at in self.mission.points and self.mission.points[self.at].kind == 'station':
            calls.append((self.at, source, len(got), {f.meta.get('camera', 'dabai') for f in got}))
        return got
    monkeypatch.setattr(FakeRobot, 'frames', frames)
    return calls


def test_stations_choose_their_camera(tmp_path, monkeypatch):
    calls = spy_frames(monkeypatch)
    result, robot, out, log, rows = play(tmp_path, mission_path=mono_mission(tmp_path))
    assert result['parked'] and len(result['done']) == 15 and robot.violations == []
    by_point = {}
    for at, source, n, cams in calls:
        by_point.setdefault(at, []).append((source, n, cams))
    for name in MONO:
        assert by_point[name] == [('mono', 3, {'mono'})]
    assert by_point['A_street'] == [('color', 3, {'dabai'})]
    assert by_point['D_tower'] == [('color', 3, {'dabai'}), ('thermal', 3, {'dabai'})]
    assert all(not r['error'] for r in rows if r['task'] in ('plate', 'garbage')) and '单目' not in log


def test_without_the_mono_those_stations_use_the_dabai(tmp_path, monkeypatch):
    calls = spy_frames(monkeypatch)
    result, robot, out, log, rows = play(tmp_path, mission_path=mono_mission(tmp_path), mono=False)
    assert result['parked'] and len(result['done']) == 15
    assert [c[:3] for c in calls if c[0] == 'car_2'] == [('car_2', 'mono', 0), ('car_2', 'color', 3)]
    for name in MONO:
        assert '%s：单目相机没有画面，改用 Dabai 彩色相机' % name in log
    assert log.count('单目相机没有画面') == len(MONO)
    assert all(not r['error'] for r in rows if r['task'] in ('plate', 'garbage'))


def test_a_broken_mono_camera_does_not_stop_the_round(tmp_path, monkeypatch):
    from sc_finals.backends.fake import FakeRobot
    real = FakeRobot.frames

    def frames(self, source='color', n=1):
        if source == 'mono':
            raise OSError('VIDIOC_DQBUF: No such device')
        return real(self, source, n)
    monkeypatch.setattr(FakeRobot, 'frames', frames)
    result, robot, out, log, rows = play(tmp_path, mission_path=mono_mission(tmp_path))
    assert result['parked'] and len(result['done']) == 15
    assert 'car_1：单目相机取图出错（OSError: VIDIOC_DQBUF' in log and 'car_1：单目相机没有画面，改用 Dabai' in log
    assert all(not r['error'] for r in rows if r['task'] == 'plate')


def test_default_mission_never_asks_the_mono(tmp_path, monkeypatch):
    calls = spy_frames(monkeypatch)
    play(tmp_path)
    assert calls and all(source in ('color', 'thermal') for _, source, _, _ in calls)


def test_rescue_and_resume(tmp_path):
    out = str(tmp_path / 'r')
    with pytest.raises(RuntimeError):
        R.run(out=out, emit=lambda s: None, crash=['light_2'])
    progress = json.load(open(os.path.join(out, 'progress.json'), encoding='utf-8'))
    first = progress['done']
    assert first[:3] == ['A_street', 'junction', 'B_street'] and 'D_tower' not in first
    result, robot, out2, log, rows = play(tmp_path, resume=out)
    assert out2 == out and result['parked'] and robot.violations == []
    assert result['done'] == stations('via_middle')
    assert '续跑：A_street 已完成，跳过' in log
    assert [r['record'] for r in rows] == list(range(1, 20))           # numbering continued, nothing twice
    assert open(os.path.join(out, 'summary.txt'), encoding='utf-8').read().count('社区内共有18人') == 1


# ------------------------------------------------------------------ the no-entry sign: two places, looked for before the junction
def sign_looks(rows):
    return [(r['facts'].get('place'), r['facts']['present']) for r in rows if r['task'] == 'noentry']


def junction_stops(robot):
    """(name, yaw) of the stops from the junction on, up to the next point."""
    i = [n for n, _ in robot.trail].index('junction')
    out = robot.trail[i:]
    return out[:next(k for k, (n, _) in enumerate(out) if n != 'junction') + 1]


def test_sign_at_the_second_place(tmp_path):
    """Not seen at the first place (left road ahead): turn on the spot to the second (middle road entrance), see it there,
    keep on the left road. Both looks happen at the junction point, before the junction."""
    result, robot, out, log, rows = play(tmp_path, sign='side')
    j = M.points['junction']
    assert result['route'] == 'via_left' and result['parked'] and robot.violations == []
    assert sign_looks(rows) == [(1, False), (2, True)]
    stops = junction_stops(robot)
    assert [n for n, _ in stops] == ['junction', 'junction', 'B_street_w']
    assert abs(stops[0][1] - j.pose[2]) < 1e-6 and abs(stops[1][1] - j.params['yaw_2']) < 1e-6
    assert log.index('原地转向第2个位置') < log.index('前方是禁止直行指示牌') < log.index('选择路线：via_left（禁止通行牌在第2个位置')


def test_sign_at_the_first_place_needs_no_turn(tmp_path):
    result, robot, out, log, rows = play(tmp_path, sign='ahead')
    assert result['route'] == 'via_middle' and sign_looks(rows) == [(1, True)]
    assert [n for n, _ in junction_stops(robot)] == ['junction', 'B_street']
    assert '选择路线：via_middle（禁止通行牌在第1个位置' in log and '转向' not in log


def test_sign_seen_nowhere(tmp_path):
    """Neither place shows the sign: both looked at twice (params sign_tries), then branch 'unseen' (default: absent),
    said loudly on the terminal."""
    result, robot, out, log, rows = play(tmp_path, sign='none')
    assert sign_looks(rows) == [(1, False), (2, False), (1, False), (2, False)]
    assert result['route'] == 'via_left' and result['parked'] and robot.violations == []
    assert '两个位置都没有看到禁止通行牌' in log and '按默认路线 via_left' in log and '扣 10 分' in log
    assert [n for n, _ in junction_stops(robot)] == ['junction'] * 4 + ['B_street_w']


def test_sign_seen_nowhere_takes_the_configured_route(tmp_path):
    text = open(R.DEFAULT_MISSION, encoding='utf-8').read()
    assert 'unseen: via_left' in text
    path = str(tmp_path / 'm.yaml')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text.replace('unseen: via_left', 'unseen: via_middle'))
    result, robot, out, log, rows = play(tmp_path, sign='none', mission_path=path)
    assert result['route'] == 'via_middle' and '按默认路线 via_middle' in log


def test_a_faint_hint_chooses_the_route(tmp_path, monkeypatch):
    """Seen at neither place, but a faint hint at one (a no-straight sign off the lane, a plain red ring): take the
    route of that place rather than the default."""
    real = T.run

    def run(task, frames, point):
        res = real(task, frames, point)
        if task == 'noentry' and point.params.get('view', 1) == 1:
            res.facts['faint'] = True
        return res
    monkeypatch.setattr(T, 'run', run)
    result, robot, out, log, rows = play(tmp_path, sign='none')
    assert result['route'] == 'via_middle' and '第1个位置有疑似的牌' in log


def test_junction_not_reached(tmp_path):
    """No looks from somewhere else and no turning there: the default route at once."""
    result, robot, out, log, rows = play(tmp_path, sign='ahead', stuck=['junction'])
    assert sign_looks(rows) == [] and result['route'] == 'via_left' and result['parked']
    assert '未能到达 junction' in log and '没有看禁止通行牌' in log


def test_turn_to_the_second_place_fails(tmp_path, monkeypatch):
    """Turning on the spot to the second place fails (move_base gives up): no more turning, the default route."""
    from sc_finals.backends.fake import FakeRobot
    real = FakeRobot.goto

    def goto(self, pose, timeout_s=60.0, name=None):
        if name == 'junction' and self.at == 'junction':           # the turn, already standing at the junction
            return False
        return real(self, pose, timeout_s, name)
    monkeypatch.setattr(FakeRobot, 'goto', goto)
    result, robot, out, log, rows = play(tmp_path, sign='side')
    assert sign_looks(rows) == [(1, False)] and result['route'] == 'via_left' and result['parked']
    assert '[路口] 没能转向第2个位置' in log and '按默认路线 via_left' in log
