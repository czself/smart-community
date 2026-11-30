"""config/mission_school_1114.yaml (the school mat, points of 11-13/14 on the car): a valid mission in the multi-view
writing, image areas the calibration tool accepts, rounds on the fake robot, and the budget estimate
(tools/budget_round.py)."""
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
yaml = pytest.importorskip('yaml')

import budget_round as B  # noqa: E402
import calibrate as C  # noqa: E402
import offline_run as R  # noqa: E402
from sc_finals.plan import load  # noqa: E402

SCHOOL = os.path.join(HERE, '..', 'config', 'mission_school_1114.yaml')
AREAS = {k for v in C.KEYS.values() for k in v} | set(C.EXTRA_KEYS) | {'camera'}


@pytest.fixture(scope='module')
def m():
    return load(SCHOOL)


def test_both_routes_look_twice_at_each_street(m):
    for name, route in m.routes.items():
        seen = [n for n in m.main + route if 'people' in m.points[n].tasks]
        assert sorted(m.points[n].params['street'] for n in seen) == ['A', 'A', 'B', 'B'], name
        assert {'B_street_w', 'fire_A', 'fire_C', 'light_2', 'park'} <= set(route)
        assert route[-1] == 'park' and len(set(route)) == len(route)
    assert sorted(m.points['B_street_w'].params['names']) == ['fire_A', 'fire_C']
    assert m.branch.point == 'junction' and m.points['junction'].params['yaw_2'] == 2.26


def test_image_areas_pass_the_calibration_check(m):
    checked = 0
    for name, p in m.points.items():
        for key, value in p.params.items():
            if key in AREAS:
                assert C.check(key, value) == value, (name, key)
                checked += 1
    assert checked >= 9
    # measured on the car (11-14): the plate centres and building B's area
    assert [m.points['car_%d' % k].params['plate_xy'] for k in (1, 2, 3)] == [[0.447, 0.42], [0.584, 0.422], [0.47, 0.425]]
    assert m.points['fire_B'].params['roi'] == [0.39, 0.0, 0.65, 0.72]


def test_every_point_can_be_written_back(tmp_path):
    """tools/calibrate.py writes params into one-line points only: every point of the file is one."""
    path = str(tmp_path / 'mission.yaml')
    shutil.copyfile(SCHOOL, path)
    for name in load(SCHOOL).points:
        assert C.main([name, '--set', 'camera=dabai', '--mark', 'camera', '--mission', path, '--out', str(tmp_path / 'p')]) == 0
    assert all(p.params.get('camera') == 'dabai' for p in load(path).points.values())


@pytest.mark.parametrize('sign,route', [('ahead', 'via_middle'), ('side', 'via_left'), ('none', 'via_left')])
def test_a_round_on_the_fake_robot(tmp_path, sign, route):
    lines = []
    result, robot, out = R.run(SCHOOL, sign, out=str(tmp_path / sign), emit=lines.append)
    m = load(SCHOOL)
    assert result['route'] == route and result['parked'] and not robot.violations
    assert set(result['done']) == {n for n in m.main + m.routes[route] if m.points[n].kind == 'station'}
    assert not any('Traceback' in l for l in lines)


def test_the_budget_estimate(tmp_path):
    """At the planned speed every point staying its full work_s: both routes park in time, skipping a little."""
    m = load(SCHOOL)
    for sign, route in (('ahead', m.branch.present), ('side', m.branch.absent)):
        result, robot, lines = B.play(SCHOOL, sign, out=str(tmp_path / sign))
        assert result['route'] == route and result['parked']
        assert result['elapsed_s'] <= m.limit_s
        assert B.planned(m, route) > m.limit_s - m.margin_s                  # over the deadline when nothing is skipped
        assert 0 < len(result['skipped']) <= 3
        arrived = {}
        for t, what, name in robot.log:                                     # each station stays its work_s
            if what == 'at':
                arrived.setdefault(name, t)
            elif what == 'left' and m.points[name].kind == 'station' and name != 'junction':
                assert abs(t - arrived[name] - m.points[name].work_s) < 0.05, name
    text = B.report(SCHOOL)
    assert '## via_middle' in text and '## via_left' in text
