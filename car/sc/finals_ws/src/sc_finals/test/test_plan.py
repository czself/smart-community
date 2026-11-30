"""mission.yaml -> Mission: parsing, defaults and the checks that catch config mistakes early."""
import copy
import json

import pytest

from sc_finals.plan import build, load
from sc_finals.types import Branch, Mission, Point


def sample():
    return {
        'start': [1.7, 1.7, 3.1416],
        'budget': {'limit_s': 300, 'margin_s': 15, 'speed_mps': 0.2, 'path_factor': 1.3},
        'points': {
            'light_1': {'kind': 'light', 'pose': [0.4, 1.7, 3.1416], 'work_s': 13},
            'A_street': {'kind': 'station', 'pose': [-0.5, 1.7, 1.57], 'tasks': ['people', 'bikes'],
                         'params': {'street': 'A'}, 'work_s': 8, 'value': 8},
            'corner': {'kind': 'via', 'pose': [-1.7, 1.7, -1.57]},
            'sign': {'kind': 'station', 'pose': [-1.7, 0.5, -1.57], 'tasks': ['noentry'], 'work_s': 3},
            'bins': {'kind': 'station', 'pose': [-1.0, 0.5, 0], 'tasks': ['garbage'], 'work_s': 8, 'value': 10},
            'meters': {'kind': 'station', 'pose': [0.0, -0.5, 0], 'tasks': ['gauge', 'meter'], 'work_s': 8,
                       'value': 14, 'required': False},
            'park': {'kind': 'park', 'pose': [1.7, 1.7, 0.0], 'work_s': 15, 'value': 10},
        },
        'main': ['light_1', 'A_street', 'corner', 'sign'],
        'branch': {'point': 'sign', 'present': 'route_2', 'absent': 'route_1'},
        'routes': {'route_1': ['bins', 'meters', 'park'], 'route_2': ['meters', 'park']},
    }


def test_build_sample():
    m = build(sample())
    assert isinstance(m, Mission)
    assert m.start == (1.7, 1.7, 3.1416) and isinstance(m.start, tuple)
    assert (m.limit_s, m.margin_s, m.speed_mps, m.path_factor) == (300.0, 15.0, 0.2, 1.3)
    assert m.main == ['light_1', 'A_street', 'corner', 'sign']
    assert m.routes['route_2'] == ['meters', 'park']
    assert m.branch == Branch('sign', 'route_2', 'route_1', 'route_1')      # unseen: absent unless set
    a = m.points['A_street']
    assert isinstance(a, Point) and a.name == 'A_street' and a.kind == 'station'
    assert a.pose == (-0.5, 1.7, 1.57) and all(isinstance(v, float) for v in a.pose)
    assert a.tasks == ['people', 'bikes'] and a.params == {'street': 'A'}
    assert (a.work_s, a.value, a.required) == (8.0, 8.0, False)
    c = m.points['corner']
    assert (c.tasks, c.params, c.work_s, c.value, c.required) == ([], {}, 0.0, 0.0, False)


def test_required_defaults():
    m = build(sample())
    assert m.points['light_1'].required and m.points['park'].required
    assert m.points['sign'].required                       # the branch point
    assert not m.points['bins'].required and not m.points['meters'].required


def test_second_place_of_the_sign():
    cfg = sample()
    cfg['branch']['unseen'] = 'route_2'
    cfg['points']['sign']['params'] = {'ahead_x': [0.3, 0.7], 'yaw_2': 0, 'ahead_x_2': [0.2, 0.6], 'sign_tries': 3}
    m = build(cfg)
    assert m.branch == Branch('sign', 'route_2', 'route_1', 'route_2')
    assert m.points['sign'].params['yaw_2'] == 0.0 and isinstance(m.points['sign'].params['yaw_2'], float)


def test_camera_choice():
    cfg = sample()
    cfg['points']['bins']['params'] = {'camera': 'mono'}
    cfg['points']['meters']['params'] = {'camera': 'dabai'}
    m = build(cfg)
    assert m.points['bins'].params == {'camera': 'mono'} and m.points['meters'].params == {'camera': 'dabai'}
    assert 'camera' not in m.points['A_street'].params               # not given: the Dabai


def test_budget_defaults_and_no_branch():
    cfg = sample()
    del cfg['budget']
    cfg['main'] = ['light_1', 'A_street', 'park']
    del cfg['branch']
    del cfg['routes']
    m = build(cfg)
    assert (m.limit_s, m.margin_s, m.speed_mps, m.path_factor) == (300.0, 15.0, 0.2, 1.3)
    assert m.branch is None and m.routes == {}


def test_input_not_modified():
    cfg = sample()
    before = copy.deepcopy(cfg)
    build(cfg)
    assert cfg == before


def test_load_json(tmp_path):
    p = tmp_path / 'm.json'
    p.write_text(json.dumps(sample()), encoding='utf-8')
    assert load(str(p)).points['bins'].tasks == ['garbage']
    with pytest.raises(ValueError):
        load(str(tmp_path / 'm.txt'))


def broken(change):
    cfg = sample()
    change(cfg)
    return cfg


BAD = [
    ('peple', lambda c: c['points']['A_street'].update(tasks=['peple'])),
    ('A_street', lambda c: c['points']['A_street'].update(tasks=[])),
    ('corner', lambda c: c['points']['corner'].update(tasks=['people'])),
    ('tower', lambda c: c['points']['corner'].update(kind='tower')),
    ('pose', lambda c: c['points']['bins'].update(pose=[1, 2])),
    ('pose', lambda c: c['points']['bins'].update(pose=[1, 'x', 0])),
    ('pose', lambda c: c['points']['bins'].update(pose=[1, True, 0])),
    ('start', lambda c: c.update(start=[0, 0])),
    ('work_s', lambda c: c['points']['bins'].update(work_s=-1)),
    ('value', lambda c: c['points']['bins'].update(value=-2)),
    ('params', lambda c: c['points']['bins'].update(params=['x'])),
    ('colour', lambda c: c['points']['bins'].update(colour='red')),
    ('camera', lambda c: c['points']['bins'].update(params={'camera': 'usb'})),
    ('ghost', lambda c: c['main'].append('ghost')),
    ('ghost', lambda c: c['routes']['route_1'].insert(0, 'ghost')),
    ('route_3', lambda c: c['branch'].update(present='route_3')),
    ('route_9', lambda c: c['branch'].update(unseen='route_9')),
    ('yaw_2', lambda c: c['points']['sign'].update(params={'yaw_2': 'east'})),
    ('yaw_2', lambda c: c['points']['sign'].update(params={'yaw_2': 7.0})),
    ('sign_tries', lambda c: c['points']['sign'].update(params={'sign_tries': 0})),
    ('sign', lambda c: c['main'].append('corner')),                       # branch point must end main
    ('bins', lambda c: c['branch'].update(point='bins')),                 # branch point needs noentry
    ('route_2', lambda c: c['routes'].update(route_2=['meters'])),        # route must end at a park point
    ('route_1', lambda c: c['routes'].update(route_1=['park', 'bins', 'park'])),
    ('main', lambda c: c.update(main=[])),
    ('main', lambda c: (c.pop('branch'), c.pop('routes'))),               # no branch: main must end at park
    ('points', lambda c: c.update(points={})),
    ('limit_s', lambda c: c['budget'].update(limit_s=0)),
    ('margin_s', lambda c: c['budget'].update(margin_s=300)),
    ('speed_mps', lambda c: c['budget'].update(speed_mps=-0.1)),
    ('speeed', lambda c: c['budget'].update(speeed=1)),
    ('extra', lambda c: c.update(extra=1)),
]


@pytest.mark.parametrize('word,change', BAD, ids=[b[0] + str(i) for i, b in enumerate(BAD)])
def test_errors_name_the_problem(word, change):
    with pytest.raises(ValueError) as e:
        build(broken(change))
    assert word in str(e.value)
