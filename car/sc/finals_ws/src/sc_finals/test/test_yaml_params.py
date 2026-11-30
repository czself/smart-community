"""yaml_params: write calibrated params back into mission.yaml, keeping every other byte (comments too)."""
import math

import numpy as np
import pytest

from sc_finals.yaml_params import dump_flow, set_params

TEXT = (
    "# 决赛任务配置（占位版）。坐标：米\n"
    "start: [1.69, 1.69, 3.1416]\n"
    "budget: {limit_s: 300, margin_s: 15}\n"
    "points:\n"
    "  light_1:   {kind: light, pose: [0.40, 1.69, 3.1416], work_s: 13}\n"
    "  A_street:  {kind: station, pose: [-0.50, 1.69, -1.5708], tasks: [people, bikes], params: {street: A}, work_s: 8, value: 8}\n"
    "  # 四个桶的画面区域用 calibrate.py 标：params: {bins: ...}\n"
    "  bins:      {kind: station, pose: [-0.10, -0.90, 0.0], tasks: [garbage], work_s: 8, value: 10}   # 四个桶\n"
    "  D_tower:   {kind: station, pose: [-1.69, -0.90, 0.0], tasks: [thermal], params: {building: D, floors: 3}, work_s: 6, value: 10}\n"
    "  car_1:     {kind: station, pose: [1.09, -1.69, 0.0], tasks: [plate], params: {slot: 1, plate_xy: [0.5, 0.70]}, work_s: 4}\n"
    "  park:      {kind: park, pose: [1.69, 1.69, 3.1416]}\n"
    "main: [light_1, A_street]\n"
    "routes:\n"
    "  # 注释里也有 A_street: {params: {street: A}}\n"
    "  r1: [D_tower, car_1, park]\n"
)
LINES = TEXT.split('\n')


def changed(old, new):
    """Indices of the lines that differ (same number of lines required)."""
    a, b = old.split('\n'), new.split('\n')
    assert len(a) == len(b)
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def test_replace_a_value():
    out = set_params(TEXT, 'A_street', {'street': 'B'})
    assert changed(TEXT, out) == [5]
    assert out.split('\n')[5] == ("  A_street:  {kind: station, pose: [-0.50, 1.69, -1.5708], tasks: [people, bikes], "
                                  "params: {street: B}, work_s: 8, value: 8}")


def test_add_keys_after_the_existing_ones():
    out = set_params(TEXT, 'A_street', {'roi': [0.1, 0.4, 0.9, 1.0], 'min_height': 0.12})
    assert changed(TEXT, out) == [5]
    assert "params: {street: A, roi: [0.1, 0.4, 0.9, 1.0], min_height: 0.12}, work_s: 8, value: 8}" in out.split('\n')[5]


def test_insert_params_after_tasks_and_keep_the_comment():
    bins = [['other', (0.0, 0.45, 0.25, 1.0)], ['recyclable', (0.25, 0.45, 0.5, 1.0)]]
    out = set_params(TEXT, 'bins', {'bins': bins})
    assert changed(TEXT, out) == [7]
    assert out.split('\n')[7] == (
        "  bins:      {kind: station, pose: [-0.10, -0.90, 0.0], tasks: [garbage], "
        "params: {bins: [[other, [0.0, 0.45, 0.25, 1.0]], [recyclable, [0.25, 0.45, 0.5, 1.0]]]}, work_s: 8, value: 10}   # 四个桶")


def test_insert_params_at_the_end_without_tasks():
    out = set_params(TEXT, 'park', {'heading': 3.1416})
    assert out.split('\n')[10] == "  park:      {kind: park, pose: [1.69, 1.69, 3.1416], params: {heading: 3.1416}}"


def test_untouched_values_keep_their_text():
    out = set_params(TEXT, 'car_1', {'slot': 2})
    assert out.split('\n')[9] == ("  car_1:     {kind: station, pose: [1.09, -1.69, 0.0], tasks: [plate], "
                                  "params: {slot: 2, plate_xy: [0.5, 0.70]}, work_s: 4}")


def test_delete_keys_and_empty_params():
    out = set_params(TEXT, 'car_1', {'plate_xy': None})
    assert "params: {slot: 1}, work_s: 4}" in out.split('\n')[9]
    out = set_params(TEXT, 'D_tower', {'building': None, 'floors': None})
    assert out.split('\n')[8] == "  D_tower:   {kind: station, pose: [-1.69, -0.90, 0.0], tasks: [thermal], work_s: 6, value: 10}"
    assert set_params(TEXT, 'bins', {'nothing': None}) == TEXT             # deleting a missing key changes nothing


def test_several_calls_and_comments_elsewhere():
    out = set_params(set_params(TEXT, 'A_street', {'street': 'B'}), 'D_tower', {'building_rows': [20, 172]})
    assert changed(TEXT, out) == [5, 8]
    assert "params: {building: D, floors: 3, building_rows: [20, 172]}" in out.split('\n')[8]
    for i in (0, 6, 13):                                                   # comments that mention params stay as they are
        assert out.split('\n')[i] == LINES[i]


def test_crlf_text_stays_crlf():
    crlf = TEXT.replace('\n', '\r\n')
    out = set_params(crlf, 'A_street', {'street': 'B'})
    assert out.count('\r\n') == crlf.count('\r\n') and '\n' not in out.replace('\r\n', '')
    assert out.replace('\r\n', '\n') == set_params(TEXT, 'A_street', {'street': 'B'})


def test_errors():
    with pytest.raises(KeyError):
        set_params(TEXT, 'nowhere', {'a': 1})
    with pytest.raises(KeyError):
        set_params(TEXT, 'r1', {'a': 1})                                  # a route, not a point
    block = "points:\n  bins:\n    kind: station\n    pose: [0, 0, 0]\nmain: [bins]\n"
    with pytest.raises(ValueError):
        set_params(block, 'bins', {'a': 1})                               # only one-line {...} points
    broken = "points:\n  bins: {kind: station, pose: [0, 0, 0}\n"
    with pytest.raises(ValueError):
        set_params(broken, 'bins', {'a': 1})


def test_dump_flow_scalars():
    assert dump_flow(3) == '3' and dump_flow(np.int64(7)) == '7'
    assert dump_flow(0.45) == '0.45' and dump_flow(2.0) == '2.0' and dump_flow(1 / 3) == '0.3333'
    assert dump_flow(np.float32(0.25)) == '0.25' and dump_flow(0.123456) == '0.1235'
    assert dump_flow(True) == 'true' and dump_flow(False) == 'false' and dump_flow(None) == 'null'
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            dump_flow(bad)


def test_dump_flow_strings():
    for plain in ('A', 'other', 'D_tower', '锦绣大厦', '楼宇A', 'x1'):
        assert dump_flow(plain) == plain
    assert dump_flow('12') == "'12'" and dump_flow('3.5') == "'3.5'"
    for word in ('yes', 'No', 'TRUE', 'false', 'null', 'on', 'Off', '~'):
        assert dump_flow(word) == "'%s'" % word
    assert dump_flow('a: b') == "'a: b'" and dump_flow('x#1') == "'x#1'" and dump_flow('a,b') == "'a,b'"
    assert dump_flow("it's") == "'it''s'" and dump_flow('') == "''" and dump_flow(' A') == "' A'"
    assert dump_flow('[x]') == "'[x]'" and dump_flow('{x}') == "'{x}'" and dump_flow('-x') == "'-x'"


def test_dump_flow_containers():
    assert dump_flow([1, 2.5, 'A']) == '[1, 2.5, A]' and dump_flow((0.1, 0.2)) == '[0.1, 0.2]'
    assert dump_flow({'a': 1, 'b': [1, None]}) == '{a: 1, b: [1, null]}'
    assert dump_flow(np.array([[1, 2], [3, 4]])) == '[[1, 2], [3, 4]]'
    assert dump_flow([]) == '[]' and dump_flow({}) == '{}'
    with pytest.raises(ValueError):
        dump_flow(object())


def test_result_parses_like_the_values():
    yaml = pytest.importorskip('yaml')
    upd = {'bins': [['other', [0.0, 0.45, 0.25, 1.0]]], 'name': '锦绣大厦', 'n': 3, 'flag': True, 'w': "it's", 'z': [None]}
    out = yaml.safe_load(set_params(TEXT, 'bins', upd))
    assert out['points']['bins']['params'] == {'bins': [['other', [0.0, 0.45, 0.25, 1.0]]], 'name': '锦绣大厦',
                                               'n': 3, 'flag': True, 'w': "it's", 'z': [None]}
    assert out['points']['A_street'] == yaml.safe_load(TEXT)['points']['A_street']
