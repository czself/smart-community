"""Fixes in fusion.py (review 2026-11-01): first-seen box kept on upgrade, one-to-one
matching inside an observation, LightDebounce restarts after an invalid frame."""
from sc_vision.fusion import LightDebounce, PeopleRegistry, fuse_people, vote_plate


def person(category, ground, box, record='01', figure=None, block='A', confidence=0.8, match_score=None):
    return {'category': category, 'ground': ground, 'box': box, 'record': record, 'figure': figure, 'block': block,
            'confidence': confidence, 'match_score': match_score, 'name': category}


# ---------------------------------------------------------------- _upgrade keeps the first box
def test_upgrade_keeps_first_box_and_record():
    reg = PeopleRegistry()
    first, new = reg.add(person('unknown', (0.0, 0.0), '01-1', record='01'), 0)
    assert new
    entry, new = reg.add(person('community', (0.01, 0.0), '02-3', record='02', figure='C5', match_score=0.6), 1)
    assert not new and entry is first
    assert entry['box'] == '01-1' and entry['record'] == '01'          # duplicate source = first sighting
    assert entry['category'] == 'community' and entry['figure'] == 'C5'
    assert entry['confidence'] == 0.8 and entry['match_score'] == 0.6
    assert entry['upgraded_box'] == '02-3' and entry['upgraded_record'] == '02'


def test_no_upgrade_keys_when_category_known():
    reg = PeopleRegistry()
    reg.add(person('community', (0.0, 0.0), '01-1'), 0)
    entry, new = reg.add(person('non_community', (0.0, 0.01), '02-1', record='02'), 1)
    assert not new
    assert entry['category'] == 'community' and entry['box'] == '01-1'
    assert 'upgraded_box' not in entry


# ---------------------------------------------------------------- one-to-one, nearest first
def test_nearest_old_entry_wins():
    reg = PeopleRegistry()
    e1, _ = reg.add(person('community', (0.00, 0.0), '01-1'), 0)
    e2, _ = reg.add(person('community', (0.05, 0.0), '01-2'), 0)       # same observation: never merged
    assert len(reg.people) == 2
    got, new = reg.add(person('community', (0.04, 0.0), '02-1', record='02'), 1)
    assert not new and got is e2                                       # 0.01 away beats 0.04 away


def test_old_entry_matched_once_per_observation():
    reg = PeopleRegistry()
    e1, _ = reg.add(person('community', (0.00, 0.0), '01-1'), 0)
    e2, _ = reg.add(person('community', (0.05, 0.0), '01-2'), 0)
    a, new_a = reg.add(person('community', (0.04, 0.0), '02-1', record='02'), 1)
    b, new_b = reg.add(person('community', (0.045, 0.0), '02-2', record='02'), 1)
    assert a is e2 and not new_a
    assert b is e1 and not new_b                                       # e2 already taken in observation 1
    c, new_c = reg.add(person('community', (0.05, 0.001), '02-3', record='02'), 1)
    assert new_c and len(reg.people) == 3                              # both taken -> a new figure


def test_taken_entries_free_again_in_next_observation():
    reg = PeopleRegistry()
    e1, _ = reg.add(person('community', (0.0, 0.0), '01-1'), 0)
    reg.add(person('community', (0.01, 0.0), '02-1', record='02'), 1)
    got, new = reg.add(person('community', (0.0, 0.01), '03-1', record='03'), 2)
    assert got is e1 and not new


def test_same_figure_radius_and_no_ground_rule_kept():
    reg = PeopleRegistry()
    e1, _ = reg.add(person('community', (0.0, 0.0), '01-1', figure='C1'), 0)
    got, new = reg.add(person('community', (0.2, 0.0), '02-1', figure='C1', record='02'), 1)
    assert got is e1 and not new                                       # same reference figure within 0.25 m
    got, new = reg.add(person('community', (0.2, 0.0), '02-2', figure='C2', record='02'), 1)
    assert new                                                         # different figure, 0.2 m apart
    g1, _ = reg.add(person('community', None, '03-1', figure='C9', block='B'), 2)
    got, new = reg.add(person('community', None, '04-1', figure='C9', block='B', record='04'), 3)
    assert got is g1 and not new                                       # no ground: same figure + block
    got, new = reg.add(person('community', None, '04-2', figure='C9', block='A', record='04'), 3)
    assert new


def test_counts_unchanged():
    reg = PeopleRegistry()
    reg.add(person('community', (0.0, 0.0), '01-1'), 0)
    reg.add(person('non_community', (1.0, 0.0), '01-2'), 0)
    reg.add(person('community', (0.0, 0.01), '02-1', record='02'), 1)
    c = reg.counts()
    assert c['A']['community'] == 1 and c['A']['non_community'] == 1


# ---------------------------------------------------------------- LightDebounce
def test_debounce_restarts_after_invalid_frame():
    d = LightDebounce(need=2)
    assert d.update('green') is None
    assert d.update('unknown') is None
    assert d.update('green') is None          # count restarted by the invalid frame
    assert d.update('green') == 'green'


def test_debounce_none_and_none_string_also_reset():
    for bad in (None, 'none', 'unknown'):
        d = LightDebounce(need=2)
        d.update('red')
        d.update(bad)
        assert d.update('red') is None
        assert d.update('red') == 'red'


def test_debounce_basic_behaviour_kept():
    d = LightDebounce(need=2)
    assert d.update('red') is None
    assert d.update('red') == 'red'
    assert d.update('red') is None            # already reported
    assert d.update('green') is None
    assert d.update('green') == 'green'
    assert d.update('red') is None
    assert d.update('red') == 'red'
    d3 = LightDebounce(need=3)
    assert [d3.update(s) for s in ('yellow', 'yellow', 'yellow')] == [None, None, 'yellow']


# ---------------------------------------------------------------- untouched helpers still work
def test_fuse_people_and_vote_plate_unchanged():
    det = {'bbox_xyxy': (0, 0, 10, 20), 'category': 'community', 'figure': 'C1', 'confidence': 0.9,
           'match_score': 0.5, 'ground': (1.0, 2.0)}
    fused = fuse_people([[det], [dict(det)], []])
    assert len(fused) == 1 and fused[0]['frames_seen'] == 2 and fused[0]['category'] == 'community'
    p = {'text_normalized': '苏AB8Q62', 'confidence': 0.95, 'name': '苏A·B8Q62'}
    v = vote_plate([p, None, dict(p, confidence=0.85)])
    assert v['frames_agree'] == 2 and abs(v['confidence'] - 0.9) < 1e-9
