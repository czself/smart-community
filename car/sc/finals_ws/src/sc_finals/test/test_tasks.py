"""tasks.run(): the station glue around the recognisers (frame choice, voting, ROIs, marks, facts)."""
import os
import sys

import numpy as np

import synth_fire
import synth_garbage
import synth_gauge
import synth_lcd
import synth_sign
from sc_finals import report, tasks as T
from sc_finals.types import Frame, Point

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))


def frames_of(imgs):
    return [Frame(img, k, 'color') for k, img in enumerate(imgs)]


def test_fire_votes_over_frames_and_keeps_the_roi():
    rng = np.random.default_rng(1)
    img, boxes, roi = synth_fire.render(4, rng)
    H, W = img.shape[:2]
    p = Point('fire_A', 'station', (0, 0, 0), ['fire'],
              {'building': '锦绣大厦', 'roi': (roi[0] / W, roi[1] / H, roi[2] / W, roi[3] / H)})
    blank = img.copy()
    for b in boxes[:2]:
        blank[b[1]:b[3], b[0]:b[2]] = 200                     # one frame where two stickers are hidden
    r = T.run('fire', frames_of([img, blank, img]), p)
    assert r.facts == {'building': '锦绣大厦', 'count': 4} and len(r.marks) == 4 and not r.error
    assert report.lines_for(r) == ['锦绣大厦发现火灾隐患4个']


def test_garbage_reads_stickers_and_lids():
    import bench
    rng = np.random.default_rng(2)
    items = (('recyclable', '塑料瓶'), ('other', '烟头'), ('kitchen', '药片'), ('hazardous', '油漆'))   # 药片 in the kitchen bin: wrong
    lids = (True, False, False, True)
    img, bins, names, opens = bench.garbage_scene(1280, 720, rng, items, lids)
    assert all(len(b) == 4 for b in bins)                      # the calibrated areas: positions, no bin names
    p = Point('bins', 'station', (0, 0, 0), ['garbage'], {'bins': bins})
    r = T.run('garbage', frames_of([img] * 3), p)
    assert [b['item'] for b in r.facts['bins']] == names and [b['open'] for b in r.facts['bins']] == list(lids)
    assert [(b['bin'], b['colour'], b['by']) for b in r.facts['bins']] == [
        ('recyclable', 'blue', 'colour'), ('other', 'grey', 'colour'), ('kitchen', 'green', 'colour'), ('hazardous', 'red', 'colour')]
    lines = report.lines_for(r)
    assert lines[0] == '可回收垃圾桶状态为打开，垃圾桶里的垃圾为塑料瓶，投放正确'
    assert lines[2] == '厨余垃圾桶状态为关闭，垃圾桶里的垃圾为药片，投放错误'
    assert lines[4] == '（按桶身颜色认桶：1号位蓝色，2号位灰色，3号位绿色，4号位红色）' and len(lines) == 5
    assert len(r.marks) == 8 and sum(m.label.endswith(('打开', '关闭')) or ' 打开 ' in m.label or ' 关闭 ' in m.label
                                       for m in r.marks) == 4


def test_garbage_bins_in_any_order():
    """The order of the bins is random every round, their places are fixed: the bin in each calibrated area is
    told by its body colour (grey other, blue recyclable, green kitchen, red hazardous)."""
    import bench
    rng = np.random.default_rng(11)
    stock = {'recyclable': '塑料瓶', 'other': '烟头', 'kitchen': '药片', 'hazardous': '油漆'}
    for _ in range(4):
        order = [list(stock)[i] for i in rng.permutation(4)]
        lids = [bool(v) for v in rng.integers(0, 2, 4)]
        img, bins, names, opens = bench.garbage_scene(1280, 720, rng, [(b, stock[b]) for b in order], lids)
        r = T.run('garbage', frames_of([img] * 3), Point('bins', 'station', (0, 0, 0), ['garbage'], {'bins': bins}))
        assert [b['bin'] for b in r.facts['bins']] == order
        how = [b['by'] for b in r.facts['bins']]                # a grey bin with a coloured sticker: by elimination
        assert how.count('colour') >= 3 and set(how) <= {'colour', 'elimination'}
        assert [b['item'] for b in r.facts['bins']] == names and [b['open'] for b in r.facts['bins']] == lids
        k = order.index('kitchen')
        assert report.lines_for(r)[k] == '厨余垃圾桶状态为%s，垃圾桶里的垃圾为药片，投放错误' % ('打开' if lids[k] else '关闭')
        # the old form of the areas, [[bin, area], ...], still works; the names in it no longer count
        old = [[name, box] for name, box in zip(('other', 'recyclable', 'kitchen', 'hazardous'), bins)]
        r = T.run('garbage', frames_of([img]), Point('bins', 'station', (0, 0, 0), ['garbage'], {'bins': old}))
        assert [b['bin'] for b in r.facts['bins']] == order


def test_garbage_on_the_sandbox_bins():
    """The four bins of a sandbox photo (test/data/bins_sandbox/p08_*, 2026-11-07) put side by side in other orders."""
    import cv2
    import json
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'bins_sandbox')
    with open(os.path.join(d, 'index.json'), encoding='utf-8') as f:
        index = json.load(f)
    crops = {}
    for key in sorted(k for k in index if k.startswith('p08')):
        img = cv2.imdecode(np.fromfile(os.path.join(d, key + '.jpg'), np.uint8), cv2.IMREAD_COLOR)
        crops[index[key]['bin']] = cv2.resize(img, (int(img.shape[1] * 320 / img.shape[0]), 320))
    for order in (['other', 'kitchen', 'hazardous', 'recyclable'], ['recyclable', 'hazardous', 'other', 'kitchen'],
                  ['kitchen', 'recyclable', 'other', 'hazardous']):
        row = np.hstack([crops[b] for b in order])
        edges = np.cumsum([0] + [crops[b].shape[1] for b in order]) / row.shape[1]
        bins = [[float(edges[k]), 0.0, float(edges[k + 1]), 1.0] for k in range(4)]
        r = T.run('garbage', frames_of([row] * 3), Point('bins', 'station', (0, 0, 0), ['garbage'], {'bins': bins}))
        assert [b['bin'] for b in r.facts['bins']] == order and all(b['by'] == 'colour' for b in r.facts['bins'])
        names = {'other': '其他', 'recyclable': '可回收', 'kitchen': '厨余', 'hazardous': '有害'}
        assert [m.label.split('垃圾桶')[0] for m in r.marks if '贴纸' not in m.label] == [names[b] for b in order]


def test_gauge_marks_both_needles():
    rng = np.random.default_rng(3)
    imgs = [synth_gauge.render(23.0, 61.0, rng)[0] for _ in range(3)]
    r = T.run('gauge', frames_of(imgs), Point('room', 'station', (0, 0, 0), ['gauge']))
    assert r.facts == {'temperature': 23, 'humidity': 61} and not r.error
    assert sum(m.polygon is not None for m in r.marks) == 2
    assert report.lines_for(r) == ['温度表读数为23度。湿度表读数为61%。']


def test_meter_and_sign():
    rng = np.random.default_rng(4)
    imgs = [synth_lcd.render('00235.1', rng)[0] for _ in range(3)]
    r = T.run('meter', frames_of(imgs), Point('room', 'station', (0, 0, 0), ['meter']))
    assert r.facts == {'reading': '235.1'}
    img, box = synth_sign.render('no_straight', np.random.default_rng(5), distractors=0)
    W = img.shape[1]
    cx = (box[0] + box[2]) / 2 / W
    ahead = Point('junction', 'station', (0, 0, 0), ['noentry'], {'ahead_x': (cx - 0.1, cx + 0.1)})
    aside = Point('junction', 'station', (0, 0, 0), ['noentry'], {'ahead_x': (cx + 0.2, cx + 0.4)})
    assert T.run('noentry', frames_of([img]), ahead).facts == {'present': True, 'faint': False, 'place': 1}
    # a no-straight sign outside the lane is only a faint hint (used when neither place shows the sign)
    assert T.run('noentry', frames_of([img]), aside).facts == {'present': False, 'faint': True, 'place': 1}
    second = Point('junction', 'station', (0, 0, 0), ['noentry'], {'ahead_x': (0.0, 0.1), 'view': 2})
    assert T.run('noentry', frames_of([img]), second).facts['place'] == 2


def test_sign_hints():
    # a plain red ring in the lane is a faint hint too; a picture without a sign is neither
    img, box = synth_sign.render('ring', np.random.default_rng(6), distractors=0)
    W = img.shape[1]
    cx = (box[0] + box[2]) / 2 / W
    p = Point('junction', 'station', (0, 0, 0), ['noentry'], {'ahead_x': (cx - 0.1, cx + 0.1)})
    assert T.run('noentry', frames_of([img]), p).facts == {'present': False, 'faint': True, 'place': 1}
    blank = np.full_like(img, 70)
    assert T.run('noentry', frames_of([blank]), p).facts == {'present': False, 'faint': False, 'place': 1}


def test_missing_frames_and_unknown_task(monkeypatch):
    p = Point('x', 'station', (0, 0, 0), ['thermal'])
    assert T.run('thermal', frames_of([np.zeros((10, 10, 3), np.uint8)]), p).error == '没有红外图像'
    monkeypatch.delitem(T.RECOGNISERS, 'bikes')
    assert T.run('bikes', frames_of([np.zeros((10, 10, 3), np.uint8)]), p).error == T.NOT_DONE


class StubBikes:
    """Bike detections per picture, looked up by the value of its first pixel."""

    def __init__(self, table):
        self.table = table

    def __call__(self, image):
        return list(self.table.get(int(image[0, 0, 0]), []))


def marked(k):
    img = np.zeros((480, 640, 3), np.uint8)
    img[0, 0, 0] = k
    return img


def standing(box, score=0.9, name='standing'):
    from sc_finals.vision.bikes import Bike
    return Bike(box, score, name, False)


def lying(box, score=0.8):
    from sc_finals.vision.bikes import Bike
    return Bike(box, score, 'fallen', True)


def test_bikes_in_a_block_all_count_as_parked_illegally(monkeypatch):
    from sc_finals.vision import bikes
    table = {1: [standing((100, 200, 160, 300)), lying((300, 350, 420, 400)),
                 standing((600, 60, 630, 130))],                   # foot point above the block (roi): not counted
             2: [standing((100, 200, 160, 300))],                 # one frame misses the fallen bike
             3: [standing((100, 200, 160, 300)), lying((300, 350, 420, 400))]}
    monkeypatch.setattr(bikes, 'detector', lambda path=None: StubBikes(table))
    p = Point('A_street', 'station', (0, 0, 0), ['people', 'bikes'], {'street': 'A', 'roi': (0.0, 0.3, 1.0, 1.0)})
    r = T.run('bikes', frames_of([marked(1), marked(2), marked(3)]), p)
    assert r.facts == {'street': 'A', 'illegal': 2} and not r.error
    assert int(r.frame.image[0, 0, 0]) == 3 and len(r.marks) == 2 and all(m.colour == 'red' for m in r.marks)
    assert report.lines_for(r) == ['A街区有2辆非机动车违停']
    empty = Point('B_street', 'station', (0, 0, 0), ['bikes'], {'street': 'B'})
    r = T.run('bikes', frames_of([marked(7)] * 3), empty)
    assert r.facts == {'street': 'B', 'illegal': 0} and report.lines_for(r) == ['B街区未发现非机动车违停']


def test_bikes_in_the_parking_area_normal_and_fallen(monkeypatch):
    from sc_finals.vision import bikes
    row = [standing((40 + 80 * k, 200, 100 + 80 * k, 300)) for k in range(5)]
    table = {1: row + [lying((450, 260, 560, 300)), lying((560, 270, 630, 300))],
             2: row + [lying((450, 260, 560, 300))],
             3: row + [lying((450, 260, 560, 300)), lying((560, 270, 630, 300)),
                       standing((300, 10, 330, 20)),                       # too small: under bikes_min_height
                       standing((10, 200, 60, 300), name='bicycle')]}      # a class the experts exclude
    monkeypatch.setattr(bikes, 'detector', lambda path=None: StubBikes(table))
    p = Point('bike_park', 'station', (0, 0, 0), ['bikes'],
              {'area': 'parking', 'bikes_min_height': 0.05, 'bikes_ignore': ['bicycle']})
    r = T.run('bikes', frames_of([marked(1), marked(2), marked(3)]), p)
    assert r.facts == {'area': 'parking', 'normal': 5, 'fallen': 2}
    assert int(r.frame.image[0, 0, 0]) == 3 and len(r.marks) == 7
    assert sorted(m.colour for m in r.marks) == ['green'] * 5 + ['red'] * 2
    assert report.lines_for(r) == ['停车区内非机动车正常5辆，倒伏2辆']


class StubPeople:
    def __init__(self, dets):
        self.dets = dets

    def infer(self, image):
        return {'detections': [dict(d) for d in self.dets]}


def person(box, category, conf=0.8):
    return {'bbox_xyxy': list(box), 'category': category, 'confidence': conf}


def test_a_bike_taken_for_a_person_is_not_counted(monkeypatch):
    from sc_finals import legacy
    from sc_finals.vision import bikes
    dets = [person((100, 200, 140, 330), 'community'), person((200, 210, 240, 330), 'non_community'),
            person((400, 220, 430, 330), 'unknown', 0.6),            # the head-on bike
            person((500, 200, 540, 330), 'unknown', 0.7)]             # a figure the references missed
    monkeypatch.setattr(legacy, 'engine', lambda kind: StubPeople(dets))
    monkeypatch.setattr(bikes, 'detector', lambda path=None: StubBikes({0: [standing((392, 215, 440, 335))]}))
    p = Point('B_street', 'station', (0, 0, 0), ['people', 'bikes'], {'street': 'B'})
    frames = frames_of([np.zeros((480, 640, 3), np.uint8)] * 3)
    r = T.run('people', frames, p)
    assert r.facts == {'street': 'B', 'total': 3, 'non_community': 1}, r.facts
    assert T.run('bikes', frames, p).facts == {'street': 'B', 'illegal': 1}
    alone = Point('B_street', 'station', (0, 0, 0), ['people'], {'street': 'B'})     # no bike task: counted as before
    assert T.run('people', frames_of([np.zeros((480, 640, 3), np.uint8)] * 3), alone).facts['total'] == 4


def test_a_figure_behind_a_bike_is_counted(monkeypatch):
    """A figure half hidden by a bike is not that bike: its head is above the bike's box, or the two boxes hardly
    match. A bike taken for a person has nearly the bike's box and nothing above it (synthetic scenes with the
    official figures, runs/finals/code_20261111/occlusion: of 101 unconfirmed figures behind a bike 1 still dropped,
    47 with the old rule "half of the box inside the bike's"; of 51 bikes taken for a person none kept)."""
    from sc_finals import legacy
    from sc_finals.vision import bikes
    dets = [person((400, 220, 430, 330), 'unknown', 0.6),            # the head-on bike taken for a person
            person((498, 160, 552, 340), 'unknown', 0.7),            # behind a head-on bike, the head above it
            person((150, 200, 200, 335), 'unknown', 0.7)]            # behind a bike seen from the side
    monkeypatch.setattr(legacy, 'engine', lambda kind: StubPeople(dets))
    monkeypatch.setattr(bikes, 'detector', lambda path=None: StubBikes(
        {0: [standing((392, 215, 440, 335)), standing((500, 230, 550, 340)), standing((100, 250, 260, 340))]}))
    p = Point('A_street', 'station', (0, 0, 0), ['people', 'bikes'], {'street': 'A'})
    r = T.run('people', frames_of([np.zeros((480, 640, 3), np.uint8)] * 3), p)
    assert r.facts == {'street': 'A', 'total': 2, 'non_community': 0}, r.facts


def test_the_person_threshold_is_lower_where_bikes_are_counted(monkeypatch):
    """A YOLO person score above 0.30 counts where the station also counts bikes, above 0.40 (the semi-final's)
    elsewhere: a figure behind a bike scores lower (the synthetic scenes: 161 instead of 148 of 180 counted right,
    no person too many in 600 scenes without one). params person_conf sets it per station."""
    from sc_finals import legacy
    from sc_finals.vision import bikes
    dets = [person((100, 200, 140, 330), 'community', 0.8), person((300, 200, 340, 330), 'unknown', 0.35),
            person((500, 200, 540, 330), 'unknown', 0.25)]
    monkeypatch.setattr(legacy, 'engine', lambda kind: StubPeople(dets))
    monkeypatch.setattr(bikes, 'detector', lambda path=None: StubBikes({}))

    def total(tasks, **params):
        p = Point('A_street', 'station', (0, 0, 0), tasks, dict(street='A', **params))
        return T.run('people', frames_of([np.zeros((480, 640, 3), np.uint8)] * 3), p).facts['total']
    assert total(['people', 'bikes']) == 2
    assert total(['people']) == 1                                    # no bikes at the station: as in the semi-final
    assert total(['people', 'bikes'], person_conf=0.4) == 1
    assert total(['people'], person_conf=0.3) == 2


def test_the_people_engine_finds_boxes_down_to_the_bike_station_threshold(monkeypatch):
    """The detector itself keeps boxes from 0.30 on (the stations without bikes drop those up to 0.40 afterwards:
    the same boxes as a detector at 0.40, NMS goes from the best score down)."""
    from sc_finals import legacy
    legacy._sc_vision()
    from sc_vision import people_engine
    made = {}
    monkeypatch.setattr(people_engine, 'PersonEngine', lambda *a, **kw: made.update(kw) or 'engine')
    monkeypatch.setattr(legacy, '_ENGINES', {})
    assert legacy.engine('people') == 'engine'
    assert made['conf'] == legacy.PERSON_CONF_BIKES == 0.30 and legacy.PERSON_CONF == 0.40
