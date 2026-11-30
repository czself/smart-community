"""Building name from the roof plate (vision/building.py) and its use in the fire task."""
import os
import sys

import cv2
import numpy as np
import pytest

from sc_finals import report, tasks as T
from sc_finals.types import Frame, Point
from sc_finals.vision import building as B

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
PHOTO = os.path.join(HERE, 'data', 'building_rules_p13.jpg')     # rules p13: 锦绣大厦 with three flame stickers


def line(text, box=(10, 10, 90, 40), conf=0.9):
    return {'text_raw': text, 'text_normalized': text.upper(), 'confidence': conf, 'bbox_xyxy': list(box)}


class StubOCR:
    def __init__(self, per_frame):
        self.per_frame, self.calls = per_frame, []

    def infer(self, image, roi=None):
        k = int(image[0, 0, 0])
        self.calls.append((k, roi))
        return {'detections': [], 'rejected': self.per_frame.get(k, [])}


def frames(n, shape=(480, 640)):
    out = []
    for k in range(n):
        img = np.zeros(shape + (3,), np.uint8)
        img[0, 0, 0] = k + 1
        out.append(Frame(img, k, 'color'))
    return out


def test_clean_and_pattern():
    assert B.clean(' 锦绣 大厦。') == '锦绣大厦' and B.clean('A1 晨光大厦!') == '晨光大厦'
    assert B.clean('晨光大廈') == '晨光大厦' and B.clean('錦繡大樓') == '锦绣大楼'          # the OCR's traditional forms
    got = B.names_in({'detections': [], 'rejected': [line('锦绣大厦'), line('火灾'), line('口口口口'), line('ABC大厦'),
                                                     line('中华人民共和国大厦')]})
    assert [g[0] for g in got] == ['锦绣大厦']
    assert B.names_in({'rejected': [line('科技馆'), line('星辰中心')]})[1][0] == '星辰中心'


def test_plate_area_covers_the_roof():
    assert B.plate_area((480, 640), (100, 100, 300, 400)) == (80, 25, 320, 190)
    assert B.plate_area((480, 640), (0, 0, 640, 480)) == (0, 0, 640, 144)


def test_votes_and_stops_when_two_frames_agree():
    ocr = StubOCR({1: [line('锦绣大厦', conf=0.95)], 2: [line('锦绣大厦', conf=0.85), line('晨光大厦', conf=0.6)],
                   3: [line('晨光大厦')]})
    name, box, conf = B.read_name(frames(3), (100, 100, 300, 400), engine=ocr)
    assert name == '锦绣大厦' and box == (10, 10, 90, 40) and abs(conf - 0.9) < 1e-6
    assert [k for k, _ in ocr.calls] == [1, 2] and ocr.calls[0][1] == (80, 25, 320, 190)
    assert B.read_name(frames(3), (100, 100, 300, 400), engine=StubOCR({})) is None
    weak = StubOCR({k: [line('锦绣大厦', conf=0.3)] for k in (1, 2, 3)})
    assert B.read_name(frames(3), (100, 100, 300, 400), engine=weak) is None


def test_fire_task_uses_the_name_or_the_configured_one(monkeypatch):
    import synth_fire
    rng = np.random.default_rng(1)
    img, _, roi = synth_fire.render(2, rng)
    H, W = img.shape[:2]
    p = Point('fire_A', 'station', (0, 0, 0), ['fire'], {'building': '楼宇A', 'roi': (roi[0] / W, roi[1] / H, roi[2] / W, roi[3] / H)})
    monkeypatch.setattr(B, 'read_name', lambda fr, r, **kw: ('晨光大厦', (r[0], r[1], r[0] + 50, r[1] + 20), 0.93))
    r = T.run('fire', [Frame(img, 0, 'color')] * 3, p)
    assert r.facts == {'building': '晨光大厦', 'count': 2} and r.marks[-1].label == '楼名 晨光大厦 0.93'
    assert report.lines_for(r) == ['晨光大厦发现火灾隐患2个']
    monkeypatch.setattr(B, 'read_name', lambda fr, r, **kw: None)
    assert T.run('fire', [Frame(img, 0, 'color')] * 3, p).facts['building'] == '楼宇A'
    off = Point('fire_A', 'station', (0, 0, 0), ['fire'], dict(p.params, read_name=False))
    monkeypatch.setattr(B, 'read_name', lambda fr, r, **kw: 1 / 0)
    assert T.run('fire', [Frame(img, 0, 'color')] * 3, off).facts['building'] == '楼宇A'


def test_real_ocr_on_the_rules_photo():
    pytest.importorskip('rapidocr')
    img = cv2.imdecode(np.fromfile(PHOTO, np.uint8), cv2.IMREAD_COLOR)
    got = B.read_name([Frame(img, 0, 'color')], (50, 20, 380, 560))
    assert got is not None and got[0] == '锦绣大厦', got
    x1, y1, x2, y2 = got[1]
    assert 130 <= x1 < x2 <= 320 and 20 <= y1 < y2 <= 90                  # the plate on the roof


def test_real_ocr_on_a_synthetic_building():
    pytest.importorskip('rapidocr')
    import bench
    rng = np.random.default_rng(4)
    for name in ('晨光大厦', '星辰大楼'):
        img, n, roi = bench.fire_scene(1280, 720, rng, n=3, name=name)
        p = Point('fire_B', 'station', (0, 0, 0), ['fire'], {'building': '楼宇B', 'roi': roi})
        r = T.run('fire', [Frame(img, k, 'color') for k in range(3)], p)
        assert r.facts == {'building': name, 'count': 3}, r.facts
