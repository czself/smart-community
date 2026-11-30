"""legacy.plate: OCR a window around params 'plate_xy' first, the whole frame only when the window has no
plate; early stop; the plate nearest to plate_xy counts. Stub OCR for the logic, RapidOCR for one real read."""
import os
import sys

import numpy as np
import pytest

from sc_finals import legacy, report
from sc_finals.types import Frame, Point

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))


def det(text, box, conf=0.95):
    x1, y1, x2, y2 = box
    return {'bbox_xyxy': [float(v) for v in box], 'text_normalized': text, 'confidence': conf,
            'polygon': [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]}


class StubOCR:
    """Answers per frame (by the value of its first pixel) and per call kind ('roi' / 'full')."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def infer(self, image, roi=None):
        k = int(image[0, 0, 0])
        self.calls.append((k, roi))
        found = self.answers.get((k, 'roi' if roi is not None else 'full'), [])
        if roi is not None:                                   # what the real engine returns: boxes inside the window
            found = [d for d in found if roi[0] <= d['bbox_xyxy'][0] and d['bbox_xyxy'][2] <= roi[2]]
        return {'detections': list(found), 'rejected': []}


def frames(n, shape=(1080, 1920)):
    out = []
    for k in range(n):
        img = np.zeros(shape + (3,), np.uint8)
        img[0, 0, 0] = k + 1
        out.append(Frame(img, k, 'color'))
    return out


def slot(params):
    return Point('car_1', 'station', (0, 0, 0), ['plate'], dict({'slot': 1}, **params))


def test_window_geometry():
    assert legacy.plate_window((1080, 1920), (0.5, 0.5)) == (560, 260, 1360, 820)
    assert legacy.plate_window((1080, 1920), (0.98, 0.02)) == (1120, 0, 1920, 560)     # moved inside the frame
    assert legacy.plate_window((480, 640), (0.3, 0.7)) == (0, 0, 640, 480)            # small frame: all of it


def test_window_first_and_early_stop(monkeypatch):
    plate = det('苏AB8Q62', (900, 600, 1100, 660))
    ocr = StubOCR({(1, 'roi'): [plate], (2, 'roi'): [plate], (3, 'roi'): [plate]})
    monkeypatch.setattr(legacy, 'engine', lambda kind: ocr)
    r = legacy.plate(frames(3), slot({'plate_xy': (0.52, 0.58)}))
    assert r.facts == {'slot': 1, 'plate': '苏AB8Q62'} and not r.error
    assert [k for k, _ in ocr.calls] == [1, 2] and all(roi is not None for _, roi in ocr.calls)
    assert report.lines_for(r) == ['1号停车场车牌号为苏AB8Q62'] and len(r.marks) == 1


def test_no_plate_in_the_window_whole_frame_from_then_on(monkeypatch):
    plate = det('苏AB8Q62', (1080, 400, 1240, 450), conf=0.88)                 # near plate_xy, but the window read fails
    ocr = StubOCR({(k, 'full'): [plate] for k in (1, 2, 3)})
    monkeypatch.setattr(legacy, 'engine', lambda kind: ocr)
    r = legacy.plate(frames(3), slot({'plate_xy': (0.6, 0.4)}))
    assert r.facts['plate'] == '苏AB8Q62'
    assert [(k, roi is None) for k, roi in ocr.calls] == [(1, False), (1, True), (2, True), (3, True)]


def test_a_neighbours_plate_is_not_this_slots(monkeypatch):
    # rules p16: three slots side by side; this slot's plate unreadable, the neighbour's 0.3 of the width away
    neighbour = det('豫A99999', (1440, 600, 1640, 660), conf=0.99)
    for answers in ({(k, 'roi'): [neighbour] for k in (1, 2, 3)}, {(k, 'full'): [neighbour] for k in (1, 2, 3)}):
        ocr = StubOCR(answers)
        monkeypatch.setattr(legacy, 'engine', lambda kind: ocr)
        r = legacy.plate(frames(3), slot({'plate_xy': (0.5, 0.58)}))
        assert r.facts == {'slot': 1, 'plate': None} and r.marks == [], answers
        assert report.lines_for(r) == ['1号停车场未识别出车牌']
    ocr = StubOCR({(k, 'full'): [neighbour] for k in (1, 2, 3)})
    monkeypatch.setattr(legacy, 'engine', lambda kind: ocr)
    assert legacy.plate(frames(3), slot({'plate_xy': (0.5, 0.58), 'plate_tol': 0.4})).facts['plate'] == '豫A99999'
    assert legacy.plate(frames(3), slot({})).facts['plate'] == '豫A99999'          # no plate_xy: no limit


def test_the_rules_photo_with_three_slots():
    pytest.importorskip('rapidocr')
    import cv2
    img = cv2.imdecode(np.fromfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'plates_rules_p16.jpg'),
                                   np.uint8), cv2.IMREAD_COLOR)
    fr = [Frame(img, k, 'color') for k in range(3)]
    got = {k: legacy.plate(fr, slot({'plate_xy': xy})).facts['plate']
           for k, xy in ((1, (0.161, 0.352)), (2, (0.450, 0.345)), (3, (0.788, 0.336)))}
    middle = got[2]
    assert middle is not None, got
    assert got[1] != middle and got[3] != middle, got                         # each slot only its own plate


def test_without_plate_xy_the_whole_frame(monkeypatch):
    ocr = StubOCR({(k, 'full'): [det('云CKU5JZ', (900, 500, 1100, 560))] for k in (1, 2, 3)})
    monkeypatch.setattr(legacy, 'engine', lambda kind: ocr)
    assert legacy.plate(frames(3), slot({})).facts['plate'] == '云CKU5JZ'
    assert all(roi is None for _, roi in ocr.calls) and len(ocr.calls) == 2


def test_the_plate_of_this_slot_not_the_neighbour(monkeypatch):
    mine, neighbour = det('苏AB8Q62', (880, 700, 1080, 760)), det('宁P41227', (1100, 690, 1300, 750), conf=0.99)
    ocr = StubOCR({(k, 'roi'): [neighbour, mine] for k in (1, 2, 3)})
    monkeypatch.setattr(legacy, 'engine', lambda kind: ocr)
    assert legacy.plate(frames(3), slot({'plate_xy': (0.5, 0.68)})).facts['plate'] == '苏AB8Q62'


def test_nothing_read(monkeypatch):
    ocr = StubOCR({})
    monkeypatch.setattr(legacy, 'engine', lambda kind: ocr)
    r = legacy.plate(frames(3), slot({'plate_xy': (0.5, 0.5)}))
    assert r.facts == {'slot': 1, 'plate': None} and r.marks == [] and r.frame is not None
    assert report.lines_for(r) == ['1号停车场未识别出车牌']


def test_real_ocr_reads_the_window():
    pytest.importorskip('rapidocr')
    import bench
    rng = np.random.default_rng(11)
    img, text, (cx, cy) = bench.plate_scene(1920, 1080, rng)
    H, W = img.shape[:2]
    calls = []
    real = legacy.engine('plate')

    class Spy:
        def infer(self, image, roi=None):
            calls.append(roi)
            return real.infer(image, roi=roi)
    p = slot({'plate_xy': (cx / W, cy / H)})
    saved = legacy.engine
    try:
        legacy.engine = lambda kind: Spy()
        r = legacy.plate([Frame(img, 0, 'color'), Frame(img, 1, 'color'), Frame(img, 2, 'color')], p)
    finally:
        legacy.engine = saved
    assert r.facts['plate'] == text
    assert calls and all(c is not None for c in calls)
