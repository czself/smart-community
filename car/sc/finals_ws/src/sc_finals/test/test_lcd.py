"""Electricity meter reading (vision/lcd.py, RapidOCR + the decimal point checked on the picture):
photos of the station's screen in data/meter, cut from the 11-08 photos in runs/finals/arrival_20261107
(batch4/meter_5..8: front_a, front_b from in front, side_a, side_b from the side, where the screen
washes out and the bezel hides a digit; batch5/photos 01-06, the station with the thermo-hygrometer
mounted above the screen: with_gauge (01) from in front, gauge_only the dial alone, side_c, side_d
(02, 04) from the side, washed out, low_view, low_view_b (05, 06) from below on the left as the car's
camera sees it, the bezel covering the right of the last digit) and synthetic screens (synth_lcd.py)."""
import os

import cv2
import numpy as np
import pytest

from synth_lcd import random_reading, render
from sc_finals.vision.lcd import LcdReading, normalise, read_lcd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'meter')
SCREEN = {'front_a': (78, 64, 495, 362), 'front_b': (172, 95, 556, 386),     # x1, y1, x2, y2 in the photos
          'with_gauge': (180, 457, 396, 616)}


def photo(name, scale=1.0):
    img = cv2.imdecode(np.fromfile(os.path.join(DATA, name + '.jpg'), np.uint8), cv2.IMREAD_COLOR)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    return img


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union else 0.0


class DotlessOCR:
    """The real OCR with the decimal point taken out of what it reads (as it reads big screens); its
    settings are the real engine's."""

    def __init__(self, ocr, put=None):
        self.__dict__.update(real=ocr, put=put)

    def __getattr__(self, name):
        return getattr(self.real, name)

    def __setattr__(self, name, value):
        setattr(self.real, name, value)

    def __call__(self, image, **kw):
        result = self.real(image, **kw)
        txts = [t.replace('.', '') for t in result.txts]
        if self.put is not None:                     # a point where the screen has none
            txts = [t[:self.put] + '.' + t[self.put:] if t.isdigit() and len(t) > self.put else t for t in txts]
        result.txts = tuple(txts)
        return result


@pytest.fixture(scope='module')
def ocr():
    pytest.importorskip('rapidocr')
    from sc_finals import legacy
    return legacy.engine('plate').model


def test_normalise():
    assert normalise('00235.1') == '235.1'
    assert normalise('000.5') == '0.5'
    assert normalise('0000') == '0'
    assert normalise('1200') == '1200'
    for bad in ['', '1.2.3', '12a', '.5', '5.']:
        with pytest.raises(ValueError):
            normalise(bad)


def test_bad_input():
    for bad in [None, np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), np.float32), 'img']:
        with pytest.raises(ValueError):
            read_lcd(bad)


@pytest.mark.parametrize('name', ['front_a', 'front_b'])
@pytest.mark.parametrize('scale', [0.35, 0.6, 1.0, 2.0])
def test_photo_from_in_front(ocr, name, scale):
    r = read_lcd(photo(name, scale), ocr)
    assert r is not None and r.text == '123.4' and r.raw == '123.4', r
    screen = tuple(v * scale for v in SCREEN[name])
    assert iou(r.box, screen) >= 0.8, (r.box, screen)
    assert len(r.digit_boxes) == 4
    lefts = [b[0] for b in r.digit_boxes]
    assert lefts == sorted(lefts) and all(screen[0] <= b[0] < b[2] <= screen[2] for b in r.digit_boxes)


@pytest.mark.parametrize('name', ['front_a', 'front_b'])
def test_photo_in_a_car_frame(ocr, name):
    """The photo pasted into a 1920 x 1080 frame (the Dabai colour stream), screen about 300 px wide."""
    rng = np.random.default_rng(8)
    frame = np.clip(rng.normal(110, 6, (1080, 1920, 3)), 0, 255).astype(np.uint8)
    img = photo(name, 0.75)
    h, w = img.shape[:2]
    frame[300:300 + h, 900:900 + w] = img
    r = read_lcd(frame, ocr)
    assert r is not None and r.text == '123.4', r
    assert r.box[0] >= 900 and r.box[1] >= 300


@pytest.mark.parametrize('name', ['side_a', 'side_b', 'side_c', 'side_d'])
@pytest.mark.parametrize('scale', [0.6, 1.0, 1.6])
def test_photo_from_the_side_is_not_read(ocr, name, scale):
    assert read_lcd(photo(name, scale), ocr) is None


def test_the_shared_engine_keeps_its_settings(ocr):
    """read_lcd uses the recogniser alone; the plates and building names (same engine) still detect."""
    before = (ocr.use_det, ocr.use_cls, ocr.use_rec)
    assert read_lcd(photo('front_a'), ocr) is not None
    assert (ocr.use_det, ocr.use_cls, ocr.use_rec) == before and ocr.use_det


@pytest.mark.parametrize('scale', [0.6, 1.0, 2.0])
def test_photo_with_the_gauge_above(ocr, scale):
    """The dial's numbers (0, 10, 20, ... OCR reads them all at confidence 1.00) are not the reading:
    123.4 from the screen, and the box is the screen's."""
    r = read_lcd(photo('with_gauge', scale), ocr)
    assert r is not None and r.text == '123.4', r
    screen = tuple(v * scale for v in SCREEN['with_gauge'])
    assert iou(r.box, screen) >= 0.8, (r.box, screen)


@pytest.mark.parametrize('scale', [0.6, 1.0, 2.0])
def test_gauge_alone_is_not_a_meter(ocr, scale):
    assert read_lcd(photo('gauge_only', scale), ocr) is None


@pytest.mark.parametrize('name', ['low_view', 'low_view_b'])
@pytest.mark.parametrize('scale', [0.6, 1.0, 2.0])
def test_photo_from_below_never_a_wrong_number(ocr, name, scale):
    """Seen from below on the left the bezel covers part of the last digit: 123.4 or nothing."""
    r = read_lcd(photo(name, scale), ocr)
    assert r is None or r.text == '123.4', r


def test_point_dropped_by_the_ocr_is_found_on_the_picture(ocr):
    for name in ('front_a', 'front_b'):
        r = read_lcd(photo(name), DotlessOCR(ocr))
        assert r is not None and r.text == '123.4', (name, r)


def test_point_the_picture_does_not_show_is_not_reported(ocr):
    """The OCR says 12.34: the picture's point is after the third digit -> nothing, not a guess."""
    for name in ('front_a', 'front_b'):
        assert read_lcd(photo(name), DotlessOCR(ocr, put=2)) is None, name


def test_point_painted_over(ocr, monkeypatch):
    """Without its point the screen shows 1234: read as 1234 only (or not at all), and not at all with
    POINT_REQUIRED."""
    from sc_finals.vision import lcd
    for name in ('front_a', 'front_b'):
        img = photo(name)
        r = read_lcd(img, ocr)
        x1, y1, x2, y2 = r.digit_boxes[2]
        bx1 = r.digit_boxes[3][0]
        dh = y2 - y1
        y = y2 - int(0.25 * dh)
        img[y:y2 + int(0.08 * dh), x2 - 1:bx1 - 1] = np.median(img[y1:y2, x2:bx1].reshape(-1, 3), axis=0)
        r = read_lcd(img, ocr)
        assert r is None or r.text == '1234', (name, r)
        monkeypatch.setattr(lcd, 'POINT_REQUIRED', True)
        assert read_lcd(img, ocr) is None, name
        monkeypatch.setattr(lcd, 'POINT_REQUIRED', False)


def test_reads_synthetic_meters(ocr):
    """Never a wrong number; most readings with a point read."""
    rng = np.random.default_rng(20261108)
    ok_text = ok_box = points = 0
    wrong, misses = [], []
    for _ in range(40):
        raw, norm = random_reading(rng)
        points += '.' in raw
        img, box = render(raw, rng)
        r = read_lcd(img, ocr)
        if r is None:
            misses.append(raw)
            continue
        assert isinstance(r, LcdReading) and r.text == normalise(r.raw)
        assert len(r.digit_boxes) == len(r.raw.replace('.', ''))
        if r.text == norm:
            ok_text += 1
        else:
            wrong.append((raw, r.raw))
        ok_box += iou(r.box, box) >= 0.7
    assert not wrong, 'misread (shown, read): %s' % wrong
    assert ok_text >= 0.7 * points, 'read %d of %d with a point; not read: %s' % (ok_text, points, misses)
    assert ok_box == ok_text, 'screen box IoU >= 0.7 in %d/%d' % (ok_box, ok_text)


def test_blank_screen_and_no_screen(ocr):
    rng = np.random.default_rng(7)
    for i in range(6):
        img, _ = render('235.1', rng, blank=True)
        if i % 2:
            img[:] = img[0, 0]                                  # nothing at all
        assert read_lcd(img, ocr) is None
