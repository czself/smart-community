"""The station on the school's sand table, 11-14, from the car's camera (Dabai colour 1920 x 1080): the electricity
meter (vision/lcd.py) and the thermo-hygrometer (vision/gauge.py) on the photos in data/station_real (cut from the
frames, README there). Each picture is read as cut and pasted back into a 1920 x 1080 frame where it was taken.

The meter shows 1234 kWh: four digits and no decimal point (a faint speck after the 3 on the final picture is no
point: the 11-08 screen's real point was as dark as the strokes). The dial, read by eye on the ticks (needle crossing
the scale between the ticks around it; humidity on the sub-dial, roll from the main scale's long ticks): temperature
to 1 degC, the smallest tick, humidity to 2 %, its smallest tick; the needles moved between the pictures (the gauge
was handled)."""
import os

import cv2
import numpy as np
import pytest

from sc_finals.vision.gauge import read_gauge
from sc_finals.vision.lcd import read_lcd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'station_real')
OFFSET = {'final_130424': (840, 90), 'near_meter2': (760, 100), 'near_meter': (760, 100),
          'meter_off_123645': (780, 100)}
DIAL = {'final_130424': (20.2, 80.0), 'near_meter2': (22.2, 80.0), 'near_meter': (22.2, 84.0),
        'meter_off_123645': (19.2, 90.0)}                 # degC, %RH by eye


def photo(name, framed=False):
    img = cv2.imdecode(np.fromfile(os.path.join(DATA, name + '.jpg'), np.uint8), cv2.IMREAD_COLOR)
    if not framed:
        return img
    rng = np.random.default_rng(14)
    frame = np.clip(rng.normal(90, 25, (1080, 1920, 3)), 0, 255).astype(np.uint8)
    x, y = OFFSET[name]
    frame[y:y + img.shape[0], x:x + img.shape[1]] = img
    return frame


@pytest.fixture(scope='module')
def ocr():
    pytest.importorskip('rapidocr')
    from sc_finals import legacy
    return legacy.engine('plate').model


@pytest.mark.parametrize('framed', [False, True])
@pytest.mark.parametrize('name', ['final_130424', 'near_meter2', 'near_meter'])
def test_meter_reads_1234(ocr, name, framed):
    """The final place (screen about 129 px wide) and the two before it (about 122 px): 1234, no point."""
    r = read_lcd(photo(name, framed), ocr)
    assert r is not None and r.text == '1234' and r.raw == '1234', r
    assert len(r.digit_boxes) == 4


@pytest.mark.parametrize('framed', [False, True])
def test_meter_turned_away_is_not_read(ocr, framed):
    """The meter's back (label ZT070), switched off: nothing."""
    assert read_lcd(photo('meter_off_123645', framed), ocr) is None


def check_dial(r, name):
    t, h = DIAL[name]
    assert abs(r.raw_temperature - t) <= 1.0 and abs(r.temperature - t) <= 1.0, (name, r.raw_temperature, t)
    assert abs(r.raw_humidity - h) <= 2.0 and abs(r.humidity - h) <= 2.0, (name, r.raw_humidity, h)


@pytest.mark.parametrize('framed', [False, True])
def test_dial_at_the_final_place(framed):
    r = read_gauge(photo('final_130424', framed))
    assert r is not None
    check_dial(r, 'final_130424')
    assert r.temperature in (20, 21)                    # the needle just past the 20 tick
    (x0, y0), (x1, y1) = r.temp_needle                  # drawn from the hub towards the tip (up and right)
    assert x1 > x0 and y1 < y0


@pytest.mark.parametrize('framed', [False, True])
@pytest.mark.parametrize('name', ['near_meter2', 'meter_off_123645', 'near_meter'])
def test_dial_elsewhere_right_or_nothing(name, framed):
    r = read_gauge(photo(name, framed))
    if r is not None:
        check_dial(r, name)


@pytest.mark.parametrize('scale', [0.7, 0.85, 1.2, 1.5, 2.0])
def test_dial_at_the_final_place_at_other_sizes(scale):
    """The same reading whatever the size (dial 130-380 px wide): the old reader's readings moved with it."""
    img = photo('final_130424')
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    r = read_gauge(img)
    assert r is not None
    check_dial(r, 'final_130424')
