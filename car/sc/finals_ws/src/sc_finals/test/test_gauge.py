"""得力 No.9011 thermo-hygrometer reading: synthetic dials (synth_gauge.py) + the photo in the rules."""
import math
import os

import cv2
import numpy as np
import pytest

from synth_gauge import HUM, TEMP, render
from sc_finals.vision.gauge import DELI_9011, GaugeReading, read_gauge

PHOTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'deli_9011_rules_p15.jpg')


def test_model_constants():
    for key, scale in (('temperature', TEMP), ('humidity', HUM)):
        got = dict(DELI_9011[key], table=list(DELI_9011[key]['table']))
        assert got == dict(scale, table=list(scale['table']))


def test_bad_input():
    for bad in [None, np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), np.float32), 'x']:
        with pytest.raises(ValueError):
            read_gauge(bad)


def test_no_gauge_returns_none():
    rng = np.random.default_rng(3)
    nones = 0
    for _ in range(10):
        img = np.zeros((480, 640, 3), np.uint8)
        img[:] = rng.integers(40, 220, 3)
        for _ in range(8):
            x, y = int(rng.integers(0, 600)), int(rng.integers(0, 440))
            cv2.rectangle(img, (x, y), (x + 80, y + 60), tuple(int(v) for v in rng.integers(0, 256, 3)), -1)
        nones += read_gauge(img) is None
    assert nones >= 9


def test_reads_synthetic_dials():
    rng = np.random.default_rng(20261102)
    ok_t = ok_h = ok_c = 0
    misses = []
    for _ in range(40):
        t, h = float(rng.uniform(-25, 45)), float(rng.uniform(5, 95))
        img, truth = render(t, h, rng)
        r = read_gauge(img)
        if r is None:
            misses.append((round(t, 1), round(h, 1), None))
            continue
        assert isinstance(r, GaugeReading) and isinstance(r.temperature, int) and isinstance(r.humidity, int)
        assert r.temperature == int(round(r.raw_temperature)) and r.humidity == int(round(r.raw_humidity))
        good_t, good_h = abs(r.temperature - t) <= 0.75, abs(r.humidity - h) <= 1.5   # official rounding rule
        ok_t += good_t
        ok_h += good_h
        ok_c += math.dist(r.centre, truth['centre']) < 0.08 * truth['radius']
        if not (good_t and good_h):
            misses.append((round(t, 1), round(h, 1), (r.temperature, r.humidity)))
        for (x0, y0), (x1, y1) in (r.temp_needle, r.hum_needle):
            assert all(isinstance(v, (int, float)) for v in (x0, y0, x1, y1))
        assert math.dist(*r.temp_needle) > 0.5 * truth['radius']
    assert ok_t >= 37 and ok_h >= 36, 'temperature %d/40, humidity %d/40; misses (T, H, read): %s' % (ok_t, ok_h, misses[:8])
    assert ok_c >= 38


def test_photo_in_the_rules_is_plausible():
    img = cv2.imdecode(np.fromfile(PHOTO, np.uint8), cv2.IMREAD_COLOR)   # cv2.imread fails on non-ASCII paths (Windows)
    r = read_gauge(img)
    assert r is not None
    # measured on the photo (runs/finals/gauge_calib_rules_photo.json, needle line fits): temperature 22.3 degC
    # (official rule: 22 or 23 count), humidity 66.45 %RH, between the 66 and 68 ticks (66, 67 or 68 count)
    assert r.temperature in (22, 23) and r.humidity in (66, 67, 68), (r.temperature, r.humidity)
