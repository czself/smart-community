"""Measuring the scales of the 得力 No.9011 from a photo (vision/gauge_calib.py): the angle of every tick,
checked on dials drawn with deliberately bent scales (so the built-in tables are not the answer) and on
the photo in the rules, whose tables were measured by hand around the printed band centres
(runs/finals/gauge_calib_rules_photo.json): compared with fit.ring; the tables in the reader's frame
(fit.temperature / fit.humidity) are checked by reading dials with them."""
import copy
import math
import os

import cv2
import numpy as np
import pytest

import synth_gauge
from sc_finals.vision.gauge import DELI_9011, read_gauge
from sc_finals.vision.gauge_calib import ScaleFit, measure_many, measure_scales, scale_model

PHOTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'deli_9011_rules_p15.jpg')


def bent(table, amp, period):
    """A smoothly distorted scale: the same end points, ticks shifted by up to amp degrees."""
    t = np.asarray(table, float)
    x = (t - t[0]) / (t[-1] - t[0])
    return tuple(float(v) for v in t + amp * np.sin(2 * math.pi * x * period) * np.sin(math.pi * x))


@pytest.fixture
def bent_dials(monkeypatch):
    temp = dict(synth_gauge.TEMP, table=bent(synth_gauge.TEMP_TABLE, 2.5, 1.5))
    hum = dict(synth_gauge.HUM, table=bent(synth_gauge.HUM_TABLE, 3.0, 1.0))
    monkeypatch.setattr(synth_gauge, 'TEMP', temp)
    monkeypatch.setattr(synth_gauge, 'HUM', hum)
    return temp['table'], hum['table']


def errors(got, want):
    return np.abs(np.asarray(got, float) - np.asarray(want, float))


def check_fit(fit):
    assert isinstance(fit, ScaleFit)
    assert len(fit.temperature) == 81 and len(fit.humidity) == 51
    for table in (fit.temperature, fit.humidity):
        assert all(isinstance(v, float) for v in table) and all(b > a for a, b in zip(table, table[1:]))
    assert isinstance(fit.roll, float) and abs(fit.roll) < 25
    assert len(fit.centre) == 2 and all(isinstance(v, float) for v in fit.centre)
    assert set(fit.majors) == {'temperature', 'humidity'} and set(fit.residual) == {'temperature', 'humidity'}
    assert len(fit.ring['temperature']) == 81 and len(fit.ring['humidity']) == 51 and isinstance(fit.ring['roll'], float)


def test_bent_synthetic_dials(bent_dials):
    want_t, want_h = bent_dials
    rng = np.random.default_rng(20261103)
    done, good_t, good_h = 0, 0, 0
    for _ in range(12):
        img, truth = synth_gauge.render(float(rng.uniform(-25, 45)), float(rng.uniform(5, 95)), rng)
        fit = measure_scales(img)
        if fit is None:
            continue
        check_fit(fit)
        done += 1
        et, eh = errors(fit.ring['temperature'], want_t), errors(fit.ring['humidity'], want_h)
        good_t += np.median(et) < 1.2 and np.mean(et <= 1.6) >= 0.9 and et.max() < 4.0     # 1 deg ~ 0.33 degC
        good_h += np.mean(eh <= 2.0) >= 0.85 and eh.max() < 6.0                              # 1 deg ~ 1.1 %
        assert math.dist(fit.centre, truth['centre']) < 0.06 * truth['radius']
    assert done >= 9 and good_t >= 8 and good_h >= 8, (done, good_t, good_h)


def test_several_photos_of_one_dial(bent_dials):
    want_t, want_h = bent_dials
    rng = np.random.default_rng(5)
    imgs = [synth_gauge.render(float(rng.uniform(-25, 45)), float(rng.uniform(5, 95)), rng)[0] for _ in range(5)]
    fit = measure_many(imgs + [np.full((480, 640, 3), 128, np.uint8)])        # one frame without a dial
    assert fit is not None
    check_fit(fit)
    et, eh = errors(fit.ring['temperature'], want_t), errors(fit.ring['humidity'], want_h)
    assert np.median(et) < 1.0 and et.max() < 2.5 and np.mean(eh <= 2.0) >= 0.9, (np.round(et, 2).tolist(), np.round(eh, 2).tolist())
    assert measure_many([np.full((480, 640, 3), 128, np.uint8)] * 3) is None


def test_measured_model_reads_the_bent_dials(bent_dials):
    rng = np.random.default_rng(7)
    img, _ = synth_gauge.render(10.0, 50.0, rng)
    fit = measure_scales(img)
    assert fit is not None
    model = scale_model(fit)
    assert model['temperature']['table'] == fit.temperature and model['humidity']['table'] == fit.humidity
    assert model['temperature']['a0'] == fit.temperature[0] and model['humidity']['a1'] == fit.humidity[-1]
    assert DELI_9011['temperature']['table'] != fit.temperature                    # the built-in model is untouched
    ok = 0
    for _ in range(10):
        t, h = float(rng.uniform(-25, 45)), float(rng.uniform(5, 95))
        img, _ = synth_gauge.render(t, h, rng)
        r = read_gauge(img, model)
        ok += r is not None and abs(r.raw_temperature - t) <= 0.9 and abs(r.raw_humidity - h) <= 1.8
    assert ok >= 8, ok


def test_photo_in_the_rules():
    img = cv2.imdecode(np.fromfile(PHOTO, np.uint8), cv2.IMREAD_COLOR)
    fit = measure_scales(img)
    assert fit is not None
    check_fit(fit)
    et = errors(fit.ring['temperature'], DELI_9011['temperature']['table'])
    eh = errors(fit.ring['humidity'], DELI_9011['humidity']['table'])
    assert np.mean(et <= 1.5) >= 0.9 and et.max() < 4.0, np.round(et, 2).tolist()
    assert np.mean(eh <= 2.5) >= 0.85 and eh.max() < 6.0, np.round(eh, 2).tolist()
    assert abs(fit.ring['roll'] - (-3.06)) < 1.5                          # the hand measurement: bands F -> F2
    assert fit.majors['temperature'] >= 7 and fit.majors['humidity'] >= 8
    r = read_gauge(img, scale_model(fit))
    assert r is not None and r.temperature in (22, 23) and r.humidity in (66, 67, 68), r   # measured 22.3 degC, 66.45 %


def test_no_gauge_and_bad_input():
    rng = np.random.default_rng(3)
    blank = np.full((480, 640, 3), 128, np.uint8)
    noise = rng.integers(0, 255, (480, 640, 3)).astype(np.uint8)
    assert measure_scales(blank) is None and measure_scales(noise) is None
    for bad in (np.zeros((40, 40), np.uint8), np.zeros((40, 40, 3), np.float32), 'x'):
        with pytest.raises(ValueError):
            measure_scales(bad)


def test_scale_model_keeps_the_rest_of_the_model():
    fit = ScaleFit(tuple(float(v) for v in np.linspace(-120, 120, 81)), tuple(float(v) for v in np.linspace(45, 315, 51)),
                   -2.0, (100.0, 100.0), {'temperature': 9, 'humidity': 11}, {'temperature': 0.1, 'humidity': 0.2}, {})
    base = copy.deepcopy(DELI_9011)
    m = scale_model(fit)
    assert DELI_9011 == base and m is not DELI_9011
    for name in ('temperature', 'humidity'):
        for key in ('lo', 'hi', 'c', 'r'):
            assert m[name][key] == DELI_9011[name][key]
    assert m['temperature']['a0'] == -120.0 and m['temperature']['a1'] == 120.0
    assert m['humidity']['a0'] == 45.0 and m['humidity']['a1'] == 315.0
