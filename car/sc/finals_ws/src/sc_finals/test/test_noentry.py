"""禁止直行 sign detector on synthetic pictures (synth_sign.py) and on photos from the car (data/noentry_real)."""
import os

import cv2
import numpy as np
import pytest

from synth_sign import render
from sc_finals import tasks as T
from sc_finals.types import Frame, Point
from sc_finals.vision.noentry import Sign, find_signs

# Larger cameras (2026-11-09). With the Dabai's 86 deg horizontal view the 30 cm sign face is about
# 51 / d px in radius in a 640-wide picture (d in metres): NEAR = 0.55-1.5 m, FAR = 1.5-2.9 m, scaled
# to each picture's width. A 1920 x 1080 picture used to lose every sign nearer than about 1.5 m.
LARGE = [(1280, 720), (1920, 1080), (2592, 1944)]
NEAR, FAR = (35, 94), (18, 35)


def radius(size, r640):
    f = size[0] / 640
    return round(r640[0] * f), round(r640[1] * f)


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union else 0.0


def strong(signs, kind):
    return [s for s in signs if s.kind == kind and s.score >= 0.5]


def test_bad_input():
    for bad in [None, np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), np.float64), [1]]:
        with pytest.raises(ValueError):
            find_signs(bad)


def test_output_format():
    img, box = render('no_straight', np.random.default_rng(1), distractors=0)
    signs = find_signs(img)
    assert signs and all(isinstance(s, Sign) for s in signs)
    assert all(0.0 < s.score <= 1.0 and s.kind in ('no_straight', 'ring') and len(s.box) == 4 for s in signs)
    assert [s.score for s in signs] == sorted((s.score for s in signs), reverse=True)


def test_finds_no_straight_signs():
    rng = np.random.default_rng(20261102)
    hit = 0
    for _ in range(40):
        img, box = render('no_straight', rng)
        hit += any(iou(s.box, box) >= 0.5 for s in strong(find_signs(img), 'no_straight'))
    assert hit >= 38, 'found %d/40' % hit


def test_plain_ring_is_not_no_straight():
    rng = np.random.default_rng(11)
    ring = wrong = 0
    for _ in range(20):
        img, box = render('ring', rng)
        signs = find_signs(img)
        ring += any(iou(s.box, box) >= 0.5 for s in strong(signs, 'ring'))
        wrong += bool(strong(signs, 'no_straight'))
    assert ring >= 18, 'ring found %d/20' % ring
    assert wrong <= 1, 'ring taken for no_straight %d/20' % wrong


def test_distractors_only():
    rng = np.random.default_rng(5)
    false = 0
    for i in range(30):
        kind = ['red_disc', 'red_bin', 'flame', 'blue_arrow'][i % 4]
        img, _ = render(kind, rng, distractors=3)
        false += bool(strong(find_signs(img), 'no_straight') + strong(find_signs(img), 'ring'))
    assert false <= 2, 'false signs in %d/30 pictures' % false


@pytest.mark.parametrize('size', LARGE)
def test_near_signs_in_large_frames(size):
    rng = np.random.default_rng([20261109, size[0]])
    hit = 0
    for _ in range(20):
        img, box = render('no_straight', rng, size=size, radius=radius(size, NEAR))
        hit += any(iou(s.box, box) >= 0.5 for s in strong(find_signs(img), 'no_straight'))
    assert hit >= 19, '%dx%d: found %d/20' % (size[0], size[1], hit)


@pytest.mark.parametrize('size', LARGE)
def test_far_signs_in_large_frames(size):
    rng = np.random.default_rng([20261110, size[0]])
    hit = 0
    for _ in range(20):
        img, box = render('no_straight', rng, size=size, radius=radius(size, FAR))
        hit += any(iou(s.box, box) >= 0.5 for s in strong(find_signs(img), 'no_straight'))
    assert hit >= 19, '%dx%d: found %d/20' % (size[0], size[1], hit)


@pytest.mark.parametrize('size', LARGE)
def test_large_frames_rings_and_distractors(size):
    rng = np.random.default_rng([20261111, size[0]])
    both = radius(size, (FAR[0], NEAR[1]))
    ring = wrong = false_ns = false_ring = 0
    for _ in range(10):
        img, box = render('ring', rng, size=size, radius=both)
        signs = find_signs(img)
        ring += any(iou(s.box, box) >= 0.5 for s in strong(signs, 'ring'))
        wrong += bool(strong(signs, 'no_straight'))
    for i in range(12):
        img, _ = render(['red_disc', 'red_bin', 'flame', 'blue_arrow'][i % 4], rng, distractors=3, size=size, radius=both)
        signs = find_signs(img)
        false_ns += bool(strong(signs, 'no_straight'))
        false_ring += bool(strong(signs, 'ring'))
    assert ring >= 9 and wrong == 0, 'rings found %d/10, taken for no_straight %d' % (ring, wrong)
    # The station only uses no_straight. A small red bin (white square on red) can pass for a plain ring:
    # about 6 % of the 640 x 480 distractor pictures too (2026-11-09, 100 pictures per size: 5-11 %).
    assert false_ns == 0, 'no_straight in %d/12 distractor pictures' % false_ns
    assert false_ring <= 2, 'plain rings in %d/12 distractor pictures' % false_ring


def test_junction_task_on_a_1920_picture():
    # The station's recogniser on what the car would see near the junction: a sign about 1 m ahead in a
    # 1920 x 1080 picture. Boxes are in the picture's own pixels (the saved image is marked with them).
    rng = np.random.default_rng(7)
    point = Point('junction', 'station', (0.0, 0.0, 0.0), ['noentry'], {'ahead_x': (0.0, 1.0)})
    found = 0
    for _ in range(5):
        img, box = render('no_straight', rng, size=(1920, 1080), radius=(140, 160))
        r = T.run('noentry', [Frame(img, 0.0, 'color')], point)
        ok = r.facts == {'present': True, 'faint': False, 'place': 1} and r.marks and iou(r.marks[0].box, box) >= 0.5
        found += bool(ok)
    assert found == 5, 'reported %d/5' % found


# Photos from the car at the junction (2026-11-13/14, data/noentry_real/README.md), 960 x 540, scaled back to the
# camera's 1920 x 1080. The sign stands 0.45-0.6 m from the camera: the top of the red ring is often out of the
# picture, but the yellow pole and the green four-legged base are always whole. Expected: the pole's place across
# the picture (fraction of the width), measured on the full-size photos.
REAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'noentry_real')
SIGN_AT = {'pos1_121023': 0.578, 'pos1_121232': 0.403, 'pos1_121259': 0.531, 'pos1_121311': 0.511,
           'pos1_121320': 0.478, 'pos1_junction_115425': 0.500,
           'pos2_121857': 0.339, 'pos2_122015': 0.416, 'pos2_122024': 0.386, 'pos2_122033': 0.239,
           'pos2_122042': 0.330, 'pos2_122054': 0.330, 'pos2_junction_yaw2_114412': 0.391}
NO_SIGN = ['empty_junction_113938', 'empty_junction_yaw2_113944', 'other_A_street_113751', 'other_light_1_171041',
           'other_station_meter', 'other_fire_C_141419', 'other_B_street_w_123438']


def photo(name):
    img = cv2.imdecode(np.fromfile(os.path.join(REAL, name + '.jpg'), np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_LINEAR)


def junction(view, lane):
    return Point('junction', 'station', (0.0, 0.0, 0.0), ['noentry'], {'ahead_x': lane, 'view': view})


@pytest.mark.parametrize('name', sorted(SIGN_AT))
def test_real_sign_found(name):
    img = photo(name)
    signs = strong(find_signs(img), 'no_straight')
    assert signs, 'no sign'
    x1, y1, x2, y2 = signs[0].box
    assert abs((x1 + x2) / 2 / img.shape[1] - SIGN_AT[name]) < 0.03, signs[0]
    assert y2 > 0.5 * img.shape[0] and y2 - y1 > 0.3 * img.shape[0], signs[0]    # down to the base on the floor
    # The station's answer: the first place's lane is the default; the second place's must take in 0.24 (122033)
    lane = (0.25, 0.75) if name.startswith('pos1') else (0.15, 0.65)
    r = T.run('noentry', [Frame(img, 0.0, 'color')], junction(1 if name.startswith('pos1') else 2, lane))
    assert r.facts['present'] and r.marks and r.marks[0].colour == 'red'


@pytest.mark.parametrize('name', NO_SIGN)
def test_real_no_sign_in_the_lane(name):
    img = photo(name)
    for view, lane in ((1, (0.25, 0.75)), (2, (0.15, 0.65))):
        r = T.run('noentry', [Frame(img, 0.0, 'color')], junction(view, lane))
        assert not r.facts['present'], (view, r.marks)
    if name.startswith('empty'):
        assert not strong(find_signs(img), 'no_straight')
