"""Bin lid open / closed in one bin area (vision/bins.py): the eight bins of the rules photos and
recoloured, scaled, tilted, re-lit versions of them (synth_bins.py); areas without a bin."""
import json
import os
import time

import cv2
import numpy as np
import pytest

import synth_bins
from sc_finals import tasks as T
from sc_finals.types import Frame, Point
from sc_finals.vision.bins import LidState, lid_state

BINS = ('other', 'recyclable', 'kitchen', 'hazardous')


def check_state(s, img):
    assert isinstance(s, LidState)
    assert s.open in (True, False, None)
    assert isinstance(s.score, float) and 0.0 <= s.score <= 1.0
    if s.open is None:
        assert s.score == 0.0
    else:
        assert s.score > 0.0
    if s.box is not None:
        x1, y1, x2, y2 = s.box
        assert all(isinstance(v, int) for v in s.box)
        assert 0 <= x1 < x2 <= img.shape[1] and 0 <= y1 < y2 <= img.shape[0]


def test_the_photo_bins():
    for key, (img, is_open, _) in synth_bins.load().items():
        s = lid_state(img)
        check_state(s, img)
        assert s.open is is_open, key
        x1, y1, x2, y2 = s.box
        assert x2 - x1 >= 0.5 * img.shape[1], (key, s.box)          # the body of the bin, not a detail


def test_recoloured_and_transformed_bins():
    rng = np.random.default_rng(20261102)
    crops = synth_bins.load()
    right = {True: 0, False: 0}
    total = {True: 0, False: 0}
    undecided, wrong = 0, []
    for key in sorted(crops):
        for k in range(40):
            img, is_open, colour = synth_bins.render(key, rng, BINS[k % 4], crops)
            s = lid_state(img)
            check_state(s, img)
            total[is_open] += 1
            if s.open is None:
                undecided += 1
            elif s.open is is_open:
                right[is_open] += 1
            else:
                wrong.append((key, colour, is_open))
    n = total[True] + total[False]
    assert right[True] >= 0.95 * total[True] and right[False] >= 0.95 * total[False], (right, total, wrong[:10])
    assert undecided <= 0.03 * n, undecided


def test_areas_without_a_bin():
    rng = np.random.default_rng(7)
    found = []
    for _ in range(60):
        img = synth_bins.no_bin(rng)
        s = lid_state(img)
        check_state(s, img)
        if s.open is not None:
            found.append(img.shape)
    assert len(found) <= 6, found


def test_bad_input_and_tiny_areas():
    for bad in (np.zeros((40, 40), np.uint8), np.zeros((40, 40, 3), np.float32), np.zeros((40, 40, 4), np.uint8), [[0]]):
        with pytest.raises(ValueError):
            lid_state(bad)
    s = lid_state(np.full((10, 30, 3), 120, np.uint8))
    assert s == LidState(None, 0.0, None)


def test_fast_enough_for_a_station():
    rng = np.random.default_rng(3)
    crops = synth_bins.load()
    imgs = [synth_bins.render(key, rng, None, crops)[0] for key in sorted(crops)] * 2      # 4 bins x 3 frames + 4
    lid_state(imgs[0])
    t0 = time.perf_counter()
    for img in imgs:
        lid_state(img)
    assert time.perf_counter() - t0 < 0.4


# Photos from the car at the school sandbox bin station (2026-11-14 evening, data/bins_real/README.md): one frame of
# each placement of the four bins (two of g4), 960 x 540, scaled back to the camera's 1920 x 1080; index.json gives
# each bin's area (as the station's 'bins' params, left to right) and its lid. The packaged model was trained on
# these placements (all frames, full size), so this checks the packaged model rather than measuring it; on the
# placements left out of its training it gets 65/68 bins (tools/bins_train.py --leave-one-group-out).
REAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'bins_real')
with open(os.path.join(REAL, 'index.json'), encoding='utf-8') as _f:
    REAL_INDEX = json.load(_f)


def real_photo(name):
    img = cv2.imdecode(np.fromfile(os.path.join(REAL, name), np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_LINEAR)


def px(area):
    return [int(round(v * s)) for v, s in zip(area, (1920, 1080, 1920, 1080))]


@pytest.mark.parametrize('name', sorted(REAL_INDEX))
def test_real_lids(name):
    img = real_photo(name)
    for b in REAL_INDEX[name]['bins']:
        x1, y1, x2, y2 = px(b['area'])
        s = lid_state(img[y1:y2, x1:x2])
        check_state(s, img[y1:y2, x1:x2])
        assert s.open is b['open'], (b['colour'], s)


@pytest.mark.parametrize('name', sorted(REAL_INDEX))
def test_real_station(name):
    """The whole garbage station on three copies of the frame: each bin's colour and lid, left to right."""
    img = real_photo(name)
    bins = REAL_INDEX[name]['bins']
    r = T.run('garbage', [Frame(img, k, 'color') for k in range(3)],
              Point('bins', 'station', (0.0, 0.0, 0.0), ['garbage'], {'bins': [b['area'] for b in bins]}))
    assert [(b['colour'], b['open']) for b in r.facts['bins']] == [(b['colour'], b['open']) for b in bins]
    assert all(b['by'] == 'colour' for b in r.facts['bins'])
