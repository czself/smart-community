"""Which bin stands in each calibrated bin area, from the body colour (vision/bins.py colour_shares, assign_colours).

The order of the four bins is random every round (training 2026-11-09), their places are fixed: grey = other, blue =
recyclable, green = kitchen, red = hazardous. Tested on the bins of the rules photos (test/data/bins/) and of two
sandbox photos (test/data/bins_sandbox/, 2026-11-07) in every order, on recoloured / transformed bins of
synth_bins.py with garbage stickers in random orders, and on drawn areas for the undecided cases (elimination, guess).
"""
import itertools
import json
import os
import sys

import cv2
import numpy as np
import pytest

import synth_bins
from sc_finals.vision.bins import BIN_OF_COLOUR, COLOURS, assign_colours, colour_shares, own_colour

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
SANDBOX = os.path.join(HERE, 'data', 'bins_sandbox')
COLOUR_OF_BIN = {b: c for c, b in BIN_OF_COLOUR.items()}
BGR = {'grey': (128, 128, 125), 'blue': (190, 95, 25), 'green': (60, 150, 45), 'red': (40, 70, 225)}


def bins_of(areas):
    return [BIN_OF_COLOUR[c] if c else None for c, _ in assign_colours([colour_shares(a) for a in areas])]


def area(colour, rng, body=0.5, w=120, h=160):
    """A drawn bin area: dark mat, a body of the bin colour in the middle (`body`: its share of the width)."""
    img = np.clip(rng.normal(45, 4, (h, w, 3)), 0, 255).astype(np.uint8)
    if colour:
        bw = int(body * w)
        img[int(0.3 * h):int(0.95 * h), (w - bw) // 2:(w + bw) // 2] = BGR[colour]
    return img


def mixed(rng, w=120, h=160):
    """An area with as much green as blue in the middle: no colour of its own."""
    img = area(None, rng, w=w, h=h)
    img[int(0.3 * h):int(0.95 * h), int(0.3 * w):int(0.5 * w)] = BGR['green']
    img[int(0.3 * h):int(0.95 * h), int(0.5 * w):int(0.7 * w)] = BGR['blue']
    return img


def test_constants():
    assert set(COLOURS) == {'grey', 'blue', 'green', 'red'}
    assert BIN_OF_COLOUR == {'grey': 'other', 'blue': 'recyclable', 'green': 'kitchen', 'red': 'hazardous'}


@pytest.mark.parametrize('photo', ['r093', 'r094'])
def test_rules_photo_bins_in_every_order(photo):
    crops = {k: v for k, v in synth_bins.load().items() if k.startswith(photo)}
    assert len(crops) == 4
    for order in itertools.permutations(sorted(crops)):
        assert bins_of([crops[k][0] for k in order]) == [crops[k][2] for k in order], order


@pytest.mark.parametrize('photo', ['p08', 'p11'])
def test_sandbox_photo_bins_in_every_order(photo):
    with open(os.path.join(SANDBOX, 'index.json'), encoding='utf-8') as f:
        index = json.load(f)
    crops = {k: cv2.imdecode(np.fromfile(os.path.join(SANDBOX, k + '.jpg'), np.uint8), cv2.IMREAD_COLOR)
             for k in index if k.startswith(photo)}
    assert len(crops) == 4
    for k, img in crops.items():                              # the sandbox colours, each on its own
        assert own_colour(colour_shares(img).shares) == COLOUR_OF_BIN[index[k]['bin']], k
    for order in itertools.permutations(sorted(crops)):
        assert bins_of([crops[k] for k in order]) == [index[k]['bin'] for k in order], order


def test_shuffled_synthetic_bins_with_stickers():
    import bins_train
    rng = np.random.default_rng(20261111)
    crops, stickers = synth_bins.load(), list(bins_train.load_stickers().values())
    names = ('other', 'recyclable', 'kitchen', 'hazardous')
    wrong, by = [], {'colour': 0, 'elimination': 0, 'guess': 0}
    for k in range(240):
        order = [names[i] for i in rng.permutation(4)]
        areas = []
        for name in order:
            keys = sorted(key for key, (_, _, src) in crops.items() if name == 'other' or src != 'other')
            img = synth_bins.render(keys[int(rng.integers(len(keys)))], rng, name, crops)[0]
            if rng.random() < 0.7:
                img = bins_train.with_sticker(img, stickers[int(rng.integers(len(stickers)))], rng)
            areas.append(img)
        got = assign_colours([colour_shares(a) for a in areas])
        for _, b in got:
            by[b] += 1
        if [BIN_OF_COLOUR[c] for c, _ in got] != order:
            wrong.append((k, order, got))
    assert len(wrong) <= 3, wrong[:5]                         # sets with any bin wrong, of 240
    assert by['guess'] <= 0.01 * 960, by


def test_grey_bin_with_a_big_green_sticker():
    rng = np.random.default_rng(1)
    grey = area('grey', rng)
    grey[100:150, 35:85] = BGR['green']                       # a leaf picture: green, but much smaller than a body
    got = assign_colours([colour_shares(a) for a in (area('red', rng), grey, area('green', rng), area('blue', rng))])
    assert [BIN_OF_COLOUR[c] for c, _ in got] == ['hazardous', 'other', 'kitchen', 'recyclable']
    assert got[1][1] in ('colour', 'elimination') and all(b == 'colour' for _, b in got[::2])


def test_one_undecided_area_by_elimination():
    rng = np.random.default_rng(2)
    got = assign_colours([colour_shares(a) for a in (area('blue', rng), mixed(rng), area('red', rng), area('grey', rng))])
    assert got == [('blue', 'colour'), ('green', 'elimination'), ('red', 'colour'), ('grey', 'colour')]


def test_two_undecided_areas_are_guessed():
    rng = np.random.default_rng(3)
    got = assign_colours([colour_shares(a) for a in (area('blue', rng), mixed(rng), mixed(rng), area('red', rng))])
    assert got[0] == ('blue', 'colour') and got[3] == ('red', 'colour')
    assert {c for c, _ in got[1:3]} == {'green', 'grey'} and [b for _, b in got[1:3]] == ['guess', 'guess']


def test_a_colour_claimed_twice_stays_with_the_larger_body():
    rng = np.random.default_rng(4)
    areas = [area('green', rng, body=0.25), area('green', rng, body=0.6), area('red', rng), area('blue', rng)]
    got = assign_colours([colour_shares(a) for a in areas])
    assert got == [('grey', 'elimination'), ('green', 'colour'), ('red', 'colour'), ('blue', 'colour')]


def test_fewer_areas_and_empty_input():
    rng = np.random.default_rng(5)
    assert assign_colours([colour_shares(a) for a in (area('red', rng), area('green', rng), area('blue', rng))]) == [
        ('red', 'colour'), ('green', 'colour'), ('blue', 'colour')]
    assert assign_colours([]) == []
    with pytest.raises(ValueError):
        colour_shares(np.zeros((40, 40), np.uint8))


def test_shares_and_boxes():
    rng = np.random.default_rng(6)
    c = colour_shares(area('blue', rng, body=0.5, w=200, h=100))
    assert set(c.shares) == {'red', 'green', 'blue'} and c.shares['blue'] > 0.4 and c.shares['red'] < 0.01
    x1, y1, x2, y2 = c.boxes['blue']
    assert abs(x1 - 50) <= 3 and abs(x2 - 150) <= 3 and abs(y1 - 30) <= 3 and abs(y2 - 95) <= 3
    assert c.boxes['red'] is None
