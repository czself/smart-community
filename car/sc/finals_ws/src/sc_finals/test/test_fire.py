"""Fire-hazard sticker counter on synthetic facades (synth_fire.py)."""
import numpy as np
import pytest

from synth_fire import render
from sc_finals.vision.fire import Flame, find_flames


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union else 0.0


def test_bad_input():
    for bad in [None, np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), np.float32), 'x']:
        with pytest.raises(ValueError):
            find_flames(bad)
    with pytest.raises(ValueError):
        find_flames(np.zeros((50, 50, 3), np.uint8), roi=(10, 10, 5, 40))


def test_counts_on_the_building():
    rng = np.random.default_rng(20261102)
    right = found = total = 0
    wrong = []
    for i in range(40):
        n = i % 7
        img, boxes, roi = render(n, rng)
        flames = find_flames(img, roi)
        assert all(isinstance(f, Flame) and 0.0 < f.score <= 1.0 for f in flames)
        for f in flames:
            cx, cy = (f.box[0] + f.box[2]) / 2, (f.box[1] + f.box[3]) / 2
            assert roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]
        right += len(flames) == n
        if len(flames) != n:
            wrong.append((n, len(flames)))
        total += n
        found += sum(any(iou(f.box, b) >= 0.4 for f in flames) for b in boxes)
    assert right >= 36, 'count right %d/40; (truth, got): %s' % (right, wrong)
    assert found >= 0.92 * total, 'boxed %d/%d stickers' % (found, total)


def test_roi_none_sees_the_whole_picture():
    rng = np.random.default_rng(4)
    img, boxes, roi = render(3, rng, decoys=False)
    assert len(find_flames(img)) >= len(find_flames(img, roi)) == 3


def test_decoys_only():
    rng = np.random.default_rng(12)
    zero = sum(len(find_flames(*render(0, rng)[::2])) == 0 for _ in range(10))
    assert zero >= 9
