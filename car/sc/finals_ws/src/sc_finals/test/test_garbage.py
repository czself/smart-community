"""Garbage sticker classifier (24 pictures of the rules p12) on synthetic bin-front crops."""
import numpy as np
import pytest

from synth_garbage import REF_DIR, load_refs, render
from sc_finals.vision.garbage import StickerClassifier, StickerMatch

REFS = load_refs()


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union else 0.0


@pytest.fixture(scope='module')
def clf():
    return StickerClassifier(REF_DIR)


def test_loads_the_24_references(clf, tmp_path):
    assert len(REFS) == 24 and sorted(clf.names) == sorted(REFS)
    with pytest.raises(ValueError):
        StickerClassifier(str(tmp_path))                     # no png in it


def test_bad_input(clf):
    for bad in [None, np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), np.float32), 'x']:
        with pytest.raises(ValueError):
            clf.classify(bad)


def test_classifies_synthetic_stickers(clf):
    rng = np.random.default_rng(20261102)
    right = boxed = 0
    wrong = []
    for name in sorted(REFS):
        for _ in range(4):
            img, box = render(name, rng, REFS)
            m = clf.classify(img)
            if m is not None:
                assert isinstance(m, StickerMatch) and 0.0 < m.score <= 1.0 and len(m.box) == 4
                boxed += iou(m.box, box) >= 0.5
            if m is not None and m.name == name:
                right += 1
            else:
                wrong.append((name, m.name if m else None))
    assert right >= 90, 'right %d/96; wrong (truth, got): %s' % (right, wrong[:10])
    assert boxed >= 82, 'sticker box IoU >= 0.5 in %d/96' % boxed


def test_empty_bin_front(clf):
    rng = np.random.default_rng(9)
    nones = sum(clf.classify(render('果核', rng, REFS, empty=True)[0]) is None for _ in range(10))
    assert nones >= 9
