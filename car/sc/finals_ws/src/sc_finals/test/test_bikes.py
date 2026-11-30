"""E-bike detector (vision/bikes.py with data/bikes/bikes_yolo11n.onnx): runtime pieces without the model,
then the model on synthetic scenes of tools/bikes_data.py made with seeds the training set did not use.
The scenes come from the same generator as the training pictures: this checks the pipeline and catches a
broken model, it says nothing about real photos (see HANDOFF-决赛.md section 10)."""
import os
import sys
import time

import numpy as np
import pytest

from sc_finals.vision import bikes as B

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))


class Box:
    fixed, imgsz, stride = None, 640, 32


def test_nms_keeps_the_best_of_overlapping_boxes():
    boxes = np.float32([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [0, 0, 10, 10]])
    scores = np.float32([0.8, 0.9, 0.7, 0.3])
    assert B.nms(boxes, scores, 0.5) == [1, 2]
    assert B.nms(boxes, scores, 0.99) == [1, 0, 2]
    assert B.nms(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), 0.5) == []


def test_letterbox_is_the_minimum_rectangle():
    for (h, w), shape in (((480, 640), (480, 640)), ((720, 1280), (384, 640)), ((1080, 1920), (384, 640)), ((100, 50), (640, 320))):
        out = B.BikeDetector.letterbox(Box(), np.zeros((h, w, 3), np.uint8))
        assert out.shape[:2] == shape, (h, w, out.shape)


def test_missing_model_file():
    pytest.importorskip('onnxruntime')
    with pytest.raises(FileNotFoundError):
        B.BikeDetector('/nonexistent/bikes.onnx')


@pytest.fixture(scope='module')
def det():
    pytest.importorskip('onnxruntime')
    if not os.path.isfile(B.model_path()):
        pytest.skip('no model %s' % B.model_path())
    return B.BikeDetector(threads=4)


def run_scenes(det, kind, count, seed, size=(640, 480)):
    import bikes_data
    rng = np.random.default_rng(seed)
    n_ok = both_ok = 0
    misses = []
    for _ in range(count):
        n = int(rng.integers(0, 6)) if kind == 'street' else int(rng.integers(3, 9))
        img, labels = bikes_data.compose(size[0], size[1], rng, kind, n=n, fallen=int(rng.integers(0, min(n, 3) + 1)))
        found = det(img)
        t_all, t_fallen = len(labels), sum(1 for lab in labels if lab[0] == 1)
        f_all, f_fallen = len(found), sum(b.fallen for b in found)
        n_ok += f_all == t_all
        both_ok += f_all == t_all and f_fallen == t_fallen
        if (f_all, f_fallen) != (t_all, t_fallen):
            misses.append(((t_all, t_fallen), (f_all, f_fallen)))
    return n_ok, both_ok, misses


def test_model_classes(det):
    assert det.names == ['standing', 'fallen']
    assert det(np.zeros((480, 640, 3), np.uint8)) == []


def test_street_scenes(det):
    n_ok, both_ok, misses = run_scenes(det, 'street', 60, 91102)
    assert n_ok >= 48 and both_ok >= 45, (n_ok, both_ok, misses[:10])


def test_parking_rows(det):
    n_ok, both_ok, misses = run_scenes(det, 'parking', 60, 91103)
    assert n_ok >= 45 and both_ok >= 42, (n_ok, both_ok, misses[:10])


def test_figures_alone_are_not_bikes(det):
    import bikes_data
    rng = np.random.default_rng(91104)
    false = sum(len(det(bikes_data.compose(640, 480, rng, 'empty')[0])) for _ in range(40))
    assert false <= 4, false


def test_bigger_frames_work_too(det):
    n_ok, both_ok, misses = run_scenes(det, 'street', 20, 91105, size=(1280, 720))
    assert n_ok >= 15, (n_ok, misses[:10])


def test_fast_enough_on_the_cpu(det):
    import bikes_data
    img = bikes_data.compose(640, 480, np.random.default_rng(1), 'street')[0]
    det(img)
    t0 = time.perf_counter()
    for _ in range(5):
        det(img)
    assert (time.perf_counter() - t0) / 5 < 0.25
