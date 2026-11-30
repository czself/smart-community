"""Person engine on ONNX Runtime (CPU, the robot) against the original ultralytics / torch path.

  python3 people_onnx_check.py [images or globs ...] [--threads 4] [--out FILE]
Default images: runs/p1/pose_*.png and the raw camera frames of three semi-final simulated patrols.
Per image, both engines run infer() with every box classified:
  torch = models/yolo11n.pt, torch matcher on the GPU when there is one (the semi-final configuration)
  onnx  = models/yolo11n.onnx, OpenCV BFMatcher (what the robot runs, no torch)
and the person boxes are paired by IoU. Printed: per image the box count, the largest corner and
score difference and every decision (reference figure, category) that differs. Exit 0 when every
image has the same boxes (paired IoU >= 0.98) and the same decisions.
"""
import argparse
import glob
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, os.environ.get('SC_VISION_SRC') or os.path.join(REPO, 'sc_ws', 'src', 'sc_vision'))
from sc_vision import assets  # noqa: E402
from sc_vision.people_engine import PersonEngine, iou  # noqa: E402

DEFAULT = ['runs/p1/pose_*.png', 'runs/p6/repro_verify/patrol/vision/raw/*.png',
           'runs/p6/repro_formal/patrol/vision/raw/*.png', 'runs/p5/c_test/seg3_vision_test/raw/*.png']


def pair(a, b):
    """Greedy one-to-one pairing of two detection lists by IoU (best first)."""
    cand = sorted(((iou(x['bbox_xyxy'], y['bbox_xyxy']), i, j) for i, x in enumerate(a) for j, y in enumerate(b)),
                  reverse=True)
    used_a, used_b, out = set(), set(), []
    for v, i, j in cand:
        if v > 0 and i not in used_a and j not in used_b:
            used_a.add(i), used_b.add(j), out.append((v, a[i], b[j]))
    return out


def decision(d):
    return (d['category'], d['figure'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='*')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    files = sorted({f for g in (a.images or [os.path.join(REPO, p) for p in DEFAULT])
                    for f in (glob.glob(g) if any(c in g for c in '*?[') else [g])})
    engines = {k: PersonEngine(assets.yolo_model(k), assets.template_dir(), threads=a.threads) for k in ('torch', 'onnx')}
    for k, pe in engines.items():
        print('%-5s %s, device %s, matcher %s' % (k, os.path.basename(assets.yolo_model(k)), pe.device, pe.matcher_kind))
    bad, n_boxes, worst_px, worst_conf, worst_iou = 0, 0, 0.0, 0.0, 1.0
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print('SKIP  unreadable %s' % f)
            continue
        dt, do = (engines[k].infer(img)['detections'] for k in ('torch', 'onnx'))
        pairs = pair(dt, do)
        px = max([max(abs(u - v) for u, v in zip(x['bbox_xyxy'], y['bbox_xyxy'])) for _, x, y in pairs] or [0])
        dc = max([abs(x['confidence'] - y['confidence']) for _, x, y in pairs] or [0])
        low = min([v for v, _, _ in pairs] or [1])
        differ = ['%s -> %s' % (decision(x), decision(y)) for _, x, y in pairs if decision(x) != decision(y)]
        ok = len(dt) == len(do) == len(pairs) and low >= 0.98 and not differ
        bad += not ok
        n_boxes += len(dt)
        worst_px, worst_conf, worst_iou = max(worst_px, px), max(worst_conf, dc), min(worst_iou, low)
        print('%s %-48s boxes %d/%d  max |d corner| %.2f px  max |d score| %.4f  min IoU %.4f  %s' % (
            'PASS' if ok else 'FAIL', os.path.relpath(f, REPO)[-48:], len(dt), len(do), px, dc, low,
            ('decisions differ: ' + '; '.join(differ)) if differ else
            ' '.join('%s' % (d['figure'] or '?') for d in do)))
    print('RESULT %d/%d images same boxes and decisions (%d boxes; worst corner %.2f px, score %.4f, IoU %.4f)' % (
        len(files) - bad, len(files), n_boxes, worst_px, worst_conf, worst_iou))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
