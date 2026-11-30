"""Check the bridge to the semi-final recognisers on the phase-1 renders (runs/p1/pose_*.png).

  python3 legacy_check.py [runs/p1]     exit 0 = all as expected
Expected values are the validated semi-final results (HANDOFF.md section 12/13).
"""
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from sc_finals import tasks as T  # noqa: E402
from sc_finals.types import Frame, Point  # noqa: E402

SEMI = {'roi': (0.0, 0.86, 1.0, 1.0), 'min_height': 0.25}       # the semi-final image rule for these renders
CASES = [('a_north_row', 'people', dict(SEMI, street='A'), {'total': 3, 'non_community': 0}),
         ('a_south_row', 'people', dict(SEMI, street='A'), {'total': 3, 'non_community': 1}),
         ('car_1', 'plate', {'slot': 1}, {'plate': '苏AB8Q62'}),
         ('car_3', 'plate', {'slot': 3}, {'plate': '云U1L027'})]


def main(images):
    bad = 0
    for name, task, params, want in CASES:
        img = cv2.imread(os.path.join(images, 'pose_%s.png' % name))
        frames = [Frame(img, k, 'color') for k in range(3)]
        r = T.run(task, frames, Point(name, 'station', (0, 0, 0), [task], params))
        ok = not r.error and all(r.facts.get(k) == v for k, v in want.items())
        bad += not ok
        print('%s %s %s: %s %s' % ('PASS' if ok else 'FAIL', task, name, r.facts, r.error))
    light = T.light_state(Frame(cv2.imread(os.path.join(images, 'pose_upper_stop.png')), 0))
    print('%s light upper_stop: %s' % ('PASS' if light == 'green' else 'FAIL', light))
    bad += light != 'green'
    print('RESULT %d/%d' % (len(CASES) + 1 - bad, len(CASES) + 1))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', '..', '..', '..', 'runs', 'p1')))
