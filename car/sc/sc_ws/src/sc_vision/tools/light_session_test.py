#!/usr/bin/env python3
"""Light-session bookkeeping of VisionCore (phase 4b), without ROS and without the people /
plate engines. Run with the vision venv (scripts/p4_py.sh).

  light_session_test.py [--out DIR]

Case "re-stop": released on green while approaching (light_go), then the light turns
yellow before the line and the robot stops again (light_stop), red, green, light_go.
Expected: ONE session for the light, colour changes green -> yellow -> red -> green, the
stop -> go wait measured from the (second) stop, and the summary line names it once.
Case "observe inside a session": a light_check, then a people observe (B_east stands just
before the lower stop line), then light_stop / light_go: still one session.
Frames: the phase 1 render at the upper stop line (green) and the same render with the top
third replaced by the red / yellow rows of runs/p1/light_cycle.png (as replay_patrol.py does).
"""
import argparse
import os
import sys
import tempfile

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import offline_test as OT  # noqa: E402
from sc_vision.core import VisionCore  # noqa: E402

results = []


def check(name, ok, detail=''):
    results.append(bool(ok))
    print('%s %s%s' % ('PASS' if ok else 'FAIL', name, (' — ' + detail) if detail else ''))


def frames(images):
    _, cycle = OT.p1_log_truth(os.path.join(OT.REPO, 'runs', 'p1_all.log'))
    base = cv2.imread(os.path.join(images, 'pose_upper_stop.png'))
    strip_img = cv2.imread(os.path.join(images, 'light_cycle.png'))
    out = {'green': base}
    for colour in ('red', 'yellow'):
        row = next(i for i, s in enumerate(cycle) if s == colour)
        img = base.copy()
        strip = strip_img[row * 107:(row + 1) * 107]
        img[:base.shape[0] // 3] = cv2.resize(strip, (base.shape[1], base.shape[0] // 3), interpolation=cv2.INTER_CUBIC)
        out[colour] = img
    return out


def feed(core, img, t0, n, dt=0.25):
    for k in range(n):
        core.light_frame(img, t=t0 + k * dt)
    return t0 + n * dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=os.path.join(OT.REPO, 'runs', 'p1'))
    ap.add_argument('--out', default=os.path.join(tempfile.gettempdir(), 'sc_light_session_test'))
    a = ap.parse_args()
    img = frames(a.images)
    core = VisionCore(out_root=a.out, people=False, plates=False, emit=lambda s: None)
    check('test frames classified', all(core.traffic.infer(img[c])['state'] == c for c in img),
          ', '.join('%s→%s' % (c, core.traffic.infer(img[c])['state']) for c in img))

    # re-stop: go on green while moving, yellow before the line, stop, red, green, go
    core.start(os.path.join(a.out, 'restop'))
    core.light_begin('upper', 'light_check', t=10.0)
    t = feed(core, img['green'], 10.0, 3)
    core.light_event('light_go', t=t)
    t = feed(core, img['yellow'], t + 0.5, 3)           # frames between go and the new stop: no open session
    core.light_begin('upper', 'light_stop', t=t)
    t_stop = t
    t = feed(core, img['yellow'], t, 3)
    t = feed(core, img['red'], t + 2.0, 4)
    t = feed(core, img['green'], t + 5.0, 2)
    core.light_frame(img['green'], force=True, t=t)
    core.light_event('light_go', t=t)
    data = core.summary()
    ups = [s for s in data['lights'] if s['light'] == 'upper']
    check('re-stop: one session for the upper light', len(ups) == 1, '%d sessions' % len(ups))
    if ups:
        s = ups[0]
        check('re-stop: colour changes green → yellow → red → green', s['states'] == ['green', 'yellow', 'red', 'green'],
              '→'.join(s['states']))
        check('re-stop: wait from the second stop to the go', s['t_stop'] == t_stop and abs(s['wait_s'] - (t - t_stop)) < 1e-6,
              'stop %.2f go %.2f wait %.2f' % (s['t_stop'], s['t_go'], s['wait_s']))
    line = next((x for x in data['lines'] if x.startswith('红绿灯识别记录')), '')
    check('re-stop: summary names the light once', line.count('上路口') == 1, line)

    # observe inside a session (lower light: check, B_east observe, stop, go)
    core.start(os.path.join(a.out, 'observe'))
    core.light_begin('lower', 'light_check', t=100.0)
    t = feed(core, img['green'], 100.0, 3)
    # (the node only pauses the session during an observe; VisionCore keeps it open)
    t = feed(core, img['yellow'], t + 6.0, 2)
    core.light_begin('lower', 'light_stop', t=t)
    t = feed(core, img['red'], t + 1.0, 3)
    t = feed(core, img['green'], t + 6.0, 2)
    core.light_event('light_go', t=t)
    data = core.summary()
    lows = [s for s in data['lights'] if s['light'] == 'lower']
    check('observe inside: one session, green → yellow → red → green', len(lows) == 1 and
          lows[0]['states'] == ['green', 'yellow', 'red', 'green'], str([s['states'] for s in lows]))
    print('RESULT %d/%d' % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
