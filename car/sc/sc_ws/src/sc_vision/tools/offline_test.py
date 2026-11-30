#!/usr/bin/env python3
"""Offline checks of sc_vision on the phase-1 renders (no ROS, no simulation).

  offline_test.py [--images runs/p1] [--out runs/p4/offline] [--stages geometry,pipeline,lights]

geometry  fits the camera pitch to what the renders show: figure feet / heads
          (YOLO boxes, identity from the reference match), lamp centres
          (TrafficEngine lamp boxes) and plate centres (OCR boxes) against their
          sc_sim.layout positions projected from the capture poses.
pipeline  runs VisionCore over the renders in route order (upper light, five
          people stations, lower light, cars 1 and 3, summary) exactly like the
          node does, writes the annotated images to --out and compares every
          record with what layout.py says the image must contain.
lights    TrafficEngine on the ten rows of runs/p1/light_cycle.png (states from
          runs/p1_all.log).
matcher   reference matching on the GPU (torch) vs the original OpenCV BFMatcher
          on every person box: same decisions?
roi       the people stations again without poses (image-only ROI rule).
stations  observation poses: where in its lane must the robot stand (facing the
          block, centred on the group) to see every figure of a group in full.
Prints PASS / FAIL per check and a timing table; exit code 1 on any FAIL.
"""
import argparse
import json
import math
import os
import re
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))           # sc_ws/src
for p in (os.path.dirname(HERE), os.path.join(SRC, 'sc_sim')):
    if p not in sys.path:
        sys.path.insert(0, p)
REPO = os.path.dirname(os.path.dirname(SRC))

from sc_sim import layout as L  # noqa: E402
from sc_vision import regions  # noqa: E402
from sc_vision.camera import Camera  # noqa: E402

FRONT = 0.16
# capture poses of runs/p1/pose_*.png: copied from sc_sim/tools/pose_check.py (POSES)
POSES = {
    'upper_stop': (L.STOP_LINES['upper']['near'] + 0.02 + FRONT, L.ROADS['upper']['centre'], L.WEST),
    'central_stop': (L.ROADS['central']['centre'], L.STOP_LINES['central']['near'] + 0.02 + FRONT, L.SOUTH),
    'car_3': (L.ROADS['right']['centre'], L.CARS[2][2], L.EAST),
    'car_1': (L.ROADS['right']['centre'], L.CARS[0][2], L.EAST),
    'a_north_row': (-0.90, L.ROADS['upper']['centre'], L.SOUTH),
    'a_west_col': (L.ROADS['left']['centre'], 1.10, L.EAST),
    'a_south_row': (-0.90, L.ROADS['middle']['centre'], L.NORTH),
    'b_north_row': (-0.96, L.ROADS['middle']['centre'], L.SOUTH),
    'b_east_col': (L.ROADS['central']['centre'], -0.255, L.WEST),
}
STATION_OF = {'a_north_row': 'A_north', 'a_west_col': 'A_west', 'a_south_row': 'A_south',
              'b_north_row': 'B_north', 'b_east_col': 'B_east'}
GROUP_OF_PREFIX = {'a_n': 'A_north', 'a_w': 'A_west', 'a_s': 'A_south', 'b_n': 'B_north', 'b_e': 'B_east'}
LIGHT_OF = {'upper_stop': 'upper', 'central_stop': 'lower'}

results = []


def check(name, ok, detail=''):
    results.append((name, bool(ok), detail))
    print('%s  %-34s %s' % ('PASS' if ok else 'FAIL', name, detail))


def contact_sheet(src, dst, width=420):
    files = sorted(f for f in os.listdir(src) if f.endswith('.jpg'))
    if not files:
        return
    tiles = [cv2.resize(cv2.imread(os.path.join(src, f)), (width, width * 3 // 4), interpolation=cv2.INTER_AREA) for f in files]
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(dst, np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 80])


def p1_log_truth(path):
    """Light states at the pose captures and in the light-cycle rows, from runs/p1_all.log."""
    poses, cycle = {}, []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = re.match(r'^(\w+)\s+pose \(.*\) t=[\d.]+ light (\S+)', line)
            if m:
                poses[m.group(1)] = dict(kv.split('=') for kv in m.group(2).split(','))
            m = re.match(r'^t=\s*[\d.]+\s+state (\S+)', line)
            if m:
                cycle.append(dict(kv.split('=') for kv in m.group(1).split(','))['upper'])
    return poses, cycle


def figure_corners(fig):
    pid, tex, street, x, y, yaw = fig
    out = []
    for dy in (-0.025, 0.025):
        for z in (0.0, 0.15):
            out.append(L.local_to_world((x, y, yaw), 0.0, dy, z))
    return np.array(out)


def expected_people(cam, station):
    """must: group figures fully in view and facing the camera; may: partly in view."""
    must, may = [], []
    for fig in L.PEOPLE:
        pid, tex, street, x, y, yaw = fig
        if GROUP_OF_PREFIX[pid[:3]] != station:
            continue
        facing = math.cos(yaw) * (cam.t[0] - x) + math.sin(yaw) * (cam.t[1] - y) > 0
        uv, depth = cam.project(figure_corners(fig))
        inside = cam.inside(uv, depth)
        if facing and inside.all():
            must.append(tex)
        elif facing and ((uv[:, 0] > 0) & (uv[:, 0] < cam.width)).any() and (depth > 0).all():
            may.append(tex)
    return must, may


# ---------------------------------------------------------------- geometry
def stage_geometry(images, people_engine, plate_engine, traffic):
    plates = json.load(open(os.path.join(SRC, 'sc_sim', 'models', 'community_assets', 'plates.json'), encoding='utf-8'))
    tex_pos = {fig[1]: fig for fig in L.PEOPLE}
    obs = []   # (kind, name, measured u, measured v, world xyz, pose)
    for name, pose in POSES.items():
        img = cv2.imread(os.path.join(images, 'pose_%s.png' % name))
        if img is None:
            continue
        if name in STATION_OF:
            r = people_engine.infer(img, select=lambda boxes: [b[3] - b[1] > 250 for b in boxes])
            for d in r['detections']:
                if not d.get('figure') or d['figure'] not in tex_pos:
                    continue
                pid, tex, street, x, y, yaw = tex_pos[d['figure']]
                x1, y1, x2, y2 = d['bbox_xyxy']
                if x1 < 3 or x2 > img.shape[1] - 3:
                    continue
                obs.append(('foot', '%s:%s' % (name, tex), (x1 + x2) / 2, y2, (x, y, 0.0), pose))
                obs.append(('head', '%s:%s' % (name, tex), (x1 + x2) / 2, y1, (x, y, 0.15), pose))
        if name in LIGHT_OF:
            r = traffic.infer(img)
            if r['detections']:
                for lamp in r['detections'][0]['lamps']:
                    x1, y1, x2, y2 = lamp['bbox_xyxy']
                    wx, wy, wz, _ = L.lamp_world_pose(LIGHT_OF[name], lamp['color'], L.LIGHT_BODY[0] / 2)
                    obs.append(('lamp', '%s:%s' % (name, lamp['color']), (x1 + x2) / 2, (y1 + y2) / 2, (wx, wy, wz), pose))
        if name.startswith('car_'):
            slot = int(name[4:])
            r = plate_engine.infer(img)
            want = plates[str(slot)]['text']
            for d in r['detections']:
                if d['text_normalized'] == want:
                    poly = np.array(d['polygon'])
                    car = L.CARS[slot - 1]
                    obs.append(('plate', '%s' % name, poly[:, 0].mean(), poly[:, 1].mean(),
                                (car[1] - L.CAR_BOARD[0] / 2 - 0.0004, car[2], L.PLATE_CENTRE_Z), pose))

    def residuals(pitch, cam_z=0.12):
        du, dv = [], []
        for kind, nm, u, v, w, pose in obs:
            cam = Camera.from_pose(*pose, cam_xyz=(0.16, 0.0, cam_z), pitch_deg=pitch)
            uv, depth = cam.project([w])
            du.append(uv[0, 0] - u)
            dv.append(uv[0, 1] - v)
        return np.array(du), np.array(dv)

    def rms(a):
        return float(np.sqrt(np.mean(a ** 2))) if len(a) else float('nan')

    grid = np.arange(-30.0, 30.01, 0.05)
    scores = [rms(residuals(p)[1]) for p in grid]
    best = float(grid[int(np.argmin(scores))])
    kinds = sorted({o[0] for o in obs})
    print('geometry: %d measurements (%s) from %d images' % (
        len(obs), ', '.join('%s %d' % (k, sum(o[0] == k for o in obs)) for k in kinds), len({o[1].split(':')[0] for o in obs})))
    rows = []
    for label, pitch, cz in (('URDF pitch -15 (axis 15 deg UP)', -15.0, 0.12), ('pitch +15 (axis 15 deg DOWN)', 15.0, 0.12),
                             ('best fit', best, 0.12), ('-15, camera at 0.23 m', -15.0, 0.23), ('+15, camera at 0.23 m', 15.0, 0.23)):
        du, dv = residuals(pitch, cz)
        rows.append((label, pitch, cz, rms(du), rms(dv), float(np.max(np.abs(dv)))))
        print('  %-32s pitch %+6.2f z %.2f : rms du %7.1f px, rms dv %7.1f px, max |dv| %7.1f px' % rows[-1])
    du, dv = residuals(-15.0)
    for k in kinds:
        sel = np.array([o[0] == k for o in obs])
        print('  at -15: %-5s n=%2d  mean dv %+5.1f  rms dv %5.1f  rms du %5.1f px' % (k, sel.sum(), dv[sel].mean(), rms(dv[sel]), rms(du[sel])))
    r_up, r_down, r_up23 = residuals(-15.0)[1], residuals(15.0)[1], residuals(-15.0, 0.23)[1]
    for i, o in enumerate(obs):
        if o[0] == 'lamp':
            print('  lamp %-22s measured v %6.1f | predicted: up15 %7.1f, down15 %7.1f, up15 with camera at 0.23 m %6.1f'
                  % (o[1], o[3], r_up[i] + o[3], r_down[i] + o[3], r_up23[i] + o[3]))
    cam = Camera.from_pose(0, 0, 0)
    print('  horizon row at -15: v = %.1f (image centre 480)' % cam.project([[100.0, 0.0, 0.12]])[0][0, 1])
    check('geometry: best-fit pitch within 0.5 deg of URDF -15', abs(best + 15.0) <= 0.5, 'best %.2f deg' % best)
    check('geometry: rms dv at URDF pitch < 6 px', rows[0][4] < 6.0, '%.1f px (down-15 hypothesis %.0f px)' % (rows[0][4], rows[1][4]))
    return {'best_pitch': best, 'rows': rows, 'n': len(obs)}


# ---------------------------------------------------------------- pipeline
def stage_pipeline(images, out, core, truth_poses):
    plates = json.load(open(os.path.join(SRC, 'sc_sim', 'models', 'community_assets', 'plates.json'), encoding='utf-8'))
    core.start(out)
    timing = {'people': [], 'plate': [], 'light': []}
    exp_people = {}
    # consistency of the station ground strips with the layout groups
    bad = [f[0] for f in L.PEOPLE if regions.owner(f[3], f[4]) != GROUP_OF_PREFIX[f[0][:3]]]
    check('regions: 18 figures -> own station strip', not bad, 'mismatch %s' % bad if bad else 'all 18 consistent')

    def frame(name):
        img = cv2.imread(os.path.join(images, 'pose_%s.png' % name))
        return img, Camera.from_pose(*POSES[name])

    seq = 0
    # upper light (robot at the upper stop line)
    for name in ('upper_stop',):
        img, cam = frame(name)
        core.light_begin(LIGHT_OF[name], 'light_check')
        t0 = time.monotonic()
        rec = None
        for _ in range(3):
            rec = core.light_frame(img) or rec
        timing['light'].append((time.monotonic() - t0) / 3)
        core.light_event('light_go')
        want = truth_poses.get(name, {}).get(LIGHT_OF[name])
        check('light %s (%s)' % (name, LIGHT_OF[name]), rec and rec['state'] == want,
              'got %s %.2f, truth %s, image %s' % (rec and rec['state'], rec['confidence'] if rec else 0, want, rec and rec['image']))
    for name in ('a_north_row', 'a_west_col', 'a_south_row', 'b_north_row', 'b_east_col'):
        seq += 1
        img, cam = frame(name)
        station = STATION_OF[name]
        ev = {'event': 'observe', 'seq': seq, 'station': station, 'block': regions.block_of(station), 'target': 'people'}
        t0 = time.monotonic()
        rec = core.observe_people(ev, [(img, cam)])
        timing['people'].append(time.monotonic() - t0)
        must, may = expected_people(cam, station)
        exp_people[station] = must
        got = [p['figure'] for p in rec['people'] if p['duplicate_of'] is None]
        cats = {p['figure']: p['category'] for p in rec['people']}
        unknown = sum(1 for p in rec['people'] if p['category'] == 'unknown')
        ok_set = set(must) <= set(got) and set(got) <= set(must) | set(may) and None not in got
        ok_cat = all((cats.get(t) == 'non_community') == t.startswith('F') for t in got if t)
        check('people %s' % station, ok_set and ok_cat and not unknown and rec['pose_source'] == 'tf',
              'expected %s%s | got %s (outsiders %s) | %s' % (
                  sorted(must, key=str), ' (+maybe %s)' % sorted(may) if may else '', sorted(got, key=str),
                  [t for t in got if cats.get(t) == 'non_community'], rec['image']))
    for name in ('central_stop',):
        img, cam = frame(name)
        core.light_begin(LIGHT_OF[name], 'light_check')
        rec = None
        for _ in range(3):
            rec = core.light_frame(img) or rec
        core.light_event('light_go')
        want = truth_poses.get(name, {}).get(LIGHT_OF[name])
        check('light %s (%s)' % (name, LIGHT_OF[name]), rec and rec['state'] == want,
              'got %s, truth %s, image %s' % (rec and rec['state'], want, rec and rec['image']))
    for name in ('car_1', 'car_3'):
        seq += 1
        slot = int(name[4:])
        img, cam = frame(name)
        ev = {'event': 'observe', 'seq': seq, 'station': name, 'block': None, 'target': 'plate', 'slot': slot}
        t0 = time.monotonic()
        rec = core.observe_plate(ev, [(img, cam)] * 3)
        timing['plate'].append((time.monotonic() - t0) / max(1, rec['frames']))
        want = plates[str(slot)]['text']
        got = (rec['plate'] or '').replace('·', '')
        check('plate %s' % name, got == want, 'expected %s got %s conf %.3f (%d/%d frames) %s' % (
            want, rec['plate'], rec['confidence'], rec['frames_agree'], rec['frames'], rec['image']))
    data = core.summary()
    # expected summary for what the p1 renders cover
    tex_block = {f[1]: f[2] for f in L.PEOPLE}
    seen = [t for st in exp_people.values() for t in st]
    res = {b: sum(1 for t in seen if tex_block[t] == b and L.is_community(t)) for b in 'AB'}
    outs = {b: sum(1 for t in seen if tex_block[t] == b and not L.is_community(t)) for b in 'AB'}
    sentence = '社区内共有%d人，其中A街人数%d人，B街人数%d人，发现%d名非社区人员（%s），图片已保存' % (
        res['A'] + res['B'], res['A'], res['B'], outs['A'] + outs['B'],
        '，'.join('%s街%d名' % (b, outs[b]) for b in 'AB' if outs[b]))
    check('summary sentence', sentence in data['lines'], 'expected: %s' % sentence)
    check('summary plates', data['plates'].get('1') == '苏A·B8Q62' and data['plates'].get('3', '').replace('·', '') == plates['3']['text']
          and data['plates'].get('2') is None, str(data['plates']))
    # one-to-one: every record line has its image, every image has its record
    log = open(os.path.join(out, 'terminal.log'), encoding='utf-8').read().splitlines()
    recs = [re.match(r'^\[(\d\d)\]', s).group(1) for s in log if re.match(r'^\[\d\d\]', s)]
    imgs = sorted(f[:2] for f in os.listdir(os.path.join(out, 'images')))
    named = all(any(f.startswith(r + '_') and f in s for f in os.listdir(os.path.join(out, 'images')))
                for r, s in ((re.match(r'^\[(\d\d)\]', s).group(1), s) for s in log if re.match(r'^\[\d\d\]', s)))
    check('terminal <-> images one to one', recs == imgs and named, '%d records, %d images' % (len(recs), len(imgs)))
    return timing, data


def stage_roi(images, out, core):
    """People stations without any pose (TF missing): the image-only ROI rule."""
    core.start(out)
    for name, station in STATION_OF.items():
        img = cv2.imread(os.path.join(images, 'pose_%s.png' % name))
        rec = core.observe_people({'event': 'observe', 'station': station, 'target': 'people'}, [(img, None)])
        must, may = expected_people(Camera.from_pose(*POSES[name]), station)
        got = [p['figure'] for p in rec['people']]
        check('people %s, ROI rule (no pose)' % station, set(must) <= set(got) <= set(must) | set(may) and None not in got,
              'expected %s got %s' % (sorted(must, key=str), sorted(got, key=str)))


def stage_guard(images, out, core):
    """A wrong pose (another station's) with a station's picture: the guard must notice."""
    core.start(out)
    for name, wrong in (('a_west_col', 'a_north_row'), ('b_east_col', 'b_north_row'), ('a_south_row', 'a_north_row')):
        station = STATION_OF[name]
        img = cv2.imread(os.path.join(images, 'pose_%s.png' % name))
        rec = core.observe_people({'event': 'observe', 'station': station, 'target': 'people'},
                                  [(img, Camera.from_pose(*POSES[wrong]))])
        must, may = expected_people(Camera.from_pose(*POSES[name]), station)
        got = [p['figure'] for p in rec['people']]
        check('pose guard: %s picture, %s pose' % (station, STATION_OF[wrong]),
              rec['pose_source'] == 'tf_rejected' and set(must) <= set(got) <= set(must) | set(may),
              'pose_source %s, expected %s got %s' % (rec['pose_source'], sorted(must, key=str), sorted(got, key=str)))


def stage_lights(images, traffic, cycle_truth):
    path = os.path.join(images, 'light_cycle.png')
    img = cv2.imread(path)
    if img is None or not cycle_truth:
        print('lights: light_cycle.png / truth missing, skipped')
        return
    rows = img.shape[0] // 107
    ok, got = 0, []
    for i in range(min(rows, len(cycle_truth))):
        r = traffic.infer(img[i * 107:(i + 1) * 107])
        got.append(r['state'])
        ok += r['state'] == cycle_truth[i]
    check('light cycle rows (480x107 crops)', ok == min(rows, len(cycle_truth)),
          '%d/%d  truth %s got %s' % (ok, min(rows, len(cycle_truth)), ''.join(s[0] for s in cycle_truth), ''.join(s[0] for s in got)))


def stage_matcher(images, pe):
    same, total, rows = 0, 0, []
    kind_before = pe.matcher_kind
    if not hasattr(pe, 'all_desc'):          # ONNX backend: the torch matcher only for this comparison
        pe.enable_torch_matcher()
    for name in STATION_OF:
        img = cv2.imread(os.path.join(images, 'pose_%s.png' % name))
        boxes = [b for b, _ in pe.detect(img)]
        for box in boxes:
            out = {}
            for kind in ('torch', 'bf'):
                pe.matcher_kind = kind
                t0 = time.monotonic()
                m = pe.classify(img, box)
                out[kind] = (m['figure'] if m else None, m['match_inliers'] if m else 0, time.monotonic() - t0)
            pe.matcher_kind = kind_before
            total += 1
            same += out['torch'][0] == out['bf'][0]
            rows.append(out)
    t_gpu = np.mean([r['torch'][2] for r in rows]) * 1e3
    t_cpu = np.mean([r['bf'][2] for r in rows]) * 1e3
    check('matcher: torch == OpenCV BFMatcher decisions', same == total,
          '%d/%d boxes same reference (or both none); %.0f ms vs %.0f ms per box' % (same, total, t_gpu, t_cpu))


STATION_LANES = {  # station: (road, robot yaw facing the block, coordinate along the row = group centre)
    'A_north': ('upper', L.SOUTH), 'A_west': ('left', L.EAST), 'A_south': ('middle', L.NORTH),
    'B_north': ('middle', L.SOUTH), 'B_east': ('central', L.WEST),
}


def stage_stations():
    """Feasible robot positions across the lane (body inside the lane) that show the whole group."""
    advice = {}
    for station, (road, yaw) in STATION_LANES.items():
        group = [f for f in L.PEOPLE if GROUP_OF_PREFIX[f[0][:3]] == station]
        r = L.ROADS[road]
        along = float(np.mean([f[3] if r['axis'] == 'y' else f[4] for f in group]))
        lo, hi = r['width'][0] + FRONT, r['width'][1] - FRONT
        ok = []
        for c in np.arange(lo, hi + 1e-9, 0.005):
            pose = (along, c, yaw) if r['axis'] == 'y' else (c, along, yaw)
            must, _ = expected_people(Camera.from_pose(*pose), station)
            if len(must) == len(group):
                ok.append(c)
        centre_pose = (along, r['centre'], yaw) if r['axis'] == 'y' else (r['centre'], along, yaw)
        n_centre = len(expected_people(Camera.from_pose(*centre_pose), station)[0])
        axis = 'y' if r['axis'] == 'y' else 'x'
        rng = '%s %.3f..%.3f' % (axis, min(ok), max(ok)) if ok else 'none'
        advice[station] = (ok, n_centre, len(group))
        if n_centre < len(group):   # two shots from the lane centre, half a row apart
            half = 0.5 * (max(f[3] if r['axis'] == 'y' else f[4] for f in group) - min(f[3] if r['axis'] == 'y' else f[4] for f in group))
            seen = set()
            for d in (-half / 2, half / 2):
                pose = (along + d, r['centre'], yaw) if r['axis'] == 'y' else (r['centre'], along + d, yaw)
                seen |= set(expected_people(Camera.from_pose(*pose), station)[0])
            print('stations: %-8s two shots from the lane centre at %s %.3f / %.3f see %d/%d in full'
                  % (station, 'x' if axis == 'y' else 'y', along - half / 2, along + half / 2, len(seen), len(group)))
        print('stations: %-8s %d figures, robot %s=%.3f facing %4.0f deg: lane centre %s=%.3f sees %d/%d; whole group from %s'
              % (station, len(group), 'x' if axis == 'y' else 'y', along, math.degrees(yaw), axis, r['centre'],
                 n_centre, len(group), rng))
    return advice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=os.path.join(REPO, 'runs', 'p1'))
    ap.add_argument('--log', default=os.path.join(REPO, 'runs', 'p1_all.log'))
    ap.add_argument('--out', default=os.path.join(REPO, 'runs', 'p4', 'offline'))
    ap.add_argument('--stages', default='geometry,pipeline,roi,lights,matcher,stations')
    a = ap.parse_args()
    stages = a.stages.split(',')
    truth_poses, cycle = p1_log_truth(a.log)
    from sc_vision.core import VisionCore
    t0 = time.monotonic()
    core = VisionCore(out_root=a.out)
    print('engines loaded in %.1f s (YOLO %s on %s, matcher %s)' % (time.monotonic() - t0, core.people_engine.backend,
                                                                     core.people_engine.device, core.people_engine.matcher_kind))
    if os.path.isdir(a.out):
        for sub in ('images', 'raw'):
            d = os.path.join(a.out, sub)
            for f in os.listdir(d) if os.path.isdir(d) else []:
                os.remove(os.path.join(d, f))
        for f in ('terminal.log', 'records.jsonl', 'summary.txt', 'summary.json'):
            if os.path.exists(os.path.join(a.out, f)):
                os.remove(os.path.join(a.out, f))
    if 'geometry' in stages:
        stage_geometry(a.images, core.people_engine, core.plate_engine, core.traffic)
    if 'pipeline' in stages:
        timing, _ = stage_pipeline(a.images, a.out, core, truth_poses)
    if 'roi' in stages:
        stage_roi(a.images, a.out + '_roi', core)
        stage_guard(a.images, a.out + '_guard', core)
    if 'lights' in stages:
        stage_lights(a.images, core.traffic, cycle)
    if 'matcher' in stages:
        stage_matcher(a.images, core.people_engine)
    if 'stations' in stages:
        stage_stations()
    if 'pipeline' in stages:
        contact_sheet(os.path.join(a.out, 'images'), os.path.join(a.out, 'sheet.jpg'))
    # light_state message (light_watch window: upper half since phase 3, upper third before) on
    # every render: at the stop lines the true state, elsewhere 'none' or the true colour of a
    # light that is in view (never a wrong colour)
    for roi in (0.5, 1.0 / 3):
        msgs = {name: core.light_state_message(cv2.imread(os.path.join(a.images, 'pose_%s.png' % name)), roi) for name in POSES}
        good = all(msgs[k].split()[0] == truth_poses.get(k, {}).get(LIGHT_OF[k]) if k in LIGHT_OF
                   else msgs[k].split()[0] in {'none'} | set(truth_poses.get(k, {}).values()) for k in POSES)
        check('/vision/light_state on the 9 renders, roi %.2f' % roi, good, ', '.join('%s=%s' % (k, msgs[k]) for k in POSES))
    # per-frame engine timing
    pe, oc, te = core.people_engine, core.plate_engine, core.traffic
    rows = []
    for name in POSES:
        img = cv2.imread(os.path.join(a.images, 'pose_%s.png' % name))
        if img is None:
            continue
        r = pe.infer(img)
        rows.append(('people', r['detector_wall_s'], r['processing_wall_s'] - r['detector_wall_s'], len(r['detections'])))
        if name.startswith('car_'):
            from sc_vision.core import VisionCore
            cam = Camera.from_pose(*POSES[name])
            roi = VisionCore._plate_roi(img.shape, VisionCore._plate_target(img.shape, cam, int(name[4:])))
            rows.append(('plate', oc.infer(img)['processing_wall_s'], 0, 0))
            rows.append(('plate_roi', oc.infer(img, roi=roi)['processing_wall_s'], 0, 0))
        rows.append(('light', te.infer(img)['processing_wall_s'], 0, 0))
    for kind in ('people', 'plate', 'plate_roi', 'light'):
        sel = [r for r in rows if r[0] == kind]
        if sel:
            if kind == 'people':
                print('timing %-6s YOLO %.1f ms + reference matching %.0f ms per frame (%d frames, %.1f boxes, all boxes classified)' % (
                    kind, 1e3 * np.mean([r[1] for r in sel]), 1e3 * np.mean([r[2] for r in sel]), len(sel), np.mean([r[3] for r in sel])))
            else:
                print('timing %-6s %.1f ms per frame (%d frames)' % (kind, 1e3 * np.mean([r[1] for r in sel]), len(sel)))
    n_ok = sum(r[1] for r in results)
    print('RESULT %d/%d checks passed' % (n_ok, len(results)))
    return 0 if n_ok == len(results) else 1


if __name__ == '__main__':
    sys.exit(main())
