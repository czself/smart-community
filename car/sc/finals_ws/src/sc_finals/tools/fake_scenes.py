"""What the fake robot's cameras see at each point of config/mission.yaml, and the right answers there.

Used by scripts/fake_nav.py (ROS1 desktop test) and tools/offline_run.py --synth, where the real recognisers
run on these pictures. Colour pictures are the scenes of tools/bench.py: a street block with figures and
e-bikes, the e-bike parking row, a car with its plate, the thermo-hygrometer next to the electricity meter, a
building with flame stickers and its roof name plate, four bins with lids and stickers (in a random order), the
no-straight sign,
the traffic light in a given state, elsewhere an empty room. Thermal: temperature frames of
thermal_shape (default 62 x 80, the LSM8062; (192, 256) for the P2 Pro) from backends/fake_thermal.py,
the D tower with its hot floor at a 'thermal' station.
truth[point][task] holds the facts the task should return there. The no-entry sign (`sign`): 'ahead' (or True) at
its first place, seen from the branch point looking its own way; 'side' (or False) at the second place, seen from
there turned to params yaw_2 (picture and truth '<point>@2'); 'none': at neither (tests the fallback).
A parking station with params views (the row seen from one spot turned to several yaws) gets a row wider than one
picture (parking_views): its own picture and one per yaw of views ('<point>@2', '@3', ...); the truth is the whole row.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
PKG = os.path.dirname(HERE)
sys.path[:0] = [p for p in (HERE, os.path.join(PKG, 'test'), os.path.join(PKG, 'src')) if p not in sys.path]

import bench  # noqa: E402
from sc_finals.backends import fake_thermal  # noqa: E402

PLATES = {1: '苏A·B8Q62', 2: '豫A·3C77D', 3: '豫B·6M2K7'}     # ones RapidOCR reads in bench's plate font at 1280 x 720
BUILDINGS = {'楼宇A': '锦绣大厦', '楼宇B': '晨光大厦', '楼宇C': '星辰大厦'}     # roof plate per configured building
STREET_BIKES = {'A': (2, 1), 'B': (1, 0)}                                     # bikes parked in the block, fallen of them
PARKING = (7, 2)                                                               # bikes in the parking area, fallen


def parking_views(W, H, rng, yaws, n=PARKING[0], fallen=PARKING[1], hfov=86.0, inside=12.0):
    """The parking row seen from one spot turned to each of yaws (radians: the station's pose, then its params views):
    n bikes (fallen of them lying, heads to the camera) in one row on a cylinder around the camera, the row's end bikes
    `inside` deg within the outer sides of the outermost pictures, so that no one picture holds all of it (when the
    yaws are apart enough); each picture the pinhole view (hfov) of the cylinder at its yaw, so a bike has the same
    bearing in all of them. Returns ([BGR image per yaw], (normal, fallen))."""
    import cv2
    import bikes_data
    f = (W / 2.0) / math.tan(math.radians(hfov) / 2.0)
    degs = [math.degrees(y) for y in yaws]
    left, right, pad = max(degs) + hfov / 2.0, min(degs) - hfov / 2.0, 4.0
    res = bikes_data.default_assets()
    canvas, horizon = bikes_data.mat(int(math.ceil(f * math.radians(left - right + 2 * pad))), H, rng, res.backgrounds)
    ground = H - horizon
    states = [True] * fallen + [False] * (n - fallen)
    rng.shuffle(states)
    y0 = horizon + ground * rng.uniform(0.45, 0.7)
    objs = []
    for k, down in enumerate(states):
        bearing = (left - inside) + ((right + inside) - (left - inside)) * k / max(1, n - 1)
        fx, fy = f * math.radians(left + pad - bearing), y0 + rng.normal(0, 0.02 * ground)
        pool = res.profiles if down else res.cutouts
        cut = None if not pool or rng.random() < 0.18 else pool[int(rng.integers(len(pool)))]
        length = W * (0.07 + 0.28 * (fy - horizon) / max(1, ground)) * rng.uniform(0.85, 1.0)
        rgba = bikes_data.bike_instance(cut, down, length, rng, front=True)
        objs.append((fy, rgba, int(fx - rgba.shape[1] / 2), int(fy - rgba.shape[0]), down))
    for _, rgba, x, y, down in sorted(objs, key=lambda o: o[0]):          # far first: near ones hide them
        bikes_data._shadow(canvas, rgba, x, y, down, rng)
        bikes_data._paste(canvas, rgba, x, y)
    canvas = bikes_data.finish(canvas, rng)
    alpha = np.arctan((np.arange(W, dtype=np.float64) - W / 2.0) / f)       # right of the middle: positive
    rows = np.arange(H, dtype=np.float64)[:, None] - H / 2.0
    out = []
    for d in degs:
        map_x = np.tile(f * np.radians(left + pad - (d - np.degrees(alpha))), (H, 1)).astype(np.float32)
        map_y = (H / 2.0 + rows * np.cos(alpha)[None, :]).astype(np.float32)
        out.append(cv2.remap(canvas, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return out, (n - fallen, fallen)


class Scenes:
    def __init__(self, mission, W=1280, H=720, seed=7, sign=True, thermal_floor=2, thermal_shape=fake_thermal.SHAPE):
        self.mission, self.W, self.H, self.floor, self.seed = mission, W, H, thermal_floor, seed
        self.sign = {True: 'ahead', False: 'side'}.get(sign, sign)
        if self.sign not in ('ahead', 'side', 'none'):
            raise ValueError("sign: 'ahead', 'side' or 'none' expected, got %r" % (sign,))
        self.thermal_shape = tuple(thermal_shape)
        self.rng = np.random.default_rng(seed)
        self.pictures, self.truth = {}, {}
        # a building whose name another point reads (params names) has its roof plate cut off at its own point, as on
        # the mat (11-14): its name is only on that other point's picture, at the configured box
        self.named_at = {f for p in mission.points.values() for f in (p.params.get('names') or {})}
        for name, p in mission.points.items():
            if p.kind == 'station':
                self.pictures[name], self.truth[name] = self._make(p)
        b = mission.branch
        if b is not None and 'yaw_2' in mission.points[b.point].params:      # turned to the second place of the sign
            seen = self.sign == 'side'
            rng = np.random.default_rng([seed, 2])    # its own stream: points added to the mission shift no sign picture
            self.pictures[b.point + '@2'] = bench.sign_scene(W, H, rng)[0] if seen else bench._room(W, H, rng)
            self.truth[b.point + '@2'] = {'noentry': {'present': seen}}

    def _make(self, p):
        W, H, rng, prm = self.W, self.H, self.rng, p.params
        truth = {}
        tasks = [t for t in p.tasks if t != 'thermal']
        if 'people' in tasks:
            n, down = STREET_BIKES.get(prm.get('street'), (1, 0))
            img, t = bench.street_scene(W, H, rng, bikes=n, fallen=down)
            truth['people'] = {'street': prm['street'], 'total': t['total'], 'non_community': t['non_community']}
            if 'bikes' in tasks:
                truth['bikes'] = {'street': prm['street'], 'illegal': t['illegal']}
        elif tasks == ['bikes']:
            img, (normal, down) = bench.parking_scene(W, H, rng, *PARKING)
            if prm.get('views'):         # own stream: the pictures of the points after it as without views
                imgs, (normal, down) = parking_views(W, H, np.random.default_rng([self.seed, 3]),
                                                     [p.pose[2]] + [float(y) for y in prm['views']])
                img = imgs[0]
                self.pictures.update(('%s@%d' % (p.name, k), im) for k, im in enumerate(imgs[1:], 2))
            truth['bikes'] = {'area': 'parking', 'normal': normal, 'fallen': down}
        elif 'plate' in tasks:
            text = PLATES.get(prm.get('slot'), PLATES[1])
            img, plate, _ = bench.plate_scene(W, H, rng, text)
            truth['plate'] = {'slot': prm.get('slot'), 'plate': plate}
        elif tasks[:2] == ['gauge', 'meter']:
            g, (temp, hum) = bench.gauge_scene(W // 2, H, rng)
            m, reading = bench.meter_scene(W - W // 2, H, rng)
            img = np.hstack([g, m])
            truth['gauge'], truth['meter'] = {'temperature': temp, 'humidity': hum}, {'reading': reading}
        elif 'fire' in tasks:            # only this building: the station's default roi would also catch a neighbour
            name = BUILDINGS.get(prm.get('building'), prm.get('building', '楼宇'))
            full, n, roi = bench.fire_scene(W, H, rng, name=None if p.name in self.named_at else name)
            x1, y1, x2, y2 = int(roi[0] * W), int(roi[1] * H), int(roi[2] * W), int(roi[3] * H)
            img = np.full_like(full, 60)
            img[y1:y2, x1:x2] = full[y1:y2, x1:x2]
            truth['fire'] = {'building': name, 'count': n}
        elif 'garbage' in tasks:         # the order of the bins is random every round (training 2026-11-09)
            order = [bench.GARBAGE[i] for i in rng.permutation(len(bench.GARBAGE))]
            img, _, items, lids = bench.garbage_scene(W, H, rng, order)
            truth['garbage'] = {'bins': [{'bin': b, 'open': o, 'item': i} for (b, _), i, o in zip(order, items, lids)]}
        elif 'noentry' in tasks and self.sign == 'ahead':
            img = bench.sign_scene(W, H, rng)[0]
            truth['noentry'] = {'present': True}
        else:
            img = bench._room(W, H, rng)
            if 'noentry' in tasks:
                truth['noentry'] = {'present': False}
        if 'thermal' in p.tasks:
            truth['thermal'] = {'building': prm.get('building', 'D'), 'floor': self.floor}
        for fire, box in (prm.get('names') or {}).items():      # the roof plates of buildings read from here
            b = self.mission.points[fire].params.get('building', '楼宇')
            img = bench.name_plate(img, box, BUILDINGS.get(b, b))
        return img, truth

    def colour(self, name, light=None):
        """BGR picture at point `name` (None: between points); light: the lamp lit at a light point."""
        p = self.mission.points.get(name) if name else None
        if p is not None and p.kind == 'light':
            key = (name, light or 'red')
            if key not in self.pictures:
                self.pictures[key] = bench.light_scene(self.W, self.H, self.rng, light or 'red')[0]
            return self.pictures[key]
        if name not in self.pictures:
            self.pictures[name] = bench._room(self.W, self.H, self.rng)
        return self.pictures[name]

    def thermal(self, name):
        """Temperatures (thermal_shape, deg C) at point `name`: the D tower with its hot floor at a thermal
        station, else the room."""
        p = self.mission.points.get(name) if name else None
        if p is not None and 'thermal' in p.tasks:
            floors = int(p.params.get('floors', 4))
            rows = p.params.get('building_rows') or fake_thermal.tower_rows(self.thermal_shape)
            return fake_thermal.tower_temps(self.rng, self.floor, floors, self.thermal_shape, rows)
        return fake_thermal.room_temps(self.rng, self.thermal_shape)
