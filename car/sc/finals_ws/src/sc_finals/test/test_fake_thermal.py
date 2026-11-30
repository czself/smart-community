"""The fake thermal camera (backends/fake_thermal.py) at the LSM8062's 80 x 62 and the P2 Pro's 256 x 192, the
hot spot / floor settings of the thermal task on both, and the fake robot's synthetic pictures (tools/fake_scenes.py)."""
import os
import sys

import numpy as np
import pytest

from sc_finals import tasks as T
from sc_finals.backends import fake_thermal as F
from sc_finals.types import Frame, Point
from sc_finals.vision.thermal import hotspots, parse_p2pro

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
MISSION = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'mission.yaml')


def tower(shape, **extra):
    return Point('D_tower', 'station', (0, 0, 0), ['thermal'],
                 dict({'building': 'D', 'floors': 4, 'building_rows': list(F.tower_rows(shape))}, **extra))


def run(temps, point):
    return T.run('thermal', [Frame(t, k, 'thermal') for k, t in enumerate(temps)], point)


def test_frame_sizes_and_the_placeholder_rows():
    rng = np.random.default_rng(1)
    assert F.SHAPE == (62, 80) and F.tower_rows() == (6, 56) and F.tower_rows(F.P2PRO) == (19, 173)
    assert F.tower_temps(rng).shape == (62, 80) and F.room_temps(rng).dtype == np.float32
    assert F.tower_temps(rng, shape=F.P2PRO).shape == (192, 256)
    with pytest.raises(ValueError):
        F.tower_temps(rng, floor=5)                                        # the sandbox D tower has 4 floors


def test_p2pro_raw_frames_still_decode():
    temps = F.tower_temps(np.random.default_rng(2), floor=2, shape=F.P2PRO)
    raw = F.encode(temps)
    assert raw.shape == (384, 256, 2) and raw.dtype == np.uint8
    gray, back = parse_p2pro(raw)
    assert gray.shape == (192, 256) and np.abs(back - temps).max() < 1 / 64 + 1e-4
    with pytest.raises(ValueError):
        F.encode(F.tower_temps(np.random.default_rng(2)))                  # 62 x 80 is not a P2 Pro frame


@pytest.mark.parametrize('shape', [F.SHAPE, F.P2PRO])
def test_every_floor_on_both_sizes(shape):
    rng = np.random.default_rng(3)
    for floor in (1, 2, 3, 4):
        for blur in (0.0, 0.8):                                            # a small sensor smears a small heater
            r = run([F.tower_temps(rng, floor, shape=shape, blur=blur) for _ in range(3)], tower(shape))
            assert r.facts == {'building': 'D', 'floor': floor} and len(r.marks) == 1, (shape, floor, blur)
    assert run([F.room_temps(rng, shape)], tower(shape)).facts['floor'] is None


def test_small_frames_ignore_single_hot_pixels():
    rng = np.random.default_rng(4)
    t = F.room_temps(rng)
    t[30, 40] = 60.0                                                       # one pixel: noise or a reflection
    assert run([t], tower(F.SHAPE)).facts['floor'] is None
    t[30:32, 40:42] = 60.0                                                 # 2 x 2: a heater far away
    assert run([t], tower(F.SHAPE)).facts['floor'] == 3
    assert run([t], tower(F.SHAPE, hot_min_area=6)).facts['floor'] is None
    warm = F.room_temps(rng)
    warm[29:33, 38:42] += 6.0                                              # only 6 degrees above the room
    assert run([warm], tower(F.SHAPE)).facts['floor'] is None
    assert run([warm], tower(F.SHAPE, hot_delta=4.0)).facts['floor'] == 3
    assert len(hotspots(warm, delta_c=4.0, min_area=2)) == 1


def test_the_offline_robot_shows_the_scenes():
    pytest.importorskip('yaml')
    from fake_scenes import Scenes
    from sc_finals.backends.fake import FakeRobot
    from sc_finals.plan import load
    mission = load(MISSION)
    assert mission.points['D_tower'].params['building_rows'] == [6, 56]
    assert mission.points['D_tower'].params['floors'] == 4             # the sandbox D tower: 4 floors, a heater each

    class Few(Scenes):                       # only what this test looks at: no recognisers needed
        def _make(self, p):
            return np.full((self.H, self.W, 3), 50, np.uint8), {}
    robot = FakeRobot(mission, scenes=Few(mission, 640, 480, 1, thermal_floor=4))
    robot.set_start(mission.start)
    assert robot.goto(mission.points['D_tower'].pose, name='D_tower')
    th = robot.frames('thermal', 2)
    assert len(th) == 2 and th[0].image.shape == (62, 80) and th[0].meta == {}
    assert T.run('thermal', th, mission.points['D_tower']).facts['floor'] == 4
    assert robot.goto(mission.points['light_1'].pose, name='light_1')
    colour = robot.frames('color', 1)[0]
    assert colour.image.shape == (480, 640, 3) and 'light' not in colour.meta
