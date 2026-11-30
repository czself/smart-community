"""Offline robot for testing the mission flow without ROS, pictures or a field.

Virtual clock (nothing really waits); driving takes distance x path_factor / speed
plus turning time; traffic lights cycle red 10 s -> green 15 s -> yellow 3 s (rules
p25), each light with its own phase; frames are blank pictures whose meta carries
the light state at that moment and the ground truth of the point the robot is at, or, with
`scenes` (tools/fake_scenes.py), synthetic pictures for the real recognisers (thermal: fake
temperature frames, 62 x 80 by default; the mono camera's frames are colour frames like the Dabai's, none with
mono=False). `violations` lists every departure from a light that
was not green at that moment; `trail` every stop (name, yaw). At the branch point the robot sees the first place of
the no-entry sign looking the point's way and the second one turned to params yaw_2: there the truth and the scene of
'<point>@2' (view_key()); likewise a station with params views turned to its k-th yaw: '<point>@<k + 1>'.
"""
import math

import numpy as np

from ..types import Frame

CYCLE = (('red', 10.0), ('green', 15.0), ('yellow', 3.0))
PERIOD = sum(d for _, d in CYCLE)


def light_at(t, phase=0.0):
    x = (t + phase) % PERIOD
    for state, d in CYCLE:
        if x < d:
            return state
        x -= d
    return CYCLE[-1][0]


class FakeRobot:
    # DWAPlannerROS parameters as the race sets them (screen.NAV_DEFAULTS and the vendor's), for set_dwa
    DWA_DEFAULTS = {'max_vel_x': 0.3, 'min_vel_x': -0.15, 'max_vel_theta': 1.2, 'min_vel_theta': 0.6, 'acc_lim_x': 2.0,
                    'acc_lim_theta': 5.0, 'xy_goal_tolerance': 0.07, 'yaw_goal_tolerance': 0.1, 'sim_time': 1.0,
                    'path_distance_bias': 90.0, 'goal_distance_bias': 24.0, 'occdist_scale': 0.3, 'twirling_scale': 0.0,
                    'forward_point_distance': 0.325}

    def __init__(self, mission, truth=None, slow=1.0, phases=None, frame_dt=0.1, turn_rad_s=0.5, fail_at=(), crash_at=(),
                 scenes=None, mono=True):
        self.mission, self.truth, self.slow, self.scenes, self.mono = mission, truth or {}, slow, scenes, mono
        self.phases, self.frame_dt, self.turn_rad_s = phases or {}, frame_dt, turn_rad_s
        self.fail_at = set(fail_at)            # points that goto() never reaches (stuck robot)
        self.crash_at = set(crash_at)          # goto() raises here: the team stops the round (rescue)
        self.t, self.p, self.at = 0.0, (0.0, 0.0, 0.0), None
        self.log, self.violations, self.trail = [], [], []
        self.exposure = None                   # the colour exposure set last (set_color_exposure), None: never set
        self.dwa = dict(self.DWA_DEFAULTS)     # the DWA parameters in use (set_dwa)

    # ------------------------------------------------------------------ clock
    def now(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, s)

    def wait_start(self):
        self.log.append((self.t, 'start', None))

    def shutdown(self):
        pass

    # ------------------------------------------------------------------ motion
    def set_start(self, pose):
        self.p, self.at = tuple(pose), None

    def pose(self):
        return self.p

    def odom_pose(self):
        """The pose as the odometry has it (RosRobot.odom_pose): the fake's odometry is the map, exact."""
        return self.p

    def light_state(self, name):
        return light_at(self.t, self.phases.get(name, 0.0))

    def goto(self, pose, timeout_s=60.0, name=None, early=None):
        """Drive there in the time the plan's pace takes (early, a via passed through: the same, the fake car
        has no stop and start to save)."""
        here = self.mission.points.get(self.at) if self.at else None
        if here is not None and here.kind == 'light':
            state = self.light_state(here.name)
            if state != 'green':
                self.violations.append((round(self.t, 2), here.name, state))
        d = math.hypot(pose[0] - self.p[0], pose[1] - self.p[1]) * self.mission.path_factor
        turn = abs((pose[2] - self.p[2] + math.pi) % (2 * math.pi) - math.pi)
        need = d / (self.mission.speed_mps * self.slow) + turn / self.turn_rad_s
        if name in self.crash_at:
            raise RuntimeError('rescue at %s' % name)
        if name in self.fail_at:
            self.t += timeout_s
            self.log.append((self.t, 'stuck', name))
            return False
        self.t += need
        self.p, self.at = tuple(pose), name
        self.log.append((self.t, 'at', name))
        self.trail.append((name, self.p[2]))
        return True

    def set_dwa(self, values):
        """DWAPlannerROS parameters, as RosRobot.set_dwa: the previous values of these keys back; logged as
        (t, 'nav', values). The fake car drives the same with any of them."""
        old = {k: self.dwa[k] for k in values}
        self.dwa.update(values)
        self.log.append((self.t, 'nav', dict(values)))
        return old

    def view_key(self):
        """The point the camera shows: '<branch point>@2' when turned there to params yaw_2; at a station with params
        views '<point>@<k + 1>' turned to its k-th yaw (the nearest of its pose's and those); else the point."""
        b, point = self.mission.branch, self.mission.points.get(self.at) if self.at else None
        if point is not None and point.params.get('views'):
            yaws = [point.pose[2]] + [float(y) for y in point.params['views']]
            k = min(range(len(yaws)), key=lambda i: abs((self.p[2] - yaws[i] + math.pi) % (2 * math.pi) - math.pi))
            return self.at if k == 0 else '%s@%d' % (self.at, k + 1)
        if b is None or point is None or point.name != b.point or 'yaw_2' not in point.params:
            return self.at
        d1 = abs((self.p[2] - point.pose[2] + math.pi) % (2 * math.pi) - math.pi)
        d2 = abs((self.p[2] - point.params['yaw_2'] + math.pi) % (2 * math.pi) - math.pi)
        return self.at + '@2' if d2 < d1 else self.at

    def stop(self):
        pass

    # ------------------------------------------------------------------ cameras
    def set_color_exposure(self, value, gain=0):
        """The Dabai's colour exposure (0 auto, 1-5000 fixed), as RosRobot.set_color_exposure: at once here, logged
        as (t, 'exposure', value); the colour frames carry it in meta exposure."""
        self.exposure = value
        self.log.append((self.t, 'exposure', value))
        return True

    def frames(self, source='color', n=1):
        """source 'color' (the Dabai), 'mono' (colour frames too, meta camera 'mono'; none with mono=False) or
        'thermal'."""
        if source == 'mono':
            got = self._frames('color', n) if self.mono else []
            return [Frame(f.image, f.stamp, f.source, dict({k: v for k, v in f.meta.items() if k != 'exposure'},
                                                           camera='mono')) for f in got]
        return self._frames(source, n)

    def _frames(self, source, n):
        out = []
        point = self.mission.points.get(self.at) if self.at else None
        key = self.view_key()
        for _ in range(n):
            self.t += self.frame_dt
            light = self.light_state(point.name) if point is not None and point.kind == 'light' else None
            if self.scenes is not None:
                if source == 'thermal':
                    img = self.scenes.thermal(self.at)
                else:
                    img = self.scenes.colour(key, light)
                out.append(Frame(img, self.t, source, {} if source == 'thermal' or self.exposure is None
                                 else {'exposure': self.exposure}))
                continue
            meta = {'truth': self.truth.get(key, {})}
            if light is not None:
                meta['light'] = light
            if source != 'thermal' and self.exposure is not None:
                meta['exposure'] = self.exposure
            img = np.full((62, 80), 24.0, np.float32) if source == 'thermal' else np.full((480, 640, 3), 90, np.uint8)
            out.append(Frame(img, self.t, source, meta))
        return out
