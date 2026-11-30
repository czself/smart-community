"""One round of the finals: start signal -> lights -> stations -> route choice -> parking.

The robot backend (backends/fake.py offline, backends/ros1.py on the car) provides
now / sleep / wait_start / set_start / goto / stop / pose / frames. Before every
point the remaining route is re-estimated (budget.py) and low-value stations are
skipped when it no longer fits into the round; lights and parking are never skipped.
A light is passed only after `light_need` consecutive green frames (yellow counts as
red); a light never recognised is left after `light_max_wait_s`. Every task result is
printed and saved at once (results after the 5-minute mark do not count), the
cross-street totals as soon as they are complete. progress.json in the run directory
lets a rescued robot (put back at the start) resume without redoing finished stations.
With a referee machine (judge.Judge) every station's results and the cross-street totals are also uploaded
(judge.Feed: the referee tasks, sub_ids and pictures); the upload outcomes are printed between stations and
the last uploads are waited for once the round is over.
A station's colour pictures come from the Dabai (frames('color')), or with params `camera: mono` from the
team's mono camera (frames('mono')), and from the Dabai after all when the mono gives none: with params `dabai` (yaw:
the Dabai's view, and params for it, e.g. its plate_xy) the car first turns there, once a visit, and the station's
tasks read those pictures with those params (11-19: the mono on the car's right reads car_2 / car_3 from the lane,
where the Dabai looks along it). They are taken rest_s
after move_base said reached (or turned the car there): the car may still be turning then (user 11-17).
A row of bikes wider than one picture (bike_park: 79-81.5 deg of the Dabai's 86; user 11-20 17:5x:
"再拍一张后去重") is seen from one stop turned on the spot: params views (yaws, radians) after the station's own pose,
one move_base goal each at the same xy (look_around), the pictures of all the views one look of the bikes task (frame
meta view, view_yaw, view_xy: the car's heading and centre, AMCL's at the first view plus the turn and drift the
odometry measured since; tasks._bikes_views counts each bike once by its bearing, with params views_depth from the
car's centre).
The no-entry sign stands at one of two places and must be seen before the junction (rules p8, training
2026-11-09): find_sign() looks the branch point's own way first and, not seeing it, turns on the spot to params
yaw_2 to look at the second place; sign_tries rounds of both. Seen at the first place -> branch.present, at the
second -> branch.absent; at neither: the place with a faint hint (a no-straight sign off the lane, a plain red ring),
else branch.unseen, said on the terminal with the risk of the wrong route.
One target may be seen from several points. All points whose params name the same street look at that street (e.g.
from both sides: the figures stand back to back): its total waits for every one of them, or until it is clear one
will not come (skipped, not reached, on the other route), and the looks are merged (sentences.merge_people). A
building's name may be read at another point (that point's params names: {fire point: the building's box there},
a station or a light): the fire result is kept back until that point was there (before or after the flames were
counted), then said and sent once, with the name read there, else its own plate's, else the spare name params
building, said so. The kept-back results and the names read are in progress.json too (images in held/).
A station's results are put out (terminal line, picture, referee) only once its look recognised everything the station
needs, steadily (confirm.py; user 11-16): an incomplete or unsteady look is looked at again, a target cut by the
picture first turned to (once, the same xy, one more move_base goal: no /cmd_vel at a station); at most `looks`
looks or the station's look_s (default work_s), never past the round's deadline. Then the best look is put out and
the terminal says what was not confirmed. Only confirm.WAIT_TASKS are looked at again (user 11-16: "两种结合"); the
counts (people, bikes) stand with the first look, and the roof names a station reads (params names) are looked at
again until read with name_min_conf.
The counts (BACKGROUND_TASKS: people, bikes) are recognised in the background (user 11-17: "改"): the car takes the
station's pictures and drives on, one worker thread recognises them meanwhile (Background: oldest first, at a lower CPU
priority, and not while the main thread recognises a station's own work), and the main thread puts them out once it
got somewhere else (collect(): after each goto, while waiting at a light) and, after parking, waits for the last ones
(at most drain_max_s). The roof names such a station reads are still waited for there. The budget plans such a station
at its pictures (stop_s). progress.json counts a station as done only once its counts are out. background='defer'
(offline, tests): the same, recognised in the main thread at the next collect(); 'off': recognised at the station.
background_tasks='all' (finals_node's default since 11-19, user: "改"; the car stood 30 s a round for plates, bins,
flames, the meter and names): every station's work and the roof names it reads (NAMES_JOB) go to the background the
same way, the car only takes the pictures. Nothing is looked at again (an unsure result is put out as it is, the
terminal says so); a fire result still waits for its building's name, whichever is recognised first. The no-entry
sign (FOREGROUND_TASKS) is still recognised at the junction: the route is chosen by it there.
The Dabai's colour exposure (Exposure; user 11-19: "按站切曝光"): a point's params exposure (0 auto, 1-5000 fixed)
for its own pictures, the round's (finals_node color_exposure) for the others. Before each goal the next point that
takes pictures is looked up and its exposure asked for, so the switch runs while the car drives there (exposure_thread
on the car); its colour pictures wait for it at most exposure_wait_s; the first point's is set before the start. 'counts' (the
default here: offline tools, tests) is the 11-17 split.
"""
import collections
import contextlib
import json
import math
import os
import queue
import re
import threading
import time
from dataclasses import replace

from . import confirm as C, framing as FR, report, sentences as S, tasks as T
from .budget import Budget, Step, travel_s
from .judge import Feed, news_line
from .types import Frame, Mark, Result

CAMERAS = {'color': '彩色', 'mono': '单目', 'thermal': '红外'}      # frames() sources, as the log names them
VIEW_PARAMS = ('roi', 'plate_xy', 'plate_tol', 'names', 'min_height')  # where things are in a camera's picture
BACKGROUND_TASKS = ('people', 'bikes')     # recognised while the car drives on (user 11-17)
# what a station of counts costs the car then: its pictures (11-17 00:34 on the car, recognising at the station: the
# street stations stayed 4.9-12.5 s, bike_park 0.7 s)
BACKGROUND_STOP_S = 1.0
# which station work the background recognises: 'counts' BACKGROUND_TASKS (11-17); 'all' everything a station does,
# its roof names too (user 11-19: "改"; the car stood 30 s a round for plates, bins, flames, the meter and names)
BACKGROUND_SETS = ('counts', 'all')
FOREGROUND_TASKS = ('noentry',)   # never in the background: the route is chosen by it there and then
NAMES_JOB = 'names'          # a background job reading a station's roof names (its params names: those still wanted)
# a further view of a station (params views): one more in-place turn of about 22 deg, the car at rest, its pictures
# (bikepark_1120/README.md: about 3 s on the car)
VIEW_STOP_S = 3.0


def stop_s(point, background=True, tasks='counts'):
    """How long the car stays at a point, as the budget plans it: its work_s; with the counts in the background, a
    station whose tasks are all counts and that reads no roof names (params names) only takes its pictures; with
    tasks='all' in the background, every station but those of FOREGROUND_TASKS (the junction) only takes its pictures.
    Each further view (params views) adds VIEW_STOP_S."""
    more = VIEW_STOP_S * len(point.params.get('views') or ())
    if background and point.kind == 'station' and point.tasks and (
            (tasks == 'all' and not any(t in FOREGROUND_TASKS for t in point.tasks)) or (
            not point.params.get('names') and all(t in BACKGROUND_TASKS for t in point.tasks))):
        return min(point.work_s, BACKGROUND_STOP_S) + more
    return point.work_s + more


class Background:
    """The counts of the stations, recognised while the car drives on. put() queues the tasks of one look with its
    frames; threaded, one worker thread recognises the jobs in order at nice +10 (the navigation first; the engines it
    loads, and their threads, are its own) and only while no foreground() is open (the main thread recognising what
    the car waits for at a station gets the CPU). collect() hands the finished jobs back, oldest first, as
    (point, [(task, Result)], hfov); with wait_s it waits up to that long (real seconds) for all of them. Not
    threaded (offline, tests): the jobs are recognised at collect(), in the caller's thread. pending: the names of the
    points whose jobs are not collected yet."""

    def __init__(self, recognise, threaded=True):
        self.recognise, self.threaded = recognise, threaded
        self.idle, self.depth = threading.Event(), 0
        self.idle.set()
        self.todo, self.finished, self.deferred = queue.Queue(), queue.Queue(), []
        self.waiting = collections.Counter()               # point name -> jobs put and not collected
        if threaded:
            threading.Thread(target=self._work, name='sc_counts', daemon=True).start()

    @property
    def pending(self):
        return {n for n, k in self.waiting.items() if k > 0}

    def put(self, point, tasks, frames, hfov):
        self.waiting[point.name] += 1
        job = (point, list(tasks), frames, hfov)
        if self.threaded:
            self.todo.put(job)
        else:
            self.deferred.append(job)

    def _run(self, job):
        point, tasks, frames, hfov = job
        try:
            return point, [(t, self.recognise(t, frames, point)) for t in tasks], hfov
        except Exception as e:                                   # never lose a job: its tasks as errors
            return point, [(t, Result(t, point.name, frame=frames[0] if frames else None,
                                      error='%s: %s' % (type(e).__name__, e))) for t in tasks], hfov

    def _work(self):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except (AttributeError, OSError):                        # not Linux: the normal priority
            pass
        while True:
            job = self.todo.get()
            self.idle.wait()
            self.finished.put(self._run(job))

    @contextlib.contextmanager
    def foreground(self):
        """While open the worker starts no new job (one already running goes on)."""
        self.depth += 1
        self.idle.clear()
        try:
            yield
        finally:
            self.depth -= 1
            if not self.depth:
                self.idle.set()

    def collect(self, wait_s=0.0):
        if not self.threaded:
            out, self.deferred = [self._run(j) for j in self.deferred], []
        else:
            out, end = [], time.monotonic() + wait_s
            while sum(self.waiting.values()) > len(out):
                left = end - time.monotonic()
                try:
                    out.append(self.finished.get(timeout=left) if left > 0 else self.finished.get_nowait())
                except queue.Empty:
                    break
        for point, _, _ in out:
            self.waiting[point.name] -= 1
        return out


class Exposure:
    """The Dabai colour camera's exposure, switched while the car drives (user 11-19: "按站切曝光"). request(value)
    (0 auto, 1-5000 fixed, 0.1 ms) hands the value to one worker thread that calls apply(value) (the robot's
    set_color_exposure: backends/color_exposure.py; on the car 0.3 s to auto, about 5.6 s to a fixed value) and returns
    at once; the latest value asked for wins, the one asked for last is not set again. ready(value, timeout_s, label)
    waits until value is in use (True), or its switch failed (failed: that value) or is late (False); waited: real
    seconds waited per label. Not threaded (offline, tests): applied at request(), in the caller's thread."""

    def __init__(self, apply, threaded=True):
        self.apply, self.threaded = apply, threaded
        self.cond = threading.Condition()
        self.target = self.current = self.failed = None
        self.pending = False
        self.waited = collections.defaultdict(float)
        if threaded:
            threading.Thread(target=self._work, name='sc_exposure', daemon=True).start()

    def request(self, value):
        with self.cond:
            if value == self.target:
                return
            self.target, self.pending = value, True
            self.cond.notify_all()
        if not self.threaded:
            self._run()

    def _run(self):
        with self.cond:
            if not self.pending:
                return
            value, self.pending = self.target, False
        try:
            ok = bool(self.apply(value))
        except Exception:                                        # a broken driver service must not stop the round
            ok = False
        with self.cond:
            self.current, self.failed = (value, None) if ok else (None, value)
            self.cond.notify_all()

    def _work(self):
        while True:
            with self.cond:
                while not self.pending:
                    self.cond.wait()
            self._run()

    def ready(self, value, timeout_s, label=None):
        start = time.monotonic()
        with self.cond:
            while self.current != value and self.failed != value:
                left = start + timeout_s - time.monotonic()
                if left <= 0:
                    break
                self.cond.wait(left)
            ok = self.current == value
        self.waited[label] += time.monotonic() - start
        return ok


class Runner:
    looks = 3               # looks at a station at most until it is recognised (params looks)
    # turning on the spot to look again (car 11-16 22:30, G parameters): a 4 deg goal is within move_base's yaw tolerance
    # (0.1 rad), it says reached and does not turn; 8 deg turned 3-11 deg; 12 and 20 deg turned within 3-4 deg of it.
    # A smaller turn is sent as min_turn_deg when the target leaves room for it (+ turn_error_deg), else not at all.
    min_turn_deg = 12.0
    turn_error_deg = 3.0
    name_min_conf = 0.9     # a roof plate read at another point: right reads 0.94-1.00 (11-13), a wrong one 0.85 (11-15)
    drain_max_s = 60.0      # after parking: the longest wait for counts still being recognised (real seconds)
    # move_base says reached while the car still turns (V4: under 0.3 rad/s counts as stopped). Car 11-17 12:28, 13
    # arrivals: the first picture then turned up to 28 deg/s, 12 of them blurred (left-right sharpness 0.25-0.62 of the
    # car at rest); 0.2 s later all at rest and sharp (>= 0.92). The pictures at a point wait this long (user 11-17).
    rest_s = 0.2
    # the colour pictures wait this long at most for their point's exposure (a switch to a fixed value took 5.6 s on
    # the car 11-19, the legs it runs on 9-26 s), the first point's before the start this long
    exposure_wait_s = 8.0
    exposure_first_s = 15.0

    def __init__(self, mission, robot, reporter, light_fn=None, frames_per_station=3, light_check_s=0.2,
                 light_need=2, light_max_wait_s=30.0, goto_timeout_s=60.0, resume_dir=None, resume_offset_s=None,
                 judge=None, judge_flush_s=15.0, background='defer', raw=None, background_tasks='counts',
                 exposure=None, exposure_gain=0, exposure_thread=False):
        if background not in ('thread', 'defer', 'off'):
            raise ValueError("background must be 'thread', 'defer' or 'off'")
        if background_tasks not in BACKGROUND_SETS:
            raise ValueError("background_tasks must be 'counts' or 'all'")
        self.m, self.robot, self.rep = mission, robot, reporter
        self.raw = raw                          # raw_frames.RawFrames of a practice round: every picture kept as taken
        self.bg = None if background == 'off' else Background(self._recognise, threaded=background == 'thread')
        self.bg_all = self.bg is not None and background_tasks == 'all'     # a station only takes its pictures
        # the Dabai's colour exposure: the round's own (finals_node color_exposure; None: not given, auto) and the
        # points' params exposure; the camera is left alone when neither is given or the robot cannot set it
        set_exposure = getattr(robot, 'set_color_exposure', None)
        asked = any('exposure' in p.params for p in mission.points.values())
        self.exposure_base = int(exposure) if exposure is not None else 0
        self.exposure = Exposure(lambda v: set_exposure(v, exposure_gain), threaded=exposure_thread) \
            if set_exposure is not None and (exposure is not None or asked) else None
        self.exposure_said = set()                 # points a failed or late switch was said for
        self.judge = judge if judge is not None and judge.enabled else None
        self.feed, self.judge_flush_s = Feed(self.judge) if self.judge else None, judge_flush_s
        self.light_fn = light_fn or T.light_state
        self.n_frames, self.check_s, self.need = frames_per_station, light_check_s, light_need
        self.max_wait_s, self.goto_timeout_s = light_max_wait_s, goto_timeout_s
        self.resume_dir, self.resume_offset_s = resume_dir, resume_offset_s
        self.budget = Budget(mission.limit_s, mission.margin_s)
        names = list(mission.main) + [n for r in mission.routes.values() for n in r]
        lights = [n for n in dict.fromkeys(names) if mission.points[n].kind == 'light']
        self.light_no = {n: i for i, n in enumerate(lights, 1)}
        self.views = {task: {} for task in ('people', 'bikes')}     # task -> street -> the points looking at it
        self.name_wait = {}                                         # fire point -> points still to read its name
        for n in self.on_routes():
            p = mission.points[n]
            for task in self.views:
                if task in p.tasks and 'street' in p.params:
                    self.views[task].setdefault(p.params['street'], []).append(n)
            for fire in p.params.get('names') or {}:
                self.name_wait.setdefault(fire, set()).add(n)
        self.summary = S.Summary(streets=self._streets('people'), bike_streets=self._streets('bikes'), views=self.views)
        self.done, self.skipped, self.route, self.sign, self.parked = [], [], None, None, False
        self.names, self.held, self.held_res = {}, {}, {}   # names read elsewhere; fire results kept back for theirs
        self.aggregates, self.said = [], []     # the totals; said: [task, line] of those said (and sent) in this run
        self.lights_said, self.park_said = [], ''   # for summary.txt (report.summary_lines)
        self.est_sum = self.real_sum = 0.0     # planned vs real travel time of the legs driven so far
        self.reached_at = None                 # when the last move_base goal was over: the pictures wait rest_s
        self.dabai_view = {}                   # station -> its Dabai view (params dabai) turned to this visit, the mono out

    def _streets(self, task):
        found = {p.params['street'] for p in self.m.points.values() if task in p.tasks and 'street' in p.params}
        return tuple(sorted(found)) or ('A', 'B')

    def on_routes(self):
        """The points of main and of the route taken (of every route while it is open), in order, once each."""
        routes = [self.m.routes[self.route]] if getattr(self, 'route', None) else list(self.m.routes.values())
        return list(dict.fromkeys(list(self.m.main) + [n for r in routes for n in r]))

    # ------------------------------------------------------------------ helpers
    def elapsed(self):
        return self.robot.now() - self.t0

    def say(self, line):
        self.rep.say(line)

    def say_light(self, line):
        self.lights_said.append(line)
        self.say(line)

    def total(self, lines, task):
        for line in lines:
            for note in self.summary.notes(task):              # how the looks at a street were merged
                self.say('合并：' + note)
            self.aggregates.append(line)
            self.said.append([task, line])
            self.say('汇总：' + line)
            if self.feed:
                self.to_judge(self.feed.total, task, line)

    def to_judge(self, fn, *args):
        """Hand results to the referee feed: a problem there is printed and never stops the round."""
        try:
            fn(*args)
        except Exception as e:
            self.say('[裁判] 组织上报出错（%s: %s），这条没有上报' % (type(e).__name__, e))

    def judge_news(self):
        for row in self.judge.news() if self.judge else []:
            self.say(news_line(row))

    def steps(self, rest):
        """Budget steps for the points still ahead (the longer route while the branch is open)."""
        names = list(rest)
        if self.route is None and self.m.branch and self.m.branch.point in names:
            cands = [self.m.routes[self.m.branch.present], self.m.routes[self.m.branch.absent]]
            names += max(cands, key=lambda r: sum(self.m.points[n].work_s for n in r) + len(r))
        out, prev = [], self.robot.pose()
        for n in names:
            p = self.m.points[n]
            tr = travel_s(prev, p.pose, self.m.speed_mps, self.m.path_factor) * self.pace()
            work = 0.0 if n in self.done else stop_s(p, self.bg is not None, 'all' if self.bg_all else 'counts')
            out.append(Step(n, tr, work, p.value, p.required, pose=p.pose))
            prev = p.pose
        return out

    def pace(self):
        """Real / planned travel time so far (1.0 until 20 s were driven), clamped to 0.8-3."""
        if self.est_sum < 20.0:
            return 1.0
        return min(3.0, max(0.8, self.real_sum / self.est_sum))

    def leg_s(self, a, b):
        """Planned time from pose a to pose b at the pace so far (the budget: legs between the stops kept)."""
        return travel_s(a, b, self.m.speed_mps, self.m.path_factor) * self.pace()

    def save_progress(self):
        done = [n for n in self.done if n not in self.bg.pending] if self.bg else self.done     # counts not out: redo
        data = {'t0_wall': self.t0_wall, 'elapsed_s': round(self.elapsed(), 2), 'done': done,
                'skipped': self.skipped, 'route': self.route, 'sign': self.sign, 'parked': self.parked,
                'names': self.names, 'held': self.held, 'totals': self.said}
        with open(os.path.join(self.rep.out_dir, 'progress.json'), 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=1)

    def load_progress(self):
        with open(os.path.join(self.resume_dir, 'progress.json'), encoding='utf-8') as f:
            data = json.load(f)
        self.done, self.route, self.sign = list(data['done']), data['route'], data['sign']
        self.names, self.held = dict(data.get('names', {})), dict(data.get('held', {}))
        self.said = [list(t) for t in data.get('totals', [])]
        offset = self.resume_offset_s if self.resume_offset_s is not None else time.time() - data['t0_wall']
        return data['t0_wall'], offset

    # ------------------------------------------------------------------ the round
    def run(self):
        if self.exposure is not None:           # the first point's before the start: light 1 is 5 s away, a switch 5.6 s
            first = next((self.m.points[n] for n in self.m.main if self.m.points[n].kind in ('station', 'light')), None)
            value = self.exposure_of(first) if first is not None else self.exposure_base
            self.exposure.request(value)
            self.exposure.ready(value, self.exposure_first_s, 'start')
        self.robot.wait_start()
        self.t0, self.t0_wall, offset = self.robot.now(), time.time(), 0.0
        if self.resume_dir:
            self.t0_wall, offset = self.load_progress()
            self.t0 -= offset
        self.rep.start(self.resume_dir, '（救援后续跑，已用 %.0f s）' % offset if self.resume_dir else '')
        if self.judge:
            self.judge.start(self.rep.out_dir)
            self.say('[裁判] 结果上报到 %s，队名 %s' % (self.judge.host, self.judge.team))
        if self.resume_dir:
            for task, line in self.said:                        # said before the rescue (maybe with a look dropped)
                self.aggregates.append(line)
                self.summary.mark_sent(task)
            if self.route:                                      # the looks on the other route will not come
                self.settle_route()
            for row in self.rep.records():                      # rebuild the totals, nothing re-printed or re-sent
                if not row.get('error'):
                    if self.feed and row.get('image'):
                        self.to_judge(self.feed.remember, row['task'], row['facts'],
                                      os.path.join(self.rep.out_dir, row['image']), row['point'])
                    try:
                        lines = self.summary.add(row['task'], row['facts'], row['point'])
                    except ValueError:
                        continue
                    self.aggregates += lines
                    self.said += [[row['task'], line] for line in lines]
            for wait in self.name_wait.values():                # the names read before the rescue are in progress
                wait.difference_update(self.done)
            for fire in [f for f in self.held if not self.name_wait.get(f)]:
                self.release(fire)
        else:       # a rescue before the first point is done resumes too, on the clock of this start (rounds.py)
            self.save_progress()
        self.robot.set_start(self.m.start)
        seq = list(self.m.main) + (list(self.m.routes[self.route]) if self.route else [])
        try:
            i = self.points(seq)
        except BaseException:                                   # rescue, Ctrl-C: what is recognised goes out
            self.salvage()
            raise
        if self.bg is not None and self.bg.pending:              # parked (or out of time): the last counts
            wait = min(self.drain_max_s, max(0.0, self.m.limit_s - self.elapsed()) + 5.0)
            self.collect(wait)
            if self.bg.pending:
                self.say('[后台] %s 的%s等了 %.0f s 还没识别完，不再等' % (
                    '、'.join(sorted(self.bg.pending)), '识别' if self.bg_all else '人数、非机动车', wait))
        for name in seq[max(0, i - 1):]:                        # not reached in time: what waits for them goes on
            self.drop(name, '时间到了没去')
        for fire in list(self.held):
            self.release(fire)
        for task, line in self.summary.flush_tagged():
            self.total([line], task)
        self.robot.stop()
        elapsed = self.elapsed()
        end = '本轮结束：用时 %.1f s，完成 %d 站，跳过 %d 站%s' % (
            elapsed, len(self.done), len(self.skipped), '，已泊车' if self.parked else '，未泊车')
        self.say(end)
        if self.raw is not None:                                # practice only: after the clock line
            written, dropped = self.raw.close()
            self.say('[练习] 原图存了 %d 张%s（%s/raw/）' % (written, '，没存上 %d 张' % dropped if dropped else '',
                                                    self.rep.out_dir))
        if self.judge:                                          # the last uploads after the clock line, not counted in it
            left = self.judge.flush(self.judge_flush_s)
            self.judge_news()
            c = self.judge.counts
            self.say('[裁判] 本轮上报 %d 条：成功 %d，失败 %d%s' % (
                c['ok'] + c['failed'] + left, c['ok'], c['failed'], '，还有 %d 条没发完' % left if left else ''))
        self.save_progress()
        skipped = '（跳过的站：%s）' % '、'.join(self.skipped) if self.skipped else ''
        self.rep.finish(report.summary_lines(self.rep.records(), self.said, self.lights_said, self.park_said,
                                             end + skipped))
        return {'route': self.route, 'done': self.done, 'skipped': self.skipped, 'parked': self.parked,
                'elapsed_s': elapsed, 'aggregates': self.aggregates}

    def points(self, seq):
        """Drive the points of seq in turn (the route chosen at the branch point is added to seq); the index after the
        last point gone to."""
        i = 0
        while i < len(seq):
            name, p = seq[i], self.m.points[seq[i]]
            i += 1
            if self.budget.over(self.elapsed()):
                self.say('[时间] 已用 %.0f s，到达截止时间，停止后续任务' % self.elapsed())
                break
            if p.kind == 'station' and name in self.done:
                self.say('续跑：%s 已完成，跳过' % name)
                continue
            if p.kind == 'station' and not p.required and self.m.skip and name in self.budget.plan(
                    self.elapsed(), self.steps(seq[i - 1:]), travel=self.leg_s, start=self.robot.pose()):
                self.skipped.append(name)
                self.say('[时间] 剩余 %.0f s 不够，跳过 %s' % (self.budget.left(self.elapsed()), name))
                self.drop(name, '时间不够跳过')
                self.save_progress()                            # a total said for the skip is said for good
                continue
            self.exposure_ahead(seq, i - 1)                     # switched while the car drives there
            est, t_go = travel_s(self.robot.pose(), p.pose, self.m.speed_mps, self.m.path_factor), self.robot.now()
            early = None                                        # a via passed through: the next goal follows at once
            if p.kind == 'via' and self.m.pass_xy_m > 0 and not p.params.get('stop') and i < len(seq):
                early = (self.m.pass_xy_m, self.m.pass_yaw_rad)
            with self.point_nav(p):
                reached = self.go(p.pose, name, early)
            if reached and est > 1.0:
                self.est_sum, self.real_sum = self.est_sum + est, self.real_sum + self.robot.now() - t_go
            self.collect()                                      # the counts recognised on the way
            if not reached:
                self.say('未能到达 %s（%.0f s）' % (name, self.elapsed()))
                self.drop(name, '没到')
            if p.kind == 'light':
                if reached and p.params.get('names'):
                    self.read_names(p, self.grab(p, 'color'))
                self.wait_light(name)
            elif self.m.branch and name == self.m.branch.point and self.route is None:
                self.route = self.find_sign(p, reached)
                if reached:
                    self.done.append(name)
                self.settle_route()
                self.judge_news()
                seq += self.m.routes[self.route]
            elif p.kind == 'station' and reached:
                self.observe(p)
                self.done.append(name)
                self.judge_news()
            elif p.kind == 'park':
                self.parked = reached
                self.park_said = S.parking_line(reached) + '（%.1f s）' % self.elapsed()
                self.say(self.park_said)
            self.save_progress()
            if p.kind == 'park':
                break
        return i

    def salvage(self):
        """The round was stopped (a rescue, Ctrl-C): put out the counts recognised so far (not waiting for the others),
        so a resumed round need not look at their stations again; never raises."""
        if self.bg is None or not self.bg.pending:
            return
        try:
            self.collect()
            self.save_progress()
        except Exception as e:
            try:
                self.say('[后台] 停下时输出后台已识别的结果出错（%s: %s）' % (type(e).__name__, e))
            except Exception:
                pass

    def wait_light(self, name):
        self.exposure_ready(self.m.points[name])
        no, t_start, greens, shown = self.light_no[name], self.robot.now(), 0, None
        while True:
            self.collect()                                      # counts recognised while waiting
            frames = self.robot.frames('color', 1)
            if self.raw is not None:
                self.raw.put(name, 'color', frames, light=True)
            state = self.light_fn(frames[0]) if frames else 'unknown'
            greens = greens + 1 if state == 'green' else 0
            if greens >= self.need:
                self.say_light(S.light_line(no, 'green', 'go') + '（%.1f s）' % self.elapsed())
                return
            if state in ('red', 'yellow') and state != shown:
                shown = state
                self.say_light(S.light_line(no, state, 'wait') + '（%.1f s）' % self.elapsed())
            if self.robot.now() - t_start > self.max_wait_s or self.budget.over(self.elapsed()):
                self.say_light('第%d处红绿灯等待超过 %.0f s 仍未识别到绿灯，继续前进' % (no, self.robot.now() - t_start))
                return
            self.robot.sleep(self.check_s)

    def find_sign(self, p, reached):
        """Look for the no-entry sign at its two places from the branch point; returns the route (and says why)."""
        b = self.m.branch
        if not reached:                                           # from elsewhere the places are not where calibrated
            self.say('[路口] 没到路口，没有看禁止通行牌：按默认路线 %s 走，可能走错（扣 10 分）' % b.unseen)
            return self.choose(b.unseen, '没到路口，没有看牌')
        looks = [(1, p.pose, p)]
        if 'yaw_2' in p.params:
            pose2 = (p.pose[0], p.pose[1], float(p.params['yaw_2']))
            lane2 = p.params.get('ahead_x_2', p.params.get('ahead_x', (0.25, 0.75)))
            looks.append((2, pose2, replace(p, pose=pose2, tasks=['noentry'], params=dict(p.params, ahead_x=lane2, view=2))))
        again = replace(p, tasks=['noentry'])                    # later looks at the first place: only the sign
        tries, faint, n, here = int(p.params.get('sign_tries', 2)), set(), 0, 1
        for t in range(tries):
            for k, pose, point in looks:
                if t and k == 1:
                    point = again
                if k != here:
                    if self.budget.over(self.elapsed()):
                        break
                    self.say('[路口] 第%d个位置没看到禁止通行牌，原地转向第%d个位置再看' % (here, k))
                    if not self.go(pose, p.name):
                        self.say('[路口] 没能转向第%d个位置' % k)
                        break
                    here = k
                found = self.observe(point).get('noentry')
                n += 1
                if found is not None and not found.error:
                    if found.facts.get('present'):
                        self.sign = k
                        return self.choose(b.present if k == 1 else b.absent, '禁止通行牌在第%d个位置' % k)
                    if found.facts.get('faint'):
                        faint.add(k)
            else:
                continue
            break
        if len(faint) == 1:
            k = faint.pop()
            return self.choose(b.present if k == 1 else b.absent,
                               '两个位置都没有看到禁止通行牌（共看了 %d 次），第%d个位置有疑似的牌，按牌在那里走' % (n, k))
        self.say('[路口] 两个位置都没有看到禁止通行牌（共看了 %d 次）：按默认路线 %s 走，可能走错（扣 10 分）' % (n, b.unseen))
        return self.choose(b.unseen, '两个位置都没有看到禁止通行牌，按默认路线')

    def choose(self, route, why):
        self.say('选择路线：%s（%s）' % (route, why))
        return route

    @contextlib.contextmanager
    def point_nav(self, p):
        """A point's params nav (DWAPlannerROS parameters) for the goal to it: set before, the previous values put back
        after, reached or not (user 11-19: "先转好角度然后直往下走"; on the reverse into the start box DWA turned the car
        about 100 deg and back, its corners over the box's lines). Only move_base parameters through
        dynamic_reconfigure, no /cmd_vel of our own. A robot that cannot, or a failure, is said; the goal goes all the
        same."""
        values, old = p.params.get('nav'), None
        if values:
            set_dwa = getattr(self.robot, 'set_dwa', None)
            if set_dwa is None:
                self.say('%s：导航参数没改成（这个机器人不能改 DWA 参数），按原来的开' % p.name)
            else:
                try:
                    old = set_dwa(dict(values))
                except Exception as e:                            # no dynamic_reconfigure server: drive as before
                    self.say('%s：导航参数没改成（%s: %s），按原来的开' % (p.name, type(e).__name__, e))
        try:
            yield
        finally:
            if old:
                try:
                    self.robot.set_dwa(old)
                except Exception as e:
                    self.say('%s：导航参数没改回去（%s: %s）' % (p.name, type(e).__name__, e))

    def go(self, pose, name, early=None):
        """One move_base goal; the pictures after it wait until rest_s after it was over (grab). early (xy_m, yaw_rad):
        a via point passed through, done as soon as the car is that near pose (the robot's goto(early=))."""
        if early:
            reached = self.robot.goto(pose, self.goto_timeout_s, name=name, early=early)
        else:
            reached = self.robot.goto(pose, self.goto_timeout_s, name=name)
        self.reached_at = self.robot.now()
        return reached

    def exposure_of(self, p):
        """The colour exposure p's pictures are taken at: its params exposure, else the round's (0 auto)."""
        return int(p.params.get('exposure', self.exposure_base))

    def exposure_ahead(self, seq, k):
        """Before the goal to seq[k]: ask for the exposure of the next point that takes pictures (seq[k] or one after
        it, not done or skipped; the round's own after the last one), so that the switch runs while the car drives."""
        if self.exposure is None:
            return
        for n in seq[k:]:
            q = self.m.points[n]
            if q.kind in ('station', 'light') and n not in self.done and n not in self.skipped:
                self.exposure.request(self.exposure_of(q))
                return
        self.exposure.request(self.exposure_base)

    def exposure_ready(self, p):
        """Before p's colour pictures: its exposure in use, waited for at most exposure_wait_s. A failed or late switch
        is said (once a point) and the pictures are taken as the camera is."""
        if self.exposure is None:
            return
        value = self.exposure_of(p)
        self.exposure.request(value)
        if self.exposure.ready(value, self.exposure_wait_s, p.name) or p.name in self.exposure_said:
            return
        self.exposure_said.add(p.name)
        shown = '自动' if value == 0 else str(value)
        if self.exposure.failed == value:
            self.say('%s：彩色相机的曝光没切成 %s，按现在的拍' % (p.name, shown))
        else:
            self.say('%s：彩色相机的曝光 %.0f s 还没切到 %s，按现在的拍' % (p.name, self.exposure_wait_s, shown))

    def grab(self, p, source):
        wait = self.reached_at + self.rest_s - self.robot.now() if self.reached_at is not None else 0.0
        if wait > 0:                                              # the first pictures since the goal: the car at rest
            self.robot.sleep(wait)
        if source == 'color':
            self.exposure_ready(p)
        try:
            frames = self.robot.frames(source, self.n_frames)
        except Exception as e:                                    # a broken camera must not stop the round either
            self.say('%s：%s相机取图出错（%s: %s）' % (p.name, CAMERAS[source], type(e).__name__, e))
            return []
        if self.raw is not None and frames:
            try:
                pose = self.robot.pose()
            except Exception:
                pose = None
            self.raw.put(p.name, source, frames, pose=pose)
        return frames

    @staticmethod
    def dabai_point(p):
        """The station as the Dabai looks at it when its mono gives no picture (params dabai: yaw and params of that
        view), or p itself without params dabai (the Dabai then looks from where the car stands). Where things are in
        the mono's picture (VIEW_PARAMS) is not the Dabai's: only those params dabai gives (a mono plate_tol let wide,
        no neighbour in its view, would take a neighbour's plate in the Dabai's)."""
        d = p.params.get('dabai')
        if not d:
            return p
        params = {k: v for k, v in p.params.items() if k not in ('camera', 'dabai') + VIEW_PARAMS}
        params.update({k: v for k, v in d.items() if k != 'yaw'})
        return replace(p, pose=(p.pose[0], p.pose[1], float(d['yaw'])), params=params)

    def look(self, p, first=True):
        """One look: the station's frames and the horizontal field of view of the camera they came from. The station
        as the frames are to be read: dabai_view.get(p.name, p)."""
        frames = []
        if p.params.get('camera') == 'mono' and p.name not in self.dabai_view:   # its colour pictures from the mono
            frames = self.grab(p, 'mono')
            alt = self.dabai_point(p) if not frames else p
            if alt is not p:                                      # turn to the Dabai's view, then it for this visit
                self.say('%s：单目相机没有画面，转过去用 Dabai 彩色相机看' % p.name)
                self.dabai_view[p.name] = alt
                if not self.go(alt.pose, p.name):
                    self.say('%s：没能转过去，原地用 Dabai 看' % p.name)
            elif not frames and first:
                self.say('%s：单目相机没有画面，改用 Dabai 彩色相机' % p.name)
        hfov = C.MONO_HFOV_DEG if frames else FR.HFOV_DEG
        if not frames:
            frames = self.grab(p, 'color')
        if 'thermal' in p.tasks:
            frames += self.grab(p, 'thermal')
        return frames, hfov

    def where(self):
        """(map pose, odometry pose) of the car now, each (x, y, yaw) or None where not known: AMCL's through TF
        (robot.pose) and the wheels' own (robot.odom_pose, TF odom -> base_footprint; the replay car has none)."""
        try:
            pose = self.robot.pose()
        except Exception:
            pose = None
        odom = getattr(self.robot, 'odom_pose', None)
        try:
            moved = odom() if odom is not None else None
        except Exception:
            moved = None
        return (tuple(float(v) for v in pose) if pose else None), (tuple(float(v) for v in moved) if moved else None)

    def look_around(self, p, frames, hfov):
        """The station's own look (frames) and one from each yaw of params views, turned on the spot (one move_base
        goal each, the station's xy, as a look again: no /cmd_vel), all frames tagged for tasks._bikes_views: meta
        view (0 the station's own, then 1, 2, ...), view_yaw, view_xy and hfov. view_yaw / view_xy: the car's map yaw
        and xy, AMCL's at the station's own look plus the turn and the drift the odometry measured since (AMCL corrects
        itself in steps while the car turns; only how the views lie to each other matters to the count), AMCL's alone
        without odometry, the goal's without either. A view not turned to is said and taken from where the car stands
        (its pose is measured); none past the round's deadline."""
        first = self.where()

        def tag(fs, k, goal):
            amcl, odom = first if k == 0 else self.where()
            if first[0] is not None and first[1] is not None and odom is not None:
                rot = first[0][2] - first[1][2]                   # the odometry's frame turned onto the map's
                dx, dy = odom[0] - first[1][0], odom[1] - first[1][1]
                xy = (first[0][0] + math.cos(rot) * dx - math.sin(rot) * dy,
                      first[0][1] + math.sin(rot) * dx + math.cos(rot) * dy)
                yaw = first[0][2] + (odom[2] - first[1][2] + math.pi) % (2 * math.pi) - math.pi
                off = (amcl[2] - yaw + math.pi) % (2 * math.pi) - math.pi if amcl is not None else 0.0
                if abs(off) > math.radians(1.0):                  # for the record: AMCL moved on its own meanwhile
                    self.say('%s：第 %d 张车头按里程计 %.1f°，AMCL 是 %.1f°，按里程计算' % (
                        p.name, k + 1, math.degrees(yaw), math.degrees(amcl[2])))
            elif amcl is not None:
                xy, yaw = amcl[:2], amcl[2]
            else:
                xy, yaw = tuple(p.pose[:2]), goal
            for f in fs:
                f.meta.update(view=k, view_yaw=yaw, view_xy=xy, hfov=hfov)
            return fs
        out = tag(list(frames), 0, p.pose[2])
        for k, yaw in enumerate(p.params['views'], 1):
            if self.budget.over(self.elapsed()):
                break
            if not self.go((p.pose[0], p.pose[1], float(yaw)), p.name):
                self.say('%s：没能转到第 %d 个朝向（%.0f°），在原地拍' % (
                    p.name, k + 1, math.degrees(float(yaw))))
            out += tag(self.grab(p, 'color'), k, float(yaw))
        return out

    def foreground(self):
        """Recognising what the car waits for: the background starts nothing new meanwhile."""
        return self.bg.foreground() if self.bg else contextlib.nullcontext()

    def recognise(self, task, frames, p):
        with self.foreground():
            return self._recognise(task, frames, p)

    @staticmethod
    def _recognise(task, frames, p):
        try:
            if task == NAMES_JOB:                                 # the roof names p.params names asks for
                return Result(task, p.name, {'got': T.building_names(frames, p)})
            return T.run(task, frames, p)
        except Exception as e:                                    # a broken recogniser must not stop the round
            return Result(task, p.name, frame=frames[0] if frames else None, error='%s: %s' % (type(e).__name__, e))

    def collect(self, wait_s=0.0):
        """Put out what the background recognised so far (waiting up to wait_s for all of it): terminal line, picture,
        totals, referee, as observe() does with a station's own results. A fire result waits for its building's name
        (hold); roof names read (NAMES_JOB) go to the fire results waiting for them (take_names)."""
        got = self.bg.collect(wait_s) if self.bg else []
        for p, results, hfov in got:
            done = []
            for task, res in results:
                if task == NAMES_JOB:
                    if res.error:
                        self.say('%s：读楼名出错（%s）' % (p.name, res.error))
                    self.take_names(p, p.params.get('names') or {}, {} if res.error else res.facts.get('got') or {})
                    continue
                chk = C.check(res, p, hfov, name_elsewhere=p.name in self.names or bool(self.name_wait.get(p.name)))
                if not chk.ok:
                    self.say('%s：%s（%s）' % (p.name, '；'.join(chk.why) or '原因不明',
                                              '数人、数车不再看' if task in BACKGROUND_TASKS else '拍完就走，不再看'))
                if task == 'fire' and not res.error and self.hold(p, res):
                    continue
                out = self.output(p, res)
                if out:
                    done.append(out)
            if self.feed and done:
                self.to_judge(self.feed.station, p, done)
        if got:
            self.save_progress()

    @staticmethod
    def best(tried):
        """The look to put out when none was confirmed: answers found, then all in the picture, then steady, then the
        answer most looks gave, then the latest."""
        return max(range(len(tried)), key=lambda i: (
            tried[i][1].answered, tried[i][1].complete, tried[i][1].steady,
            sum(C.same_answer(tried[i][0], r) for r, _ in tried), i))

    def sure_looks(self, p):
        """Look until every task of the station is confirmed (confirm.py): {task: (Result, Check)}, the number of
        looks. Another look while something is missing, a cut target first turned to (once, the same xy, a move_base
        goal); at most params looks (default LOOKS) or the station's look_s (default its work_s), and not past the
        round's deadline."""
        start, n, turned = self.robot.now(), 0, False
        look_s, most = float(p.params.get('look_s', p.work_s or 6.0)), int(p.params.get('looks', self.looks))
        counts = [t for t in p.tasks if t not in FOREGROUND_TASKS and (self.bg_all or t in BACKGROUND_TASKS)] \
            if self.bg else []
        tried, sure = {t: [] for t in p.tasks if t not in counts}, {}
        elsewhere = p.name in self.names or bool(self.name_wait.get(p.name))
        self.dabai_view.pop(p.name, None)                         # a new visit: the mono first again
        while True:
            frames, hfov = self.look(p, n == 0)
            q = self.dabai_view.get(p.name, p)                    # the station as these frames are read
            n += 1
            if n == 1 and p.params.get('views'):                  # the row from the same spot turned: one look
                frames = self.look_around(p, frames, hfov)
            if n == 1 and counts:                                 # recognised while the car drives on
                self.bg.put(q, counts, frames, hfov)
            for task in [t for t in tried if t not in sure and (n == 1 or t in C.WAIT_TASKS)]:
                res = self.recognise(task, frames, q)
                chk = C.check(res, q, hfov, name_elsewhere=elsewhere)
                if not chk.ok and chk.complete and any(c.complete and C.same_answer(r, res) for r, c in tried[task]):
                    chk = replace(chk, ok=True, steady=True, why=[])      # a second look gave the same answer
                tried[task].append((res, chk))
                if chk.ok:
                    sure[task] = len(tried[task]) - 1
            todo = [t for t in tried if t not in sure and t in C.WAIT_TASKS]       # counts: the first look stands
            if not todo or n >= most or self.robot.now() - start >= look_s or self.budget.over(self.elapsed()):
                break
            last = [tried[t][-1][1] for t in todo]
            why = '；'.join(dict.fromkeys(w for c in last for w in c.why))
            want = None if turned else next((c for c in last if c.turn_deg and c.reachable), None)
            turn = 0.0
            if want is not None:                # too small a goal does not turn: at least min_turn_deg, if it fits
                turn = want.turn_deg
                if abs(turn) < self.min_turn_deg:
                    fits = want.room_deg >= self.min_turn_deg + self.turn_error_deg
                    turn = math.copysign(self.min_turn_deg, turn) if fits else 0.0
            if not turn and all(c.answered and c.steady for c in last):
                break                       # only the picture is wrong and no turn fixes it: the same again from here
            if turn:
                turned = True
                self.say('%s：%s，往%s转 %.0f° 再看' % (p.name, why, '左' if turn > 0 else '右', abs(turn)))
                yaw = (self.robot.pose() or p.pose)[2] + math.radians(turn)
                if not self.go((p.pose[0], p.pose[1], yaw), p.name):
                    self.say('%s：没能转过去，原地再看' % p.name)
            else:
                self.say('%s：%s，再看一次' % (p.name, why))
        out = {}
        for task in tried:
            i = sure.get(task, self.best(tried[task]))
            out[task] = tried[task][i]
            if task not in sure and task in C.WAIT_TASKS:
                self.say('%s 识别未确认：%s（看了 %d 次，用最好的一次）' % (
                    p.name, '；'.join(out[task][1].why) or '原因不明', n))
            elif task not in sure:                                 # a count: not looked at again
                self.say('%s：%s（数人、数车不再看）' % (p.name, '；'.join(out[task][1].why) or '原因不明'))
        return out, frames

    def observe(self, p):
        """Look until the station is recognised (sure_looks), only then put its results out: terminal line, picture,
        referee (user 11-16: no picture before everything of the station is recognised)."""
        looked, frames = self.sure_looks(p)
        done = []                                                 # (result, lines, record number, picture) for the referee
        results = {}
        for task in looked:                                       # the counts come later (collect)
            res = looked[task][0]
            if task == 'fire' and not res.error and self.hold(p, res):
                results[task] = res
                continue
            out = self.output(p, res)
            if out:
                done.append(out)
                results[task] = res
        if self.feed and done:
            self.to_judge(self.feed.station, p, done)
        if p.params.get('names') and self.bg_all:
            self.names_later(p, frames)
        elif p.params.get('names'):
            self.read_names(p, frames)
        return results

    def output(self, p, res):
        """Print and save one result, hand it to the totals and the referee feed: (result, lines, record number,
        picture) for feed.station, None after the time limit."""
        try:
            lines = report.lines_for(res)
        except (KeyError, ValueError, TypeError) as e:
            res.error = '结果格式不对：%s' % e
            lines = report.lines_for(res)
        lines = self.annotate(p, res, lines)
        if self.elapsed() > self.m.limit_s:
            self.say('[时间] 已超过 %.0f s，%s 的结果不再输出' % (self.m.limit_s, res.task))
            return None
        rec = self.rep.record(res, lines, self.elapsed())
        image = self.rep.last_row.get('image')
        out = (res, lines, rec, os.path.join(self.rep.out_dir, image) if image else None)
        if not res.error:
            if self.feed:                                         # a total completed here carries this picture too
                self.to_judge(self.feed.remember, res.task, res.facts, out[3], p.name)
            try:
                self.total(self.summary.add(res.task, res.facts, p.name), res.task)
            except ValueError as e:
                self.say('汇总数据有误（%s）：%s' % (p.name, e))
        return out

    def annotate(self, p, res, lines):
        """The terminal lines of a look at a street seen from several points, and where a building's name came from
        (not uploaded: the referee gets lines[0])."""
        if res.error or not lines:
            return lines
        street = res.facts.get('street')
        if res.task in self.views and street:
            looks = [n for n in self.views[res.task].get(street, []) if n in self.on_routes()]
            if len(looks) > 1:
                lines = [lines[0] + '（本点所见，%s街共 %d 个观察点，合并见汇总）' % (street, len(looks))] + lines[1:]
        views = (res.frame.meta.get('view_yaws') or ()) if res.task == 'bikes' and res.frame is not None else ()
        if len(views) > 1:                                        # one look from several headings (look_around)
            lines = lines + ['（原地转身拍了 %d 张，车头 %s，按方位去重：每辆只在一张里数，分界是黄线 %s）' % (
                len(views), '、'.join('%.1f°' % y for y in views),
                '、'.join('%.1f°' % s for s in res.frame.meta.get('splits') or ()))]
        elif res.task == 'bikes' and res.frame is not None and res.frame.meta.get('views_error'):
            lines = lines + ['（%d 张没合并成（%s），只按第 1 张数）' % (
                res.frame.meta.get('views_n', 2), res.frame.meta['views_error'])]
        if res.task == 'fire':
            spare = p.params.get('building', '楼宇')
            if res.facts.get('name_at'):
                lines = lines + ['（楼名在 %s 读到）' % res.facts['name_at']]
            elif res.facts.get('building') == spare and (p.params.get('read_name', True) or p.name in self.name_wait):
                lines = lines + ['（楼名未读到，用备用名“%s”）' % spare]
        return lines

    # ------------------------------------------------------------------ several points, one target
    def drop(self, name, why):
        """A point that will not be looked at (why: said on the terminal, '' says nothing): the totals and the
        building names that wait for it go on without it."""
        for task, line in self.summary.drop(name, why):
            self.total([line], task)
        for fire, wait in self.name_wait.items():
            if name in wait:
                wait.discard(name)
                if not wait and fire in self.held:
                    self.release(fire)

    def settle_route(self):
        """The route is chosen: the looks and name readings on the other route will not come."""
        on = set(self.on_routes())
        for name in self.m.points:
            if name not in on:
                self.drop(name, '')

    def rename(self, res, got):
        own = res.facts.get('building')
        res.facts = dict(res.facts, building=got['name'], name_at=got['at'])
        if own not in (got['name'], self.m.points[res.point].params.get('building', '楼宇')):
            self.say('%s：本点读到的楼名“%s”和 %s 读到的“%s”不一样，用后者' % (res.point, own, got['at'], got['name']))

    def hold(self, p, res):
        """A fire result whose building name another point reads: with that name when read already, else kept back
        (not printed, not sent; its picture in held/) while such a point is still to come. True: kept back."""
        if p.name in self.names:
            self.rename(res, self.names[p.name])
            return False
        wait = self.name_wait.get(p.name)
        if not wait:
            return False
        image = None
        if res.frame is not None and res.frame.image is not None:
            import cv2
            image = os.path.join('held', '%s.jpg' % re.sub(r'[^A-Za-z0-9_]+', '_', p.name))
            os.makedirs(os.path.join(self.rep.out_dir, 'held'), exist_ok=True)
            if not cv2.imwrite(os.path.join(self.rep.out_dir, image), res.frame.image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                image = None
        self.held[p.name] = {'facts': res.facts, 'image': image, 'stamp': res.frame.stamp if res.frame else 0.0,
                             'marks': [[list(m.box), m.label, list(m.colour) if isinstance(m.colour, tuple) else m.colour]
                                       for m in res.marks]}
        self.held_res[p.name] = res
        self.say('%s：火焰已数好，楼名等 %s 读（读到后再输出）' % (p.name, '、'.join(n for n in self.on_routes() if n in wait)))
        return True

    def held_result(self, fire):
        """The kept-back result of `fire` (after a rescue: from progress.json and its picture in held/)."""
        if fire in self.held_res:
            return self.held_res.pop(fire)
        h, frame = self.held[fire], None
        if h.get('image'):
            import cv2
            img = cv2.imread(os.path.join(self.rep.out_dir, h['image']))
            frame = Frame(img, h.get('stamp', 0.0), 'color') if img is not None else None
        marks = [Mark(tuple(b), label, tuple(c) if isinstance(c, list) else c) for b, label, c in h.get('marks', [])]
        return Result('fire', fire, dict(h['facts']), marks, frame)

    def release(self, fire):
        """Say and send a kept-back fire result now: with the name read elsewhere, else its own or the spare one."""
        res = self.held_result(fire)
        del self.held[fire]
        if fire in self.names:
            self.rename(res, self.names[fire])
        p = self.m.points[fire]
        out = self.output(p, res)
        if self.feed and out:
            self.to_judge(self.feed.station, p, [out])

    def names_in(self, p, frames, wanted):
        try:
            with self.foreground():
                return T.building_names(frames, replace(p, params=dict(p.params, names=wanted)))
        except Exception as e:                                    # a broken OCR must not stop the round
            self.say('%s：读楼名出错（%s: %s）' % (p.name, type(e).__name__, e))
            return {}

    def names_wanted(self, p):
        """The buildings of p's params names still to be named: on the route (no OCR time for buildings not visited
        this round), not skipped, and their fire result kept back, still in the background or their point to come."""
        route, pending = self.on_routes(), self.bg.pending if self.bg else set()
        return {k: v for k, v in p.params['names'].items() if k in route and k not in self.skipped
                and (k in self.held or k in pending or k not in self.done)}

    def names_later(self, p, frames):
        """The roof names p reads, read in the background (background_tasks 'all'); take_names when they are in."""
        wanted = self.names_wanted(p)
        if wanted:
            self.bg.put(replace(p, params=dict(p.params, names=wanted)), [NAMES_JOB], frames, FR.HFOV_DEG)

    def read_names(self, p, frames):
        """The roof plates of the buildings in params names, read here (looked at again until read well); the fire
        results waiting for them go on."""
        wanted = self.names_wanted(p)
        if not wanted:
            return
        got = self.names_in(p, frames, wanted)
        start, n = self.robot.now(), 1                            # names not read well: look again (user 11-16)
        most, look_s = int(p.params.get('looks', self.looks)), float(p.params.get('look_s', p.work_s or 6.0))
        while n < most and self.robot.now() - start < look_s and not self.budget.over(self.elapsed()):
            missing = {k: v for k, v in wanted.items() if not got.get(k) or got[k][2] < self.name_min_conf}
            if not missing:
                break
            self.say('%s：%s 的楼名没读稳，再看一次' % (p.name, '、'.join(missing)))
            frames, n = self.look(p, False)[0], n + 1
            # all the buildings asked again, not only the missing ones: the plates go to the buildings by where they
            # are, one building asked alone gets any plate in the picture (11-17 09:25: fire_A got fire_C's 晨光大厦);
            # and a name read well here for one building is not given to another
            taken = {g[0]: k for k, g in got.items() if k not in missing and g}
            for k, g in self.names_in(p, frames, wanted).items():
                if k not in missing or not g:
                    continue
                if g[0] in taken:
                    self.say('%s：%s 读到的“%s”已是 %s 的楼名，不用' % (p.name, k, g[0], taken[g[0]]))
                elif not got.get(k) or g[2] > got[k][2]:
                    got[k] = g
        self.take_names(p, wanted, got)

    def take_names(self, p, wanted, got):
        """Roof names read at p ({fire point: (name, box, confidence) or None}) for the buildings `wanted`: kept when
        read well (name_min_conf; the best of several points), and the fire results waiting for them go on."""
        for fire in wanted:
            g = got.get(fire)
            if g and g[2] < self.name_min_conf:                   # 11-15: 晨光 half hidden read as 星光 0.85
                self.say('%s：%s 的楼名“%s”只有 %.2f，不用' % (p.name, fire, g[0], g[2]))
            elif g:
                if fire not in self.names or g[2] > self.names[fire]['conf']:
                    self.names[fire] = {'name': g[0], 'conf': round(float(g[2]), 3), 'at': p.name}
                self.say('%s：读到 %s 的楼名“%s”（%.2f）' % (p.name, fire, g[0], g[2]))
            else:
                self.say('%s：没读到 %s 的楼名' % (p.name, fire))
            self.name_wait.get(fire, set()).discard(p.name)
            if fire in self.held and (fire in self.names or not self.name_wait.get(fire)):
                self.release(fire)
