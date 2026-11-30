"""The recognition tasks of a station: frames in, Result out.

run(task, frames, point) picks the frames a task needs (colour or thermal) and calls
its recogniser. Offline (fake backend) a frame may carry the ground truth in
meta['truth'][task]; the task then returns exactly that, so the mission flow can be
tested without real pictures. A task without a recogniser returns a Result with error
'未实现'. Point params (image areas as fractions x1, y1, x2, y2 of the colour picture,
marked with tools/calibrate.py):
  people   'street', 'roi' (foot points of counted figures), 'min_height'
  bikes    'street' or 'area': 'parking', 'roi' (foot points), 'bikes_min_height', 'bikes_ignore'
  plate    'slot', 'plate_xy' (where the plate is: OCR there first)
  fire     'roi' (this building), 'building' (when the roof name plate cannot be read), 'read_name'
  (names)  'names' at any station or light: {fire point: building box here}, read by building_names()
  garbage  'bins': [area, ...] (the places of the bins, left to right; which bin by its colour): used when they
           hold the bins found in the picture (vision/bins.py locate), else the bins found
  gauge    'gauge_scale' (tick tables measured by tools/calibrate.py gauge, a file in config/)
  noentry  'ahead_x' (the lane where the sign would stand, fractions of the width), 'view' (1 or 2: which place)
  thermal  'building', 'floors', 'multi_floor' (every hot floor, default true; false: the hottest), 'tower_delta';
           without the tower's windows in the colour picture: 'building_rows' ([top, bottom] rows of the building
           in the thermal picture), 'hot_delta', 'hot_min_area'
"""
from . import sentences as S
from .types import Mark, Result

NOT_DONE = '未实现'


def light_state(frame):
    """'red' | 'yellow' | 'green' | 'unknown' for one colour frame."""
    truth = frame.meta.get('light')
    if truth is not None:
        return truth
    from . import legacy                       # the validated semi-final HSV engine
    try:
        return legacy.light(frame.image)
    except ImportError:
        return 'unknown'


def _truth(task, frames):
    for f in frames:
        t = f.meta.get('truth', {})
        if task in t:
            return t[task], f
    return None, None


def run(task, frames, point):
    colour = [f for f in frames if f.source == 'color']
    thermal = [f for f in frames if f.source == 'thermal']
    use = thermal if task == 'thermal' else colour
    truth, frame = _truth(task, use)
    if truth is not None:
        facts = dict(truth)
        marks = [Mark(tuple(b), lab, col) for b, lab, col in facts.pop('_marks', [])]
        return Result(task, point.name, facts, marks, frame)
    frame = use[-1] if use else None
    if frame is None:
        return Result(task, point.name, frame=None, error='没有%s图像' % ('红外' if task == 'thermal' else '彩色'))
    fn = RECOGNISERS.get(task)
    if fn is None:
        return Result(task, point.name, frame=frame, error=NOT_DONE)
    return fn(frames if task == 'thermal' else use, point)       # thermal: the colour frames find the floors


def thermal_settings(temps, params):
    """(hot_delta, hot_min_area) of a thermal station: how far above the picture's median a hot spot is (deg C,
    default 8) and its least size in pixels (default 4 on the P2 Pro's 256 x 192, 2 on smaller modules such as the
    80 x 62 one)."""
    small = temps.size < 192 * 256
    return float(params.get('hot_delta', 8.0)), int(params.get('hot_min_area', 2 if small else 4))


def thermal_spots(temps, params):
    """The hot spots of a thermal frame as the station sees them, hottest first (also tools/calibrate.py's
    --floors-by-heat)."""
    from .vision.thermal import hotspots
    delta, area = thermal_settings(temps, params)
    return hotspots(temps, delta_c=delta, min_area=area)


def _thermal(frames, point):
    """The hot floors of the D tower, from the thermal picture and the colour one together (11-20). The tower and its
    floors come from the colour picture: its windows, 'floors' rows of them (vision/thermal.py facade), carried into
    the thermal picture (tower_in_thermal; the thermal module in its higher resting place when the car's own front is
    not in the bottom of its picture, car_front); a floor is hot when a hot spot is on it (tower_spots: 'tower_delta'
    deg C above the tower, default 4.5, each floor on its own). When a floor has none but every floor's heater is
    found together off the floors (heater_offset: the module knocked elsewhere), the floors move onto them.
    'multi_floor' (default true): every hot floor, else the hottest one. The picture: the colour view with the hot
    floors boxed beside the thermal view with their hot spots boxed. Without the windows in the colour picture (no
    colour frame, none found, another thermal camera): the hottest of thermal_spots in 'building_rows' (rows of the
    thermal picture), its floor from them, as before."""
    from .types import Frame
    from .vision import thermal as TH
    thermal = [f for f in frames if f.source == 'thermal']
    colour = [f for f in frames if f.source == 'color' and f.image is not None]
    p = point.params
    building, n = p.get('building', 'D'), int(p.get('floors', 4))
    temps = TH.merge_frames([f.image for f in thermal])
    raised = not TH.car_front(temps)
    fac = geo = None
    for c in reversed(colour[-3:]):                              # the latest first: the car stood longest then
        fac = TH.facade(c.image, n)
        if fac is not None:
            geo = TH.tower_in_thermal(fac, c.image.shape, temps.shape, p.get('thermal_map'), raised)
            break
    if geo is None:
        return _thermal_rows(temps, thermal[-1], point)
    cols, bands = geo
    delta, area = float(p.get('tower_delta', 4.5)), thermal_settings(temps, p)[1]
    spots = TH.tower_spots(temps, cols, bands, delta_c=delta, min_area=area)
    if sum(s is not None for s in spots) < n:
        shift = TH.heater_offset(temps, cols, bands, delta_c=delta, min_area=area)[0]
        if shift is not None and abs(shift) > 0.5 * (bands[0][1] - bands[0][0]):
            bands = [(t + shift, b + shift) for t, b in bands]
            spots = TH.tower_spots(temps, cols, bands, delta_c=delta, min_area=area)
    hot = [(k, s) for k, s in enumerate(spots, 1) if s is not None]
    if hot and not p.get('multi_floor', True):
        hot = [max(hot, key=lambda h: h[1].peak_c)]
    img, kc, kt, x0 = TH.side_by_side(c.image, temps)
    x1, x2 = fac.box[0] * kc, fac.box[2] * kc
    marks = [Mark((x1, y1 * kc, x2, y2 * kc), '%d楼' % k, 'red') for k, _ in hot for y1, y2 in [fac.band(k)]]
    marks += [Mark((s.box[0] * kt + x0, s.box[1] * kt, s.box[2] * kt + x0, s.box[3] * kt),
                   '%d楼 热点 %.1f℃' % (k, s.peak_c), 'red') for k, s in hot]
    if not hot:
        marks = [Mark(tuple(v * kc for v in fac.box), '%s座' % building, 'yellow')]
    floors = [k for k, _ in hot]
    floor = floors[0] if len(floors) == 1 else (floors or None)
    return Result('thermal', point.name, {'building': building, 'floor': floor}, marks,
                  Frame(img, thermal[-1].stamp, 'thermal', {}))


def _thermal_rows(temps, frame, point):
    """The hottest spot of thermal_spots in 'building_rows' (spots outside them are not on the tower: the car's own
    warm front at the bottom of the LSM8062's picture, 11-19 and 11-20); its floor from them and 'floors'. The rows
    stay as set whatever car_front says (the fake thermal camera's pictures have no car in them)."""
    from .vision.thermal import floor_of
    p = point.params
    spots = thermal_spots(temps, p)
    if p.get('building_rows'):
        top, bottom = p['building_rows']
        spots = [s for s in spots if top <= s.centroid[1] <= bottom]
    marks = [Mark(s.box, '热点 %.1f℃' % s.peak_c, 'red') for s in spots[:1]]
    floor = None
    if spots and p.get('building_rows'):
        floor = floor_of(spots[0].centroid[1], top, bottom, int(p.get('floors', 4)))
    return Result('thermal', point.name, {'building': p.get('building', 'D'), 'floor': floor}, marks, frame)


def _meter(frames, point):
    # one misread frame must not decide: majority text over all frames, ties to the latest frame
    from .vision.lcd import read_lcd
    reads = [(r, f) for f in frames for r in [read_lcd(f.image)] if r is not None]
    if not reads:
        return Result('meter', point.name, {'reading': None}, [], frames[-1])
    votes = [r.text for r, _ in reads]
    r, frame = max(reversed(reads), key=lambda rf: votes.count(rf[0].text))
    label = '电表屏幕 %s（%d/%d 帧一致）' % (r.raw, votes.count(r.text), len(frames))
    return Result('meter', point.name, {'reading': r.text}, [Mark(r.box, label, 'plate')], frame,
                  agree=votes.count(r.text) / float(len(frames)))


def _noentry(frames, point):
    """The referee puts the sign at one of two places (rules p8); mission.find_sign looks at each in turn (params
    'view': 1 or 2, 'ahead_x' the lane at that place). Only a no-straight sign in that lane counts: box centre within
    `ahead_x` (fractions of the width). 'faint': a no-straight sign off the lane, or a plain red ring in it (a hint,
    used only when neither place shows the sign)."""
    from .vision.noentry import find_signs
    frame = frames[-1]
    lo, hi = point.params.get('ahead_x', (0.25, 0.75))
    width = frame.image.shape[1]
    found = [s for s in find_signs(frame.image) if s.score >= 0.5]

    def in_lane(s):
        return lo * width <= (s.box[0] + s.box[2]) / 2 <= hi * width
    signs = [s for s in found if s.kind == 'no_straight']
    ahead = [s for s in signs if in_lane(s)]
    rings = [s for s in found if s.kind != 'no_straight' and in_lane(s)]
    marks = [Mark(s.box, '禁止直行 %.2f%s' % (s.score, '' if s in ahead else '（不在本车道）'),
                  'red' if s in ahead else 'other') for s in signs[:2]]
    if not ahead:
        marks += [Mark(s.box, '疑似（红圈）%.2f' % s.score, 'other') for s in rings[:1]]
    facts = {'present': bool(ahead), 'faint': not ahead and bool(signs or rings), 'place': int(point.params.get('view', 1))}
    return Result('noentry', point.name, facts, marks, frame)


def _people(frames, point):
    """legacy.people; where the station also counts e-bikes, a person the reference figures do not confirm
    ('unknown') with nearly a bike's box and nothing above it is that bike, not a person (legacy.people)."""
    from . import legacy
    return legacy.people(frames, point, bikes_of=_bike_boxes if 'bikes' in point.tasks else None)


def bike_detections(frame):
    """Bikes in a frame, detected once and kept in frame.meta for the other tasks of the station; one box per bike
    (vision/bikes.py one_per_bike: a bike found as standing and as fallen counts once)."""
    if 'bikes' not in frame.meta:
        from .vision.bikes import detector, one_per_bike
        frame.meta['bikes'] = one_per_bike(detector()(frame.image))
    return frame.meta['bikes']


def _bike_boxes(frame):
    try:
        return [b.box for b in bike_detections(frame)]
    except (ImportError, FileNotFoundError):            # no bike model: nothing to exclude
        return []


def _plate(frames, point):
    from . import legacy
    return legacy.plate(frames, point)


def _px(frame, roi):
    """Fractions (x1, y1, x2, y2) of the image -> pixel box."""
    H, W = frame.image.shape[:2]
    return (int(roi[0] * W), int(roi[1] * H), int(roi[2] * W), int(roi[3] * H))


def _mode(values):
    """Most common value, ties to the latest."""
    return max(reversed(values), key=values.count)


_SCALES = {}


def _gauge_model(name):
    """Tick tables measured by tools/calibrate.py gauge (params 'gauge_scale': a file in config/), else the
    built-in ones of the rules photo."""
    from .vision.gauge import DELI_9011
    if not name:
        return DELI_9011
    import os
    path = name if os.path.isabs(name) else os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', 'config', name)
    if path not in _SCALES:
        from .vision.gauge_calib import load_scale
        _SCALES[path] = load_scale(path)
    return _SCALES[path]


def _gauge(frames, point):
    from .vision.gauge import read_gauge
    model = _gauge_model(point.params.get('gauge_scale'))
    reads = [(r, f) for f in frames for r in [read_gauge(f.image, model)] if r is not None]
    if not reads:
        return Result('gauge', point.name, {'temperature': None, 'humidity': None}, [], frames[-1])
    t, h = _mode([r.temperature for r, _ in reads]), _mode([r.humidity for r, _ in reads])
    match = [(r, f) for r, f in reads if r.temperature == t and r.humidity == h]
    r, frame = (match or reads)[-1]
    cx, cy, R = r.centre[0], r.centre[1], r.radius * 1.1
    marks = [Mark((int(cx - R), int(cy - R), int(cx + R), int(cy + R)), '温湿度表', 'other'),
             Mark(_line_box(r.temp_needle), '温度指针 %d度' % t, 'red', polygon=_line(r.temp_needle)),
             Mark(_line_box(r.hum_needle), '湿度指针 %d%%' % h, 'plate', polygon=_line(r.hum_needle))]
    return Result('gauge', point.name, {'temperature': t, 'humidity': h}, marks, frame,
                  agree=len(match) / float(len(frames)))


def _line(seg):
    return [tuple(int(round(v)) for v in seg[0]), tuple(int(round(v)) for v in seg[1])]


def _line_box(seg):
    (x0, y0), (x1, y1) = seg
    return (int(min(x0, x1)), int(min(y0, y1)), int(max(x0, x1)) + 1, int(max(y0, y1)) + 1)


def _fire(frames, point):
    """Flame stickers of one building, the most common count over the frames. The building is found in the picture
    (vision/fire.py find_building_flames: the facade each flame is on); params 'roi' only hints which building
    when several are in view, it is not a limit. facts 'roof_cut': the top edge of the picture cuts the building,
    so flames may be missing. The building name is read on its roof plate (vision/building.py), else params
    'building'. 'read_name': false skips the OCR."""
    from .vision.fire import find_building_flames
    p = point.params
    roi = p.get('roi')
    got_all = []
    for f in frames:
        W = f.image.shape[1]
        got_all.append(find_building_flames(f.image, (roi[0] * W, roi[2] * W) if roi else None))
    per = [g[0] for g in got_all]
    n = _mode([len(x) for x in per])
    i = max(k for k in range(len(per)) if len(per[k]) == n)
    cut = any(g[1]['roof_cut'] for g in got_all if g[1])
    marks = [Mark(fl.box, '火焰标志 %.2f' % fl.score, 'red') for fl in per[i]]
    if cut:
        marks.append(Mark((0, 0, frames[i].image.shape[1], 6), '楼顶被画面上沿切掉', 'other'))
    info = got_all[i][1]
    if info:
        area = (info['box'][0], 0, info['box'][2], info['box'][3])
    else:
        area = _px(frames[-1], roi or (0.15, 0.0, 0.85, 1.0))
    building = p.get('building', '楼宇')
    if p.get('read_name', True):
        try:
            from .vision.building import read_name
            got = read_name(frames, area)
        except ImportError:                                # no OCR installed: the configured name
            got = None
        if got:
            building = got[0]
            marks.append(Mark(got[1], '楼名 %s %.2f' % (got[0], got[2]), 'plate'))
    return Result('fire', point.name, {'building': building, 'count': n, 'roof_cut': bool(cut)}, marks, frames[i],
                  agree=sum(len(x) == n for x in per) / float(len(per)))


def building_names(frames, point):
    """The roof plates read at a point other than the buildings' own (their plates are cut off there): params
    'names' {fire point: [x1, y1, x2, y2] the building in this point's picture, fractions} -> {fire point: (name,
    box in pixels, confidence) or None}. The plates are read in the whole upper picture and given to the buildings
    by where they are, left to right (vision/building.py read_names): the boxes only tell which building is which,
    a building moved or the car stopped a little turned still gets its name. Offline a frame may carry the
    answers in meta['truth']['names'] ({fire point: name or None})."""
    names = point.params.get('names') or {}
    colour = [f for f in frames if f.source == 'color']
    truth, _ = _truth('names', colour)
    if truth is not None:
        return {k: (truth[k], (0, 0, 1, 1), 1.0) if truth.get(k) else None for k in names}
    if not colour or not names:
        return {k: None for k in names}
    from .vision import building
    W = colour[-1].image.shape[1]
    hints = {k: (roi[0] + roi[2]) / 2.0 * W for k, roi in names.items()}
    try:
        return building.read_names(colour, hints)
    except ImportError:                                    # no OCR installed
        return {k: None for k in names}


def _bikes(frames, point):
    """In a street block every e-bike counts as parked illegally, standing or lying; in the parking area the
    standing ones are normal and the ones lying on the ground fallen (rules p17, organisers' answer 11). Only
    bikes whose foot point (bottom centre) lies in 'roi' count (the block or the parking area in the image; at a
    street station the same 'roi' as the people task), at least 'bikes_min_height' of the image height tall;
    'bikes_ignore': class names not to count. The count is the most common one over the frames. In a street, a bike
    stands among the street's figures: where the people task found the figures' horizon (frame meta 'street_depth',
    legacy.people), a bike whose foot is less than STREET_DEPTH of the farthest figure's depth below the horizon is
    farther away, in another block (a model trained without the 11-16 20:53 photos found one at A_street_w, 79 px
    below the horizon, the figures 386-461 px and the street's bike 278 px: the street merge takes the largest
    count, so one such bike makes 1 into 2).
    A look from several headings at one stop (params views, mission.Runner.look_around: frame meta view, view_yaw,
    hfov) is counted by _bikes_views; frames without them as always."""
    p = point.params
    rx1, ry1, rx2, ry2 = p.get('roi', (0.0, 0.0, 1.0, 1.0))
    min_h, ignore = float(p.get('bikes_min_height', 0.0)), set(p.get('bikes_ignore', ()))
    parking = p.get('area') == 'parking'

    def keep(b, f):
        H, W = f.image.shape[:2]
        x1, y1, x2, y2 = b.box
        depth = None if parking else f.meta.get('street_depth')
        return (b.name not in ignore and rx1 <= (x1 + x2) / 2 / W <= rx2 and ry1 <= y2 / H <= ry2
                and y2 - y1 >= min_h * H and (depth is None or y2 - depth[0] >= STREET_DEPTH * depth[1]))
    views, failed = view_groups(frames), None
    if len(views) > 1:
        try:
            return _bikes_views(views, point, keep, parking)
        except Exception as e:                  # the count must not be lost: the station's own look, said so
            failed = '%s: %s' % (type(e).__name__, e)
    frames = views[0]
    per = [[b for b in bike_detections(f) if keep(b, f)] for f in frames]
    counts = [(sum(not b.fallen for b in x), sum(b.fallen for b in x)) for x in per]
    keys = counts if parking else [sum(c) for c in counts]
    key = _mode(keys)
    i = max(k for k in range(len(per)) if keys[k] == key)
    if parking:
        facts = {'area': 'parking', 'normal': key[0], 'fallen': key[1]}
        marks = [Mark(b.box, '非机动车 %s %.2f' % ('倒伏' if b.fallen else '正常', b.score), 'red' if b.fallen else 'green')
                 for b in per[i]]
    else:                                       # in a block every one counts, standing or not: no state on the picture
        facts = {'street': p['street'], 'illegal': key}
        marks = [Mark(b.box, '违停非机动车 %.2f' % b.score, 'red') for b in per[i]]
    if failed:                                  # mission.Runner.annotate says it
        frames[i].meta.update(views_error=failed, views_n=len(views))
    return Result('bikes', point.name, facts, marks, frames[i], agree=keys.count(key) / float(len(keys)))


def view_groups(frames):
    """The frames of a look from several headings at one stop (mission.Runner.look_around: meta view 0, 1, ... with
    view_yaw), by view in that order; [frames] when they carry no view. Views whose heading is not known cannot be
    merged: only the station's own (view 0) then."""
    if not any('view' in f.meta for f in frames):
        return [frames]
    groups = {}
    for f in frames:
        groups.setdefault(int(f.meta.get('view', 0)), []).append(f)
    views = [groups[k] for k in sorted(groups)]
    if not all(f.meta.get('view_yaw') is not None for g in views for f in g):
        return views[:1]
    return views


def _bikes_views(views, point, keep, parking):
    """A look from several headings at one stop (params views, 11-20: the parking row is wider than one picture leaves
    room for): the k-th frames of the views make one count (vision/bikes.py merge_views: each bike once, by its
    bearing; headings from frame meta view_yaw), the most common count over k as with one view. With params
    views_depth (m, how far the row is from the car) the bearings are from the car's centre at the station's own look
    (frame meta view_xy: where the car's centre was at each view; the camera CAMERA_AHEAD_M ahead of it). The picture:
    the views side by side (side_by_side), the bikes counted boxed where they were counted, the splits drawn."""
    import math
    from .framing import HFOV_DEG
    from .vision.bikes import View, merge_views
    depth = point.params.get('views_depth')
    origin = views[0][0].meta.get('view_xy')
    if not all(f.meta.get('view_xy') is not None for g in views for f in g):
        depth = None                            # where a view was taken is not known: from each camera

    def view(f):
        yaw = f.meta['view_yaw']
        offset = None
        if depth:
            x, y = f.meta['view_xy']
            offset = (x + CAMERA_AHEAD_M * math.cos(yaw) - origin[0], y + CAMERA_AHEAD_M * math.sin(yaw) - origin[1])
        return View(math.degrees(yaw), f.image.shape[1], [b for b in bike_detections(f) if keep(b, f)],
                    float(f.meta.get('hfov', HFOV_DEG)), offset)
    pairs = [[g[min(k, len(g) - 1)] for g in views] for k in range(max(len(g) for g in views))]
    merged = [merge_views([view(f) for f in fs], depth=depth) for fs in pairs]
    counts = [(sum(not b.fallen for _, b in m.bikes), sum(b.fallen for _, b in m.bikes)) for m in merged]
    keys = counts if parking else [sum(c) for c in counts]
    key = _mode(keys)
    i = max(k for k in range(len(keys)) if keys[k] == key)
    frame, marks = side_by_side(pairs[i], merged[i], parking)
    if parking:
        facts = {'area': 'parking', 'normal': key[0], 'fallen': key[1]}
    else:
        facts = {'street': point.params['street'], 'illegal': key}
    return Result('bikes', point.name, facts, marks, frame, agree=keys.count(key) / float(len(keys)))


VIEW_GAP_PX = 8         # between the pictures of one look side by side
# the Dabai ahead of the car's turning centre (nav_tune_1116/layout_1117/RESULT.md: the laser bins, the 15:39 photo)
CAMERA_AHEAD_M = 0.10


def side_by_side(frames, merged, parking):
    """The pictures of a look from several headings (merged: vision/bikes.py merge_views of frames) left to right on
    one canvas, VIEW_GAP_PX apart: a Frame (meta panes: [(x1, x2)] the columns of each picture, left to right;
    view_yaws, splits, clear: deg) and the marks: the bikes counted, each in the picture it was counted in, and every
    split as a line in both pictures next to it."""
    import numpy as np
    from .types import Frame
    imgs = [frames[i].image for i in merged.order]
    H = max(im.shape[0] for im in imgs)
    panes, x = [], 0
    for im in imgs:
        panes.append((x, x + im.shape[1]))
        x += im.shape[1] + VIEW_GAP_PX
    canvas = np.full((H, x - VIEW_GAP_PX, 3), 30, np.uint8)
    for im, (x1, x2) in zip(imgs, panes):
        canvas[:im.shape[0], x1:x2] = im
    at = {i: k for k, i in enumerate(merged.order)}
    marks = []
    for i, b in merged.bikes:
        dx = panes[at[i]][0]
        box = (b.box[0] + dx, b.box[1], b.box[2] + dx, b.box[3])
        if parking:
            marks.append(Mark(box, '非机动车 %s %.2f' % ('倒伏' if b.fallen else '正常', b.score),
                              'red' if b.fallen else 'green'))
        else:
            marks.append(Mark(box, '违停非机动车 %.2f' % b.score, 'red'))
    top = int(0.3 * H)
    for k, s in enumerate(merged.splits):
        for side, i in (('左', merged.order[k]), ('右', merged.order[k + 1])):
            x1, x2 = panes[at[i]]
            u = merged.views[i].column(s, merged.depth)
            if 0 <= u < x2 - x1:
                xs = int(round(x1 + u))
                marks.append(Mark((xs - 2, top, xs + 3, H), '分界：%s边的车按这张数' % side, 'yellow',
                                  polygon=[(xs, top), (xs, H - 1)]))
    meta = {'panes': panes, 'view_yaws': [round(merged.views[i].heading, 2) for i in merged.order],
            'splits': [round(s, 2) for s in merged.splits],
            'clear': [None if d is None else round(d, 2) for d in merged.clear], 'depth': merged.depth}
    return Frame(canvas, max(f.stamp for f in frames), 'color', meta), marks


STREET_DEPTH = 0.5
_STICKERS = None
DEFAULT_BINS = [(0.00, 0.45, 0.25, 1.0), (0.25, 0.45, 0.50, 1.0), (0.50, 0.45, 0.75, 1.0), (0.75, 0.45, 1.00, 1.0)]
BIN_RGB = {'grey': (150, 150, 150), 'blue': (40, 120, 255), 'green': (40, 230, 90), 'red': (255, 40, 40)}


def bin_areas(params):
    """params 'bins': the calibrated places of the bins, [[x1, y1, x2, y2], ...] left to right. The old form
    [[bin, [x1, y1, x2, y2]], ...] is read as its areas: the names in it no longer count."""
    return [tuple(b[1]) if len(b) == 2 and isinstance(b[0], str) else tuple(b) for b in params.get('bins', DEFAULT_BINS)]


# a found bin's area: its body and around it, as the bins were cut out to train the lid model (the whole bin with its
# lid and 30 px to the sides, 70 above, 25 below at 1920 x 1080: runs/finals/map_20261113/crop_lids.py)
AREA_PAD = (0.12, 0.35, 0.12, 0.08)         # of a bin's width (sides) and of its body's height (above, below)
STICKER_BELOW = 0.25    # the sticker is read with this much below the body: it sits at the bottom of the front, down
#                         to the body's lower edge (11-17 09:49: 易拉罐 read as 水银温度计 with 0.08 below)


def located_areas(row, W, H, below=None):
    """Pixel areas (x1, y1, x2, y2) of the bins of vision/bins.py locate(): each body with AREA_PAD around it (below:
    another share of the body's height under it)."""
    w, h = row.width, row.rows[1] - row.rows[0]
    below = AREA_PAD[3] if below is None else below
    return [(max(0, int(x1 - AREA_PAD[0] * w)), max(0, int(y1 - AREA_PAD[1] * h)),
             min(W, int(x2 + AREA_PAD[2] * w)), min(H, int(y2 + below * h))) for x1, y1, x2, y2 in
            (b.box for b in row.bins)]


def agrees(row, areas, told):
    """Do the calibrated areas hold the bins vision/bins.py locate() found in the picture? Every bin found stands (its
    middle) in an area told its colour, and an area told grey holds the grey bin found (none found: no)."""
    def holds(k, b):
        return areas[k][0] <= (b.box[0] + b.box[2]) / 2.0 < areas[k][2]
    if not all(any(holds(k, b) and told[k][0] == b.colour for k in range(len(areas))) for b in row.bins):
        return False
    return all(any(holds(k, b) for b in row.bins if b.colour == 'grey') for k, (c, _) in enumerate(told) if c == 'grey')


def _garbage(frames, point):
    """The places of the bins are fixed, their order is random every round (training 2026-11-09). Calibrated places
    (params 'bins', default the four quarters of the lower picture) are told by their colour shares averaged over the
    frames (vision/bins.py assign_colours: grey other, blue recyclable, green kitchen, red hazardous; an area without a
    clear colour of its own gets the one colour left over, else a guess; facts 'by' says which). They are checked
    against the bins found in the picture (vision/bins.py locate: the red, green and blue bodies by their hue, the grey
    one by its likeness to them): the car stops a few cm / degrees off the point, and an area showing only the mat had
    no colour and was taken for the grey bin (11-16 20:53, 11-17 00:24 / 00:34). When they do not agree (agrees()),
    the bins found are the areas, each told by its own colour. In each bin's area the garbage sticker
    (vision/garbage.py) and the lid state (vision/bins.py), each the most common answer over the frames."""
    global _STICKERS
    import os
    from .vision.bins import BIN_OF_COLOUR, COLOURS, BinColour, assign_colours, colour_shares, lid_state, locate
    from .vision.garbage import StickerClassifier
    if _STICKERS is None:
        _STICKERS = StickerClassifier(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'garbage'))
    # the bins are found on the frame that shows the most of them, the latest of those (11-17 12:33: the grey bin near
    # the picture's edge found on two of three frames); that frame is the one put out
    rows = [locate(f.image) for f in frames]
    k = max(range(len(frames)), key=lambda i: (len(rows[i].bins) if rows[i] is not None else -1, i))
    frame, row = frames[k], rows[k]
    areas = [_px(frame, roi) for roi in bin_areas(point.params)]
    crops = [[f.image[y1:y2, x1:x2] for f in frames] for x1, y1, x2, y2 in areas]
    colours = []
    for cs in crops:
        per = [colour_shares(c) for c in cs]
        colours.append(BinColour({c: sum(p.shares[c] for p in per) / len(per) for c in per[0].shares}, per[-1].boxes))
    told = assign_colours(colours)
    H, W = frame.image.shape[:2]
    seen = {b.colour: b.box for b in row.bins} if row is not None else {}     # the bodies found, marked as they are
    # the sticker of a bin found is read around that bin only: an area wider than its bin also searches the mat beside
    # it (11-17 09:49: a 'sticker' at the picture's left edge, another on the light mat between two bins)
    on_bin = dict(zip(seen, located_areas(row, W, H, STICKER_BELOW))) if row is not None else {}
    # the bins as found: when the areas do not hold them, or when the areas are the default quarters and all four are
    # found. Calibrated areas that hold them are kept.
    if row is not None and (not agrees(row, areas, told) or ('bins' not in point.params and len(row.bins) == len(COLOURS))):
        areas = located_areas(row, W, H)
        crops = [[f.image[y1:y2, x1:x2] for f in frames] for x1, y1, x2, y2 in areas]
        colours, told = [None] * len(areas), [(b.colour, 'colour') for b in row.bins]
    bins, marks, agree = [], [], 1.0
    for place, ((x1, y1, x2, y2), cs, colour, (c, how)) in enumerate(zip(areas, crops, colours, told), 1):
        if c is None:                                       # a fifth area: no colour left for it
            continue
        name = BIN_OF_COLOUR[c]
        sx1, sy1, sx2, sy2 = on_bin.get(c, (x1, y1, x2, y2))
        votes = [_STICKERS.classify(f.image[sy1:sy2, sx1:sx2]) for f in frames]
        names = [m.name for m in votes if m is not None]
        item = _mode(names) if names else None
        lids = [lid_state(x) for x in cs]
        states = [s.open for s in lids if s.open is not None]
        is_open = _mode(states) if states else None
        agree = min(agree, states.count(is_open) / float(len(cs)) if states else 0.0,
                    names.count(item) / float(len(cs)) if names else 0.0)
        bins.append({'bin': name, 'open': is_open, 'item': item, 'colour': c, 'by': how, 'place': place})
        lid = next((s for s in reversed(lids) if s.open is is_open and s.box is not None), None) if is_open is not None else None
        if c in seen and x1 <= (seen[c][0] + seen[c][2]) / 2.0 < x2:      # the body found in the picture
            box = seen[c]
        else:
            bx1, by1, bx2, by2 = lid.box if lid is not None else colour.boxes.get(c) or (0, 0, x2 - x1, y2 - y1)
            box = (x1 + bx1, y1 + by1, x1 + bx2, y1 + by2)
        state = '开闭未识别' if is_open is None else '%s %.2f' % ('打开' if is_open else '关闭', lid.score if lid else 0.0)
        marks.append(Mark(box, '%s垃圾桶 %s%s %s' % (BIN_NAMES[name], S.COLOUR_NAMES[c], S.HOW_NAMES[how], state),
                          BIN_RGB[c]))
        best = next((m for m in reversed(votes) if m is not None and m.name == item), None)
        if best is not None:
            bx1, by1, bx2, by2 = best.box
            marks.append(Mark((sx1 + bx1, sy1 + by1, sx1 + bx2, sy1 + by2), '%s垃圾桶 贴纸：%s %.2f' % (
                BIN_NAMES[name], item, best.score), 'plate'))
    return Result('garbage', point.name, {'bins': bins}, marks, frame, agree=agree)


BIN_NAMES = {'recyclable': '可回收', 'other': '其他', 'kitchen': '厨余', 'hazardous': '有害'}
RECOGNISERS = {'thermal': _thermal, 'meter': _meter, 'noentry': _noentry, 'people': _people, 'plate': _plate,
               'gauge': _gauge, 'fire': _fire, 'garbage': _garbage, 'bikes': _bikes}
