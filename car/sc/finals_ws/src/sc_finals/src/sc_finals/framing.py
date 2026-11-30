"""Is the target of a station all in the picture (pure functions, no ROS, no motion)?

After the recognisers ran, check_*() looks at what they found (boxes in pixels) and says whether it is complete, which
side the picture cuts, and how the car could look again: turn_deg (+ = turn left, counter-clockwise, as ROS yaw) or
back_cm (+ = move back, - = move closer), for one more move_base goal at the station (the organisers do not allow
/cmd_vel at a station, answer 10 of 11-13). Nothing here moves the car: mission.py decides whether to use it.

Geometry: a pinhole camera of horizontal field of view hfov_deg (Dabai colour 86 deg; square pixels, so the vertical
one follows from the picture's shape). distance_m is how far the target is; the defaults (DISTANCE) are estimates of
the school sandbox, pass the measured one when known. Turns are limited to MAX_TURN_DEG and moves to MAX_BACK_CM (the
lane is 0.6 m wide); a correction beyond them is still reported, with 'reachable' false: the point must be changed.

Kinds:
  building  find_building_flames' box and roof_cut (vision/fire.py) and whether the roof name plate was read
  plate     the plate box (legacy.plate's mark): cut, too small (< PLATE_MIN_W of the width), off the middle
  parking   the e-bike boxes of the parking area: the leftmost / rightmost bike at an edge
  bins      the bins vision/bins.py locate() finds in the picture (red / green / blue by their hue, the grey one by its
            likeness to them): a bin at an edge, or out of the picture (beyond the side where the row leaves no room)
  gauge     the dial (centre, radius) of vision/gauge.py: cut, too small (< GAUGE_MIN_R of the height), off the middle
  meter     the LCD box of vision/lcd.py: cut, too small
from_result(kind, result) takes the boxes from a tasks Result (marks, facts), so no recogniser runs twice.
"""
import math
from dataclasses import dataclass, field, replace

HFOV_DEG = 86.0
EDGE = 0.015                    # of the width / height: a box this close to the edge is cut by it
MARGIN = 0.03                   # where a correction brings the cut side to, from the edge
STEP = 0.06                     # of the width: how much is assumed missing when nothing tells how much
MAX_TURN_DEG = 15.0
MAX_BACK_CM = 15.0
DISTANCE = {'building': 0.9, 'plate': 0.5, 'parking': 0.7, 'bins': 0.6, 'gauge': 0.5, 'meter': 0.5}
PLATE_MIN_W = 0.06              # a plate narrower than this (of the width) is read badly (at the station 0.12-0.13)
GAUGE_MIN_R = 0.065             # of the height: smaller is read badly (11-14: r 0.063 not read, 0.066 read)
METER_MIN_W = 0.055
CENTRE_TOL = 0.25               # of the width: a plate / dial farther than this from the middle is turned to
SIDES = ('left', 'right', 'top', 'bottom')
NAMES = {'left': '左边', 'right': '右边', 'top': '上边', 'bottom': '下边'}


@dataclass
class Framing:
    kind: str
    ok: bool                                   # all of the target is in the picture, big enough
    cut: tuple = ()                            # sides of the picture that cut it
    issues: tuple = ()                         # what is wrong, in Chinese (for the log and the field check)
    turn_deg: float = 0.0                      # + = turn left (counter-clockwise)
    back_cm: float = 0.0                       # + = move back, - = closer
    reachable: bool = True                     # the correction fits MAX_TURN_DEG / MAX_BACK_CM
    extra: dict = field(default_factory=dict)

    def line(self):
        """One line in Chinese: '拍全了' or what is cut and what to do."""
        if self.ok:
            return '%s：拍全了' % KIND_NAMES.get(self.kind, self.kind)
        todo = []
        if self.turn_deg:
            todo.append('往%s转 %.0f°' % ('左' if self.turn_deg > 0 else '右', abs(self.turn_deg)))
        if self.back_cm:
            todo.append('%s %.0f cm' % ('后退' if self.back_cm > 0 else '前进', abs(self.back_cm)))
        tail = ('，建议' + '、'.join(todo)) if todo else ''
        if not self.reachable:
            tail += '（超过一次纠偏的上限，要改点位）'
        return '%s：%s%s' % (KIND_NAMES.get(self.kind, self.kind), '；'.join(self.issues), tail)


KIND_NAMES = {'building': '楼宇', 'plate': '车牌', 'parking': '停车区', 'bins': '垃圾桶', 'gauge': '温湿度表', 'meter': '电表'}


def _focal(W, hfov_deg):
    return (W / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def turn_to_bring_in(W, x_now, x_want, hfov_deg=HFOV_DEG):
    """Degrees to turn (+ = left) so that what is at column x_now (pixels, may be outside 0..W) comes to x_want."""
    f = _focal(W, hfov_deg)
    return math.degrees(math.atan((W / 2.0 - x_now) / f) - math.atan((W / 2.0 - x_want) / f))


def back_to_fit(span_now, span_want, distance_m):
    """cm to move back (+) / closer (-) so that a target now span_now (pixels, from the image centre or wide) is
    span_want: the size goes with 1 / distance."""
    if span_want <= 0 or span_now <= 0:
        return 0.0
    return 100.0 * distance_m * (span_now / float(span_want) - 1.0)


def _edges(shape, box, edge=EDGE):
    H, W = shape[:2]
    x1, y1, x2, y2 = box
    out = []
    if x1 <= edge * W:
        out.append('left')
    if x2 >= (1 - edge) * W:
        out.append('right')
    if y1 <= edge * H:
        out.append('top')
    if y2 >= (1 - edge) * H:
        out.append('bottom')
    return out


def _finish(kind, cut, issues, turn, back, extra=None):
    reachable = abs(turn) <= MAX_TURN_DEG + 1e-9 and abs(back) <= MAX_BACK_CM + 1e-9
    turn = max(-MAX_TURN_DEG, min(MAX_TURN_DEG, turn))
    back = max(-MAX_BACK_CM, min(MAX_BACK_CM, back))
    return Framing(kind, not issues, tuple(s for s in SIDES if s in cut), tuple(issues), round(turn, 1), round(back, 1),
                   reachable, dict(extra or {}))


def _sideways(kind, shape, left_cut, right_cut, missing_px, span, distance_m, hfov_deg, issues, extra=None):
    """turn / back for targets cut on the left and / or right: one side -> turn it in; both -> move back until
    the whole span (pixels, the visible one + what is missing) fits between the margins."""
    H, W = shape[:2]
    m = MARGIN * W
    turn = back = 0.0
    if left_cut and right_cut:
        back = back_to_fit(span + 2 * missing_px, W - 2 * m, distance_m)
    elif left_cut:
        turn = turn_to_bring_in(W, -missing_px, m, hfov_deg)
    elif right_cut:
        turn = turn_to_bring_in(W, W + missing_px, W - m, hfov_deg)
    return turn, back


def check_building(shape, box, roof_cut, name_read=True, top_cover=0.0, flame_h=None, distance_m=None,
                   hfov_deg=HFOV_DEG):
    """box: the building (find_building_flames info['box']: its columns, rows of its flames); roof_cut: its highest
    flame touches the top edge; name_read: its roof name plate was read; top_cover: share of the top rows that are
    the building's wall. The roof is cut when roof_cut, or when the name plate was not read and the wall reaches the
    top edge (a building whose roof is in the picture shows its plate). flame_h: a flame's height in pixels (how
    much room the roof plate needs above the highest flame, default 0.09 of the height)."""
    H, W = shape[:2]
    d = distance_m or DISTANCE['building']
    x1, y1, x2, y2 = box
    cut, issues = [s for s in _edges(shape, (x1, 0, x2, H)) if s in ('left', 'right')], []
    top = bool(roof_cut) or (not name_read and top_cover >= 0.5)
    if top:
        cut.append('top')
        issues.append('楼顶被画面上沿切掉' + ('（最上面的火焰贴着上沿，可能少数）' if roof_cut else '（楼名牌不在画面里）'))
    for s in ('left', 'right'):
        if s in cut:
            issues.append('楼的%s被画面切掉' % NAMES[s])
    fh = flame_h or 0.09 * H
    turn, back = _sideways('building', shape, 'left' in cut, 'right' in cut, STEP * W, x2 - x1, d, hfov_deg, issues)
    if top:                                    # the plate needs ~2 flame heights above the highest flame
        need = max(fh, 2 * fh - y1)
        back = max(back, back_to_fit(H / 2.0 + need, H / 2.0 - MARGIN * H, d))
    return _finish('building', cut, issues, turn, back, {'box': tuple(box)})


def check_plate(shape, box, distance_m=None, hfov_deg=HFOV_DEG):
    """The plate box: cut by an edge, too small to read well, or far from the middle (turn to it)."""
    H, W = shape[:2]
    d = distance_m or DISTANCE['plate']
    if box is None:
        return _finish('plate', [], ['没找到车牌'], 0.0, 0.0)
    x1, y1, x2, y2 = box
    cut = _edges(shape, box)
    issues = ['车牌被画面%s切掉' % NAMES[s] for s in cut]
    cx = (x1 + x2) / 2.0
    turn = back = 0.0
    if 'left' in cut or 'right' in cut or abs(cx - W / 2.0) > CENTRE_TOL * W:
        if not cut:
            issues.append('车牌偏离画面中间')
        turn = turn_to_bring_in(W, cx, W / 2.0, hfov_deg)
    if x2 - x1 < PLATE_MIN_W * W and not cut:
        issues.append('车牌太小（%.2f 画面宽）' % ((x2 - x1) / float(W)))
        back = back_to_fit(x2 - x1, PLATE_MIN_W * W * 1.5, d)
    return _finish('plate', cut, issues, turn, back, {'box': tuple(box)})


def _row(kind, shape, boxes, expected, word, distance_m, hfov_deg, edge=EDGE):
    """A row of like targets side by side (bikes, bins): the leftmost / rightmost one at an edge, fewer than
    expected; how much is missing from the median width of the whole ones."""
    H, W = shape[:2]
    d = distance_m or DISTANCE[kind]
    issues = []
    if not boxes:
        return _finish(kind, [], ['画面里没找到%s' % word], 0.0, 0.0)
    left_cut = any('left' in _edges(shape, b, edge) for b in boxes)
    right_cut = any('right' in _edges(shape, b, edge) for b in boxes)
    whole = [b[2] - b[0] for b in boxes
             if 'left' not in _edges(shape, b, edge) and 'right' not in _edges(shape, b, edge)]
    typical = sorted(whole)[len(whole) // 2] if whole else STEP * W
    missing = 0.0
    for side, cut_here, pick in (('左', left_cut, min(boxes, key=lambda b: b[0])),
                                 ('右', right_cut, max(boxes, key=lambda b: b[2]))):
        if not cut_here:
            continue
        seen = pick[2] - pick[0]
        missing = max(missing, typical - seen)
        how = '被画面切掉一部分' if seen < 0.7 * typical else '贴着画面边'
        issues.append('最%s边的%s%s' % (side, word, how))
    missing = max(missing, 0.25 * typical) if (left_cut or right_cut) else 0.0
    if expected and len(boxes) < expected and not (left_cut or right_cut):
        issues.append('只看到 %d 个%s，应有 %d 个' % (len(boxes), word, expected))
    span = max(b[2] for b in boxes) - min(b[0] for b in boxes)
    turn, back = _sideways(kind, shape, left_cut, right_cut, missing, span, d, hfov_deg, issues)
    cut = (['left'] if left_cut else []) + (['right'] if right_cut else [])
    return _finish(kind, cut, issues, turn, back, {'n': len(boxes)})


def check_parking(shape, bike_boxes, expected=None, distance_m=None, hfov_deg=HFOV_DEG, panes=None):
    """The e-bikes of the parking area (vision/bikes boxes; standing and lying). panes: [(x1, x2), ...] the columns of
    pictures side by side, left to right (one stop turned to several headings, tasks._bikes_views): the row's ends
    are checked against the first picture's left side and the last one's right (EDGE of one picture's width); no
    turn or move is worked out, the headings are the station's (params views)."""
    if not panes or len(panes) < 2:
        return _row('parking', shape, list(bike_boxes), expected, '非机动车', distance_m, hfov_deg)
    x0, W = panes[0][0], panes[-1][1] - panes[0][0]
    boxes = [(b[0] - x0, b[1], b[2] - x0, b[3]) for b in bike_boxes]
    edge = EDGE * min(x2 - x1 for x1, x2 in panes) / float(W)
    return replace(_row('parking', (shape[0], W), boxes, expected, '非机动车', distance_m, hfov_deg, edge),
                   turn_deg=0.0, back_cm=0.0, reachable=True)


def check_bins(image, expected=4, distance_m=None, hfov_deg=HFOV_DEG, answered=0):
    """The bins as vision/bins.py locate() finds them (the red, green and blue ones by their hue, the grey one by its
    likeness to them): one cut by a side of the picture, or fewer than `expected` seen. Bins not seen stand a pitch
    apart beyond the side the row says (Row.missing): turned in with the rest. answered: how many bins the recogniser
    told (tasks._garbage, from its areas too): all of them -> none is out of the picture. extra: 'colours' of the
    coloured ones seen, 'grey' where the grey one is: 'left' / 'middle' / 'right' of the row, 'left?' / 'right?' out
    of the picture on that side, None not known."""
    from .vision.bins import locate
    H, W = image.shape[:2]
    row = locate(image)
    if row is None:
        return _finish('bins', [], ['画面里没找到垃圾桶'], 0.0, 0.0, {'n': 0, 'colours': [], 'grey': None})
    boxes = [b.box for b in row.bins]
    if answered >= expected:
        expected = len(boxes)
    f = _row('bins', image.shape, boxes, expected, '垃圾桶', distance_m, hfov_deg)
    k = expected - len(boxes)
    if k > 0 and row.missing:
        right = row.missing == 'right'
        end = row.bins[-1] if right else row.bins[0]       # its middle, a cut one a whole width from its seen side
        mid = (end.box[0] + row.width / 2.0 if end.cut == 'right' else end.box[2] - row.width / 2.0 if end.cut == 'left'
               else (end.box[0] + end.box[2]) / 2.0)
        far = mid + (1 if right else -1) * (k * row.pitch + row.width / 2.0)
        turn = turn_to_bring_in(W, far, W - MARGIN * W if right else MARGIN * W, hfov_deg)
        issues = list(f.issues) + ['最%s边还有 %d 个垃圾桶不在画面里' % ('右' if right else '左', k)]
        f = _finish('bins', set(f.cut) | {row.missing}, issues, turn, 0.0, f.extra)
    grey = [k for k, b in enumerate(row.bins) if b.colour == 'grey']
    f.extra['colours'] = sorted(b.colour for b in row.bins if b.colour != 'grey')
    f.extra['grey'] = (('left' if grey[0] == 0 else 'right' if grey[0] == len(row.bins) - 1 else 'middle') if grey
                       else row.missing + '?' if row.missing else None)
    return f


def check_gauge(shape, centre, radius, distance_m=None, hfov_deg=HFOV_DEG):
    """The dial of the thermo-hygrometer: cut, too small, off the middle; None centre = not found."""
    H, W = shape[:2]
    d = distance_m or DISTANCE['gauge']
    if centre is None:
        return _finish('gauge', [], ['没找到温湿度表'], 0.0, 0.0)
    cx, cy = centre
    box = (cx - radius, cy - radius, cx + radius, cy + radius)
    cut = _edges(shape, box)
    issues = ['表盘被画面%s切掉' % NAMES[s] for s in cut]
    turn = back = 0.0
    if 'left' in cut or 'right' in cut or abs(cx - W / 2.0) > CENTRE_TOL * W:
        if not cut:
            issues.append('表盘偏离画面中间')
        turn = turn_to_bring_in(W, cx, W / 2.0, hfov_deg)
    if radius < GAUGE_MIN_R * H:
        issues.append('表盘太小（半径 %.3f 画面高）' % (radius / float(H)))
        back = back_to_fit(radius, GAUGE_MIN_R * H * 1.3, d)
    if 'top' in cut or 'bottom' in cut:
        back = max(back, back_to_fit(radius * 2, H * (1 - 2 * MARGIN), d))
    return _finish('gauge', cut, issues, turn, back, {'radius': radius / float(H)})


def check_meter(shape, box, distance_m=None, hfov_deg=HFOV_DEG):
    H, W = shape[:2]
    d = distance_m or DISTANCE['meter']
    if box is None:
        return _finish('meter', [], ['没找到电表屏幕'], 0.0, 0.0)
    x1, y1, x2, y2 = box
    cut = _edges(shape, box)
    issues = ['电表屏幕被画面%s切掉' % NAMES[s] for s in cut]
    turn = back = 0.0
    if 'left' in cut or 'right' in cut:
        turn = turn_to_bring_in(W, (x1 + x2) / 2.0, W / 2.0, hfov_deg)
    if x2 - x1 < METER_MIN_W * W and not cut:
        issues.append('电表屏幕太小')
        back = back_to_fit(x2 - x1, METER_MIN_W * W * 1.3, d)
    return _finish('meter', cut, issues, turn, back, {'box': tuple(box)})


def from_result(kind, result, image=None, **kw):
    """check_* on what a tasks Result found (its marks / facts; image = the frame for 'bins' and 'building' when the
    marks do not carry it). kind: building | plate | parking | bins | gauge | meter."""
    shape = (image if image is not None else result.frame.image).shape
    marks = result.marks
    if kind == 'building':
        flames = [m.box for m in marks if m.label.startswith('火焰')]
        name = [m for m in marks if m.label.startswith('楼名')]
        if not flames:
            return _finish('building', [], ['没找到火焰标志，判断不了楼在哪'], 0.0, 0.0)
        info = kw.pop('info', None)
        box = info['box'] if info else (min(b[0] for b in flames), min(b[1] for b in flames),
                                        max(b[2] for b in flames), max(b[3] for b in flames))
        fh = max(b[3] - b[1] for b in flames)
        return check_building(shape, box, bool(result.facts.get('roof_cut')), bool(name),
                              info.get('top_cover', 0.0) if info else 0.0, flame_h=fh, **kw)
    if kind == 'plate':
        boxes = [m.box for m in marks if m.label.startswith('车牌')]
        return check_plate(shape, boxes[0] if boxes else None, **kw)
    if kind == 'parking':
        panes = (result.frame.meta or {}).get('panes') if result.frame is not None else None
        return check_parking(shape, [m.box for m in marks if m.label.startswith('非机动车')], panes=panes, **kw)
    if kind == 'bins':
        return check_bins(image if image is not None else result.frame.image,
                          answered=len(result.facts.get('bins') or ()), **kw)
    if kind == 'gauge':
        dial = [m.box for m in marks if m.label == '温湿度表']
        if not dial:
            return check_gauge(shape, None, 0, **kw)
        x1, y1, x2, y2 = dial[0]
        return check_gauge(shape, ((x1 + x2) / 2.0, (y1 + y2) / 2.0), (x2 - x1) / 2.0 / 1.1, **kw)
    if kind == 'meter':
        boxes = [m.box for m in marks if m.label.startswith('电表')]
        return check_meter(shape, boxes[0] if boxes else None, **kw)
    raise ValueError('unknown framing kind %r' % kind)
