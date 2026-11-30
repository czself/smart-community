"""Bridge to the semi-final recognisers in sc_ws/src/sc_vision (validated 27/27 offline):
people = YOLO11n + 18 reference figures (community / non-community), plates = RapidOCR
PP-OCRv6 + Chinese plate rule, traffic lights = HSV lamp-triple engine.

sc_vision is imported as plain Python from $SC_VISION_SRC or from sc_ws/src/sc_vision next
to this repository; its models are found by sc_vision.assets (people: the ONNX detector on the
CPU unless $SC_PEOPLE_BACKEND=torch). Engines load on first use, with $SC_VISION_THREADS CPU
threads for YOLO, OCR and OpenCV (default 4 = the car's cores; tools/bench.py: 4 threads
halve the whole-frame plate OCR time of 2). The people engine also gets the real reference figures
of data/figures for its second look (vision/figures.py: cut out of the car's photos, the prints are
darker than the 18 official pictures).
Point params: people 'street', optional 'roi' (fractions x1, y1, x2, y2 of the image that
the foot point of a counted figure must lie in), 'min_height' (fraction of the image
height) and 'person_conf' (YOLO person score a figure must beat, 0.30 .. 1; default PERSON_CONF_BIKES
where the station also counts bikes, else PERSON_CONF); plate 'slot', optional 'plate_xy' (fractions: where
the plate is expected; OCR then reads a window around it first; the plate that faces the car and is the
biggest counts, within 'plate_tol' of the width from it).
"""
import math
import os
import sys

import cv2
import numpy as np

from .types import Mark, Result
from .vision import figures as FIG
from .vision import light_white as LW

HERE = os.path.dirname(os.path.realpath(__file__))     # real path: also when the package is symlinked
NAMES = {'community': '社区人员', 'non_community': '非社区人员', 'unknown': '待确认人员'}
PLATE_WINDOW = (800, 560)                               # pixels, as in the semi-final
PLATE_TOL = 0.25                                        # of the frame width: farther from plate_xy = a neighbour's plate
                                                        # (the slots are ~0.3 apart, rules p16; a stand moved 10 cm ~0.09)
PERSON_CONF = 0.40                                      # YOLO person score, as in the semi-final
PERSON_CONF_BIKES = 0.30                                # where the station also counts bikes: a figure behind one scores lower
FOOT_MIN = 0.40          # without a roi: the foot row of a figure on the mat (0.50-0.87 on the car; people behind it 0.28-0.33)
LEVEL = 0.5              # the engine's lamp triple: rise / run from lamp to lamp (its right colours <= 0.19 in a row, 0.94-
                         # 0.97 twice the lit red and two blobs; its wrong ones 4.45-12.2: lights of the room)
GLOW = 0.01              # the engine's lit lamp shines: this share of its box saturated (S > 110) and bright (V over
GLOW_V = 0.6             # GLOW_V of the picture's brightest). The light frames labelled, changed (darker, brighter,
                         # colour cast, blur, a darker room, noise): the lamps it read on the board >= 0.0109; of its 51
                         # wrong colours 42 under 0.01, the green it said for a light off (a bluish cast) 0
_ENGINES = {}


def _sc_vision():
    src = os.environ.get('SC_VISION_SRC') or os.path.normpath(
        os.path.join(HERE, '..', '..', '..', '..', '..', 'sc_ws', 'src', 'sc_vision'))
    if src not in sys.path:
        sys.path.insert(0, src)
    from sc_vision import assets, fusion
    return assets, fusion


def engine(kind):
    if kind not in _ENGINES:
        assets, _ = _sc_vision()
        threads = int(os.environ.get('SC_VISION_THREADS') or min(4, os.cpu_count() or 2))
        if kind == 'people':
            from sc_vision.people_engine import PersonEngine
            # boxes from the lowest threshold on; people() drops those below its station's (the boxes above it
            # are the same as a detector at that threshold would find: NMS goes from the best score down)
            _ENGINES[kind] = PersonEngine(assets.yolo_model(), assets.template_dir(), device=os.environ.get('SC_DEVICE') or None,
                                          threads=threads, conf=PERSON_CONF_BIKES)
            FIG.add_references(_ENGINES[kind])
        elif kind == 'plate':
            from sc_vision.plate_engine import PlateEngine
            _ENGINES[kind] = PlateEngine(assets.ocr_dir(), threads=threads)
        else:
            from sc_vision.traffic_engine import TrafficEngine
            _ENGINES[kind] = TrafficEngine(assets.traffic_parameters())
    return _ENGINES[kind]


def _level(detection):
    """The engine's lamp triple lies in a row: from lamp to lamp it rises at most LEVEL of the way across."""
    c = {l['color']: ((l['bbox_xyxy'][0] + l['bbox_xyxy'][2]) / 2.0, (l['bbox_xyxy'][1] + l['bbox_xyxy'][3]) / 2.0)
         for l in detection['lamps']}
    return all(abs(b[1] - a[1]) <= LEVEL * abs(b[0] - a[0])
               for a, b in ((c['red'], c['yellow']), (c['yellow'], c['green'])))


def _shines(image, detection):
    """The lamp the engine calls lit shines: at least GLOW of its box saturated (S > 110) and bright, V over GLOW_V of
    the picture's brightest (the 99.9th percentile of V on every 4th pixel). As the engine's own lit_pixels (S > 110,
    V > 190), but against the picture: a picture 30 % darker keeps its lamps."""
    lit = next((l for l in detection['lamps'] if l['color'] == detection['state']), None)
    if lit is None:
        return False
    x1, y1, x2, y2 = (int(v) for v in lit['bbox_xyxy'])
    box = image[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    if box.size == 0:
        return False
    top = np.percentile(cv2.cvtColor(np.ascontiguousarray(image[::4, ::4]), cv2.COLOR_BGR2HSV)[:, :, 2], 99.9)
    hsv = cv2.cvtColor(np.ascontiguousarray(box), cv2.COLOR_BGR2HSV)
    return int(((hsv[:, :, 1] > 110) & (hsv[:, :, 2] > GLOW_V * top)).sum()) >= GLOW * max(1, (x2 - x1) * (y2 - y1))


def light(image):
    """The lit lamp's white middle (vision/light_white.py, 11-18: the car photographs the lit lamp white, the semi-final
    engine then often cannot find the lamp triple or the lit one); where it says 'unknown', the semi-final engine's
    state, counted only from a lamp triple in a row (_level: it also takes three lights of the room one above the other
    for one, 11-18 13:31 and 13:48 red for a lit green / yellow, 11-19 the "red" said at 01:14 and 11:59) whose lit lamp
    shines (_shines). The rule first: the engine compares the lamps' brightness with fixed references, so in a dark
    room it also makes a "lit" lamp of a pale thing between two darker ones (11-19 22:45, some of the room's lights
    off: "yellow" said for a lit green, the rule green); on the 1038 light frames labelled it never said a colour where
    the rule did not, nor another colour than the rule's. With a bluish cast it said green for a light off (the unlit
    green lens a little brighter than the others): _shines."""
    state = LW.state(image)
    if state != 'unknown':
        return state
    res = engine('traffic').infer(image)
    d = res['detections'][0] if res['state'] != 'unknown' and res.get('detections') else None
    return res['state'] if d is not None and _level(d) and _shines(image, d) else 'unknown'


def people(frames, point, bikes_of=None):
    """bikes_of(frame) -> bike boxes, given where the station also counts bikes. There a figure counts from a YOLO
    score of PERSON_CONF_BIKES on (one half behind a bike scores lower), and an 'unknown' person (no reference
    figure matched) is a bike the detector took for a person when its box nearly is that bike's (IoU >= 0.5) and
    does not reach above it by 0.08 of its height: a figure behind a bike shows its head above the bike
    (runs/finals/code_20261111/occlusion, synthetic scenes with the official figures behind bikes: 161 of 180
    counted right, 101 with PERSON_CONF and the old rule "half of the box inside the bike's"; no person too many
    in 300 scenes of bikes alone and 300 of the empty mat).
    A box the references did not confirm gets a second look (vision/figures.py second_look). In each frame the boxes
    give the figure line (figures.figure_line: where a figure standing on the mat has its head at each foot row);
    a box off it (figures.off_the_mat) is a real person in the room, not counted (11-16 20:53: a man at a desk was
    counted at A_street_w; the referees and the audience stand around the sandbox). The frame keeps the horizon row
    and how far below it the farthest figure counted stands (meta 'street_depth') for the station's bikes task."""
    _, fusion = _sc_vision()
    p = point.params
    H, W = frames[0].image.shape[:2]
    rx1, ry1, rx2, ry2 = p.get('roi', (0.0, FOOT_MIN, 1.0, 1.0))
    min_h = float(p.get('min_height', 0.12))
    conf = float(p.get('person_conf', PERSON_CONF if bikes_of is None else PERSON_CONF_BIKES))

    def keep(d):
        x1, y1, x2, y2 = d['bbox_xyxy']
        fx, fy = (x1 + x2) / 2 / W, y2 / H
        return (d['confidence'] > conf and rx1 <= fx <= rx2 and ry1 <= fy <= ry2 and y2 - y1 >= min_h * H
                and y1 > 2)                                     # cut by the top edge: people standing behind the mat
                                                                # (11-15)

    def whole(d):                                               # not cut by the left / right edge
        x1, _, x2, _ = d['bbox_xyxy']
        return x1 > 2 and x2 < W - 2

    def a_bike(box, bike):
        return fusion.iou(box, bike) >= 0.5 and bike[1] - box[1] < 0.08 * (box[3] - box[1])
    eng = engine('people')
    per = []
    for f in frames:
        dets = [d for d in eng.infer(f.image)['detections'] if keep(d)]
        for d in dets:
            if d['category'] == 'unknown':
                match = FIG.second_look(eng, f.image, d['bbox_xyxy'])
                if match:
                    d.update(match, match_score=d['confidence'] * min(1., match['match_inliers'] / 30.) *
                             match['match_ratio'])
        # a figure cut by the left or right edge counts only when its print was recognised: then its identity keeps
        # it from counting twice when another station sees it whole (11-17 B_street_ws: 13 at the left edge, its
        # arm cut, recognised once the car stood still; the semi-final rule left out every cut figure)
        dets = [d for d in dets if whole(d) or d['category'] != 'unknown']
        line = FIG.figure_line([d['bbox_xyxy'] for d in dets], H, [d['category'] != 'unknown' for d in dets])
        dets = [d for d in dets if not FIG.off_the_mat(d['bbox_xyxy'], line)]
        if line is not None and dets:               # for the bikes task of the station (tasks._bikes, runs after)
            f.meta['street_depth'] = (line[1], min(d['bbox_xyxy'][3] for d in dets) - line[1])
        if bikes_of is not None and any(d['category'] == 'unknown' for d in dets):
            bikes = bikes_of(f)
            dets = [d for d in dets if d['category'] != 'unknown' or not any(a_bike(d['bbox_xyxy'], b) for b in bikes)]
        per.append(dets)
    fused = fusion.fuse_people(per)
    marks = [Mark(tuple(int(v) for v in d['bbox_xyxy']), '%s %.2f' % (NAMES[d['category']], d['confidence']),
                  d['category']) for d in fused]
    best = max(range(len(frames)), key=lambda i: len(per[i]))
    facts = {'street': p['street'], 'total': len(fused), 'non_community': sum(d['category'] == 'non_community' for d in fused)}
    figures = {d['figure']: d['category'] for d in fused if d.get('figure') and d['category'] != 'unknown'}
    if figures:                     # which of the 18 references were recognised: the looks at a street merge by them
        facts['figures'] = figures
    return Result('people', point.name, facts, marks, frames[best],     # frames that saw as many as fused
                  agree=sum(len(x) == len(fused) for x in per) / float(len(per)))


def plate_window(shape, xy, size=PLATE_WINDOW):
    """size (pixels) window centred on the expected plate xy (fractions), moved inside the image."""
    H, W = shape[:2]
    w, h = min(size[0], W), min(size[1], H)
    x1 = int(min(max(0, xy[0] * W - w / 2), W - w))
    y1 = int(min(max(0, xy[1] * H - h / 2), H - h))
    return x1, y1, x1 + w, y1 + h


def plate(frames, point):
    """As the semi-final observe_plate: OCR a window around 'plate_xy' first (whole frame 0.7 s, the window
    0.18 s on 4 cores at 1920 x 1080, tools/bench.py); no plate in the window -> the whole frame, for this and the
    remaining frames. Without 'plate_xy' the whole frame. Stops early when the last two frames read the same plate
    and the last one with confidence >= 0.9. Per frame the plate that faces the car and is the biggest counts: the
    widest box (a plate seen sideways is narrower, the neighbours' farther and smaller), the distance to plate_xy
    (the image centre without it) only breaks near ties, so a stand the referee moved is still read
    (runs/finals/robust_1116). Only a plate within 'plate_tol' (default PLATE_TOL) of the width from plate_xy (the
    centre without it) counts: when this slot's plate cannot be read, a neighbour's must not be reported (rules p16
    photo: the three slots are about 0.3 of the width apart)."""
    _, fusion = _sc_vision()
    xy = point.params.get('plate_xy')
    ex, ey = xy if xy is not None else (0.5, 0.5)
    tol = float(point.params.get('plate_tol', PLATE_TOL))
    per, use_window = [], xy is not None
    for f in frames:
        H, W = f.image.shape[:2]

        def off(d):                                              # distance to the expected plate, pixels
            b = d['bbox_xyxy']
            return math.hypot((b[0] + b[2]) / 2 - ex * W, (b[1] + b[3]) / 2 - ey * H)

        def score(d):                                            # facing and big: wide; nearness breaks ties
            b = d['bbox_xyxy']
            return (b[2] - b[0]) - 0.25 * off(d)

        def mine(result):
            return [d for d in result['detections'] if off(d) <= tol * W]
        dets = mine(engine('plate').infer(f.image, roi=plate_window(f.image.shape, (ex, ey)) if use_window else None))
        if use_window and not dets:
            use_window = False
            dets = mine(engine('plate').infer(f.image))
        per.append(max(dets, key=score) if dets else None)
        texts = [d['text_normalized'] for d in per if d]
        if per[-1] and len(texts) >= 2 and texts[-1] == texts[-2] and per[-1]['confidence'] >= 0.9:
            break
    slot = point.params['slot']
    v = fusion.vote_plate(per)
    if v is None:
        return Result('plate', point.name, {'slot': slot, 'plate': None}, [], frames[len(per) - 1])
    i = max((k for k, d in enumerate(per) if d and d['text_normalized'] == v['text_normalized']),
            key=lambda k: per[k]['confidence'])
    mark = Mark(tuple(int(x) for x in per[i]['bbox_xyxy']), '车牌 %s %.2f' % (v['text_normalized'], v['confidence']),
                'plate', polygon=[tuple(int(c) for c in q) for q in per[i]['polygon']])
    return Result('plate', point.name, {'slot': slot, 'plate': v['text_normalized']}, [mark], frames[i],
                  agree=sum(bool(d) and d['text_normalized'] == v['text_normalized'] for d in per) / float(len(per)))
