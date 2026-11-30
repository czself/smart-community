"""The figures of a street: what stands on the mat, and which of the 18 reference figures it is.

1. The figure line. All 18 figures are the same height and stand on the flat mat, so in one picture their box tops
   follow the box bottoms on a line: a figure whose foot is at row y2 is k (y2 - y0) high, k = figure height /
   camera height, y0 the horizon row; its top is at (1 - k) y2 + k y0. figure_line() fits it to the boxes of a
   picture (pairs of boxes and single boxes with the slope A0; the most boxes within LINE_TOL of a figure's height,
   recognised figures first). On the car's photos the figures' tops lie within 0.03 of their height of the line, k
   0.88-0.98, the horizon at 0.40-0.43 of the height on 11-16 afternoon and 0.48-0.51 at 20:53 (the camera was
   tilted differently): the line is fitted in every picture, not set once. off_the_mat(): a box whose foot is above
   the horizon, or that reaches more than ABOVE_MAX of a figure's height above where a figure's head would be, is
   no figure on the mat: a real person behind the sandbox wall (the wall hides the legs) or at a desk in the room
   (11-16 20:53 A_street_w: a man at a desk, foot at 0.48 of the height, above FOOT_MIN, was counted).
2. Real references. The printed figures are much darker than the 18 official pictures (F2's grey hoodie is navy,
   almost black, on the print; runs/finals/people_20261111): with the official pictures F2 was never recognised on
   the car (11-14, 11-16 16:30 and 20:53; 5-12 inliers, 12 needed). data/figures holds figures cut out of the car's
   photos (GrabCut from the person box), named <figure>__<photo>.png. add_references() gives them to the second
   look, with the official pictures; the engine's own matching keeps the official pictures only.
3. The second look (second_look()) at a box the engine left unknown and that is not a white back (white_share): the
   crop's contrast evened out (CLAHE), the official and real references, a looser rule (LOOSE_INLIERS matches that
   agree, the reference's outline projected onto the box with IoU >= LOOSE_IOU and a height within LOOSE_HEIGHT of
   the box's), no other figure within LOOSE_MARGIN of its inliers.
On the car's street photos (11-14, 11-16 16:25-16:33, 20:53; each day's references left out when testing it,
runs/people_1117): figures showing their front recognised 46 of 47 (37 before), none taken for another, no id on a
back or a real person. The people step takes 9 % longer (8 street pictures, 4 cores: 8.4 instead of 7.7 s).
"""
import math
import os
import re

import cv2
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
REFS_DIR = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'data', 'figures'))

A0 = 0.05                       # slope (1 - k) of a line through one box: k 0.95, as measured
LINE_SLOPE = (-0.1, 0.3)        # 1 - k: the camera 0.9 .. 1.4 times a figure's height
LINE_HORIZON = (0.15, 0.85)     # of the picture height
LINE_TOL = 0.12                 # of a figure's height: a figure's top this close to the line (measured: 0.03)
ABOVE_MAX = 0.5                 # of a figure's height above its head's place: no figure
LINE_MIN = 3                    # boxes on a line before it is used (2 with a recognised figure among them)
LOOSE_INLIERS = 6               # 8 until 11-20: daytime F2 behind the street's bike matched with 6-7 (test_street_real)
LOOSE_IOU = 0.6
LOOSE_HEIGHT = (0.75, 1.33)
LOOSE_MARGIN = 0.7
WHITE_BACK = 0.75               # white share of a box's middle from which it is a figure's back (white_share)


# ------------------------------------------------------------------ 1. the figure line
def _expected(line, y2):
    """(height, top) of a figure whose foot is at row y2."""
    k, y0 = line
    h = k * (y2 - y0)
    return h, y2 - h


def figure_line(boxes, H, recognised=None):
    """boxes [(x1, y1, x2, y2)] of one picture, recognised [bool] (a reference figure matched): (k, y0) of the line
    the most boxes stand on, or None when it is not clear (fewer than LINE_MIN boxes on any line, 2 with a
    recognised one)."""
    recognised = list(recognised or [False] * len(boxes))
    pts = [(float(b[1]), float(b[3])) for b in boxes]
    slopes = []
    for i in range(len(pts)):
        slopes.append((A0, pts[i][0] - A0 * pts[i][1]))
        for j in range(i + 1, len(pts)):
            (t1, b1), (t2, b2) = pts[i], pts[j]
            if abs(b1 - b2) >= 0.03 * H:
                a = (t1 - t2) / (b1 - b2)
                slopes.append((a, t1 - a * b1))
    best = None
    for a, b in slopes:
        if not LINE_SLOPE[0] <= a <= LINE_SLOPE[1]:
            continue
        k = 1.0 - a
        y0 = b / k
        if not LINE_HORIZON[0] * H <= y0 <= LINE_HORIZON[1] * H:
            continue
        on, rec, err, feet = 0, 0, 0.0, 0.0
        for (t, y2), r in zip(pts, recognised):
            h, top = _expected((k, y0), y2)
            if h > 0 and abs(t - top) <= LINE_TOL * h:
                on += 1
                rec += bool(r)
                err += abs(t - top) / h
                feet += y2
        if not on:
            continue
        key = (rec, on, feet / on, -err)        # recognised figures, boxes, then lower in the picture (the room's
        if best is None or key > best[0]:       # people stand higher up, behind the wall)
            best = (key, (k, y0))
    if best is None:
        return None
    (rec, on, _, _), line = best
    return line if on >= LINE_MIN or (on >= 2 and rec) else None


def off_the_mat(box, line):
    """The box is no figure standing on the mat of this line: its foot above the horizon, or its top more than
    ABOVE_MAX of a figure's height above where a figure's head would be."""
    if line is None:
        return False
    h, top = _expected(line, float(box[3]))
    return h <= 0 or top - float(box[1]) > ABOVE_MAX * h


# ------------------------------------------------------------------ 2. real references
def official_name(figure):
    """'F2' -> 'non_community_F2.png', '7' -> 'community_7.png' (the engine's reference file names)."""
    return ('non_community_%s.png' if figure.startswith('F') else 'community_%s.png') % figure


def reference_files(refs_dir=None, exclude=()):
    """The real reference pictures [(path, figure)], without those whose name contains a word of exclude (a test on
    one day's photos leaves out the references cut from them)."""
    d = refs_dir or REFS_DIR
    if not os.path.isdir(d):
        return []
    out = []
    for name in sorted(os.listdir(d)):
        m = re.match(r'(F[12]|\d+)__.+\.png$', name)
        if m and not any(word in name for word in exclude):
            out.append((os.path.join(d, name), m.group(1)))
    return out


def add_references(engine, refs_dir=None, exclude=()):
    """Give a sc_vision PersonEngine the real references for the second look (engine.second_look_refs: its own 18
    official pictures and the real ones, each under the official picture's name and category, so a match counts as
    that figure), instead of any it had: a test on one day's photos calls it again with that day in exclude. The
    engine's own matching keeps the official pictures only (as fast as before). Returns how many were added; 0 for
    an engine without references (a stand-in in the tests)."""
    if not hasattr(engine, 'templates') or not hasattr(engine, 'sift'):
        return 0
    refs = [t for t in engine.templates if t.get('scale') != 'real']
    for path, fig in reference_files(refs_dir, exclude):
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 3 or image.shape[2] != 4:
            continue
        kp, desc = engine.sift.detectAndCompute(cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY), image[:, :, 3])
        if desc is None or len(kp) < 12:
            continue
        refs.append({'file': official_name(fig), 'category': 'non_community' if fig.startswith('F') else 'community',
                     'figure': fig, 'pts': np.float32([k.pt for k in kp]), 'desc': desc.astype(np.float32),
                     'shape': image.shape[:2], 'orientation': 'original', 'scale': 'real', 'source': os.path.basename(path)})
    engine.second_look_refs = refs
    return sum(t.get('scale') == 'real' for t in refs)


# ------------------------------------------------------------------ 3. the second look
def _iou(a, b):
    area = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union > 0 else 0.


def white_share(image, box):
    """Share of white pixels (HSV saturation < 50, value > 140) in the middle of a box (0.25-0.75 of its width,
    0.15-0.85 of its height). A figure seen from behind is a white board: 0.93 (median) on the car's photos; the
    fronts 0.14, at most 0.57 (the doctor's white coat)."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    w, h = x2 - x1, y2 - y1
    mid = image[max(0, y1 + int(.15 * h)):max(0, y1 + int(.85 * h)), max(0, x1 + int(.25 * w)):max(0, x1 + int(.75 * w))]
    if mid.size == 0:
        return 0.0
    hsv = cv2.cvtColor(mid, cv2.COLOR_BGR2HSV)
    return float(((hsv[..., 1] < 50) & (hsv[..., 2] > 140)).mean())


def second_look(engine, image, box):
    """A reference figure for a box the engine's own rule left unknown, or None (see the module docstring). A box
    whose middle is WHITE_BACK white is a figure's back: no print to match, not looked at. Returns the engine's
    match fields (category, template_id, figure, match_inliers, match_ratio, reprojection_error,
    reference_orientation) plus 'second_look': True."""
    refs = getattr(engine, 'second_look_refs', None) or getattr(engine, 'templates', None)
    if not refs or not hasattr(engine, 'sift') or white_share(image, box) >= WHITE_BACK:
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    padx, pady = .1 * (x2 - x1), .1 * (y2 - y1)
    left, top = max(0, int(x1 - padx)), max(0, int(y1 - pady))
    right, bottom = min(w, math.ceil(x2 + padx)), min(h, math.ceil(y2 + pady))
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return None
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))       # per call: recognition runs in a worker thread
    kp, desc = engine.sift.detectAndCompute(clahe.apply(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)), None)
    if desc is None or len(kp) < LOOSE_INLIERS:
        return None
    target = np.float32([k.pt for k in kp])
    best = {}
    matcher = cv2.BFMatcher()                       # as the engine's own: k = 2, ratio test 0.72
    for t in refs:
        pairs = matcher.knnMatch(t['desc'], desc, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .72 * p[1].distance]
        if len(good) < LOOSE_INLIERS:
            continue
        qi, ti = np.array([m.queryIdx for m in good], int), np.array([m.trainIdx for m in good], int)
        src, dst = t['pts'][qi], target[ti]
        matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.)
        if matrix is None or mask is None or not np.isfinite(matrix).all():
            continue
        inside = mask.ravel().astype(bool)
        n = int(inside.sum())
        if n < LOOSE_INLIERS or n / float(len(qi)) < .5:
            continue
        projected = cv2.perspectiveTransform(src.reshape(1, -1, 2), matrix)[0]
        error = float(np.median(np.linalg.norm(projected[inside] - dst[inside], axis=1)))
        if not math.isfinite(error) or error > 2.5:
            continue
        th, tw = t['shape']
        corners = cv2.perspectiveTransform(np.float32([[[0, 0], [tw, 0], [tw, th], [0, th]]]), matrix)[0]
        corners += np.float32([left, top])
        if not np.isfinite(corners).all() or not cv2.isContourConvex(corners):
            continue
        pbox = (float(corners[:, 0].min()), float(corners[:, 1].min()), float(corners[:, 0].max()),
                float(corners[:, 1].max()))
        ph, bh = pbox[3] - pbox[1], float(y2 - y1)
        if (ph < 70 or cv2.contourArea(corners) > .9 * h * w or _iou(pbox, box) < LOOSE_IOU
                or not LOOSE_HEIGHT[0] * bh <= ph <= LOOSE_HEIGHT[1] * bh):
            continue
        if t['figure'] not in best or n > best[t['figure']]['match_inliers']:
            best[t['figure']] = {'category': t['category'], 'template_id': t['file'], 'figure': t['figure'],
                                 'match_inliers': n, 'match_ratio': n / float(len(qi)), 'reprojection_error': error,
                                 'reference_orientation': t['orientation'], 'second_look': True}
    ranked = sorted(best.values(), key=lambda c: -c['match_inliers'])
    if not ranked or (len(ranked) > 1 and ranked[1]['match_inliers'] >= LOOSE_MARGIN * ranked[0]['match_inliers']):
        return None
    return ranked[0]
