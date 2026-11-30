"""Training pictures for the e-bike detector (classes 0 standing, 1 fallen), made from the bikes in
the rules photos until there are photos from the car.

  python3 bikes_data.py cutouts --photos <runs/finals/rules_images> [--sheet FILE]
      cut the bikes listed in SOURCES out of the rules photos into data/bikes/cutouts/ (RGBA png +
      index.json); --sheet: contact sheet of the cut-outs for checking
  python3 bikes_data.py synth --out DIR [--train 4000] [--val 500] [--seed 1] [--size 640x480]
      YOLO data set DIR/images/{train,val}, DIR/labels/{train,val}, DIR/data.yaml

The rules photos are taken from above, the car's camera looks at the bikes from about 20 cm.
So a photo of a bike lying on the mat is the side view of a standing bike (view 'profile', stored
upright: wheels down), and it is also the ground-plane picture of a fallen bike, which the car sees
at a grazing angle: rotated at random, then squashed vertically. Bikes photographed standing
('top': from straight above, 'oblique': from above and in front) only give standing samples.
The real bikes are yellow or teal; other kinds of non-motor vehicles will be on the field (rules
p17), so colours are shifted at random and some samples are drawn bicycles. compose() is also
the picture generator of the tests and of the fake car (tools/bench.py).
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
PKG = os.path.dirname(HERE)
CUT_DIR = os.path.join(PKG, 'data', 'bikes', 'cutouts')
VISION = os.path.normpath(os.path.join(PKG, '..', '..', '..', 'sc_ws', 'src', 'sc_vision'))
NAMES = ('standing', 'fallen')

# key: (rules photo, box x1 y1 x2 y2, view, degrees counter-clockwise that make a profile upright)
SOURCES = {
    'r086_teal': ('i-010-086', (232, 158, 372, 216), 'top', 0),
    'r086_yellow': ('i-010-086', (104, 290, 230, 342), 'top', 0),
    'r086_yellow_lying': ('i-010-086', (508, 166, 624, 302), 'profile', 90),
    'r087_yellow_lying': ('i-010-087', (92, 150, 190, 262), 'profile', -90),
    'r087_teal_lying': ('i-010-087', (322, 226, 440, 306), 'profile', 180),
    'r087_teal': ('i-010-087', (540, 150, 604, 264), 'oblique', 0),
    'r135_1': ('i-017-135', (88, 262, 140, 376), 'top', 0),
    'r135_2_lying': ('i-017-135', (180, 260, 252, 384), 'profile', 90),
    'r135_3_lying': ('i-017-135', (262, 270, 350, 384), 'profile', -90),
    'r135_4': ('i-017-135', (416, 270, 462, 378), 'top', 0),
    'r135_5': ('i-017-135', (518, 272, 568, 380), 'top', 0),
    'r135_6': ('i-017-135', (646, 282, 722, 394), 'top', 0),
    'r135_7': ('i-017-135', (782, 284, 844, 400), 'top', 0),
    'r141_teal_side': ('i-018-141', (524, 60, 600, 112), 'profile', 0),
}
ROTATE = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, -90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180}


def imread(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread that also takes non-ASCII paths on Windows."""
    data = np.fromfile(path, np.uint8)
    return cv2.imdecode(data, flags) if data.size else None


def imwrite(path, img, params=()):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img, list(params))
    if ok:
        buf.tofile(path)
    return ok


def cut_out(img, box):
    """RGBA crop of one bike on the black mat. Mask: the bike's coloured parts and the white parts next to them,
    closed, then its convex hull, so the black seat and body between them are kept (with a little mat in the
    hollows, which blends into the mat backgrounds); black tyres at the outline hardly differ from the mat."""
    x1, y1, x2, y2 = box
    roi = img[y1:y2, x1:x2].copy()
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    colour = ((hsv[..., 1] > 90) & (hsv[..., 2] > 80)).astype(np.uint8)
    white = (hsv[..., 1] < 60) & (hsv[..., 2] > 165)
    k = max(2, int(round(0.04 * max(roi.shape[:2]))))
    seed = colour | (white & (cv2.dilate(colour, np.ones((4 * k + 1, 4 * k + 1), np.uint8)) > 0))
    m = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * k + 1, 4 * k + 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA].max()
        m = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.03 * big]).astype(np.uint8)
    filled = np.zeros_like(m)
    pts = cv2.findNonZero(m)
    if pts is not None:                     # convex hull: the black seat and body between the coloured parts
        cv2.fillConvexPoly(filled, cv2.convexHull(pts), 1)
    alpha = cv2.GaussianBlur(cv2.dilate(filled * 255, np.ones((3, 3), np.uint8)), (5, 5), 0)
    return np.dstack([roi, alpha])


def make_cutouts(photos, out_dir=CUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    index = {}
    for key, (photo, box, view, rot) in SOURCES.items():
        img = imread(os.path.join(photos, photo + '.jpg'))
        if img is None:
            raise FileNotFoundError(os.path.join(photos, photo + '.jpg'))
        rgba = cut_out(img, box)
        if rot:
            rgba = cv2.rotate(rgba, ROTATE[rot])
        imwrite(os.path.join(out_dir, key + '.png'), rgba)
        index[key] = {'photo': photo + '.jpg', 'box': list(box), 'view': view, 'rotated_ccw': rot}
    with open(os.path.join(out_dir, 'index.json'), 'w', encoding='utf-8') as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    return index


def load_cutouts(cut_dir=CUT_DIR):
    with open(os.path.join(cut_dir, 'index.json'), encoding='utf-8') as f:
        index = json.load(f)
    out = []
    for key, meta in sorted(index.items()):
        rgba = imread(os.path.join(cut_dir, key + '.png'), cv2.IMREAD_UNCHANGED)
        if rgba is not None and rgba.ndim == 3 and rgba.shape[2] == 4:
            out.append({'key': key, 'view': meta['view'], 'rgba': rgba})
    return out


# ------------------------------------------------------------------ one object
def trim(rgba):
    ys, xs = np.nonzero(rgba[..., 3] > 8)
    if not len(xs):
        return rgba[:1, :1]
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def transform(rgba, angle=0.0, sx=1.0, sy=1.0, scale=1.0):
    """Scale by `scale`, rotate by `angle` degrees (counter-clockwise), then stretch x by sx and y by sy."""
    h, w = rgba.shape[:2]
    a = math.radians(angle)
    A = np.diag([sx, sy]).dot(np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])) * scale
    t = (np.array([[0, 0], [w, 0], [0, h], [w, h]], float) - [w / 2, h / 2]).dot(A.T)
    lo, hi = t.min(0), t.max(0)
    size = (int(math.ceil(hi[0] - lo[0])) + 2, int(math.ceil(hi[1] - lo[1])) + 2)
    M = np.hstack([A, (1 - lo - A.dot([w / 2, h / 2]))[:, None]])
    out = cv2.warpAffine(rgba, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return trim(out)


def restyle(rgba, rng):
    """Another colour scheme (hue turned, or grey), brightness and saturation jitter."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgba[..., :3]), cv2.COLOR_BGR2HSV).astype(np.float32)
    u = rng.random()
    if u < 0.55:
        hsv[..., 0] = np.where(hsv[..., 1] > 60, (hsv[..., 0] + rng.integers(0, 180)) % 180, hsv[..., 0])
    elif u < 0.65:
        hsv[..., 1] *= 0.25
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.7, 1.2), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.7, 1.25) + rng.uniform(-15, 15), 0, 255)
    return np.dstack([cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR), rgba[..., 3]])


def _bgr(rng, s=(90, 255), v=(90, 255)):
    hsv = np.uint8([[[rng.integers(0, 180), rng.integers(*s), rng.integers(*v)]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def draw_bicycle(rng, h=160):
    """Side view of another kind of non-motor vehicle (bicycle, step-through, cargo), wheels down, RGBA."""
    w = int(h * rng.uniform(1.3, 1.8))
    img = np.zeros((h, w, 4), np.uint8)
    r = int(h * rng.uniform(0.2, 0.3))
    cy, xa, xb = h - r - 2, r + 2, w - r - 2
    paint, tyre, lw = _bgr(rng) + (255,), (int(rng.integers(10, 60)),) * 3 + (255,), max(2, h // 22)
    for x in (xa, xb):
        cv2.circle(img, (x, cy), r, tyre, max(2, r // 4), cv2.LINE_AA)
        for k in range(int(rng.integers(0, 9))):
            a = math.pi * k / 4
            cv2.line(img, (x, cy), (int(x + r * math.cos(a)), int(cy + r * math.sin(a))), (170, 170, 170, 255), 1)
    seat = (int(xa + (xb - xa) * rng.uniform(0.25, 0.45)), int(h * rng.uniform(0.12, 0.3)))
    bar = (int(xb - r * rng.uniform(0.0, 0.5)), int(h * rng.uniform(0.02, 0.15)))
    low = (int(xa + (xb - xa) * rng.uniform(0.4, 0.55)), int(cy - r * rng.uniform(0.0, 0.5)))
    for p, q in (((xa, cy), seat), (seat, low), (low, (xb, cy)), ((xb, cy), bar), (low if rng.random() < 0.5 else seat, bar)):
        cv2.line(img, p, q, paint, lw, cv2.LINE_AA)
    cv2.ellipse(img, seat, (max(3, r // 2), max(2, r // 6)), 0, 0, 360, (20, 20, 20, 255), -1)
    cv2.line(img, (bar[0] - r // 3, bar[1]), (bar[0] + r // 4, bar[1]), (30, 30, 30, 255), lw)
    if rng.random() < 0.4:                                      # basket or step-through body panel
        cv2.rectangle(img, (bar[0] - r // 2, bar[1] + r // 4), (bar[0] + r // 3, bar[1] + r), _bgr(rng) + (255,), -1)
    if rng.random() < 0.4:
        pts = np.int32([seat, low, (xb - r, cy - r // 2), bar])
        cv2.fillPoly(img, [pts], paint)
    return trim(img)


def bike_instance(cut, fallen, length, rng, front=False):
    """RGBA picture of one bike `length` pixels long as the car sees it. cut: a cut-out dict, or None for a
    drawn vehicle. Standing: upright, narrower when seen more from the front (front=True: head-on).
    Fallen: the ground-plane picture turned at random and squashed by the low viewing angle."""
    rgba = draw_bicycle(rng) if cut is None else cut['rgba']
    view = 'profile' if cut is None else cut['view']
    rgba = restyle(rgba, rng)
    if rng.random() < 0.5:
        rgba = np.ascontiguousarray(rgba[:, ::-1])
    h, w = rgba.shape[:2]
    if fallen:
        return transform(rgba, rng.uniform(0, 360), sy=rng.uniform(0.25, 0.55), scale=length / w)
    height = 0.67 * length * rng.uniform(0.9, 1.1)
    if view == 'profile':
        sx = rng.uniform(0.3, 0.55) if front else rng.uniform(0.35, 1.0)
        return transform(rgba, rng.uniform(-6, 6), sx=sx, scale=height / h)
    if view == 'top':                                           # narrow, as a stand-in for the head-on view
        if w > h:
            rgba = np.ascontiguousarray(np.rot90(rgba))
            h, w = w, h
        return transform(rgba, rng.uniform(-8, 8), scale=height / h)
    return transform(rgba, rng.uniform(-12, 12), sx=rng.uniform(0.8, 1.2), scale=height * rng.uniform(1.0, 1.3) / h)


# ------------------------------------------------------------------ scene
# parts of the rules photos without bikes: real mat, tape, the sign stand, poles (synth --photos)
BACKGROUNDS = (('i-018-141', (0, 175, 626, 469)), ('i-018-142', (0, 0, 626, 230)), ('i-017-135', (0, 400, 910, 682)),
               ('i-010-086', (0, 345, 639, 479)), ('i-011-093', (0, 280, 600, 449)), ('i-019-148', (300, 850, 1500, 1150)))


def load_backgrounds(photos):
    out = []
    for photo, (x1, y1, x2, y2) in BACKGROUNDS:
        img = imread(os.path.join(photos, photo + '.jpg'))
        if img is not None:
            out.append(img[y1:y2, x1:x2].copy())
    return out


def mat(W, H, rng, real=()):
    """Floor as the car sees it: the black glossy mat with wrinkles and white tape, a wall or the far room
    above the horizon. Returns (BGR image, horizon row)."""
    horizon = int(H * rng.uniform(0.0, 0.42))
    if real and rng.random() < 0.4:
        bg = real[int(rng.integers(len(real)))]
        if rng.random() < 0.5:
            bg = bg[:, ::-1]
        img = cv2.resize(bg, (W, H - horizon), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    else:
        base = rng.uniform(18, 55)
        g = np.full((H - horizon, W), base, np.float32)
        g += cv2.resize(rng.normal(0, 1, (6, 8)).astype(np.float32), (W, H - horizon), interpolation=cv2.INTER_CUBIC) * rng.uniform(5, 18)
        for _ in range(int(rng.integers(5, 25))):
            p = (int(rng.integers(0, W)), int(rng.integers(0, H - horizon)))
            q = (int(p[0] + rng.normal(0, W / 4)), int(p[1] + rng.normal(0, H / 4)))
            cv2.line(g, p, q, float(base + rng.uniform(-12, 28)), int(rng.integers(1, 3)), cv2.LINE_AA)
        g = cv2.GaussianBlur(g, (0, 0), 1.0)
        img = np.dstack([g + rng.uniform(-4, 4) for _ in range(3)])
        gh = H - horizon
        for _ in range(int(rng.integers(0, 4))):                 # tape: along the view or across it
            white = float(rng.uniform(170, 245))
            if rng.random() < 0.5:
                xt, xb, half = rng.uniform(-0.2, 1.2) * W, rng.uniform(-0.5, 1.5) * W, rng.uniform(4, 16)
                pts = np.float32([[xt - half * 0.3, 0], [xt + half * 0.3, 0], [xb + half, gh], [xb - half, gh]])
            else:
                y, t = rng.uniform(0.05, 1.0) * gh, rng.uniform(3, 14)
                pts = np.float32([[0, y], [W, y + rng.normal(0, 12)], [W, y + t], [0, y + t]])
            cv2.fillPoly(img, [pts.astype(np.int32)], (white, white, white), cv2.LINE_AA)
    out = np.empty((H, W, 3), np.float32)
    out[horizon:] = img
    if horizon:
        top = rng.uniform(10, 60) if rng.random() < 0.6 else rng.uniform(120, 210)     # black boards / the room
        out[:horizon] = top + rng.uniform(-6, 6, 3)
    return out, horizon


def load_figures(vision=VISION):
    """The 18 official figures (RGBA) as distractors, and white card backs of the same shapes."""
    tdir = os.path.join(vision, 'templates')
    figs = [imread(os.path.join(tdir, f), cv2.IMREAD_UNCHANGED) for f in sorted(os.listdir(tdir)) if f.endswith('.png')] \
        if os.path.isdir(tdir) else []
    return [f for f in figs if f is not None and f.ndim == 3 and f.shape[2] == 4]


def _figure(figs, height, rng):
    f = figs[int(rng.integers(len(figs)))]
    if rng.random() < 0.35:                                      # back of the card: plain white
        grey = rng.uniform(185, 245)
        f = np.dstack([np.full(f.shape[:2] + (3,), grey, np.uint8), f[..., 3]])
    return transform(f, rng.uniform(-4, 4), sx=rng.uniform(0.6, 1.0), scale=height / f.shape[0])


def _paste(canvas, rgba, x, y):
    """Alpha-blend rgba with its top-left at (x, y) (may hang over the border); returns its mask in canvas coordinates."""
    H, W = canvas.shape[:2]
    h, w = rgba.shape[:2]
    x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    mask = np.zeros((H, W), bool)
    if x2 <= x1 or y2 <= y1:
        return mask
    a = rgba[y1 - y:y2 - y, x1 - x:x2 - x, 3:4].astype(np.float32) / 255
    canvas[y1:y2, x1:x2] = rgba[y1 - y:y2 - y, x1 - x:x2 - x, :3] * a + canvas[y1:y2, x1:x2] * (1 - a)
    mask[y1:y2, x1:x2] = a[..., 0] > 0.5
    return mask


def _shadow(canvas, rgba, x, y, fallen, rng):
    """Soft contact shadow under an object (wider and taller under a fallen bike)."""
    h, w = rgba.shape[:2]
    m = np.zeros(canvas.shape[:2], np.float32)
    cv2.ellipse(m, (int(x + w / 2), int(y + h - 2)), (max(2, int(w * 0.55)), max(2, int(h * (0.35 if fallen else 0.08)))),
                0, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, h * 0.06))
    canvas *= (1 - rng.uniform(0.3, 0.6) * m)[..., None]


class Assets:
    """Cut-outs, figures and (optionally) real mat backgrounds, loaded once."""

    def __init__(self, cut_dir=CUT_DIR, photos=None, vision=VISION):
        self.cutouts = load_cutouts(cut_dir)
        self.profiles = [c for c in self.cutouts if c['view'] == 'profile']
        self.figures = load_figures(vision)
        self.backgrounds = load_backgrounds(photos) if photos else []


_DEFAULT = []


def default_assets():
    if not _DEFAULT:
        _DEFAULT.append(Assets())
    return _DEFAULT[0]


def compose(W, H, rng, kind='street', n=None, fallen=None, figures=None, res=None, xs=(0.03, 0.97), ys=(0.12, 0.98)):
    """One picture as the car would see it. kind: 'street' (bikes scattered among figures), 'parking' (a row of
    bikes, heads towards the camera), 'empty' (no bikes, figures only). n: bikes, fallen: how many of them lie
    on the ground, figures: distractor figures (defaults random); xs, ys: where street bikes stand (fractions of
    the width and of the ground below the horizon). Returns (BGR uint8 image,
    [(class 0 standing / 1 fallen, x1, y1, x2, y2), ...]) with boxes of the visible part of each bike."""
    res = res or default_assets()
    canvas, horizon = mat(W, H, rng, res.backgrounds)
    ground = H - horizon
    if n is None:
        n = {'street': int(rng.integers(1, 6)), 'parking': int(rng.integers(3, 9))}.get(kind, 0)
    if fallen is None:
        fallen = int(rng.binomial(n, 0.25 if kind == 'parking' else 0.4))
    if figures is None:
        figures = {'street': int(rng.integers(0, 9)), 'parking': int(rng.integers(0, 3))}.get(kind, int(rng.integers(1, 10)))
    states = [True] * fallen + [False] * (n - fallen)
    rng.shuffle(states)

    def length_at(fy):                                          # bike length in pixels where it stands
        return W * (0.07 + 0.28 * (fy - horizon) / max(1, ground)) * rng.uniform(0.85, 1.15)
    if kind == 'parking':
        y0 = horizon + ground * rng.uniform(0.35, 0.8)
        gap, x0 = length_at(y0) * rng.uniform(0.55, 1.0), rng.uniform(0.05, 0.25) * W
        feet = [(x0 + k * gap, y0 + rng.normal(0, 0.02 * ground)) for k in range(n)]
    else:
        feet = [(rng.uniform(*xs) * W, horizon + ground * rng.uniform(*ys)) for _ in range(n)]
    objs = []
    for (fx, fy), fl in zip(feet, states):
        pool = res.profiles if fl else res.cutouts
        cut = None if not pool or rng.random() < 0.18 else pool[int(rng.integers(len(pool)))]
        rgba = bike_instance(cut, fl, length_at(fy), rng, front=kind == 'parking')
        objs.append((fy, rgba, int(fx - rgba.shape[1] / 2), int(fy - rgba.shape[0]), int(fl)))
    for _ in range(figures if res.figures else 0):
        fy = horizon + ground * rng.uniform(0.1, 0.98)
        rgba = _figure(res.figures, 0.83 * length_at(fy), rng)
        objs.append((fy, rgba, int(rng.uniform(0, 1) * W - rgba.shape[1] / 2), int(fy - rgba.shape[0]), None))
    objs.sort(key=lambda o: o[0])                               # far first: near objects hide them
    masks = []
    for _, rgba, x, y, cls in objs:
        if cls is not None:
            _shadow(canvas, rgba, x, y, cls == 1, rng)
        masks.append(_paste(canvas, rgba, x, y))
    labels, cover = [], np.zeros((H, W), bool)
    for (_, rgba, x, y, cls), m in reversed(list(zip(objs, masks))):
        if cls is not None:
            vis = m & ~cover
            full = int(np.count_nonzero(rgba[..., 3] > 127))
            ys, xs = np.nonzero(vis)
            if len(xs) >= 0.35 * max(1, full) and xs.max() - xs.min() >= 6 and ys.max() - ys.min() >= 6:
                labels.append((cls, int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        cover |= m
    return finish(canvas, rng), labels[::-1]


def finish(canvas, rng):
    """Camera: exposure, white balance, blur, noise, JPEG."""
    img = canvas * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20)
    img = img * (1 + rng.uniform(-0.06, 0.06, 3))
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.4))
    img = np.clip(img + rng.normal(0, rng.uniform(1.5, 6), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img = cv2.imdecode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 96))])[1], cv2.IMREAD_COLOR)
    return img


def draw_labels(img, labels):
    out = img.copy()
    for cls, x1, y1, x2, y2 in labels:
        colour = (0, 220, 0) if cls == 0 else (0, 0, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(out, NAMES[cls], (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
    return out


def synth(out, n_train=4000, n_val=500, seed=1, size=(640, 480), photos=None, preview=12):
    """Write the YOLO data set; returns the image and box counts per split."""
    res = Assets(photos=photos)
    W, H = size
    counts = {}
    for split, count, s in (('train', n_train, seed), ('val', n_val, seed + 1000)):
        rng = np.random.default_rng(s)
        idir, ldir = os.path.join(out, 'images', split), os.path.join(out, 'labels', split)
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        boxes = [0, 0]
        for i in range(count):
            kind = ('street', 'parking', 'empty')[int(rng.choice(3, p=(0.55, 0.35, 0.10)))]
            img, labels = compose(W, H, rng, kind, res=res)
            name = '%s_%05d' % (split, i)
            imwrite(os.path.join(idir, name + '.jpg'), img, (cv2.IMWRITE_JPEG_QUALITY, 92))
            with open(os.path.join(ldir, name + '.txt'), 'w') as f:
                for cls, x1, y1, x2, y2 in labels:
                    boxes[cls] += 1
                    f.write('%d %.6f %.6f %.6f %.6f\n' % (cls, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))
            if split == 'val' and i < preview:
                os.makedirs(os.path.join(out, 'preview'), exist_ok=True)
                imwrite(os.path.join(out, 'preview', name + '.jpg'), draw_labels(img, labels))
        counts[split] = {'images': count, 'standing': boxes[0], 'fallen': boxes[1]}
    with open(os.path.join(out, 'data.yaml'), 'w', encoding='utf-8') as f:
        f.write('# synthetic e-bikes (tools/bikes_data.py synth, seed %d)\npath: %s\ntrain: images/train\nval: images/val\n'
                'names:\n  0: standing\n  1: fallen\n' % (seed, os.path.abspath(out)))
    with open(os.path.join(out, 'counts.json'), 'w', encoding='utf-8') as f:
        json.dump(counts, f, indent=1)
    return counts


def contact_sheet(path, cut_dir=CUT_DIR):
    tiles = []
    for c in load_cutouts(cut_dir):
        rgba = c['rgba']
        k = 150 / max(rgba.shape[:2])
        rgba = cv2.resize(rgba, (max(1, int(rgba.shape[1] * k)), max(1, int(rgba.shape[0] * k))))
        tile = np.full((170, 170, 3), (200, 170, 120), np.float32)
        _paste(tile, rgba, 5, 5)
        cv2.putText(tile, c['key'][:22], (2, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
        tiles.append(tile.astype(np.uint8))
    while len(tiles) % 6:
        tiles.append(np.full((170, 170, 3), 255, np.uint8))
    imwrite(path, np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd')
    c = sub.add_parser('cutouts')
    c.add_argument('--photos', required=True)
    c.add_argument('--sheet')
    s = sub.add_parser('synth')
    s.add_argument('--out', required=True)
    s.add_argument('--train', type=int, default=4000)
    s.add_argument('--val', type=int, default=500)
    s.add_argument('--seed', type=int, default=1)
    s.add_argument('--size', default='640x480')
    s.add_argument('--photos', help='rules photos: their bare mat is used as background too')
    a = ap.parse_args(argv)
    if a.cmd == 'cutouts':
        index = make_cutouts(a.photos)
        if a.sheet:
            contact_sheet(a.sheet)
        print('%d cut-outs in %s' % (len(index), CUT_DIR))
    elif a.cmd == 'synth':
        W, H = (int(v) for v in a.size.lower().split('x'))
        print(json.dumps(synth(a.out, a.train, a.val, a.seed, (W, H), a.photos)))
    else:
        ap.print_help()
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
