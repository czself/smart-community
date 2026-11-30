"""Bin lid open or closed, in the image area of one bin (point params 'bins').

Closed: a black lid sits on the coloured body. Open: the lid is flipped back behind the bin, the rim of
the body colour and the inside of the bin (same colour, darker) are seen.
1. The body: the largest region of the bin's own colour (the main hue of the saturated pixels; the grey
   'other' bin: unsaturated pixels clearly brighter than the mat). No such region -> undecided. The top edge
   of a coloured body is the first row it covers TOP_COVER of (a thin thing of about that hue behind the
   bin, joined to it, would otherwise lift the edge to the top of the area). On the school sandbox's light
   grey floor the grey bin's region is the whole area (11-14 photos); its edge is then the area's top.
2. Around the top edge of the body (from 0.4 body heights above it to 0.35 below), maps on a 12 x 16
   grid that do not depend on the bin colour or the light: darkness relative to the body front, body
   colour, dark unsaturated pixels (black lid); plus the share of each in the bands above / below the edge,
   and the edges there (HOG of the equalised grey picture: rim and inside of an open bin, a lid's outline).
3. A logistic regression on these features gives p(open) (data/bins/lid_model.npz, trained by
   tools/bins_train.py on the eight bins of the rules photos, recoloured and transformed, on 196 bins
   photographed by the car at the school sandbox on 11-14 to 11-17, and on the bins of 21 rounds of 11-18 / 11-19
   at the bins point, as they are and from their frames in other light; the round of 11-19 22:45 left out).

Which bin stands in an area: the places of the four bins are fixed, their order is random every round (training
2026-11-09), so the body colour decides (grey other, blue recyclable, green kitchen, red hazardous; the sandbox's
red bin is orange-red). colour_shares(): for red, green and blue, the largest patch of saturated pixels of that hue
and how much of the middle of the area (0.2-0.8 of its width: a neighbour's edge stays out) it covers.
own_colour(): a colour covering at least MIN_SHARE of the middle and RATIO times the next one is the area's own
colour; next to no colour at all (GREY_MAX) is grey; else none (a grey bin with a big coloured sticker, two half
bins). assign_colours() gives each colour to one area: a colour claimed twice stays with the larger patch (grey: the
area with the least colour); one area left without a colour gets the one colour left ('elimination'); two or more
get the colours left by their shares, best total first ('guess': nothing better is possible, the guess is noted).
"""
import itertools
import json
import os
from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
DEFAULT_MODEL = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'data', 'bins', 'lid_model.npz'))
GRID = (16, 12)                     # width x height of the maps around the top edge
HOG_SIZE = (64, 48)
TOP_COVER = 0.5                     # share of the body width the top row of a coloured body covers
_HOG = cv2.HOGDescriptor(HOG_SIZE, (16, 16), (8, 8), (8, 8), 9)


@dataclass
class LidState:
    open: Optional[bool]
    score: float
    box: Optional[tuple]


def _check(crop):
    if not isinstance(crop, np.ndarray) or crop.dtype != np.uint8 or crop.ndim != 3 or crop.shape[2] != 3:
        raise ValueError('crop must be an H x W x 3 uint8 numpy array')


def _strip_top_band(mask):
    """Without the rows of a band across the top that a gap separates from the rest (a grey wall behind a grey
    bin would otherwise merge with it)."""
    cover = mask.mean(1)
    gap = np.flatnonzero(cover < 0.3)
    if len(gap) and gap[0] > 0 and cover[:gap[0]].min() >= 0.8:
        mask = mask.copy()
        mask[:gap[0]] = False
    return mask


def _component(mask, h, w):
    """Largest closed-up region at least 0.3 of the area wide and tall: (mask, box) or None."""
    k = max(3, int(0.06 * w) | 1)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    best, best_area = 0, 0
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if bw >= 0.3 * w and bh >= 0.3 * h and area > best_area and area >= 0.12 * h * w:
            best, best_area = i, area
    if not best:
        return None
    x, y, bw, bh, _ = st[best]
    return lab == best, (int(x), int(y), int(x + bw), int(y + bh))


def find_body(crop):
    """(body mask, box (x1, y1, x2, y2), front brightness) of the bin in the area, or None. The body colour is
    the main hue of the saturated pixels; when that gives no bin-sized region, unsaturated pixels clearly
    brighter than the mat (the grey bin)."""
    h, w = crop.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(crop, (3, 3), 0), cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0].astype(np.int16), hsv[..., 1], hsv[..., 2]
    centre = np.zeros((h, w), bool)
    centre[int(0.25 * h):int(0.9 * h), int(0.2 * w):int(0.8 * w)] = True
    vivid = centre & (sat > 70) & (val > 30)
    found = None
    if np.count_nonzero(vivid) > 0.04 * h * w:
        hist = np.bincount(hue[vivid], minlength=180).astype(np.float32)
        hist = np.convolve(np.concatenate([hist[-10:], hist, hist[:10]]), np.ones(21), 'same')[10:-10]
        main = int(np.argmax(hist))
        d = np.abs(hue - main)
        found = _component((np.minimum(d, 180 - d) < 20) & (sat > 45) & (val > 25), h, w)
        if found is not None:
            m, (x1, y1, x2, y2) = found
            rows = np.flatnonzero(m[:, x1:x2].mean(1) >= TOP_COVER)
            if len(rows) and rows[0] < y2 - 1:
                found = m, (x1, int(rows[0]), x2, y2)
    if found is None:
        floor = float(np.percentile(val, 15))
        found = _component(_strip_top_band((sat < 60) & (val > max(70.0, floor + 35)) & (val < 245)), h, w)
    if found is None:
        return None
    mask, (x1, y1, x2, y2) = found
    lower = mask & (np.arange(h)[:, None] > (y1 + y2) / 2)
    front = float(np.median(val[lower])) if np.count_nonzero(lower) else float(np.median(val[mask]))
    return mask, (x1, y1, x2, y2), max(front, 20.0)


def features(crop):
    """Feature vector of the area around the top edge of the bin, and the body box; (None, None) without a bin."""
    found = find_body(crop)
    if found is None:
        return None, None
    mask, (x1, y1, x2, y2), front = found
    h, w = crop.shape[:2]
    bh = y2 - y1
    top, bottom = int(round(y1 - 0.4 * bh)), int(round(y1 + 0.35 * bh))
    pad = max(0, -top)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
    if pad:                                                      # the edge is near the top of the area
        hsv = np.concatenate([np.repeat(hsv[:1], pad, 0), hsv], 0)
        mask = np.concatenate([np.zeros((pad, w), bool), mask], 0)
    sl = (slice(top + pad, bottom + pad), slice(x1, x2))
    sat, val, body = hsv[..., 1][sl], hsv[..., 2][sl], mask[sl].astype(np.float32)
    dark = np.clip(1 - val / front, -1, 1)
    lid = ((sat < 80) & (val < 0.6 * front)).astype(np.float32)
    maps = [cv2.resize(m, GRID, interpolation=cv2.INTER_AREA) for m in (dark, body, lid)]
    edge = int(round(0.4 * bh))
    bands = []
    for m in (dark, body, lid):
        bands += [float(m[:edge].mean()) if edge else 0.0, float(m[edge:].mean()) if m[edge:].size else 0.0]
    shape = [bh / max(1, x2 - x1), float(np.count_nonzero(mask)) / max(1, (x2 - x1) * bh)]
    # edges of the same area (rim and inside of an open bin, outline and top face of a lid), contrast-normalised
    grey = cv2.cvtColor(np.clip(hsv[sl[0], max(0, x1 - (x2 - x1) // 10):min(w, x2 + (x2 - x1) // 10)], 0, 255).astype(np.uint8),
                        cv2.COLOR_HSV2BGR)
    grey = cv2.cvtColor(cv2.resize(grey, HOG_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    grey = cv2.equalizeHist(grey)
    edges = _HOG.compute(grey).ravel()
    return np.concatenate([np.ravel(maps), bands, shape, edges]).astype(np.float32), (x1, y1, x2, y2)


class LidModel:
    def __init__(self, path=None):
        path = path or os.environ.get('SC_BINS_MODEL') or DEFAULT_MODEL
        with np.load(path, allow_pickle=False) as d:
            self.w, self.b = d['w'].astype(np.float32), float(d['b'])
            self.mean, self.std = d['mean'].astype(np.float32), d['std'].astype(np.float32)
            self.meta = json.loads(str(d['meta'])) if 'meta' in d else {}
        self.path = path

    def p_open(self, x):
        z = float(np.dot((x - self.mean) / self.std, self.w) + self.b)
        return 1.0 / (1.0 + np.exp(-max(-30.0, min(30.0, z))))


_MODELS = {}


def lid_state(crop, model=None):
    """LidState(open True / False / None, score in (0, 1] (0 when undecided), body box or None)."""
    _check(crop)
    if min(crop.shape[:2]) < 16:
        return LidState(None, 0.0, None)
    x, box = features(crop)
    if x is None:
        return LidState(None, 0.0, None)
    if model is None:
        key = os.environ.get('SC_BINS_MODEL') or DEFAULT_MODEL
        if key not in _MODELS:
            _MODELS[key] = LidModel(key)
        model = _MODELS[key]
    p = model.p_open(x)
    return LidState(bool(p >= 0.5), float(max(1e-3, abs(p - 0.5) * 2)), box)


# ------------------------------------------------------------------ which bin: the body colour
COLOURS = ('grey', 'blue', 'green', 'red')
BIN_OF_COLOUR = {'grey': 'other', 'blue': 'recyclable', 'green': 'kitchen', 'red': 'hazardous'}
HUES = {'red': ((0, 14), (160, 179)), 'green': ((38, 90),), 'blue': ((92, 135),)}     # OpenCV hue bands of the bodies
MIN_SHARE = 0.10        # the own colour covers at least this much of the middle of the area ...
RATIO = 2.5             # ... and this many times as much as the next colour
GREY_MAX = 0.05         # all three colours together below this: the grey bin
WORK_WIDTH = 160        # areas are looked at this wide at most


@dataclass
class BinColour:
    shares: Dict[str, float]            # 'red' / 'green' / 'blue' -> share of the middle covered by its largest patch
    boxes: Dict[str, Optional[tuple]]   # the same -> box (x1, y1, x2, y2) of that patch in the area, or None


def colour_shares(crop):
    """BinColour of one bin area (BGR uint8)."""
    _check(crop)
    h, w = crop.shape[:2]
    k = min(1.0, WORK_WIDTH / w)
    small = cv2.resize(crop, (max(1, int(round(w * k))), max(1, int(round(h * k)))), interpolation=cv2.INTER_AREA) if k < 1 else crop
    hsv = cv2.cvtColor(cv2.GaussianBlur(small, (3, 3), 0), cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sh, sw = hue.shape
    middle = np.zeros((sh, sw), bool)
    middle[:, int(0.2 * sw):max(int(0.2 * sw) + 1, int(round(0.8 * sw)))] = True
    n_mid = float(np.count_nonzero(middle))
    vivid = (sat > 70) & (val > 30)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    shares, boxes = {}, {}
    for c, bands in HUES.items():
        m = np.zeros((sh, sw), bool)
        for lo, hi in bands:
            m |= (hue >= lo) & (hue <= hi)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx((m & vivid).astype(np.uint8), cv2.MORPH_CLOSE, kernel), 8)
        inside = np.bincount(lab[middle], minlength=n)[1:] if n > 1 else np.zeros(0, int)
        if not len(inside) or inside.max() == 0:
            shares[c], boxes[c] = 0.0, None
            continue
        best = int(np.argmax(inside)) + 1
        x, y, bw, bh = (int(v) for v in st[best, :4])
        shares[c] = float(inside[best - 1]) / n_mid
        boxes[c] = (int(x * w / sw), int(y * h / sh), min(w, int(np.ceil((x + bw) * w / sw))), min(h, int(np.ceil((y + bh) * h / sh))))
    return BinColour(shares, boxes)


def own_colour(shares):
    """The colour of an area by itself: 'red' / 'green' / 'blue' clearly covering the middle, 'grey' with next to
    no colour, else None."""
    best = max(HUES, key=lambda c: shares[c])
    rest = max(shares[c] for c in HUES if c != best)
    if shares[best] >= MIN_SHARE and shares[best] >= RATIO * rest:
        return best
    if sum(shares[c] for c in HUES) < GREY_MAX:
        return 'grey'
    return None


def assign_colours(areas):
    """[(colour, how)] for the BinColour of each area of one station, each colour at most once; how: 'colour' (the
    area's own colour), 'elimination' (the one colour left, for the one area left) or 'guess'. (None, None) only for
    areas beyond the fourth."""
    own = [own_colour(a.shares) for a in areas]
    for c in COLOURS:                           # claimed twice: the largest patch keeps it (grey: the least colour)
        claim = [i for i, o in enumerate(own) if o == c]
        if len(claim) > 1:
            keep = min(claim, key=lambda i: sum(areas[i].shares.values()) if c == 'grey' else -areas[i].shares[c])
            for i in claim:
                if i != keep:
                    own[i] = None
    out = [(o, 'colour') if o else (None, None) for o in own]
    left, free = [i for i, o in enumerate(own) if o is None], [c for c in COLOURS if c not in own]
    if not left or not free:
        return out
    how = 'elimination' if len(left) == 1 and len(free) == 1 else 'guess'

    def score(i, c):
        return -sum(areas[i].shares.values()) if c == 'grey' else areas[i].shares[c]
    best = max(itertools.permutations(free, min(len(free), len(left))), key=lambda p: sum(score(i, c) for i, c in zip(left, p)))
    for i, c in zip(left, best):
        out[i] = (c, how)
    return out


# ------------------------------------------------------------------ where the bins stand: found in the picture
# Fixed bin areas (params 'bins', by default the four quarters of the lower picture) do not hold: the car stops a few
# cm / degrees off the point (11-16/17 at bins: 3.5-5.5 cm short, yaw -5..+5 deg), and a quarter that showed only the
# mat had next to no colour, so it was taken for the grey bin and the real grey bin was told by elimination or
# guessed (the photo of 11-16 20:53, the rounds of 11-17 00:24 and 00:34). locate() finds the bins themselves: the red,
# green and blue bodies by their hue (coloured_bodies), the grey one as a box of their size in their row that looks
# like them in its edges (HOG of the grey picture: the grey bin is the same bin without the colour, the mat is not).
ROW = (0.30, 0.97)          # rows searched for the bodies (of the height): the bins stand on the mat
BODY_S = 110                # a body's pixels are at least this saturated (S) ...
BODY_V = 50                 # ... and this bright (V) ...
DARK_V = (30, 20)           # ... and a colour with no body in the row so is looked for again at these V in turn
#                             (11-17 15:39, 11-19 12:16 at the fixed exposure 40: the green bin's lower body V 35-47
#                             at S ~230, its top alone left, not level with the others; 20: those frames at 0.4 of
#                             their light); not all colours at once: at V >= 30 the bodies of the 11-16/17 photos
#                             reach down into their reflections on the mat
SIDE = 0.015                # a body this close to a side of the picture is cut by it (framing.EDGE)
SHAPE = (48, 64)            # boxes are compared at this size
GREY_MIN_SIM = 0.5          # the grey bin is at least this like the coloured ones (correlation of the edge histograms;
#                             car photos of 11-14/16: 0.73-0.85, synthetic scenes 0.53-0.76; the mat beside the bins
#                             with the grey bin painted out 0.06-0.12, with the traffic light's foot 0.53)
GREY_MAX_COLOUR = 0.2       # ... and has at most this share of body colours (S >= BODY_S, as the bodies) in its middle
#                             (S > 70 before: 11-17 15:39 the grey bin was bluish, S median 70, 35 % of its middle over
#                             70; a cool cast made it so in 22 of 23 looks of 11-18/19)
GREY_NEAR = (0.8, 2.2)      # ... and stands this many bin widths (centre to centre) from the nearest coloured bin
GREY_CUT_SEEN = 0.6         # a grey bin cut by a side of the picture: at least this share of it seen (less: the mat
#                             and the traffic light's pole at the side scored 0.6, the real 58 % of a grey bin 0.42)
_SHAPE_HOG = cv2.HOGDescriptor(SHAPE, (16, 16), (8, 8), (8, 8), 9)


@dataclass
class Located:
    colour: str             # grey / blue / green / red
    box: tuple              # the body as seen (x1, y1, x2, y2), pixels; a cut one ends at the side of the picture
    cut: str = ''           # 'left' / 'right': that side of the picture cuts the body
    score: float = 1.0      # the grey one: how like the coloured ones (HOG cosine); 1.0 for a coloured body


@dataclass
class Row:
    bins: list              # Located, left to right
    width: float            # of a whole bin (pixels): the median of the whole coloured ones
    pitch: float            # centre to centre of neighbours (the smallest gap; 1.5 widths with one bin only)
    rows: tuple             # (top, bottom) of the bodies, pixels: the medians
    missing: str = ''       # fewer than four: 'left' / 'right', the side out of the picture the rest must be at


def _merged(stats, k, least):
    """[(area, (x1, y1, x2, y2))] of the components (connectedComponentsWithStats rows) of at least `least` pixels,
    those whose boxes overlap or come within k px of each other merged: a big sticker on the body splits its colour."""
    parts = [[int(a), [int(x), int(y), int(x + w), int(y + h)]] for x, y, w, h, a in stats[1:] if a >= least]
    merged = True
    while merged:
        merged = False
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                a, b = parts[i][1], parts[j][1]
                if a[0] - k <= b[2] and b[0] - k <= a[2] and a[1] - k <= b[3] and b[1] - k <= a[3]:
                    parts[i] = [parts[i][0] + parts[j][0], [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]]
                    del parts[j]
                    merged = True
                    break
            if merged:
                break
    return [(a, tuple(b)) for a, b in parts]


def coloured_bodies(image, rows=ROW, min_area=0.004):
    """[(colour, box)] of the red, green and blue bin bodies (HUES, vivid pixels) in `rows` (of the height), at most
    one of each colour (the largest), only those in one row (bottoms level, heights alike). A colour missing from the
    row is looked for again in darker pixels (DARK_V)."""
    H, W = image.shape[:2]
    y1, y2 = int(rows[0] * H), int(rows[1] * H)
    hue, sat, val = cv2.split(cv2.cvtColor(image[y1:y2], cv2.COLOR_BGR2HSV))
    out = _level(_bodies(hue, sat, val, y1, W, H, list(HUES), BODY_V, min_area), W)
    for v in DARK_V:
        dim = [c for c in HUES if c not in dict(out)]
        more = _bodies(hue, sat, val, y1, W, H, dim, v, min_area) if dim else []
        if more:
            out = sorted(_level(out + more, W), key=lambda cb: list(HUES).index(cb[0]))
    return out


def _bodies(hue, sat, val, y1, W, H, colours, v_min, min_area):
    """[(colour, box)]: of each colour the largest region of its hue at S >= BODY_S, V >= v_min (rows from y1 on), opened
    and closed, nearby parts merged, if bin-like (at least min_area of the picture, upright, tall enough)."""
    k = max(3, W // 160)
    out = []
    for colour in colours:
        m = np.zeros(hue.shape, bool)
        for lo, hi in HUES[colour]:
            m |= (hue >= lo) & (hue <= hi)
        m &= (sat >= BODY_S) & (val >= v_min)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3 * k, 3 * k), np.uint8))
        stats = cv2.connectedComponentsWithStats(m, connectivity=8)[2]
        best = None
        for a, (x, y, x2, y2b) in _merged(stats, 2 * k, 0.15 * min_area * W * H):
            w, h = x2 - x, y2b - y
            if a >= min_area * W * H and h >= 0.6 * w and h >= 0.06 * H and (best is None or a > best[0]):
                best = (a, (x, y + y1, x2, y2b + y1))
        if best is not None:
            out.append((colour, best[1]))
    return out


def _level(out, W):
    """The bodies in one row: bottoms level with the reference body's, heights alike."""
    if len(out) > 1:            # something coloured that is not a bin is not level with the others: the middle height
        by_h = sorted(out, key=lambda cb: cb[1][3] - cb[1][1])
        ref = by_h[len(by_h) // 2][1] if len(by_h) > 2 else max(by_h, key=lambda cb: (cb[1][2] - cb[1][0]) * (cb[1][3] - cb[1][1]))[1]
        h, w = ref[3] - ref[1], ref[2] - ref[0]
        side = SIDE * W                         # a bin cut by a side of the picture may be narrow
        out = [(c, b) for c, b in out if abs(b[3] - ref[3]) <= 0.35 * h and b[3] - b[1] >= 0.5 * h
               and (b[2] - b[0] >= 0.4 * w or b[0] <= side or b[2] >= W - side)]
    return out


def _shape(grey, box):
    """The edge histograms (HOG) of a box, centred and of length 1: the dot product of two is their correlation (HOG
    values are all positive, so the plain cosine of two unlike boxes is high too)."""
    x1, y1, x2, y2 = box
    d = _SHAPE_HOG.compute(cv2.resize(grey[y1:y2, x1:x2], SHAPE, interpolation=cv2.INTER_AREA)).ravel()
    d = d - d.mean()
    return d / (np.linalg.norm(d) + 1e-9)


def _find_grey(image, spans, whole, width, top, bottom, min_sim=None):
    """The grey bin: a box `width` wide in the rows top..bottom (shifted up / down by up to 8 % and 10 % smaller or
    larger: the bins differ a little), in the picture or cut by one of its sides (0.35-0.95 of it seen, compared with
    the same part of the coloured bins), clear of the coloured bins (`spans`: where each stands) and GREY_NEAR from the
    nearest of them, little body colour in its middle, most like the whole coloured bins (`whole`: their boxes) in its
    edges. Located (a cut one: its seen part, `cut` the side) or None (the best is less like them than min_sim,
    default GREY_MIN_SIM)."""
    H, W = image.shape[:2]
    w, h = int(round(width)), bottom - top
    if not whole or w < 8 or w > W or h < 8:
        return None
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    refs = [_shape(grey, (x, top, x + w, bottom))
            for x in (min(W - w, max(0, int(round((b[0] + b[2] - w) / 2.0)))) for b in whole)]
    hue, sat, val = cv2.split(cv2.cvtColor(image[top:bottom], cv2.COLOR_BGR2HSV))
    vivid = np.zeros(hue.shape, bool)
    for bands in HUES.values():
        for lo, hi in bands:
            vivid |= (hue >= lo) & (hue <= hi)
    colour = (vivid & (sat >= BODY_S) & (val > 30)).mean(0)
    centres = [(a + b) / 2.0 for a, b in spans]
    best = None
    for x1 in range(0, W - w + 1, max(2, w // 16)):
        x2, cx = x1 + w, x1 + w / 2.0
        if any(min(x2, b) - max(x1, a) > 0.25 * w for a, b in spans):
            continue
        if not GREY_NEAR[0] * w <= min(abs(cx - c) for c in centres) <= GREY_NEAR[1] * w:
            continue
        if colour[x1 + int(0.2 * w):x1 + int(0.8 * w)].mean() > GREY_MAX_COLOUR:
            continue
        for k in (1.0, 0.9, 1.1):
            bw, bh = int(round(k * w)), int(round(k * h))
            for dy in (0.0, -0.08, 0.08):
                bx, by = int(round(cx - bw / 2.0)), int(round((top + bottom) / 2.0 + dy * h - bh / 2.0))
                if bx < 0 or by < 0 or bx + bw > W or by + bh > H:
                    continue
                d = _shape(grey, (bx, by, bx + bw, by + bh))
                s = max(float(np.dot(d, r)) for r in refs)
                if best is None or s > best[0]:
                    best = (s, (x1, top, x2, bottom), '')
    # cut by a side of the picture (11-17 09:49: the grey bin a little out on the left): its seen part against the same
    # part of the coloured bins
    starts = [min(W - w, max(0, int(round((b[0] + b[2] - w) / 2.0)))) for b in whole]
    for v in range(int(GREY_CUT_SEEN * w), int(0.95 * w) + 1, max(2, w // 16)):
        for side, (bx1, bx2), cx in (('left', (0, v), v - w / 2.0), ('right', (W - v, W), W - v + w / 2.0)):
            if any(min(bx2, b) - max(bx1, a) > 0.25 * w for a, b in spans):
                continue
            if not GREY_NEAR[0] * w <= min(abs(cx - c) for c in centres) <= GREY_NEAR[1] * w:
                continue
            if colour[bx1 + int(0.2 * v):bx2 - int(0.2 * v)].mean() > GREY_MAX_COLOUR:
                continue
            d = _shape(grey, (bx1, top, bx2, bottom))
            part = [(x + w - v, x + w) if side == 'left' else (x, x + v) for x in starts]
            s = max(float(np.dot(d, _shape(grey, (a, top, b, bottom)))) for a, b in part)
            if best is None or s > best[0]:
                best = (s, (bx1, top, bx2, bottom), side)
    if best is None or best[0] < (GREY_MIN_SIM if min_sim is None else min_sim):
        return None
    return Located('grey', best[1], best[2], round(best[0], 3))


def locate(image):
    """The row of bins in the picture (Row), or None when it shows no coloured bin body. A bin cut by a side of the
    picture is in it with its seen part; a bin not seen (or too little of it) is not, and `missing` says on which side
    the rest must stand when only that side leaves no room for them in the picture."""
    _check(image)
    H, W = image.shape[:2]
    bodies = coloured_bodies(image)
    if not bodies:
        return None
    side = SIDE * W

    def cut_of(b):
        return 'left' if b[0] <= side else 'right' if b[2] >= W - side else ''
    whole = [b for _, b in bodies if not cut_of(b)]
    base = whole or [b for _, b in bodies]
    width = float(np.median([b[2] - b[0] for b in whole])) if whole else float(max(b[2] - b[0] for b in base))
    top, bottom = int(np.median([b[1] for b in base])), int(np.median([b[3] for b in base]))

    def span(b):                                # where the bin stands: a cut one is a whole width from its seen side
        c = cut_of(b)
        return (b[2] - width, b[2]) if c == 'left' else (b[0], b[0] + width) if c == 'right' else (b[0], b[2])
    found = [Located(c, tuple(int(v) for v in b), cut_of(b)) for c, b in bodies]
    spans = [span(b) for _, b in bodies]
    grey = _find_grey(image, spans, whole, width, top, bottom) if len(found) < 4 else None
    if grey is not None:
        found.append(grey)
        spans.append(span(grey.box))
    found.sort(key=lambda f: (f.box[0] + f.box[2]) / 2.0)
    centres = sorted((a + b) / 2.0 for a, b in spans)
    gaps = [b - a for a, b in zip(centres, centres[1:])]
    pitch = min(gaps) if gaps else 1.5 * width
    missing = ''
    if len(found) < 4 and not (len(gaps) > 1 and max(gaps) > 1.6 * pitch):     # no gap in the row: at an end
        out_left = centres[0] - pitch - width / 2.0 < 0
        out_right = centres[-1] + pitch + width / 2.0 > W
        missing = 'left' if out_left and not out_right else 'right' if out_right and not out_left else ''
    return Row(found, width, pitch, (top, bottom), missing)
