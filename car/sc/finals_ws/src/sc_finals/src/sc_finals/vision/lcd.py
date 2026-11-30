"""Electricity meter: the station's small TFT screen, read with the competition OCR.

The screen (11-08 photos, runs/finals/arrival_20261107/batch4/meter_*): about 4:3, light blue, in a
black bezel; black digits drawn in a seven-segment style with thin strokes and small gaps between the
segments, a square decimal point on the baseline, "kWh" on the line below. It is readable only from
nearly in front (seen from the side it washes out).

read_lcd: bright four-sided regions with a dark ring round them are screen candidates; each is
rectified by its four corners (seen from below the screen is a trapezoid) and scaled to SCREEN_W pixels wide. On it the digit row is found from the ink (the tallest
run of inked rows, not "kWh"; in the evening the row's two halves, split by a gap under the middle bars,
joined) and split into digit cells (runs of inked columns in its upper three
quarters, so the point on the baseline joins none). The row, with nothing but its own ink, is read by
the recogniser of the plate engine's RapidOCR (legacy.engine('plate'): no second model load), without
text detection (it missed one- and two-digit rows) and without the angle classifier (it took
seven-segment digits for upside-down text: 123.4 -> hE21). Only digits with at most one decimal point
count, and the picture must agree: as many cells as digits, each cell's strokes the seven-segment
pattern of its digit, no digit cut off by the bezel, and the decimal point, a small square on the
baseline between two cells as dark as the strokes, where the OCR has it (the OCR dropping a point the
picture shows is accepted: it did on large screens). Anything else -> None, so the station says '未识别'
rather than a wrong number.

Where the picture shows no point (none, one fainter than POINT_DEPTH of the strokes, or something unclear
between two digits) the screen has DECIMALS decimals, the point before the last digit: the organisers'
meters show one ("一般只有一个小数位"), and the station's screen has shown 123.4 all along (the 11-08
photos, the user's reading on 11-18) while on the Dabai's pictures its point is mostly as faint as a speck
(a quarter to a half of the strokes' depth; taken for one on 11-14): those rounds said 1234. A point the
picture does show is used where it is (an OCR point elsewhere -> None).
"""
from dataclasses import dataclass
import re
import unicodedata

import cv2
import numpy as np

SCREEN_W = 384                 # px: width of the rectified screen (256-512 tried: 384 read most)
FIND_SIDE = 960                # px: screen candidates are searched on a picture this large at most
MAX_SCREENS = 6                # candidates read per picture
MIN_SCORE = 0.5                # OCR confidence of the digit string
DECIMALS = 1                   # where the picture shows no point: the screen's decimals (0: read as an integer)
POINT_DEPTH = .7               # a point's darkest pixel is at least this share of the strokes' depth
ROW_GAP = .15                  # a digit row that is not whole digits is joined by a run of rows this close (share of
                               # the row they make; the 11-16 evening gap under the middle bars: .07)
NUMBER = re.compile(r'\d+(\.\d+)?')


@dataclass
class LcdReading:
    text: str                  # normalised: '235.1'
    raw: str                   # as displayed (the point put in where the picture shows none: DECIMALS)
    box: tuple                 # the screen, image pixels x1, y1, x2, y2
    digit_boxes: list          # one per digit, image pixels


def normalise(raw: str) -> str:
    if not isinstance(raw, str) or NUMBER.fullmatch(raw) is None:
        raise ValueError("invalid reading")
    a, sep, b = raw.partition(".")
    return (a.lstrip("0") or "0") + sep + b


def _bounds(p, shape):
    return (max(0, int(np.floor(p[:, 0].min()))),
            max(0, int(np.floor(p[:, 1].min()))),
            min(shape[1], int(np.ceil(p[:, 0].max())) + 1),
            min(shape[0], int(np.ceil(p[:, 1].max())) + 1))


def _corners(points):
    """The four points ordered top-left, top-right, bottom-right, bottom-left."""
    p = np.float32(points).reshape(4, 2)
    order = np.argsort(p[:, 1])
    u, v = p[order[:2]], p[order[2:]]
    tl, tr = u[np.argsort(u[:, 0])]
    bl, br = v[np.argsort(v[:, 0])]
    return np.float32([tl, tr, br, bl])


def _rectify(img, quad):
    """quad: tl, tr, br, bl -> (the quad warped to a rectangle, matrix, quad)."""
    tl, tr, br, bl = quad
    w = int(round((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2))
    h = int(round((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    mat = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, mat, (w, h)), mat, quad


def _quad(hull):
    """The hull's four corners if it is close to a four-sided figure with corners of 60-120 degrees
    (a screen seen from below or the side), else None."""
    approx = cv2.approxPolyDP(hull, .03 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(np.float32)
    if len(approx) != 4:
        return None
    for i in range(4):
        a, b = approx[i - 1] - approx[i], approx[(i + 1) % 4] - approx[i]
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if abs(cos) > .5:
            return None
    return _corners(approx)


def screens(img):
    """Screen candidates (corners tl, tr, br, bl in image pixels), best first: bright regions, at one of
    several brightness thresholds, whose convex hull nearly fills a landscape 1.05-1.9 rectangle (or,
    filling less than .9 of it, at least .9 of a four-sided figure: then its corners), clearly brighter
    than a ring just outside them."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = min(1.0, FIND_SIDE / max(gray.shape))
    if f < 1:
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    H, W = gray.shape
    found = []
    for q in (30, 40, 50, 60, 70, 80, 90):
        mask = (gray > np.percentile(gray, q)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            hull = cv2.convexHull(c)         # digits touching the screen's edge (seen from below) cut notches
            area = cv2.contourArea(hull)
            if not .002 * H * W < area < .6 * H * W:
                continue
            rect = cv2.minAreaRect(hull)
            w, h = rect[1]
            quad, fill = _corners(cv2.boxPoints(rect)), area / max(w * h, 1)
            if fill < .9:                    # not a rectangle: a screen seen from below or the side?
                seen = _quad(hull)
                if seen is not None and area >= .9 * cv2.contourArea(seen):
                    tl, tr, br, bl = quad = seen
                    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
                    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
                    fill = 1.0
            w, h = max(w, h), min(w, h)
            if h < 20 or not 1.05 < w / h < 1.9 or fill < .8:
                continue
            inside = np.zeros_like(mask)
            cv2.drawContours(inside, [c], -1, 255, -1)
            grow = max(3, int(.10 * h))
            ring = cv2.dilate(inside, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) & ~inside
            light, dark = np.median(gray[inside > 0]), np.median(gray[ring > 0])
            if light - dark >= 50 and dark <= .6 * light:
                found.append((fill * (light - dark), quad, w, h))
    kept = []
    for _, quad, w, h in sorted(found, key=lambda t: -t[0]):  # the same region at other thresholds: once
        if not any(np.all(abs(quad - k) < .05 * kw) for k, kw in kept):
            kept.append((quad, w))
    return [k / f for k, _ in kept[:MAX_SCREENS]]


def _runs(values):
    z = np.r_[0, values, 0].astype(np.int8)
    return list(zip(np.where(np.diff(z) == 1)[0], np.where(np.diff(z) == -1)[0]))


def _closed(values, k):
    return cv2.morphologyEx(values.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, k), np.uint8))[0]


def _cells(ink):
    """(digit cells x1, y1, x2, y2, baseline row, digit height) or None. The digit row is the tallest
    run of inked rows; while its ink does not make whole digits, the nearest run above or below joins it
    (if closer than ROW_GAP of the row they make): in the evening the backlight thins the strokes and opens
    a gap under the middle bars (11-16 20:53: 9 rows of a 124-row digit; the round read nothing in 9
    frames), which splits the row in two. A row of whole digits is not grown: "kWh" below stays apart."""
    runs = _runs(_closed(ink.sum(axis=1) >= 2, 3))
    if not runs:
        return None
    i = j = max(range(len(runs)), key=lambda k: runs[k][1] - runs[k][0])
    while True:
        found = _row_cells(ink, runs[i][0], runs[j][1])
        if found is not None:
            return found
        near = [(runs[i][0] - runs[i - 1][1], i - 1, j)] if i > 0 else []
        near += [(runs[j + 1][0] - runs[j][1], i, j + 1)] if j + 1 < len(runs) else []
        if not near:
            return None
        gap, i, j = min(near)
        if gap > ROW_GAP * (runs[j][1] - runs[i][0]):
            return None


def _row_cells(ink, top, bottom):
    """_cells for the digit row top..bottom, or None when its ink is not whole digits. Cells are runs of
    inked columns in its upper three quarters (gaps inside a digit, about a stroke wide, closed); each must
    reach .75 of the row's height and be no wider than .9 of it (seven-segment digits are about .6 as wide
    as tall: a cell as wide as the row is tall sees the upper half of a split row)."""
    dh = bottom - top
    if dh < 10:
        return None
    occupied = _closed(ink[top:top + int(.75 * dh)].sum(axis=0) > 0, max(2, int(round(.07 * dh))))
    cells = []
    for a, b in _runs(occupied):
        column = ink[top:bottom, a:b]
        if column.sum() < .3 * dh:
            continue                                     # a speck
        ys = np.nonzero(column.sum(axis=1))[0]
        if ys[-1] - ys[0] + 1 < .75 * dh or b - a > .9 * dh:
            return None                                  # ink in the row that is not a whole digit
        cells.append((a, top, b, bottom))
    return (cells, bottom, dh) if cells else None


# segments a-g of each digit; 6, 7 and 9 also as some fonts draw them (without a / with f / without d)
_PATTERNS = {'0': ['abcdef'], '1': ['bc'], '2': ['abdeg'], '3': ['abcdg'], '4': ['bcfg'], '5': ['acdfg'],
             '6': ['acdefg', 'cdefg'], '7': ['abc', 'abcf'], '8': ['abcdefg'], '9': ['abcdfg', 'abcfg']}
_CODES = [(d, np.array([s in p for s in 'abcdefg'], float)) for d, ps in _PATTERNS.items() for p in ps]


def _digit(ink, cell, dh):
    """The digit a cell's strokes show, or None: a cell narrower than .3 dh is a 1; otherwise the
    strokes found where the seven segments lie (cell scaled to 48 x 80) against the patterns."""
    x1, y1, x2, y2 = cell
    if x2 - x1 < .3 * dh:
        return '1'
    z = cv2.resize(ink[y1:y2, x1:x2].astype(np.float32), (48, 80), interpolation=cv2.INTER_AREA)

    def horizontal(lo, hi):
        return float(np.max(z[lo:hi, 16:32].mean(axis=1)))

    def vertical(lo, hi, left, right):
        return float(np.max(z[lo:hi, left:right].mean(axis=0)))
    values = np.clip(np.array([horizontal(0, 13), vertical(18, 32, 31, 48), vertical(48, 62, 31, 48),
                               horizontal(67, 80), vertical(48, 62, 0, 17), vertical(18, 32, 0, 17),
                               horizontal(33, 47)]) / .75, 0, 1)
    error, digit = min((float(np.mean((values - code) ** 2)), d) for d, code in _CODES)
    return digit if error <= .12 else None


def _point(ink, cells, baseline, dh, gray, deep):
    """(index i of the cell the decimal point follows; None = no point; -1 = cannot tell, gaps that show a
    speck). Looked at: the blobs reaching the lower rows (baseline - .15 dh on) between two cells, each cell
    widened by its lower strokes (rows above the point's: a slanted stroke may reach further). A small square
    blob standing on the baseline is the point if its darkest pixel is as dark as the strokes' (gray <= deep;
    the 11-08 screen's point, 0.9-1.1 of the strokes' depth); fainter, it is a speck (on the 11-14 pictures the
    same point, washed out to half as deep: read_lcd then puts it in by DECIMALS). A stroke reaching into the
    gap by up to .04 dh is the end of a stroke; anything else (a point blurred into a stroke, a smudge) or
    points in two gaps is unclear."""
    lo, top = max(0, int(baseline - .15 * dh)), max(0, int(baseline - .3 * dh))
    lower = ink[cells[0][1] + int(.55 * dh):lo].any(axis=0)
    margin = max(1, int(round(.015 * dh)))
    spans = []
    for x1, _, x2, _ in cells:
        while x1 > 0 and lower[x1 - 1]:
            x1 -= 1
        while x2 < len(lower) and lower[x2]:
            x2 += 1
        spans.append((x1, x2))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink[top:baseline + 1].astype(np.uint8), connectivity=8)
    dots, specks, unclear = [], set(), False
    for i in range(len(cells) - 1):
        a, b = spans[i][1] + margin, spans[i + 1][0] - margin
        for j, (x, y, w, h, area) in enumerate(stats[1:], 1):
            reach = min(b, x + w) - max(a, x)
            if reach <= 0 or top + y + h <= lo:
                continue
            if (.03 * dh <= min(w, h) <= max(w, h) <= .2 * dh and max(w, h) <= 2.2 * min(w, h)
                    and area >= .45 * w * h and top + y + h >= baseline - .1 * dh):
                darkest = gray[top + y:top + y + h, x:x + w][labels[y:y + h, x:x + w] == j].min()
                if darkest <= deep:
                    dots.append(i)
                else:
                    specks.add(i)
            elif reach > .04 * dh or (x >= a and x + w <= b):
                unclear = True
    if unclear or len(dots) > 1:
        return -1, specks
    return (dots[0] if dots else None), specks


def _protrudes(dark, band, need):
    """dark: rows scanned from the border (column 0) inwards. True if in the rows `band` (a slice) the
    dark run from the border reaches more than `need` deeper than in the other rows: something dark
    joins the bezel there, as a digit the bezel cuts off at the side does."""
    depth = _depth(dark)
    rest = np.r_[depth[:band.start], depth[band.stop:]]
    if not len(rest):
        return True
    return bool(depth[band].max() > np.median(rest) + need)


def _depth(dark):
    return np.where(dark.all(axis=1), dark.shape[1], np.argmin(dark, axis=1))


def _rec_only(ocr, image):
    """RapidOCR's recogniser alone. RapidOCR 3.9 keeps the use_det / use_cls / use_rec given to a call
    for all later calls (update_params), and the engine is shared with the plates and building names:
    they are put back."""
    saved = {k: getattr(ocr, k) for k in ('use_det', 'use_cls', 'use_rec') if hasattr(ocr, k)}
    try:
        return ocr(image, use_det=False, use_cls=False, use_rec=True)
    finally:
        for k, v in saved.items():
            setattr(ocr, k, v)


def _recognise(ocr, patch, cells, dh):
    """(text, confidence) the OCR's recogniser reads in the digit row, padded with screen colour (patch:
    the bezel painted over in it already)."""
    H, W = patch.shape[:2]
    y1, y2 = max(0, int(cells[0][1] - .15 * dh)), min(H, int(cells[0][3] + .1 * dh))
    x1, x2 = max(0, int(cells[0][0] - .2 * dh)), min(W, int(cells[-1][2] + .2 * dh))
    row = patch[y1:y2, x1:x2]
    colour = [int(v) for v in np.median(row.reshape(-1, 3), axis=0)]
    pad = int(.2 * dh)
    row = cv2.copyMakeBorder(row, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=colour)
    result = _rec_only(ocr, np.ascontiguousarray(row))
    if not result.txts:
        return '', 0.0
    return ''.join(unicodedata.normalize('NFKC', str(result.txts[0])).split()), float(result.scores[0])


def _read_screen(patch, ocr):
    """(raw text, digit cells in patch pixels, OCR confidence) or (None, reason, None)."""
    H, W = patch.shape[:2]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    m = int(.04 * W)
    threshold, _ = cv2.threshold(gray[m:H - m, m:W - m], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (gray < threshold).astype(np.uint8)
    n, labels = cv2.connectedComponents(dark, connectivity=8)
    edge = np.zeros(n, bool)                             # the bezel and anything joining it
    edge[np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = True
    edge[0] = False
    bezel = edge[labels]
    ink = (dark > 0) & ~bezel
    found = _cells(ink)
    if found is None:
        return None, 'no digit row', None
    cells, baseline, dh = found
    # the recogniser sees only the digit row's own ink (no bezel, screen edge or "kWh")
    n, labels = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    row = np.isin(labels, np.unique(labels[cells[0][1]:baseline + 1])) & ink
    clean = patch.copy()
    clean[(dark > 0) & ~row] = np.median(patch[dark == 0], axis=0)
    text, score = _recognise(ocr, clean, cells, dh)
    if NUMBER.fullmatch(text) is None or score < MIN_SCORE:
        return None, 'OCR %r %.2f' % (text, score), None
    digits = text.replace('.', '')
    if len(cells) != len(digits):
        return None, 'OCR %s, %d cells' % (text, len(cells)), None
    strokes = ''.join(_digit(ink, c, dh) or '?' for c in cells)
    if strokes != digits:
        return None, 'OCR %s, strokes %s' % (text, strokes), None
    # a digit the bezel cuts off: at a side the bezel juts out beside the digit row; above or below, it
    # reaches the digit row
    rows, columns = slice(cells[0][1], baseline), slice(cells[0][0], cells[-1][2])
    need = max(3, .15 * dh)
    if (_protrudes(dark, rows, need) or _protrudes(dark[:, ::-1], rows, need)
            or _depth(dark.T[columns]).max() > cells[0][1] - .1 * dh
            or _depth(dark[::-1].T[columns]).max() > H - baseline - .1 * dh):
        return None, 'digits join the bezel', None
    # the strokes' depth: the darkest pixel across each vertical stroke in the upper half, the median
    middle = [gray[r, a:b].min() for r in range(cells[0][1] + int(.2 * dh), cells[0][1] + int(.4 * dh))
              for a, b in _runs(ink[r])]
    screen = float(np.median(gray[dark == 0]))
    deep = screen - POINT_DEPTH * (screen - float(np.median(middle)))
    point, specks = _point(ink, cells, baseline, dh, gray, deep)
    if point == -1:
        # a point blurred into a stroke beside it: only the darkest ink may still show it apart (a point
        # is taken from there, nothing else)
        level = (np.median(gray[ink]) + threshold) / 2
        darkest, _ = _point(ink & (gray < level), cells, baseline, dh, gray, deep)
        if darkest is not None:
            point = darkest
    elif point is None:
        # no point: a small blurred point loses its ink first, so the faint ink must not show one either
        level = (screen + threshold) / 2
        faint, more = _point((gray < level) & ~bezel, cells, baseline, dh, gray, deep)
        specks |= more
        if faint is not None:
            point = faint
    said = text.index('.') - 1 if '.' in text else None
    if point is None or point == -1:
        # no point the picture shows clearly (none, faint, or unclear): DECIMALS decimals, the point before the
        # last digit (a point the OCR reads on a speck is no reason against it)
        if said in specks:
            said = None
        point = len(digits) - 1 - DECIMALS if DECIMALS else None
        if point is not None and point < 0:
            return None, 'OCR %s, fewer digits than decimals' % text, None
    if said is not None and point != said:
        return None, 'OCR %s, point after cell %s' % (text, point), None
    raw = digits if point is None else digits[:point + 1] + '.' + digits[point + 1:]
    return raw, cells, score


def read_lcd(img, ocr=None):
    """LcdReading of the meter screen in a BGR picture, or None. ocr: a RapidOCR instance (default: the
    plate engine's)."""
    if (not isinstance(img, np.ndarray) or img.dtype != np.uint8
            or img.ndim != 3 or img.shape[2] != 3):
        raise ValueError("expected a three-channel uint8 image")
    if min(img.shape[:2]) < 24:
        return None
    if ocr is None:
        from .. import legacy
        ocr = legacy.engine('plate').model
    best = None
    for quad in screens(img):
        patch, matrix, corners = _rectify(img, quad)
        h, w = patch.shape[:2]
        if h < 16 or not 1.05 < w / h < 1.9:
            continue
        s = SCREEN_W / w
        patch = cv2.resize(patch, (SCREEN_W, max(1, int(round(h * s)))),
                           interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        raw, cells, score = _read_screen(patch, ocr)
        if raw is None or (best is not None and score <= best[0]):
            continue
        inverse = np.linalg.inv(matrix)
        digit_boxes = []
        for x0, y0, x1, y1 in cells:
            p = np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]) / s
            digit_boxes.append(_bounds(cv2.perspectiveTransform(p, inverse)[0], img.shape))
        best = score, LcdReading(normalise(raw), raw, _bounds(corners, img.shape), digit_boxes)
    return best[1] if best is not None else None
