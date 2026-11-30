"""Decode P2 Pro thermal frames and locate hot regions; the D tower's floors from its windows in the colour picture
(facade) and the hot spots on each of them in the thermal one (tower_in_thermal, tower_spots)."""

from dataclasses import dataclass, field
import math

import cv2
import numpy as np


@dataclass
class Spot:
    box: tuple
    peak_c: float
    mean_c: float
    centroid: tuple
    area: int


def parse_p2pro(raw):
    """Return grayscale and Celsius arrays from a raw YUYV frame."""
    if not isinstance(raw, np.ndarray):
        raise ValueError("raw must be a numpy array")
    if raw.dtype != np.uint8 or raw.size != 196608:
        raise ValueError("raw must contain 196608 uint8 elements")
    if raw.ndim == 3 and raw.shape != (384, 256, 2):
        raise ValueError("three-dimensional raw frames must be (384, 256, 2)")

    frame = raw.reshape(384, 256, 2)
    gray = frame[:192, :, 0].copy()
    thermal = frame[192:]
    values = (
        thermal[:, :, 0].astype(np.uint16)
        + thermal[:, :, 1].astype(np.uint16) * 256
    )
    temps = values.astype(np.float32) / np.float32(64.0) - np.float32(273.15)
    return gray, temps


def hotspots(temps, delta_c=8.0, min_c=None, min_area=4, max_spots=5):
    """Find eight-connected regions strictly above the temperature threshold."""
    temps = np.asarray(temps)
    if temps.ndim != 2:
        raise ValueError("temps must be two-dimensional")
    if temps.size == 0 or max_spots <= 0 or np.isnan(temps).all():
        return []

    threshold = float(np.nanmedian(temps)) + delta_c
    if min_c is not None:
        threshold = max(threshold, min_c)
    mask = np.ascontiguousarray(
        ((temps > threshold) & ~np.isnan(temps)).astype(np.uint8)
    )
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    spots = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        region = temps[y:y + height, x:x + width]
        region_labels = labels[y:y + height, x:x + width]
        values = region[region_labels == label]
        spots.append(
            Spot(
                box=(x, y, x + width, y + height),
                peak_c=float(np.max(values)),
                mean_c=float(np.mean(values, dtype=np.float64)),
                centroid=(float(centroids[label, 0]), float(centroids[label, 1])),
                area=area,
            )
        )

    spots.sort(key=lambda spot: spot.peak_c, reverse=True)
    return spots[:max_spots]


def floor_of(y, top, bottom, floors):
    """Map a vertical coordinate to a floor, counting upward from ground."""
    if bottom <= top or floors < 1:
        raise ValueError("bottom must exceed top and floors must be positive")
    if y < top or y > bottom:
        return None
    height = (bottom - top) / floors
    return int(min(math.floor((bottom - y) / height) + 1, floors))


def rows_from_floors(rows):
    """[top, bottom] whole rows of a building from the rows of hot spots on its floors 1..n (floor 1 first, the
    lowest: the largest row), the floors taken as evenly spaced, s = (r1 - rn) / (n - 1) rows apart, and the building
    half a floor beyond the outer spots: top = rn - s/2, bottom = r1 + s/2 (outside the picture when the building is
    not all in it; floor_of needs no picture, and cutting them at its edge would shift every floor's band).
    Returns ([top, bottom], floor_of of each spot with them). ValueError for fewer than two floors or spots that do
    not go up floor by floor."""
    rows = [float(r) for r in rows]
    if len(rows) < 2:
        raise ValueError("at least two floors expected")
    if any(upper >= lower for lower, upper in zip(rows, rows[1:])):
        raise ValueError("the hot spots must go up (smaller rows) floor by floor")
    s = (rows[0] - rows[-1]) / (len(rows) - 1)
    top, bottom = (int(math.floor(v + 0.5)) for v in (rows[-1] - s / 2, rows[0] + s / 2))
    return [top, bottom], [floor_of(r, top, bottom, len(rows)) for r in rows]


def colorize(temps, lo=None, hi=None):
    """Map temperatures linearly to an INFERNO BGR image."""
    temps = np.asarray(temps)
    if temps.ndim != 2:
        raise ValueError("temps must be two-dimensional")

    has_values = temps.size > 0 and not np.isnan(temps).all()
    if lo is None:
        lo = float(np.nanmin(temps)) if has_values else 0.0
    if hi is None:
        hi = float(np.nanmax(temps)) if has_values else lo

    if hi == lo:
        scaled = np.zeros(temps.shape, dtype=np.uint8)
    else:
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            scaled = (temps.astype(np.float64) - lo) / (hi - lo) * 255.0
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=255.0, neginf=0.0)
        scaled = np.clip(scaled, 0.0, 255.0).astype(np.uint8)

    return cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)


# ---------------------------------------------------------------- the D tower in both cameras (11-20)
# Where a point of the D tower's wall is in the thermal picture (column u, row v) from where it is in the colour one
# (x, y: fractions of the colour picture's width / height; s: colour rows from one window row to the next, a fraction
# of the height, which grows as the car stops nearer and so carries the parallax between the two cameras):
#     u = u0 + ux * x + us * s,   v = v0 + vy * y + vs * s.
# For the LSM8062 (80 x 62) as mounted on the car since 11-19 noon, fitted on the four heaters (one a floor, on its
# window row) of the 13 rounds 11-19 12:16 - 11-20 15:53 (runs/finals/dtower_1120/fit_map.py): rows off by 0.44 floor
# at worst (1216L40, all four 2.5 rows low), 0.3 floor at most in the other 12; columns 1 column at most. 'raised':
# the module has a second resting place where it looks higher (11-18, 11-19 until 01:14, 11-20 19:53): the car's own
# warm front is out of the bottom of the picture then (car_front) and the heaters sit 10.4 rows lower (10.0-10.7 in
# the five such rounds with all four heated: 0101R, 0114L, 1929L, 1948R, 1953R). Fitted again when the thermal module
# is knocked or moved: runs/finals/dtower_1120/README.md.
THERMAL_MAP = {'shape': (62, 80), 'u': (-15.562, 94.771, 37.865), 'v': (-0.696, 44.734, 42.822), 'raised': 10.4}
WINDOW_WIDTH = 960           # the colour picture is searched for windows at this width (~25 ms on the desktop)


@dataclass
class Facade:
    """The D tower's windows in a colour picture (pixels of that picture)."""
    box: tuple                   # x1, y1, x2, y2: the walls with the windows, half a floor above and below them
    rows: list                   # the row of each floor's windows, floor 1 (the lowest) first
    spacing: float               # rows from one floor's windows to the next
    windows: list = field(default_factory=list)      # (x1, y1, x2, y2) of every window found

    def band(self, floor):
        """(y1, y2) of a floor (1 = the lowest) in the colour picture."""
        y = self.rows[floor - 1]
        return y - self.spacing / 2.0, y + self.spacing / 2.0


def _panes(gray):
    """(x, y, w, h) of the window panes in a grey picture ~WINDOW_WIDTH wide: holes in a brighter frame (adaptive
    threshold), window-sized, nearly rectangular."""
    width = gray.shape[1]
    bright = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, -6)
    found = cv2.findContours(bright, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    contours, hierarchy = found[-2], found[-1]
    out = []
    if hierarchy is None:
        return out
    for contour, (_, _, _, parent) in zip(contours, hierarchy[0]):
        if parent < 0:                                    # an outline: the panes are the holes in the frames
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if not (0.015 * width <= min(w, h) and max(w, h) <= 0.12 * width and 0.4 <= w / float(h) <= 3.0):
            continue
        if cv2.contourArea(contour) >= 0.6 * w * h:
            out.append((x, y, w, h))
    return out


def _runs(values, gap):
    """Indices of `values` in runs of neighbours less than `gap` apart, in increasing order."""
    order = np.argsort(values, kind='stable')
    runs, cur = [], [int(order[0])]
    for j in order[1:]:
        if values[j] - values[cur[-1]] < gap:
            cur.append(int(j))
        else:
            runs.append(cur)
            cur = [int(j)]
    return runs + [cur]


def facade(image, floors=4):
    """The D tower in a colour picture by its windows (white-framed, the same size, `floors` evenly spaced rows of at
    least two in columns over each other: the sandbox tower's 3 x 4 and the rules photo's), or None. The largest such
    grid of like windows counts; other buildings' windows are far smaller."""
    if image is None or np.ndim(image) != 3 or floors < 1:
        return None
    h0, w0 = image.shape[:2]
    k = w0 / float(WINDOW_WIDTH)
    small = cv2.resize(image, (WINDOW_WIDTH, max(1, int(round(h0 / k)))), interpolation=cv2.INTER_AREA)
    panes = np.array(_panes(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)), float).reshape(-1, 4)
    best = None
    for _, _, w, h in panes:
        like = panes[(np.abs(panes[:, 2] - w) < 0.25 * w) & (np.abs(panes[:, 3] - h) < 0.25 * h)]
        if len(like) < 2 * floors:
            continue
        cx, cy = like[:, 0] + like[:, 2] / 2.0, like[:, 1] + like[:, 3] / 2.0
        mw, mh = float(np.median(like[:, 2])), float(np.median(like[:, 3]))
        columns = [c for c in _runs(cx, 0.6 * mw) if len(c) >= 2]          # windows over each other
        keep = set(j for c in columns for j in c)
        rows = [r for r in ([j for j in run if j in keep] for run in _runs(cy, 0.5 * mh)) if len(r) >= 2]
        for i in range(len(rows) - floors + 1):                            # `floors` neighbouring rows, evenly spaced
            pick = rows[i:i + floors]
            centres = [float(np.mean(cy[r])) for r in pick]
            gaps = np.diff(centres)
            if floors > 1 and (gaps.min() < 1.2 * mh or np.abs(gaps - np.median(gaps)).max() > 0.2 * np.median(gaps)):
                continue
            n = sum(len(r) for r in pick)
            if best is None or n > best[0]:
                best = (n, like, pick, centres, mw, mh)
    if best is None:
        return None
    _, like, pick, centres, mw, mh = best
    members = like[[j for r in pick for j in r]]
    spacing = float(np.median(np.diff(centres))) if floors > 1 else 2.0 * mh
    xs = np.sort(members[:, 0] + members[:, 2] / 2.0)
    columns = [float(np.mean(xs[c])) for c in _runs(xs, 0.6 * mw)]
    pitch = float(np.median(np.diff(columns))) if len(columns) > 1 else 2.0 * mw
    pad = max(0.5 * (pitch - mw), 0.25 * mw)
    x1, x2 = float(members[:, 0].min()) - pad, float((members[:, 0] + members[:, 2]).max()) + pad
    box = tuple(int(round(v * k)) for v in (max(0.0, x1), max(0.0, centres[0] - spacing / 2.0),
                                            min(WINDOW_WIDTH - 1.0, x2),
                                            min(small.shape[0] - 1.0, centres[-1] + spacing / 2.0)))
    windows = [tuple(int(round(v * k)) for v in (x, y, x + w, y + h)) for x, y, w, h in members]
    return Facade(box, [c * k for c in reversed(centres)], spacing * k, windows)


FRONT_MIN = 10              # front_pixels of a picture with the car's front in it


def front_pixels(temps):
    """The pixels of the car's own warm front in the bottom of the LSM8062's picture: rows 56-61, columns 16-63,
    6 deg C over the picture's median (23-110 in the 14 rounds 11-19 11:59 - 11-20 15:53, the module where THERMAL_MAP
    was fitted; none in the 12 with the module raised)."""
    temps = np.asarray(temps, np.float32)
    return int(np.count_nonzero(temps[56:, 16:64] > np.nanmedian(temps) + 6.0))


def car_front(temps):
    """Whether the car's own warm front is in the bottom of the LSM8062's picture (front_pixels at least FRONT_MIN),
    as when it sits where THERMAL_MAP was fitted. True for a picture of another shape."""
    temps = np.asarray(temps, np.float32)
    if temps.shape != tuple(THERMAL_MAP['shape']):
        return True
    return front_pixels(temps) >= FRONT_MIN


def mount_check(robot):
    """(ok, line) for the terminal before the round (finals_node): whether the car's front is in a picture of the
    robot's thermal camera, so that a module knocked out of its place shows before the round, not at D_tower (the
    main conversation 11-20 20:1x). One read of the camera (the LSM8062: about 0.2 s, 2 s at most); never raises."""
    try:
        frames = robot.frames('thermal', 1)
    except Exception as e:                            # no pyserial, no device, no permission
        return False, '红外模块位置：读不到红外（%s），请检查红外的线' % e
    if not frames or frames[0].image is None:
        return False, '红外模块位置：读不到红外画面，请检查红外的线'
    temps = np.asarray(frames[0].image, np.float32)
    if temps.shape != tuple(THERMAL_MAP['shape']):
        return True, '红外模块位置：不是 LSM8062 的画面（%d × %d），不检查' % (temps.shape[1], temps.shape[0])
    n = front_pixels(temps)
    if n >= FRONT_MIN:
        return True, '红外模块位置：看得见车头（底部 %d 个热像素）' % n
    return False, '红外模块位置：看不见车头（请检查模块；底部 %d 个热像素，要 %d 个以上）' % (n, FRONT_MIN)


def tower_in_thermal(fac, colour_shape, thermal_shape, tmap=None, raised=False):
    """(left, right) columns of the tower and (top, bottom) rows of each floor (floor 1 first) in the thermal picture,
    from its Facade in the colour one (THERMAL_MAP; raised: the module in its higher resting place, the map's 'raised'
    rows lower); None when the map is not for this thermal camera."""
    tmap = tmap or THERMAL_MAP
    if tuple(thermal_shape[:2]) != tuple(tmap['shape']):
        return None
    H, W = colour_shape[:2]
    u0, ux, us = tmap['u']
    v0, vy, vs = tmap['v']
    v0 += tmap.get('raised', 0.0) if raised else 0.0
    s = fac.spacing / H
    cols = tuple(u0 + ux * x / W + us * s for x in (fac.box[0], fac.box[2]))
    bands = [tuple(v0 + vy * y / H + vs * s for y in fac.band(f)) for f in range(1, len(fac.rows) + 1)]
    return cols, bands


def _run_out(line, i, level, lo, hi):
    """Whether the run of values >= level through line[i] goes 2 or more places past [lo, hi) on either side."""
    a = i
    while a > 0 and line[a - 1] >= level:
        a -= 1
    b = i
    while b < len(line) - 1 and line[b + 1] >= level:
        b += 1
    return a <= lo - 2 or b >= hi + 1


def _tower_box(shape, cols, bands):
    """c0, c1, r0, r1: the whole pixels of the tower (cols, the floors' bands) in a thermal picture of this shape."""
    H, W = shape[:2]
    c0, c1 = max(0, int(math.floor(cols[0]))), min(W, int(math.ceil(cols[1])) + 1)
    r0 = max(0, int(math.ceil(min(t for t, _ in bands))))
    r1 = min(H, int(math.ceil(max(b for _, b in bands))))
    return c0, c1, r0, r1


def _peaks(temps, c0, c1, r0, r1, base, delta_c, local_c, min_area):
    """The hot spots of tower_spots in temps[r0:r1, c0:c1] (base: the tower's median), hottest first, one a plateau."""
    filled = np.nan_to_num(temps, nan=-273.0)
    peak = cv2.dilate(filled, np.ones((3, 3), np.uint8))
    found = []
    for r, c in np.argwhere((filled == peak) & (filled >= base + delta_c)):
        if not (r0 <= r < r1 and c0 <= c < c1):
            continue
        t = float(temps[r, c])
        ya, xa = max(0, r - 4), max(0, c - 4)
        win = temps[ya:r + 5, xa:c + 5]
        inner = np.zeros(win.shape, bool)
        inner[max(0, r - 2) - ya:r + 3 - ya, max(0, c - 2) - xa:c + 3 - xa] = True
        ring = win[~inner]
        ring = ring[~np.isnan(ring)]
        if ring.size == 0:
            continue
        around = float(np.percentile(ring, 75))
        if t - around < local_c:
            continue
        level = (t + around) / 2.0              # across: halfway down to the tower (the sun's band is uneven)
        if _run_out(filled[r], c, (t + base) / 2.0, c0, c1) or _run_out(filled[:, c], r, level, r0, r1):
            continue
        y0, x0 = max(0, r - 2), max(0, c - 2)
        part = temps[y0:r + 3, x0:c + 3]
        ys, xs = np.nonzero(part >= level)
        if ys.size < min_area:
            continue
        found.append(Spot(box=(int(x0 + xs.min()), int(y0 + ys.min()), int(x0 + xs.max() + 1), int(y0 + ys.max() + 1)),
                          peak_c=t, mean_c=float(np.mean(part[ys, xs], dtype=np.float64)),
                          centroid=(float(x0 + xs.mean()), float(y0 + ys.mean())), area=int(ys.size)))
    kept = []                                    # hottest first; a peak in a hotter spot's box is that spot (plateau)
    for spot in sorted(found, key=lambda s: -s.peak_c):
        x, y = spot.centroid
        if not any(k.box[0] - 1 <= x < k.box[2] + 1 and k.box[1] - 1 <= y < k.box[3] + 1 for k in kept):
            kept.append(spot)
    return kept


def tower_spots(temps, cols, bands, delta_c=5.0, local_c=3.0, min_area=2):
    """The hottest spot on each floor of the tower, None where there is none. bands: (top, bottom) rows of floor 1, 2,
    ... (a spot is on a floor when top <= its centroid's row < bottom); cols: the tower's (left, right) columns. A
    spot is a local peak on the tower delta_c above the tower's median and local_c above the ring around it (the 9 x 9
    pixels round it less the middle 5 x 5), with at least min_area pixels of its 5 x 5 above halfway between the two
    (Spot.box is those pixels'), whose warm run along its column (above that level) and along its row (above
    halfway between it and the tower's median) stays on the tower: a heater is small; the sun-warmed wall behind the
    tower's roof (11-19 noon and afternoon, 11-20 15:53) goes on past its sides."""
    temps = np.asarray(temps, np.float32)
    c0, c1, r0, r1 = _tower_box(temps.shape, cols, bands)
    out = [None] * len(bands)
    if c1 <= c0 or r1 <= r0 or np.isnan(temps[r0:r1, c0:c1]).all():
        return out
    base = float(np.nanmedian(temps[r0:r1, c0:c1]))
    for spot in _peaks(temps, c0, c1, r0, r1, base, delta_c, local_c, min_area):
        floor = next((i for i, (t, b) in enumerate(bands) if t <= spot.centroid[1] < b), None)
        if floor is not None and out[floor] is None:
            out[floor] = spot
    return out


def heater_offset(temps, cols, bands, delta_c=5.0, local_c=3.0, min_area=2, reach=2.5, tol=0.25):
    """How many rows the floors must move for the heaters to sit in them, from the heaters themselves: the hot spots
    on the tower's columns from `reach` floors above its top to `reach` below its bottom (tower_spots' tests, against
    the tower's median); when len(bands) of them go up one floor apart (each gap within tol of a floor's rows) and
    are alike (the coolest at least half as far over the median as the warmest), every floor is heated and they are
    floors 1..n bottom up: the offset puts each in its floor's middle (the run nearest the floors when there are
    several). Returns (offset or None when there is no such run, the spots found). Fewer heated floors cannot say
    where the tower is. 11-20 19:53 (1953R): the LSM8062 knocked to look higher, the four heaters 10.5 rows below
    THERMAL_MAP's floors."""
    _, offset, spots = heater_run(temps, cols, bands, delta_c, local_c, min_area, reach, tol)
    return offset, spots


def heater_run(temps, cols, bands, delta_c=5.0, local_c=3.0, min_area=2, reach=2.5, tol=0.25, widen=0, line=None):
    """heater_offset's search, with what it found: the hot spots on the tower's columns (`widen` more on either side)
    from `reach` floors above its top to `reach` below its bottom; a run of len(bands) of them one floor apart and
    alike (in one column, `line` columns at most apart, when line is given) is floors 1..n bottom up. Returns (the run
    nearest the floors, floor 1 first, or None; its offset in rows, or None; all the spots found)."""
    temps = np.asarray(temps, np.float32)
    n = len(bands)
    c0, c1, r0, r1 = _tower_box(temps.shape, cols, bands)
    if n < 2 or c1 <= c0 or r1 <= r0 or np.isnan(temps[r0:r1, c0:c1]).all():
        return None, None, []
    base = float(np.nanmedian(temps[r0:r1, c0:c1]))
    centres = sorted((t + b) / 2.0 for t, b in bands)                  # the top floor first
    pitch = (centres[-1] - centres[0]) / (n - 1)
    e0 = max(0, int(math.floor(centres[0] - (reach + 0.5) * pitch)))
    e1 = min(temps.shape[0], int(math.ceil(centres[-1] + (reach + 0.5) * pitch)) + 1)
    spots = _peaks(temps, max(0, c0 - widen), min(temps.shape[1], c1 + widen), e0, e1, base, delta_c, local_c,
                   min_area)
    groups = [spots] if line is None else [[s for s in spots if abs(s.centroid[0] - a.centroid[0]) <= line]
                                           for a in spots]
    best = None
    for group in groups:
        rows = sorted(group, key=lambda s: s.centroid[1])
        for i in range(len(rows) - n + 1):
            run = rows[i:i + n]
            ys = np.array([s.centroid[1] for s in run])
            gaps = np.diff(ys)
            warm = np.array([s.peak_c - base for s in run])
            if gaps.min() < (1 - tol) * pitch or gaps.max() > (1 + tol) * pitch or warm.min() < 0.5 * warm.max():
                continue
            offset = float(np.mean(ys - np.array(centres)))
            if best is None or abs(offset) < abs(best[1]):
                best = (run[::-1], offset)
    return (best[0], best[1], spots) if best else (None, None, spots)


def merge_frames(images):
    """One thermal picture from a look's frames: the pixel median of the last three (the LSM8062's first frame after
    the car turns can still show the tower where it was before the turn: 11-20 1115R, 11-19 1315L, 1628L, 2245L), or
    the last frame when there are fewer."""
    images = [np.asarray(i, np.float32) for i in images]
    if len(images) >= 3 and all(i.shape == images[-1].shape for i in images[-3:]):
        return np.median(np.stack(images[-3:]), axis=0).astype(np.float32)
    return images[-1]


def side_by_side(colour, temps, height=540):
    """The colour picture and the thermal one (false colour, whole pixels) side by side, `height` high: (image,
    colour scale, thermal scale, x where the thermal picture starts)."""
    kc = height / float(colour.shape[0])
    left = cv2.resize(colour, (int(round(colour.shape[1] * kc)), height), interpolation=cv2.INTER_AREA)
    kt = max(1, height // temps.shape[0])
    right = cv2.resize(colorize(temps), None, fx=kt, fy=kt, interpolation=cv2.INTER_NEAREST)
    out = np.zeros((max(height, right.shape[0]), left.shape[1] + right.shape[1], 3), np.uint8)
    out[:height, :left.shape[1]] = left
    out[:right.shape[0], left.shape[1]:] = right
    return out, kc, kt, left.shape[1]
