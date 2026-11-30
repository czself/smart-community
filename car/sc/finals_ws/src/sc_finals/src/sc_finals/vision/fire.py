"""Detection of layered, warm-coloured flame stickers in BGR photographs."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Flame:
    box: tuple
    score: float


def find_flames(img, roi=None) -> list:
    """Return flame stickers whose centres lie in the requested image region.

    Colour segmentation supplies candidates; colour layering and a neutral
    paper surround distinguish stickers from solid coloured objects.
    """
    if (not isinstance(img, np.ndarray) or img.dtype != np.uint8
            or img.ndim != 3 or img.shape[2] != 3):
        raise ValueError("img must be a three-channel uint8 numpy array")

    height, width = img.shape[:2]
    if roi is None:
        region = (0.0, 0.0, float(width), float(height))
    else:
        try:
            if len(roi) != 4:
                raise ValueError
            region = tuple(float(v) for v in roi)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("roi must contain four finite coordinates") from None
        if (not all(np.isfinite(v) for v in region)
                or region[2] <= region[0] or region[3] <= region[1]):
            raise ValueError("roi must have positive width and height")

    if not height or not width:
        return []

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    warm = (((hue <= 38) | (hue >= 170))
            & (saturation >= 95) & (value >= 65))
    mask = warm.astype(np.uint8)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8)
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    results = []
    for label in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < 35 or w < 6 or h < 8:
            continue
        if not 0.30 <= w / float(h) <= 1.65:
            continue
        if area / float(w * h) < 0.25:
            continue

        local = labels[y:y + h, x:x + w] == label
        lh = hue[y:y + h, x:x + w]
        ls = saturation[y:y + h, x:x + w]
        lv = value[y:y + h, x:x + w]
        coloured = local & (ls >= 110) & (lv >= 65)
        red = coloured & ((lh <= 9) | (lh >= 173))
        yellow = coloured & (lh >= 19) & (lh <= 37)
        orange = coloured & (lh >= 10) & (lh <= 23)
        nr = int(np.count_nonzero(red))
        ny = int(np.count_nonzero(yellow))
        no = int(np.count_nonzero(orange))
        if (nr < max(6, 0.12 * area)
                or ny < max(3, 0.025 * area)
                or no < max(3, 0.035 * area)):
            continue

        # The bright core belongs within the outer flame, rather than to
        # another coloured object adjacent to it.
        ry, rx = np.nonzero(red)
        yy, yx = np.nonzero(yellow)
        if not (0.12 * w <= float(yx.mean()) <= 0.88 * w):
            continue
        if float(yy.mean()) < float(ry.mean()) - 0.15 * h:
            continue
        if not (rx.min() <= yx.mean() <= rx.max()):
            continue

        # Include paper margins in the reported box. These are proportional
        # to the measured icon, so resolution is not fixed.
        padx = max(2, int(round(w * 0.22)))
        pady = max(2, int(round(h * 0.19)))
        x1, y1 = max(0, x - padx), max(0, y - pady)
        x2, y2 = min(width, x + w + padx), min(height, y + h + pady)

        sh = saturation[y1:y2, x1:x2]
        vh = value[y1:y2, x1:x2]
        surround = np.ones(sh.shape, dtype=bool)
        surround[y - y1:y + h - y1, x - x1:x + w - x1] = False
        surround_count = int(np.count_nonzero(surround))
        if not surround_count:
            continue
        brightness = max(75.0, float(np.median(lv[coloured])) * 0.65)
        paper = (sh < 65) & (vh >= brightness)
        paper_fraction = np.count_nonzero(paper & surround) / float(surround_count)
        if paper_fraction < 0.42:
            continue

        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if not (region[0] <= cx <= region[2]
                and region[1] <= cy <= region[3]):
            continue

        score = min(1.0, 0.55 + 0.30 * paper_fraction
                    + 0.15 * min(1.0, ny / (0.10 * area)))
        results.append(Flame((x1, y1, x2, y2), float(score)))

    results.sort(key=lambda flame: (flame.box[1], flame.box[0]))
    return results


def _body_run(lab, flame, k):
    """Columns (lo, hi) of the facade the flame sticker is on, or None: at the flame's height, the pixels of the
    colour of the wall around the sticker, closed over the window slots; the run of columns covered >= 0.8."""
    H, W = lab.shape[:2]
    x1, y1, x2, y2 = flame.box
    w, h = x2 - x1, y2 - y1
    r1, r2 = max(0, y1 - h), min(H, y2 + h)
    band = lab[r1:r2]
    near = np.zeros(band.shape[:2], bool)
    near[:, max(0, x1 - 2 * w):min(W, x2 + 2 * w)] = True
    near[max(0, y1 - 3 - r1):max(0, y2 + 3 - r1), max(0, x1 - 3):x2 + 3] = False
    px = band[near]
    ok = px[(px[:, 0] > 120) & (np.abs(px[:, 1] - 128) < 14) & (np.abs(px[:, 2] - 128) < 14)]
    if len(ok) < 50:
        return None
    d = np.abs(band - np.median(ok, axis=0))
    m = ((d[..., 0] < 28) & (d[..., 1] < 10) & (d[..., 2] < 10)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2 * k, 2 * k), np.uint8))
    m[max(0, y1 - r1):max(0, y2 - r1), x1:x2] = 1
    good = m.mean(axis=0) >= 0.8
    c = min(W - 1, (x1 + x2) // 2)
    if not good[c]:
        return None
    lo = hi = c
    while lo > 0 and good[lo - 1]:
        lo -= 1
    while hi < W - 1 and good[hi + 1]:
        hi += 1
    return lo, hi


def _ref_mask(lab, ref, k):
    """Pixels of the wall colour `ref` (LAB), closed over the window slots, thin leaks opened away."""
    d = np.abs(lab - ref)
    m = ((d[..., 0] < 28) & (d[..., 1] < 10) & (d[..., 2] < 10)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2 * k, 2 * k), np.uint8))


def _bridged(good, part, width):
    """good with its gaps filled where they are narrower than `width` columns, have good columns on both sides and
    are `part` all through."""
    good = good.copy()
    step = np.diff(good.astype(np.int8))
    starts, ends = np.nonzero(step < 0)[0] + 1, np.nonzero(step > 0)[0] + 1
    for s in starts:
        e = ends[np.searchsorted(ends, s):][:1]
        if len(e) and e[0] - s < width and part[s:e[0]].all():
            good[s:e[0]] = True
    return good


def _body_runs(lab, flames, k):
    """([(lo, hi) or None per flame], wall colour or None): one band over the rows of all flames (a glass
    stairwell or a door in the middle of a facade must not split it), the wall colour taken beside the stickers,
    the run of columns covered >= 0.65 that each flame stands in. A strip narrower than a sticker covered >= 0.4
    belongs to the facade: 艺术大厦's open stairwell between its two flames, in daylight lit from behind through
    the room's windows, its grid darker than the wall (11-18/19/20 day rounds: 24-36 px covered 0.47-0.60 with
    stickers 58-66 px wide; it split the building in two, one flame and half the roof plate)."""
    H, W = lab.shape[:2]
    fh = max(f.box[3] - f.box[1] for f in flames)
    r1 = max(0, min(f.box[1] for f in flames) - fh)
    r2 = min(H, max(f.box[3] for f in flames) + fh)
    band = lab[r1:r2]
    near = np.zeros(band.shape[:2], bool)
    excl = np.zeros(band.shape[:2], bool)
    for f in flames:
        x1, y1, x2, y2 = f.box
        w, h = x2 - x1, y2 - y1
        near[max(0, y1 - h - r1):max(0, y2 + h - r1), max(0, x1 - 2 * w):x2 + 2 * w] = True
        excl[max(0, y1 - 3 - r1):max(0, y2 + 3 - r1), max(0, x1 - 3):x2 + 3] = True
    px = band[near & ~excl]
    ok = px[(px[:, 0] > 120) & (np.abs(px[:, 1] - 128) < 14) & (np.abs(px[:, 2] - 128) < 14)]
    if len(ok) < 50:
        return [None] * len(flames), None
    ref = np.median(ok, axis=0)
    m = _ref_mask(band, ref, k)
    for f in flames:
        m[max(0, f.box[1] - r1):max(0, f.box[3] - r1), f.box[0]:f.box[2]] = 1
    cover = m.mean(axis=0)
    good = _bridged(cover >= 0.65, cover >= 0.4, min(f.box[2] - f.box[0] for f in flames))
    runs = []
    for f in flames:
        x1, x2 = f.box[0], f.box[2]
        c = min(W - 1, (x1 + x2) // 2)
        seed = next((x for x in [c] + sorted(range(max(0, x1), min(W, x2)), key=lambda x: abs(x - c)) if good[x]), None)
        if seed is None:
            runs.append(None)
            continue
        lo = hi = seed
        while lo > 0 and good[lo - 1]:
            lo -= 1
        while hi < W - 1 and good[hi + 1]:
            hi += 1
        runs.append((lo, hi))
    return runs, ref


def _warm_at_top(img, lo, hi):
    """Flame colour in the top rows between columns lo..hi: a sticker the top edge of the picture cuts."""
    rows = max(2, int(0.012 * img.shape[0]))
    hue, sat, val = cv2.split(cv2.cvtColor(img[:rows, int(lo):int(hi) + 1], cv2.COLOR_BGR2HSV))
    warm = ((hue <= 38) | (hue >= 170)) & (sat >= 95) & (val >= 65)
    return int(np.count_nonzero(warm)) >= 8


def find_building_flames(img, roi=None):
    """(flames of one building, info). The flames are found in the whole picture, each is given the facade it is
    on (the columns of the wall at its height), flames on the same facade form a building, and the building
    is the one overlapping roi = (x1, x2) in pixels the most (a hint of which building, not a limit; without it
    the one with most flames, nearest the middle). info: {'box': building box in pixels, 'roof_cut': the top
    edge cuts the building: its highest flame touches it or a sticker is cut by it}; ([], None) when there is
    no flame."""
    flames = find_flames(img)
    if not flames:
        return [], None
    H, W = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)
    k = max(7, W // 60)
    runs, ref = _body_runs(lab, flames, k)
    n = len(flames)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a in range(n):
        for b in range(n):
            if a != b and runs[a] and runs[a][0] <= (flames[b].box[0] + flames[b].box[2]) / 2.0 <= runs[a][1]:
                parent[find(b)] = find(a)
    groups = {}
    for a in range(n):
        groups.setdefault(find(a), []).append(a)

    def span(g):
        return (min(runs[a][0] if runs[a] else flames[a].box[0] for a in g),
                max(runs[a][1] if runs[a] else flames[a].box[2] for a in g))
    spans = {r: span(g) for r, g in groups.items()}
    if roi is not None:
        def score(r):
            return (max(0, min(spans[r][1], roi[1]) - max(spans[r][0], roi[0])), len(groups[r]))
    else:
        def score(r):
            return (len(groups[r]), -abs((spans[r][0] + spans[r][1]) / 2.0 - W / 2.0))
    best = max(groups, key=score)
    lo, hi = spans[best]
    fl = sorted((flames[a] for a in groups[best]), key=lambda f: (f.box[1], f.box[0]))
    top, bottom = fl[0].box[1], max(f.box[3] for f in fl)
    fh = max(f.box[3] - f.box[1] for f in fl)
    top_cover = 0.0
    if ref is not None:                                    # the wall runs up to the top edge of the picture
        strip = _ref_mask(lab[:3 * k], ref, k)
        top_cover = float(strip[:3, int(lo):int(hi) + 1].mean())
    cut = top <= 0.03 * H or _warm_at_top(img, lo, hi) or top < fh
    box = (int(lo), max(0, int(top - 2 * fh)), int(hi), min(H, int(bottom + fh)))
    return fl, {'box': box, 'roof_cut': bool(cut), 'top_cover': round(top_cover, 2)}
