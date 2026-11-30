"""Traffic light state from the white middle of the lit lamp (11-18, 11-19), asked by legacy.light when the semi-final
engine says 'unknown'.

The car photographs the lit lamp of the race's light white in its middle (bright LED dots: B, G, R all near 255) with its
colour only in a ring around it; the unlit lenses keep their colour. The semi-final engine wants three coloured lamps and
compares their brightness, so with the lit one white it often finds no complete triple or cannot tell which one is lit:
in the 7 rounds of 11-18 it said green for 6 of the 223 frames with the green lamp lit, and the car waited the full 30 s
at 10 of the 14 lights.

1. Unlit lenses: on every STEP-th pixel, discs of saturated 'warm' (red or yellow hue: the amber lens is read as red in
   some light) or green pixels, MIN_H .. MAX_H pixels in the full picture (the larger of a disc's width and height: a
   lens cut on one side by a reflection keeps the other; up to half a disc, ASPECT). The green ones without the speckle
   of the dark board around them (OPEN_GREEN; the warm ones are not opened, it would cut a cut lens down further).
2. Two of them in a row (similar size, GAP lamp heights apart, level) say where the third lamp is: right of two warm
   discs the green lamp, left of a warm and a green disc the red one, half way between them the yellow one.
3. That lamp is lit when in a box of +-BOX lamp heights around its centre at least LIT_MIN of the pixels are white
   (B, G, R >= WHITE_MIN) and every quarter of the box has SPREAD of that share (LED dots all over the lamp, not a cable
   or a reflection on one side of it); neither unlit lens looks lit (white over OFF_MAX spread the same way) and each
   has at most OFF_REL of its white; the saturated pixels around it have its colour (green round the green lamp,
   HALO_SHARE of them; next to no green round the others) and the board in the darker of the two gaps between the lamps
   is dark (median brightness <= DARK_MAX).
4. Every lamp found lit has the same colour -> that colour, else 'unknown'.

11-19 (light_1, two rounds, the room lit, the camera's own exposure): the ridges of the unlit red lens reflect the room's
lights, white vertical stripes on one side of it, up to 0.09 of its box (with the light off too); the 11-18 rule wanted
the unlit lenses under 0.015 and found none of the 66 greens. The stripes also cut the lens's colour (0.41-0.44 of its
box), and the lit lamp lights the board next to it (green 145, red 162): hence 'looks lit', FILL 0.35 and the darker
gap.

11-19 11:59 (light_1 by day, the camera's own exposure): the window is reflected on the upper part of the unlit red
lens, its colour left only in the lower half (box 72-76 wide, 44-64 high); its height was the lens size, unlike the
yellow lens's (84), so the two made no pair: green for 4 of the 34 frames. The exposure probes of the same morning: the
board round the unlit green lens is speckled with green (box 108-168 for 92), red found in 1 of 3 at auto, 0 at 60.

Each frame labelled by eye (runs/finals/nav_tune_1116/light_white_1118, light_white_1119): 11-17 light_1 81 photos,
11-18 nine rounds 672 frames, 11-19 light_1 three rounds 111 frames, 11-19 12:16 (exposure 40) 3, the probes at
light_1 36 (green / red, exposure auto, 80, 60, 40, 25, 15): no frame called green that is not green (red, yellow, all
off, or not to be told), no red or yellow called wrong; green for all 297 frames with the green lamp lit and white in
the picture (the semi-final engine: 38), for none of the 98 of 11-18 over-exposed or too dark (no white to see) nor of
the probes at 15 (the unlit lenses too dark to find); red in all 15 probes at auto .. 25. No fewer greens with the
pictures 20 % smaller or 25 % larger, 15 % darker or 15-30 % brighter, JPEG at quality 80 (blurred 9 px: 2 % fewer).
989 other pictures of the car (stations, photo sets, snapshots): green only where a light really is green in them.
A frame takes 2-8 ms at 1920 x 1080 (the semi-final engine about 30 on the same PC).
"""
import cv2
import numpy as np

STEP = 4                    # lenses are looked for on every 4th pixel
LENS_S, LENS_V = 70, 15     # saturated pixels of a lens (as the semi-final engine's candidates)
MIN_H, MAX_H = 45, 220      # lens size, full-size pixels (the stops of 11-18: 86-97; a light farther away is smaller)
ASPECT = (0.5, 2.0)         # lens width / height: up to half a disc (11-19 11:59, a reflection on the red lens: 1.73)
FILL = 0.35                 # lens area / its box (11-19: the red lens cut by its reflection 0.41-0.44)
OPEN_GREEN = 3              # opening of the green lens mask (subsampled pixels): speckle of the dark board off the lens
TOP = 20                    # the largest lenses of each kind
SIZE_RATIO = 1.4            # two lenses of a row: the larger one at most this times the smaller
GAP = (1.8, 3.4)            # neighbouring lamps this many lens heights apart (11-18: 2.4-2.6)
DY = 0.25                   # and level within this many lens heights
BOX = 0.35                  # the white share is taken in +-BOX lens heights round a lamp's centre
WHITE_MIN = 200             # white: B, G and R at least this
LIT_MIN = 0.03              # lit lamp: white share at least this (11-18 greens 0.065 .. 0.84, 11-19 0.87 .. 0.97;
                            # where the green is not lit, its place has at most 0.002)
SPREAD = 0.25               # and each quarter of its box at least this part of that share (greens >= 0.43)
OFF_MAX = 0.015             # an unlit lens with more white than this, spread like a lit lamp's, is a second lamp lit
                            # (a red lamp lit with small dots 0.02; a reflection on one side of a lens is not spread)
OFF_REL = 0.2               # and its white at most this part of the lit one's (11-19 reflections <= 0.09 of 0.85+)
HALO_BOX = 0.5              # the colour round the lit lamp: +-HALO_BOX lens heights
HALO_S, HALO_V = 100, 60    # saturated pixels counted there
HALO_MIN, HALO_SHARE = 0.08, 0.9    # at least this share of the box; of them at least HALO_SHARE green (the green lamp)
                                    # or at most 1 - HALO_SHARE green (the red and yellow lamps)
DARK_BOX, DARK_MAX = 0.2, 180       # the board half way between two lamps: median brightness at most this in the
                                    # darker gap (11-18 <= 113, 11-19 <= 136, 156 with the picture 15 % brighter;
                                    # next to a lit red lamp 162)


def _warm(h):
    return (h <= 38) | (h >= 170)


def _green(h):
    return (h >= 39) & (h <= 95)


# the lit lamp: (the two unlit lenses, left one first; the lit lamp's centre from theirs; their distance in lamp gaps)
LAMPS = (('green', ('warm', 'warm'), lambda a, b: 2 * b - a, 1.0),
         ('red', ('warm', 'green'), lambda a, b: 2 * a - b, 1.0),
         ('yellow', ('warm', 'green'), lambda a, b: (a + b) / 2.0, 2.0))


def _lenses(mask):
    """[(centre, height)] of the lens-like discs of a mask of the subsampled picture, full-size pixels, largest first."""
    found = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        x, y, w, h = cv2.boundingRect(c)
        size = max(w, h)
        if not (MIN_H <= size * STEP <= MAX_H and ASPECT[0] <= w / float(h) <= ASPECT[1]):
            continue
        area = cv2.contourArea(c)
        if area >= FILL * w * h:
            found.append((area, np.array([x + w / 2.0, y + h / 2.0]) * STEP, float(size * STEP)))
    found.sort(key=lambda f: -f[0])
    return [f[1:] for f in found[:TOP]]


def _crop(image, xy, half):
    H, W = image.shape[:2]
    x1, y1 = int(round(xy[0] - half)), int(round(xy[1] - half))
    x2, y2 = int(round(xy[0] + half)) + 1, int(round(xy[1] + half)) + 1
    if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
        return None
    return image[y1:y2, x1:x2]


def _white(image, xy, m):
    """(white share, the smallest share of the four quarters) in the +-BOX lens heights round xy, None at the edge."""
    c = _crop(image, xy, BOX * m)
    if c is None:
        return None
    w = c.min(axis=2) >= WHITE_MIN
    qh, qw = w.shape[0] // 2, w.shape[1] // 2
    return float(w.mean()), min(float(q.mean()) for q in (w[:qh, :qw], w[:qh, qw:], w[qh:, :qw], w[qh:, qw:]))


def _lit(image, lit, a, b, p, m):
    """The checks of 3. for the lamp at p (a, b: the two unlit lenses); a dict of the measures or None."""
    w, wa, wb = _white(image, p, m), _white(image, a, m), _white(image, b, m)
    halo = _crop(image, p, HALO_BOX * m)
    if w is None or wa is None or wb is None or halo is None:
        return None
    share, quarter = w
    if share < LIT_MIN or quarter < SPREAD * share:
        return None
    off = max(wa[0], wb[0])
    if off > OFF_REL * share or any(s > OFF_MAX and q >= SPREAD * s for s, q in (wa, wb)):
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(halo), cv2.COLOR_BGR2HSV)
    sat = (hsv[:, :, 1] >= HALO_S) & (hsv[:, :, 2] >= HALO_V)
    green, warm = float((sat & _green(hsv[:, :, 0])).mean()), float((sat & _warm(hsv[:, :, 0])).mean())
    if green + warm < HALO_MIN or ((green < HALO_SHARE * (green + warm)) if lit == 'green' else
                                   (green > (1 - HALO_SHARE) * (green + warm))):
        return None
    row = sorted((a, b, p), key=lambda q: q[0])
    board = []
    for i in (0, 1):
        c = _crop(image, (row[i] + row[i + 1]) / 2.0, DARK_BOX * m)
        if c is None:
            return None
        board.append(float(np.median(c.max(axis=2))))
    if min(board) > DARK_MAX:
        return None
    return {'state': lit, 'xy': (int(round(p[0])), int(round(p[1]))), 'size': int(round(m)), 'white': round(share, 3),
            'off': round(off, 3), 'board': min(board)}


def lit_lamps(image):
    """Every lamp of a lamp row found lit (dicts: state, xy, size, white, off, board)."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('expected HxWx3 uint8 BGR')
    hsv = cv2.cvtColor(np.ascontiguousarray(image[::STEP, ::STEP]), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    sat = (s >= LENS_S) & (v >= LENS_V)
    green = cv2.morphologyEx((_green(h) & sat).astype(np.uint8), cv2.MORPH_OPEN,
                             np.ones((OPEN_GREEN, OPEN_GREEN), np.uint8))
    lenses = {'warm': _lenses((_warm(h) & sat).astype(np.uint8)), 'green': _lenses(green)}
    found = []
    for lit, (ka, kb), where, span in LAMPS:
        for a, ha in lenses[ka]:
            for b, hb in lenses[kb]:
                m = (ha + hb) / 2.0
                dx, dy = b[0] - a[0], abs(b[1] - a[1])
                if max(ha, hb) > SIZE_RATIO * min(ha, hb) or not GAP[0] * span * m <= dx <= GAP[1] * span * m \
                        or dy > DY * span * m:
                    continue
                f = _lit(image, lit, a, b, where(a, b), m)
                if f:
                    found.append(f)
    return found


def state(image):
    """'red' | 'yellow' | 'green' | 'unknown' from the lit lamps found (they must agree)."""
    states = set(f['state'] for f in lit_lamps(image))
    return states.pop() if len(states) == 1 else 'unknown'
