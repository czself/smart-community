"""Geometric reader for the Deli No.9011.

The first version was written by gpt-6-astra via /ds (ellipse candidates, hubs, needle search); the tick
tables (measured on the rules photo) and, on 11-14, the reading by Claude: from the car's camera (dial about
190 px wide, seen from below, a band of glare across it) the old reader found no dial at all (its ellipse
needs the colour band whole) and, given one, read the temperature off the table turned by the hubs (5 degrees
off: 1-2 degC). Now:
- the dial is found by its colour band, fitted from the pieces glare leaves of it (_dials);
- everything is measured around the printed rings, the frame of the tick tables (band centres, dial frame):
  each needle's line is found (from the bright pivot dot when there is one; the hub's dark mass is pulled off
  the pivot by the counterweight) and followed to where it crosses its ring;
- the temperature is read on the ticks around that crossing (_minor_ticks; only the long ones, every 10 degC,
  where the short ones are blurred away: _major_ticks), so a turned or slightly distorted dial does not move
  it; the long ticks also show how far the dial is turned, and the humidity is read on its table turned so.
On 11-19 (exposure 40 at the station, the dial about 200 px wide, seen lower and from the side) the reader read
none of three frames: the needle is now looked for from the dial centre too (the hub's dark mass lay off its
line), near-black is never the colour band (the needle's core, of noisy colour, was), the long ticks are told by
their period when blurred (_long_phase), and the humidity is placed by its own sub-dial's colour turns where they
are clear (_humidity: the main scale's turn put it 2 % high there). At 14:59 (the car turned 12 degrees, the
face more washed out) the two turns looked 15 % closer than the table's: the turn next to the needle places it
alone (41 -> 38 for the user's 39); a reading of the ticks the turned table disagrees with is dropped (a tick
miscounted on the washed-out face: 22.1 for 21), and so is a humidity ring found too far below (16:28: 41.4 for 39).
In the evening (exposure 25 from 19:29) the sub-dial's band was seen pale from route R, its green under _hues'
saturation: its colour turns are also told by the colour against the dial's own white (_tints; 19:36: 42.9 -> 40.2
for the user's 40). Stretching the table between the two turns is kept to the needles near them
(the referee may set the needles anywhere, rules p15: beyond them it read 2 % off on synthetic dials). The humidity
is said at its nearest tick (HUM_TICK): on a tick only that tick counts (rules p15), between two ticks either does.
A picture that reads nothing under a light of another colour, or much darker than the station's, is read again
white-balanced on its brightest part (_balanced; 11-20 replay: under the 'cool' light no dial was found at all).
Anything unclear -> None (the station says '未识别').
"""
from dataclasses import dataclass
import math
import cv2
import numpy as np


DELI_9011 = {
    # Measured on the photo in the rules (runs/finals/gauge_calib_rules_photo.json, Claude 2026-11-02): angle of
    # every tick around the printed band centre, turned into the dial's frame (humidity dial straight below).
    # The humidity scale is not linear; on that close, oblique photo the temperature ticks are not even either.
    # Re-measure on our own gauge from the robot's station pose (tools/gauge_calibrate.py, to do).
    'temperature': {'lo': -30.0, 'hi': 50.0, 'a0': -119.74, 'a1': 119.26, 'c': (0.0, 0.0), 'r': 1.0,
                    'table': (
        -119.74, -117.14, -114.34, -111.74, -108.74, -106.14, -103.14, -100.34, -97.54, -94.94, -92.14,
        -89.54, -86.74, -83.94, -81.14, -78.34, -75.54, -72.74, -69.94, -67.14, -64.54, -61.54, -58.74,
        -55.74, -52.74, -49.54, -46.54, -43.54, -40.54, -37.54, -34.74, -31.74, -28.74, -25.74, -22.74,
        -19.54, -16.54, -13.54, -10.54, -7.54, -4.54, -1.54, 1.66, 4.86, 8.06, 11.26, 14.46, 17.46, 20.66,
        23.66, 26.66, 29.66, 32.66, 35.86, 38.86, 42.06, 45.26, 48.26, 51.46, 54.46, 57.46, 60.46, 63.46,
        66.46, 69.66, 72.86, 76.06, 79.06, 82.26, 85.26, 88.26, 91.26, 94.26, 97.46, 100.66, 103.66, 106.86,
        110.06, 113.26, 116.26, 119.26)},
    # 'bands': the humidity where the band turns from red to green and from green to blue, the comfort zone
    # printed on the dial. By the table those turns read 39.7-42.4 % and 68.5-71.9 % on the photos of 11-14..11-19
    # (41.2 and 69.9 on the rules photo); on 11-19 13:17 the needle stood on the first and the user read 40 %
    # (the table, measured on the rules photo, is about 1 % off there).
    'humidity': {'lo': 0.0, 'hi': 100.0, 'a0': 46.26, 'a1': 316.06, 'c': (0.0, 0.46), 'r': 0.41,
                 'bands': (40.0, 70.0),
                 'table': (
        46.26, 52.86, 60.26, 67.56, 74.86, 82.06, 88.56, 94.86, 101.26, 107.86, 113.06, 119.06, 125.06,
        131.06, 136.86, 142.86, 148.56, 154.26, 160.26, 166.06, 171.86, 177.56, 182.86, 189.06, 194.86,
        200.26, 205.56, 211.26, 217.06, 222.56, 227.86, 233.26, 238.56, 244.06, 249.26, 254.56, 259.56,
        264.86, 270.06, 275.26, 280.26, 284.56, 288.56, 292.86, 296.86, 300.86, 303.86, 306.86, 309.86,
        313.06, 316.06)},
}


@dataclass
class GaugeReading:
    temperature: int
    humidity: int
    raw_temperature: float
    raw_humidity: float
    centre: tuple
    radius: float
    temp_needle: tuple
    hum_needle: tuple


def _rotation(a):
    a = math.radians(a)
    return np.array([[math.cos(a), -math.sin(a)],
                     [math.sin(a), math.cos(a)]])


def _contours(image, saturation):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] > saturation) &
            (hsv[:, :, 2] > 45)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            np.ones((3, 3), np.uint8))
    return cv2.findContours(mask, cv2.RETR_LIST,
                            cv2.CHAIN_APPROX_NONE)[-2]


def _ellipse_candidates(image):
    candidates = []
    for contour in _contours(image, 75):
        if len(contour) < 90:
            continue
        area = cv2.contourArea(contour)
        if area < 450:
            continue
        ellipse = cv2.fitEllipse(contour)
        centre, axes, angle = ellipse
        a, b = np.asarray(axes) / 2
        if min(a, b) < 43 or max(a, b) > min(image.shape[:2]) * .65:
            continue
        if min(a, b) / max(a, b) < .70:
            continue
        if not .04 < area / (math.pi * a * b) < .42:
            continue
        points = (contour[:, 0].astype(float) - centre).dot(_rotation(angle))
        rho = np.sqrt((points[:, 0] / a) ** 2 +
                      (points[:, 1] / b) ** 2)
        error = float(np.median(np.abs(rho - 1)))
        if error < .12:
            candidates.append((area / (1 + 15 * error), ellipse))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates


def _hub(gray, expected, radius, search):
    x, y = expected
    pad = int(math.ceil(search + radius * 2))
    x0, y0 = max(0, int(x) - pad), max(0, int(y) - pad)
    x1 = min(gray.shape[1], int(x) + pad + 1)
    y1 = min(gray.shape[0], int(y) + pad + 1)
    patch = gray[y0:y1, x0:x1]
    if not patch.size:
        return None
    binary = (patch < float(np.percentile(patch, 85)) * .51).astype(np.uint8)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    yy, xx = np.indices(patch.shape)
    distance[(xx + x0 - x) ** 2 + (yy + y0 - y) ** 2 > search ** 2] = 0
    py, px = np.unravel_index(np.argmax(distance), distance.shape)
    peak = float(distance[py, px])
    if peak < radius * .38:
        return None
    weight = np.maximum(distance - peak + 1., 0)
    weight *= ((xx - px) ** 2 + (yy - py) ** 2 <
               (radius * .65 + 1) ** 2)
    total = weight.sum()
    if total <= 0:
        return None
    return np.array([x0 + (xx * weight).sum() / total,
                     y0 + (yy * weight).sum() / total])


def _small_band(image, main, expected):
    best, best_score = None, -1.
    for contour in _contours(image, 65):
        if len(contour) < 90:
            continue
        area = cv2.contourArea(contour)
        if area < 300:
            continue
        centre, axes, angle = cv2.fitEllipse(contour)
        a, b = np.asarray(axes, dtype=float) / 2
        if not 40 < min(a, b) < 85 or max(a, b) > 95:
            continue
        if min(a, b) / max(a, b) < .75:
            continue
        centre = np.asarray(centre)
        if np.linalg.norm(centre - expected) > 30:
            continue
        if not 48 < centre[1] - main[1] < 105:
            continue
        if not .055 < area / (math.pi * a * b) < .42:
            continue
        points = (contour[:, 0] - centre).dot(_rotation(angle))
        rho = np.sqrt((points[:, 0] / a) ** 2 +
                      (points[:, 1] / b) ** 2)
        error = float(np.median(np.abs(rho - 1)))
        phases = np.arctan2(points[:, 1] / b, points[:, 0] / a)
        occupied = np.unique(
            np.floor((phases + math.pi) * 36 / (2 * math.pi))).size
        if error > .12 or occupied < 23:
            continue
        score = area / (1 + 20 * error)
        if score > best_score:
            best_score, best = score, centre
    return best


def _line_angle(dark, centre, angle, lower, upper):
    a = math.radians(angle)
    direction = np.array([math.sin(a), -math.cos(a)])
    normal = np.array([math.cos(a), math.sin(a)])
    radii = np.linspace(max(lower, .24 * upper), .92 * upper, 90)
    offsets = np.linspace(-10., 10., 81)
    points = (centre[None, None, :] +
              radii[:, None, None] * direction +
              offsets[None, :, None] * normal)
    samples = cv2.remap(dark, points[:, :, 0].astype(np.float32),
                        points[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)
    peaks = np.argmax(samples - .0015 * offsets[None, :] ** 2, axis=1)
    peak_offsets = offsets[peaks]
    weights = np.maximum(samples - .25, 0) ** 2
    weights *= np.abs(offsets[None, :] - peak_offsets[:, None]) < 3.5
    totals = weights.sum(axis=1)
    valid = (totals > .3) & (np.abs(peak_offsets) < 8.5)
    if np.count_nonzero(valid) < 35:
        return angle
    x = radii[valid]
    y = (weights[valid] * offsets).sum(axis=1) / totals[valid]
    w = np.minimum(totals[valid], 5.)
    design = np.column_stack((x, np.ones(len(x))))
    fit = np.zeros(2)
    for _ in range(5):
        root = np.sqrt(w)
        fit = np.linalg.lstsq(design * root[:, None], y * root,
                              rcond=None)[0]
        residual = y - design.dot(fit)
        w = np.minimum(totals[valid], 5.) * np.minimum(
            1., 1.0 / np.maximum(np.abs(residual), .001))
    correction = math.degrees(math.atan(float(fit[0])))
    return angle + correction if abs(correction) <= 7. else angle


def _needle_scores(dark, centre, rotation, scale, lower, upper):
    """(angles, how dark the ray from `centre` is at each)."""
    angles = np.arange(scale['a0'], scale['a1'] + .1001, .15)
    absolute = np.deg2rad(angles + rotation)
    radii = np.linspace(lower, upper, 96)
    sine, cosine = np.sin(absolute), np.cos(absolute)
    scores = np.zeros(len(angles), dtype=float)
    for offset in (-.6, 0., .6):
        mx = centre[0] + sine[:, None] * radii + cosine[:, None] * offset
        my = centre[1] - cosine[:, None] * radii + sine[:, None] * offset
        samples = cv2.remap(
            dark, mx.astype(np.float32), my.astype(np.float32),
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        sections = samples.reshape(len(angles), 6, 16).mean(axis=2)
        scores += (.40 * samples.mean(axis=1) +
                   .35 * np.quantile(samples, .25, axis=1) +
                   .25 * sections.min(axis=1))
    return angles, scores / 3


def _needle(dark, centres, rotation, scale, lower, upper):
    """(the needle's angle, the centre it was seen from) or None: the darkest ray from whichever of `centres`
    shows it best. The rays need a centre on the needle's line: the hub's dark mass may be pulled off it by
    the counterweight (11-19, the dial 200 px wide: 4 px across the needle, the ray's score .12-.30 against
    .34-.49 from the dial centre), so the dial centre is tried too."""
    found = [(_needle_scores(dark, c, rotation, scale, lower, upper), c) for c in centres]
    (angles, scores), centre = max(found, key=lambda f: f[0][1].max())
    best = int(np.argmax(scores))
    if scores[best] < .23:
        return None
    nearby = np.abs(angles - angles[best]) < (4. if upper > 80 else 7.)
    weights = np.maximum(scores[nearby] - scores[best] * .72, 0) ** 2
    angle = float(angles[best])
    if weights.sum() > 0:
        angle = float(np.sum(angles[nearby] * weights) / weights.sum())
    if upper > 80:
        angle = _line_angle(dark, centre, angle + rotation,
                            lower, upper) - rotation
    return angle, centre


def _value(angle, scale):
    if scale.get('table'):
        return float(np.interp(
            angle, scale['table'],
            np.linspace(scale['lo'], scale['hi'], len(scale['table']))))
    return float(np.clip(
        scale['lo'] + (angle - scale['a0']) /
        (scale['a1'] - scale['a0']) * (scale['hi'] - scale['lo']),
        scale['lo'], scale['hi']))


def _angle(value, scale):
    """The scale's angle (dial frame) of a value: _value turned round."""
    if scale.get('table'):
        return float(np.interp(value, np.linspace(scale['lo'], scale['hi'], len(scale['table'])), scale['table']))
    return scale['a0'] + (value - scale['lo']) / (scale['hi'] - scale['lo']) * (scale['a1'] - scale['a0'])


def _wrap(a):
    return (a + 180) % 360 - 180


def _band_turns(hues, ring):
    """Angles round the humidity ring's centre (degrees, clockwise from 12 o'clock) where its colour band turns
    from red to green and from green to blue, each with how clearly (0..2: the share of red before and of green
    after it, 20 degrees each way; the same for green and blue). (Leaving out the band the needle hides made
    the turn follow the needle: 11-19 13:46 then read 38-41 % for 40-42 %.)"""
    angles = np.arange(90, 330, .5)
    a = np.deg2rad(angles)
    votes = np.zeros((len(angles), 4))
    for r in np.arange(.30, .50, .01) * UNIT:
        xs = np.round(ring[0] + np.sin(a) * r).astype(int)
        ys = np.round(ring[1] - np.cos(a) * r).astype(int)
        inside = (xs >= 0) & (ys >= 0) & (xs < hues.shape[1]) & (ys < hues.shape[0])
        kind = np.zeros(len(a), int)
        kind[inside] = hues[ys[inside], xs[inside]]
        votes[np.arange(len(a)), kind] += 1
    kind = votes[:, 1:].argmax(axis=1) + 1
    kind[votes[:, 1:].max(axis=1) < 3] = 0
    turns = []
    at = np.arange(40, len(angles) - 40)
    for before, after in ((3, 2), (2, 1)):                 # red | green, green | blue
        b = np.concatenate(([0], np.cumsum(kind == before)))    # shares of 40 steps each side, as counts
        f = np.concatenate(([0], np.cumsum(kind == after)))
        score = (b[at] - b[at - 40]) / 40. + (f[at + 40] - f[at]) / 40.
        best = np.flatnonzero(score >= score.max() - .02)  # a gap between the colours (glare): its middle
        turns.append((float(score.max()), float(np.median(angles[40 + best]))))
    return turns


def _humidity(psi, turned, hues, ring, scale, tints=None):
    """Humidity where the needle crosses its scale at psi (round the ring centre). The ring's own colour turns
    (scale 'bands', the values at red|green and green|blue; each by `hues`, else by `tints()`, a _tints map,
    where the hues show it unclear: 11-19 19:36, exposure 25 from route R, the green too pale for the hues, the
    table turned by the ticks read 42.9 % for the user's 40, the turns by the tints 40.2), where clear and within
    10 degrees of where the turned table has them, place a needle near them: between the two turns (or up to
    BAND_NEAR beyond) both, spaced as the table within 15 %; else a turn within BAND_NEAR of the needle alone (the
    table's spacing from there). The main scale's ticks turn the table as seen up there, and the sub-dial below may look
    turned 2-12 degrees otherwise (11-19, the car's camera low and to the side: 42.1-42.9 % for the user's 40 %
    at 13:17, 40.8 for 39 at 14:59; by the red|green turn by the needle 40.3-40.8 and 38.2; on 14:59 the two
    turns were 15 % closer together than the table's, which the old fit of both turns refused). Farther from
    the turns, and without them, the table turned as the main scale's long ticks show (`turned`): stretching
    the table between the turns out to 90 % or 10 % read 2 % off on synthetic dials (the referee sets the
    needles anywhere, rules p15)."""
    if scale.get('bands'):
        turns = _band_turns(hues, ring)
        if tints is not None and min(c for c, _ in turns) < 1.4:          # (made only when needed: time)
            turns = [h if h[0] >= 1.4 else t for h, t in zip(turns, _band_turns(tints(), ring))]
        clear = [(t, b) for t, (c, b) in zip((_angle(v, scale) for v in scale['bands']), turns)
                 if c >= 1.4 and abs(b - t - turned) < 10]
        if len(clear) == 2:
            (t0, b0), (t1, b1) = clear
            if (.85 < (b1 - b0) / (t1 - t0) < 1.15
                    and _wrap(psi - b0) >= -BAND_NEAR and _wrap(psi - b1) <= BAND_NEAR):
                return _value(t0 + _wrap(psi - b0) * (t1 - t0) / (b1 - b0), scale)
        near = [(abs(_wrap(psi - b)), t, b) for t, b in clear if abs(_wrap(psi - b)) <= BAND_NEAR]
        if near:                                         # the turn by the needle: the table's spacing from it
            _, t, b = min(near)
            return _value(t + _wrap(psi - b), scale)
    return _value((psi - turned) % 360, scale)


BAND = .787          # mid radius of the printed colour band / face radius
UNIT = 180.          # face radius in the normalised frame
RINGS = .544         # main band centre to humidity band centre / face radius (rules photo)
RINGS_FAR = 1.15     # ... seen up to this many times RINGS apart (all readable pictures 11-14..11-19 .95-1.12; two
                     # at 1.20-1.21, the band ellipse fitted short, read the humidity 1-2 % off: 16:28, 41.4 for 39)
PIVOT = 8.           # px: a needle's pivot is this close to its ring's centre (seen 3-6 px off)
DARK_V = 60          # HSV value: darker is ink (the needles), not the colour band (V 125+ at exposure 40, 11-19)
BAND_NEAR = 15.      # degrees round the humidity ring: a colour turn this close to the needle places it alone
HUM_TICK = 2         # %: the humidity is said at its nearest tick. Rules p15: between two ticks the three integers
                     # count, on a tick only it; a needle on 40 read 40.9 is right as 40, wrong as 41 (synthetic
                     # needles set on a tick, 11-20: 249 of 295 right to the integer; the 11-19 13:17 frames, the
                     # user's 40: 40.0, 41.3, 40.5, voted 41 to the integer, 40 so). Temperature ticks: 1 degC.
WB_TOP = 2.          # %: a picture's brightest pixels, its white (_balanced)
WB_WHITE = 235.      # the grey they are made
WB_CAST = 1.14       # channel gains this far apart: a light of another colour (the station's pictures 11-14..11-20
                     # up to 1.10; the replay's warm and cool 1.18 and more)
WB_DARK = 1.45       # brightness gain over this: much darker than usual (the station's pictures up to 1.38, exposure
                     # 25 at night; the replay's dark x0.6 1.54 and more)
TINT = 4.            # Lab a*b*: the least colour against the face a band pixel shows (_tints; the face's own
                     # noise, 1.5 times its 90th percentile, if more: 3-6 on the station pictures)
TICKS_AGREE = .6     # degC: the ticks' reading and the table turned as they show agree this closely (all pictures
                     # read 11-14..11-19 within .36; 11-19 14:59, the face washed out, a tick miscounted: 1.17)
TURNS_AGREE = 6.     # degrees: the main scale's long ticks and the band centres agree on the dial's turn this
                     # closely (11-14..11-16 within 2.4; 11-19, seen lower and from the side, 1.9-4.6; a long
                     # tick named wrongly is 30 off)


def _dial_frame(image, ellipse):
    """The dial in the normalised frame: the band ellipse turned into a circle, face radius UNIT px, centre
    (240, 240). Returns (normalised BGR image, linear part, translation)."""
    origin, axes, degrees = ellipse
    rotation = _rotation(degrees)
    radii = np.array(axes, dtype=float) / (2 * BAND)
    linear = rotation.dot(np.diag(UNIT / radii)).dot(rotation.T)
    translation = np.array([240., 240.]) - linear.dot(origin)
    normalized = cv2.warpAffine(
        image, np.column_stack((linear, translation)), (480, 480),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255))
    return normalized, linear, translation


def _hues(hsv):
    """Per pixel: 1 blue, 2 green, 3 red (orange), 0 not a band colour (grey, white, glare)."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    coloured = (s > 60) & (v > 80)
    out = np.zeros(h.shape, np.uint8)
    out[coloured & (h >= 90) & (h <= 130)] = 1
    out[coloured & (h >= 31) & (h < 90)] = 2
    out[coloured & ((h < 31) | (h > 160))] = 3
    return out


def _tints(bgr, centre):
    """As _hues round `centre` (the humidity ring; 0 elsewhere), the colours told against the dial's own white
    (Lab a*, b* minus the face's there) instead of by a fixed saturation: bands seen pale (11-19 evening, exposure
    25, from route R: the sub-dial's green at S 20-40, its red at 20-80) keep their colour. Darker than a third of
    the face is ink, not a colour."""
    x0, y0 = (max(int(v - .55 * UNIT), 0) for v in centre)
    x1 = min(int(centre[0] + .55 * UNIT) + 1, bgr.shape[1])
    y1 = min(int(centre[1] + .55 * UNIT) + 1, bgr.shape[0])
    out = np.zeros(bgr.shape[:2], np.uint8)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return out
    lab = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    light = lab[..., 0]
    white = light >= np.median(light)
    a = lab[..., 1] - np.median(lab[..., 1][white])
    b = lab[..., 2] - np.median(lab[..., 2][white])
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a)) % 360
    coloured = ((chroma > max(TINT, 1.5 * float(np.percentile(chroma[white], 90))))
                & (light > .35 * float(np.median(light[white]))))
    box = out[y0:y1, x0:x1]
    box[coloured & (hue > 225) & (hue < 320)] = 1
    box[coloured & (hue > 95) & (hue < 185)] = 2
    box[coloured & ((hue < 75) | (hue > 335))] = 3
    return out


def _arc_seeds(coloured):
    """(centre, radius) of circles fitted to the coloured regions shaped like a piece of a ring: the band of a
    dial seen through glare falls apart into such pieces (each is enough for a first guess)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(coloured.astype(np.uint8), connectivity=8)
    seeds = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 20 or max(w, h) < 12:
            continue
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
        xs, ys = (xs + x).astype(float), (ys + y).astype(float)
        if len(xs) > 2000:
            xs, ys = xs[::len(xs) // 2000 + 1], ys[::len(ys) // 2000 + 1]
        design = np.column_stack((2 * xs, 2 * ys, np.ones(len(xs))))
        (cx, cy, c), *_ = np.linalg.lstsq(design, xs * xs + ys * ys, rcond=None)
        r2 = c + cx * cx + cy * cy
        if r2 <= 0:
            continue
        r = math.sqrt(r2)
        if not 12 < r < 400:
            continue
        d = np.hypot(xs - cx, ys - cy)
        phases = np.degrees(np.arctan2(xs - cx, cy - ys))
        span = 5 * np.unique(np.floor(phases / 5)).size
        if np.percentile(d, 95) - np.percentile(d, 5) > .25 * r or span < 45:
            continue
        seeds.append((np.array([cx, cy]), r))
    return seeds


def _band_fit(hues, centre, radius):
    """(ellipse of the main colour band, share of its 3-degree bins seen) from a first guess of its centre and
    mid radius, or None. The band lies within +-118 degrees of 12 o'clock (the sub-dial below is left out by
    the radius); each bin gives the middle of the band, an ellipse is fitted to those; blue on the left and red
    on the right, as printed. The window round the guess is narrowed and widened again in turn, so a first guess
    from one piece of the band (an arc of its other side outside the window) still finds all of it; the fit
    over the most bins is kept."""
    best = None
    for lo, hi in ((.6, 1.3), (.8, 1.2), (.7, 1.3), (.8, 1.2), (.7, 1.3), (.85, 1.15)):
        x0, y0 = max(0, int(centre[0] - hi * radius)), max(0, int(centre[1] - hi * radius))
        x1, y1 = int(centre[0] + hi * radius) + 1, int(centre[1] + hi * radius) + 1
        sub = hues[y0:y1, x0:x1]
        ys, xs = np.nonzero(sub)
        if len(xs) < 30:
            return None
        kind = sub[ys, xs]
        dx, dy = xs + x0 - centre[0], ys + y0 - centre[1]
        d = np.hypot(dx, dy)
        a = np.degrees(np.arctan2(dx, -dy))
        keep = (d > lo * radius) & (d < hi * radius) & (np.abs(a) < 118)
        if keep.sum() < 30:
            return None
        d, a, kind = d[keep], a[keep], kind[keep]
        bins = np.floor((a + 118) / 3).astype(int)
        order = np.lexsort((d, bins))                    # by bin, then distance: percentiles by index
        bins, d, kind = bins[order], d[order], kind[order]
        counts = np.bincount(bins, minlength=79)
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        used = np.flatnonzero(counts >= 3)
        n = counts[used] - 1
        near = d[starts[used] + (.05 * n).astype(int)]
        far = d[starts[used] + np.ceil(.95 * n).astype(int)]
        middle = d[starts[used] + (n // 2)]
        hist = np.bincount(bins * 4 + kind, minlength=79 * 4).reshape(-1, 4)
        ok = far - near <= .3 * radius
        used, middle = used[ok], middle[ok]
        t = np.radians(-118 + 3 * used + 1.5)
        points = np.column_stack((centre[0] + middle * np.sin(t), centre[1] - middle * np.cos(t)))
        colours = np.column_stack((-118 + 3 * used + 1.5, hist[used].argmax(axis=1)))
        if len(points) < 24:
            break
        ellipse = cv2.fitEllipse(points.astype(np.float32))
        (cx, cy), (A, B), _ = ellipse
        if not .7 < min(A, B) / max(A, B) or not 20 < (A + B) / 4 < 400:
            break
        if best is None or len(points) >= best[0]:
            best = len(points), ellipse, colours
        centre, radius = np.array([cx, cy]), (A + B) / 4
    if best is None:
        return None
    count, ellipse, colours = best
    left = colours[(colours[:, 0] > -115) & (colours[:, 0] < -15), 1]
    right = colours[(colours[:, 0] > 60) & (colours[:, 0] < 115), 1]
    if len(left) < 4 or len(right) < 4 or np.mean(left == 1) < .6 or np.mean(right == 3) < .6:
        return None
    return ellipse, count / 78.


def _dials(image):
    """Main band ellipses of the dials in a picture, the best seen first."""
    hues = _hues(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    step = 2 if min(image.shape[:2]) >= 400 else 1     # first guesses on every other pixel
    seeds = [(c * step, r * step) for c, r in sorted(_arc_seeds(hues[::step, ::step] > 0), key=lambda s: -s[1])[:12]]
    found = []
    for centre, radius in seeds:
        if any(np.hypot(*(centre - f[0][0])) < .2 * r and .7 < radius / r < 1.4
               for f in found for r in [(f[0][1][0] + f[0][1][1]) / 4]):
            continue                                     # that dial is found already
        fit = _band_fit(hues, centre, radius)
        if fit is None:
            continue
        (c, axes, _), share = fit
        r = (axes[0] + axes[1]) / 4
        if not any(np.hypot(*(np.array(c) - f[0][0])) < .2 * r for f in found):
            found.append(fit)
    found.sort(key=lambda f: -f[1])
    return [e for e, _ in found]


def _sub_dial(hues, main):
    """Centre of the humidity sub-dial's colour band (normalised frame) below the main hub, or None: a circle
    fitted to the band colours that are not the main band's (inside it, or in the gap at the bottom)."""
    ys, xs = np.nonzero(hues)
    dx, dy = xs - 240., ys - 240.
    d = np.hypot(dx, dy) / UNIT
    a = np.degrees(np.arctan2(dx, -dy))
    keep = (dy > .1 * UNIT) & ((d < .70) | ((np.abs(a) > 128) & (d < .95)))
    xs, ys = xs[keep].astype(float), ys[keep].astype(float)
    centre, radius = np.array([main[0], main[1] + .5 * UNIT]), .38 * UNIT
    for _ in range(4):
        r = np.hypot(xs - centre[0], ys - centre[1])
        sel = (r > .6 * radius) & (r < 1.35 * radius)
        if sel.sum() < 40:
            return None
        x, y = xs[sel], ys[sel]
        design = np.column_stack((2 * x, 2 * y, np.ones(len(x))))
        (cx, cy, c), *_ = np.linalg.lstsq(design, x * x + y * y, rcond=None)
        radius = math.sqrt(max(c + cx * cx + cy * cy, 1.))
        centre = np.array([cx, cy])
    phases = np.degrees(np.arctan2(x - cx, cy - y))
    if not .3 * UNIT < radius < .5 * UNIT or np.unique(np.floor(phases / 10)).size < 15:
        return None
    if not .3 * UNIT < centre[1] - main[1] < .75 * UNIT or abs(centre[0] - main[0]) > .2 * UNIT:
        return None
    return centre


def _comb(dark, centre, phi):
    """The scale's ticks around the needle crossing phi (degrees, around the ring centre): (tick angles,
    their lengths) in phi +- 45 degrees; the rows of the comb are where the angular profile varies most."""
    angles = np.arange(phi - 45, phi + 45.001, .1)
    radii = UNIT * np.linspace(.80, 1.04, 49)
    a = np.deg2rad(angles)
    mx = centre[0] + np.sin(a)[None, :] * radii[:, None]
    my = centre[1] - np.cos(a)[None, :] * radii[:, None]
    samples = cv2.remap(dark, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)
    detail = samples - cv2.GaussianBlur(samples, (0, 0), sigmaX=12, sigmaY=.01)     # along the angle only
    detail = np.maximum(detail, 0)
    away = np.abs(angles - phi) > 2.0                                                # not the needle
    strength = detail[:, away].std(axis=1)
    rows = strength >= .55 * strength.max()
    profile = detail[rows].mean(axis=0)
    profile[~away] = 0
    peaks = [i for i in range(12, len(angles) - 12)
             if profile[i] > 0 and profile[i] >= profile[i - 12:i + 13].max()]
    if not peaks:
        return np.zeros(0), np.zeros(0)
    level = np.percentile(profile[peaks], 75)
    peaks = [i for i in peaks if profile[i] > .3 * level]
    on = detail[:, peaks] > .3 * level
    return angles[peaks], on.sum(axis=0) / len(radii)


def _minor_ticks(angles, lengths, phi, scale, roll):
    """Temperature at the needle crossing phi from all the ticks of the comb (angles, lengths: _comb), and the
    scale's turn (its long ticks seen minus the table's); (None, None) when the comb is not clear. The ticks are
    numbered as most of them agree with (an even step) and a smooth curve (angle by tick number, quadratic:
    the picture's perspective) is fitted, ticks off it dropped; the major ticks are the longest, every
    tenth, named by the tick table turned by `roll` (from the band centres)."""
    if len(angles) < 10:
        return None, None
    gaps = np.diff(angles)
    good = gaps[(gaps > 2.2) & (gaps < 4.2)]
    if len(good) < 5:
        return None, None
    step = float(np.median(good))
    # numbered tick by tick outwards from the long tick nearest the needle, each gap a whole number of the
    # local step (the step changes slowly along the comb: perspective); a tick off that count (a speck, a
    # stroke of print, the needle's edge) is left out
    long = lengths >= max(.45, 1.6 * np.percentile(lengths, 75))
    if long.any():
        start = int(np.flatnonzero(long)[np.argmin(np.abs(angles[long] - phi))])
    else:                                                  # (blurred: from the longest tick; _long_phase below)
        start = int(np.argmax(lengths))
    number = np.full(len(angles), np.nan)
    number[start] = 0
    for way in (1, -1):
        last, gaps = start, [step]
        for i in range(start + way, len(angles) if way > 0 else -1, way):
            local = float(np.median(gaps[-4:]))
            count = abs(angles[i] - angles[last]) / local
            k = round(count)
            if k < 1 or k > 6 or abs(count - k) > .25 + .03 * k:     # (glare may hide a few)
                continue
            number[i] = number[last] + way * k
            gaps.append(abs(angles[i] - angles[last]) / k)
            last = i
    keep = ~np.isnan(number)
    number = np.where(keep, number, 0)
    for _ in range(2):
        if keep.sum() < 8:
            return None, None
        fit = np.polyfit(number[keep], angles[keep], 2)
        residual = np.abs(angles - np.polyval(fit, number))
        keep &= residual < .22 * step
    if keep.sum() < 8:
        return None, None
    angles, lengths, number = angles[keep], lengths[keep], number[keep].astype(int)
    fit = np.polyfit(number, angles, 2)
    spread = np.sqrt(np.mean((angles - np.polyval(fit, number)) ** 2))
    if spread > .15 * step or np.sum(np.abs(angles - phi) < 6.5 * step) < 6:
        return None, None
    if not (angles < phi).sum() >= 2 <= (angles > phi).sum():
        return None, None
    roots = np.roots(fit - np.array([0., 0., phi]))
    roots = roots[np.isreal(roots)].real
    if not len(roots):
        return None, None
    at = float(roots[np.argmin(np.abs(roots))])            # tick number at the needle
    # the major ticks: clearly the longest, all ten apart
    long = lengths >= max(.45, 1.6 * np.percentile(lengths, 75))
    phases = set(number[long] % 10)
    phase = phases.pop() if len(phases) == 1 else _long_phase(number, lengths)
    if phase is None:
        return None, None
    table = np.asarray(scale['table'], float)
    values = np.linspace(scale['lo'], scale['hi'], len(table))
    named, offsets = set(), []
    for k in range(int(number.min()) - 9, int(number.max()) + 10):
        if k % 10 != phase:
            continue
        angle = float(np.polyval(fit, k))
        if not angles.min() - 2 * step <= angle <= angles.max() + 2 * step:
            continue
        guess = float(np.interp(angle - roll, table, values))
        value = 10 * round((guess - scale['lo']) / 10) + scale['lo']
        if abs(guess - value) > 4 or not scale['lo'] <= value <= scale['hi']:
            return None, None
        named.add(k - (value - scale['lo']) / (values[1] - values[0]))
        if np.any(number == k):
            offsets.append(angle - float(np.interp(value, values, table)))
    if len(named) != 1 or not offsets:                    # majors 10 ticks apart must be 10 degrees apart
        return None, None
    temperature = scale['lo'] + (at - named.pop()) * (values[1] - values[0])
    if not scale['lo'] - .5 <= temperature <= scale['hi'] + .5:
        return None, None
    return temperature, float(np.median(offsets))


def _long_phase(number, lengths):
    """The tick number mod 10 of the major ticks where no length alone tells them (blurred: 11-19 13:46, the
    long ticks .49-.73 of the comb's rows, the others up to .43, the old level .59-.64): the phase whose ticks
    are all longer than every other tick, at least two of them and half as long again as the others on
    average; else None."""
    phases = number % 10
    best = max(set(phases), key=lambda p: lengths[phases == p].mean())
    major, rest = lengths[phases == best], lengths[phases != best]
    if len(major) < 2 or not len(rest) or major.min() <= rest.max() or major.mean() < 1.5 * rest.mean():
        return None
    return best


def _covered_needle(dark, hub, scale, roll, lower, upper):
    """The needle's angle (dial frame) where glare covers part of it: the darkest ray by the 60th percentile
    along it (a band of glare across a third of the needle leaves that), clearly darker than the rays beside
    it; None if no ray stands out."""
    angles = np.arange(scale['a0'] - 8, scale['a1'] + 8.001, .5)
    a = np.deg2rad(angles + roll)
    radii = np.linspace(lower, upper, 48)
    mx = hub[0] + np.sin(a)[:, None] * radii
    my = hub[1] - np.cos(a)[:, None] * radii
    samples = cv2.remap(dark, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)
    score = np.percentile(samples, 60, axis=1)
    best = int(np.argmax(score))
    beside = np.abs(angles - angles[best]) > 15
    if score[best] < .2 or score[best] < 2.5 * np.percentile(score[beside], 90):
        return None
    return float(angles[best])


def _major_ticks(angles, lengths, phi, scale, roll):
    """Temperature at the needle crossing phi from the long ticks alone (every 10 degC; the short ones may be
    blurred away): the long ticks either side of the needle (10 or, the needle hiding the one between, 20
    degC apart), named by the table turned by `roll`, the needle placed between them as the table spaces
    the short ticks; or a long tick within 12 degrees of the needle alone, the table's spacing from it. Also
    the scale's turn (long ticks seen minus the table's). (None, None) unless the long ticks stand out and
    are spaced as the table has them."""
    table = np.asarray(scale['table'], float)
    values = np.linspace(scale['lo'], scale['hi'], len(table))
    if len(lengths) < 4:
        return None, None
    long = lengths >= max(.45, 1.6 * np.percentile(lengths, 75))
    if not long.any():
        return None, None
    seen = []
    for angle in angles[long]:
        guess = float(np.interp(angle - roll, table, values))
        value = 10 * round((guess - scale['lo']) / 10) + scale['lo']
        if abs(guess - value) > 2.5:                     # not a long tick (glare's edge, a stroke of print)
            continue
        if any(v == value for v, _ in seen):
            return None, None
        seen.append((value, float(angle)))
    if not seen:
        return None, None
    seen.sort()
    turns = [a - float(np.interp(v, values, table)) for v, a in seen]
    if max(turns) - min(turns) > 2.5:                    # not spaced as the table
        return None, None
    below = [(v, a) for v, a in seen if a <= phi]
    above = [(v, a) for v, a in seen if a > phi]
    if below and above and above[0][0] - below[-1][0] <= 20:             # (the needle may hide the one between)
        (v0, a0), (v1, a1) = below[-1], above[0]
        t0, t1 = float(np.interp(v0, values, table)), float(np.interp(v1, values, table))
        temperature = float(np.interp(t0 + (phi - a0) * (t1 - t0) / (a1 - a0), table, values))
    else:                                                # one long tick close by (glare hides the other)
        v, a = min(seen, key=lambda va: abs(va[1] - phi))
        if abs(a - phi) > 12:
            return None, None
        temperature = float(np.interp(float(np.interp(v, values, table)) + phi - a, table, values))
    return temperature, float(np.median(turns))


def _ticks(dark, centre, phi, scale, roll):
    """Temperature at the needle crossing phi, and the scale's turn: from all the ticks (_minor_ticks), else
    from the long ones (_major_ticks)."""
    angles, lengths = _comb(dark, centre, phi)
    found = _minor_ticks(angles, lengths, phi, scale, roll)
    return found if found[0] is not None else _major_ticks(angles, lengths, phi, scale, roll)


def _line(dark, hub, angle, lower, upper, half):
    """The needle's line: (direction in degrees, a point on it), or None. Across the ray from the hub at
    `angle`, lower..upper from it, the needle's middle is found at each distance where it is dark (glare
    leaves gaps) and a straight line is fitted through those, so the hub need not be on it (a needle's
    counterweight pulls the dark mass off its pivot). The line may turn by less than `half` degrees."""
    a = math.radians(angle)
    u, n = np.array([math.sin(a), -math.cos(a)]), np.array([math.cos(a), math.sin(a)])
    radii = np.arange(lower, upper, 1.)
    offsets = np.arange(-7., 7.001, .25)
    points = hub[None, None, :] + radii[:, None, None] * u + offsets[None, :, None] * n
    samples = cv2.remap(dark, points[..., 0].astype(np.float32), points[..., 1].astype(np.float32),
                        cv2.INTER_LINEAR)
    samples = cv2.GaussianBlur(samples, (0, 0), sigmaX=1.5, sigmaY=.01)
    peak = np.argmax(samples, axis=1)
    top = samples[np.arange(len(radii)), peak]
    found = top > .25
    if found.sum() < max(8, .35 * len(radii)):
        return None
    r, middle = radii[found], []
    for row, p, t in zip(samples[found], peak[found], top[found]):
        above = row > .5 * t                             # the run round the peak: the needle's width
        lo, hi = p, p
        while lo > 0 and above[lo - 1]:
            lo -= 1
        while hi < len(row) - 1 and above[hi + 1]:
            hi += 1
        middle.append(float(np.dot(offsets[lo:hi + 1], row[lo:hi + 1]) / row[lo:hi + 1].sum()))
    middle = np.array(middle)
    w = np.ones(len(r))
    for _ in range(4):
        fit = np.polyfit(r, middle, 1, w=w)
        residual = np.abs(middle - np.polyval(fit, r))
        w = 1 / np.maximum(residual, .3)
    if np.median(residual) > 1.5:
        return None
    turn = math.degrees(math.atan(fit[0]))
    if abs(turn) >= half:
        return None
    return angle + turn, hub + fit[1] * n


def _needle_line(dark, hub, angle, lower, upper, half):
    """_line, then again along the line found (from the hub's foot on it), which may then turn 4 degrees."""
    first = _line(dark, hub, angle, lower, upper, half)
    if first is None:
        return None
    a = math.radians(first[0])
    u = np.array([math.sin(a), -math.cos(a)])
    foot = first[1] + float(np.dot(np.asarray(hub) - first[1], u)) * u
    return _line(dark, foot, first[0], lower, upper, 4.)


def _pivot(gray, hub, radius):
    """The needle's pivot: the small bright dot in the middle of its dark hub (the hub's dark mass is pulled
    off it by the counterweight), within 1.6 radius of `hub`; None if there is none (a bright speck elsewhere
    on a hub drawn without a pivot was 10 px off the ring centre)."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), .8)
    reach = int(math.ceil(1.6 * radius)) + 6
    x0, y0 = int(round(hub[0])) - reach, int(round(hub[1])) - reach
    if x0 < 0 or y0 < 0 or x0 + 2 * reach >= g.shape[1] or y0 + 2 * reach >= g.shape[0]:
        return None
    patch = g[y0:y0 + 2 * reach + 1, x0:x0 + 2 * reach + 1]
    ring = []
    for t in np.deg2rad(np.arange(0, 360, 20)):
        for k in (3.5, 4.5):
            dx, dy = int(round(k * math.sin(t))), int(round(-k * math.cos(t)))
            ring.append(np.roll(np.roll(patch, -dy, axis=0), -dx, axis=1))
    contrast = patch - np.percentile(np.array(ring), 85, axis=0)          # dark nearly all round
    yy, xx = np.indices(patch.shape)
    contrast[np.hypot(xx + x0 - hub[0], yy + y0 - hub[1]) > 1.6 * radius] = -1e9
    py, px = np.unravel_index(np.argmax(contrast), contrast.shape)
    if contrast[py, px] < 15:
        return None
    w = np.maximum(contrast[py - 1:py + 2, px - 1:px + 2], 0)
    return np.array([x0 + px + (w.sum(axis=0) * [-1, 0, 1]).sum() / w.sum(),
                     y0 + py + (w.sum(axis=1) * [-1, 0, 1]).sum() / w.sum()])


def _ray(dark, origin, angle, lower, upper, half):
    """Direction (degrees) of the darkest ray from `origin` within +-half of `angle`: by the 75th percentile
    along it (glare may cover half of the needle), the middle of the run of rays round the best that score
    within .8 of it (the rules photo, close up: the needle's black core makes 6 degrees of rays nearly as dark
    as the best, which lay at one end)."""
    angles = np.arange(angle - half, angle + half + .001, .2)
    a = np.deg2rad(angles)
    radii = np.linspace(lower, upper, 40)
    mx = origin[0] + np.sin(a)[:, None] * radii
    my = origin[1] - np.cos(a)[:, None] * radii
    samples = cv2.remap(dark, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)
    score = np.percentile(samples, 75, axis=1)
    best = int(np.argmax(score))
    if score[best] < .2:
        return None
    near = score > .8 * score[best]
    lo, hi = best, best
    while lo > 0 and near[lo - 1]:
        lo -= 1
    while hi < len(near) - 1 and near[hi + 1]:
        hi += 1
    return float(np.dot(angles[lo:hi + 1], score[lo:hi + 1]) / score[lo:hi + 1].sum())


def _crossing(point, angle, centre, radius):
    """Angle around `centre` (degrees, clockwise from 12 o'clock) where the line through `point` at `angle`
    meets the circle of `radius` round it, going that way."""
    a = math.radians(angle)
    u = np.array([math.sin(a), -math.cos(a)])
    w = np.asarray(point, float) - centre
    b = float(np.dot(w, u))
    t = -b + math.sqrt(max(b * b - float(np.dot(w, w)) + radius * radius, 0.))
    p = w + t * u
    return math.degrees(math.atan2(p[0], -p[1]))


def _attempt(image, ellipse, model):
    """Reading of one dial (its band ellipse). Everything is measured around the printed rings (the tick
    tables are angles round the band centres, in the dial's frame): each needle's line is found (the humidity
    needle's from its pivot when the pivot shows) and followed to where it crosses its ring. The temperature is read on the ticks around that crossing; the
    humidity on its table, turned as the main scale's long ticks show the dial turned."""
    normalized, linear, translation = _dial_frame(image, ellipse)
    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    main = _hub(gray, (240., 240.), 9.9, 23.)
    if main is None:
        return None
    hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)
    hues = _hues(hsv)
    # Not looked for on _tints when the hues miss it (11-19 18:47, 19:36: its band seen pale): found so, the second
    # frame of 19:36 read 41.8 for the user's 40 (its red|green turn 4-5 degrees off) and outvoted the first's 40.2.
    ring = _sub_dial(hues, main)
    if ring is None:
        return None
    small = _hub(gray, ring, 7.2, 21.)
    if small is None:
        return None
    hc = model['humidity']['c']
    d = ring - np.array([240., 240.])
    roll = (math.degrees(math.atan2(-d[0], d[1])) - math.degrees(math.atan2(-hc[0], hc[1])))   # of the bands
    if abs(roll) > 23 or not .8 < math.hypot(*d) / (RINGS * UNIT) < RINGS_FAR:
        return None
    white = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 12)
    white = np.maximum(white, float(np.percentile(gray[100:380, 100:380], 80)) * .85)
    dark = np.clip((white - gray.astype(np.float32)) / np.maximum(white, 1), 0, 1)
    # the colour band counts little; near-black pixels are not colour, whatever their (noisy) saturation: at
    # exposure 40 (11-19) 60-75 % of the needle's darkest pixels had S > 100, which cut the needle in two edges
    dark *= np.where((hsv[:, :, 1] > 100) & (hsv[:, :, 2] > DARK_V), .20, 1).astype(np.float32)
    centre = np.array([240., 240.])
    t = _needle(dark, (main, centre), roll, model['temperature'], .18 * UNIT, .87 * UNIT)
    hr = model['humidity']['r'] * UNIT
    h = _needle(dark, (small,), roll, model['humidity'], .17 * hr, .72 * hr)
    ha = h[0] if h is not None else _covered_needle(dark, small, model['humidity'], roll, .2 * hr, .7 * hr)
    if t is None or ha is None:
        return None
    ta, seen_from = t
    t_line = _needle_line(dark, seen_from, ta + roll, .25 * UNIT, .85 * UNIT, 6.)
    pivot = _pivot(gray, ring, PIVOT / 1.6)           # the needle turns about the printed ring's centre
    if pivot is not None:
        h_angle = _ray(dark, pivot, ha + roll, .3 * hr, .7 * hr, 20.)
        h_line = None if h_angle is None else (h_angle, pivot)
    else:                                                # a hub without a bright pivot: the needle's own line
        h_line = _needle_line(dark, small, ha + roll, .25 * hr, .62 * hr, 20.)
    if t_line is None or h_line is None:
        return None
    phi = _crossing(t_line[1], t_line[0], centre, .92 * UNIT)
    temperature, turned = _ticks(dark, centre, phi, model['temperature'], roll)
    if temperature is None or abs(turned - roll) > TURNS_AGREE:    # the long ticks and the band centres disagree
        return None
    if abs(temperature - _value(phi - turned, model['temperature'])) > TICKS_AGREE:
        return None                                      # the ticks counted wrong: the table, turned so, says otherwise
    psi = _crossing(h_line[1], h_line[0], ring, .84 * hr)
    humidity = _humidity(psi, turned, hues, ring, model['humidity'], lambda: _tints(normalized, ring))
    if not model['humidity']['lo'] < humidity < model['humidity']['hi']:
        return None
    inverse = np.linalg.inv(linear)

    def original(point):
        p = inverse.dot(np.asarray(point) - translation)
        return float(p[0]), float(p[1])

    def segment(hub, line, length):
        a = math.radians(line[0])
        u = np.array([math.sin(a), -math.cos(a)])
        foot = line[1] + float(np.dot(hub - line[1], u)) * u          # the hub moved onto the line
        return original(foot), original(foot + length * u)

    radius = float(np.sqrt(abs(np.linalg.det(inverse)))) * UNIT
    return GaugeReading(
        int(round(temperature)), int(HUM_TICK * round(humidity / HUM_TICK)), temperature, humidity,
        original(main), radius, segment(main, t_line, .93 * UNIT), segment(small, h_line, .73 * hr))


def read_gauge(img, model=DELI_9011):
    """Return a reading, or None if no supported pair of needles is found."""
    if (not isinstance(img, np.ndarray) or img.dtype != np.uint8 or
            img.ndim != 3 or img.shape[2] != 3):
        raise ValueError("img must be a three-channel uint8 BGR array")
    if min(img.shape[:2]) < 40:
        return None
    result = _read(img, model)
    if result is None:                                   # under a light of another colour, or much darker
        balanced = _balanced(img)
        if balanced is not None:
            result = _read(balanced, model)
    return result


def _read(img, model):
    for ellipse in _dials(img)[:4]:
        result = _attempt(img, ellipse, model)
        if result is not None:
            return result
    return None


def _balanced(image):
    """The picture white-balanced and its brightness set on its brightest part (the dial's white face, walls: the
    median of the brightest WB_TOP % of the pixels made WB_WHITE grey), or None when its light is as at the
    station: the channels' gains within WB_CAST of each other and the brightness gain under WB_DARK. The colour
    bands are told by fixed hues and saturation (_hues): under a light 12 % bluer (the replay's 'cool') no dial
    was found in any picture, under a warmer one the background turned 'red' (11-20 replay diagnosis)."""
    gains = _gains(image, max(1, min(image.shape[:2]) // 60))     # every 18th pixel of the car's picture: .3 ms
    if gains.max() / gains.min() <= WB_CAST and gains.mean() <= WB_DARK:
        return None
    gains = _gains(image, max(1, min(image.shape[:2]) // 135))    # finer for the balance itself
    lut = np.clip(np.arange(256, dtype=np.float32)[:, None] * gains[None, :], 0, 255).astype(np.uint8)
    return cv2.merge([cv2.LUT(c, lut[:, k]) for k, c in enumerate(cv2.split(image))])


def _gains(image, step):
    small = image[::step, ::step].reshape(-1, 3).astype(np.float32)
    light = small.sum(axis=1)
    ref = np.median(small[light >= np.percentile(light, 100 - WB_TOP)], axis=0)
    return np.clip(WB_WHITE / np.maximum(ref, 1.), .3, 4.)

