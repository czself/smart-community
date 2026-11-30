"""Image-based calibration of the two printed No.9011 scales: the angle of every tick, from one photo
(measure_scales) or the median over several (measure_many), as tables for vision/gauge.py read_gauge.

Written by gpt-6-astra via /ds (tick sampling and registration: _register, _measure); Claude changed the
frames (2026-11-02): the ticks are concentric with the printed colour bands, not with the needle hub (on the
rules photo the hub is 0.1 dial radius off the band centre), so each ring is measured around its band centre
with the roll of the two band centres (`ring`, comparable with the hand-measured tables), then every tick is
turned into the angle the reader sees it at: from its needle hub, minus the reader's roll (the tables).
"""
from dataclasses import dataclass
import copy
import math

import cv2
import numpy as np

from .gauge import DELI_9011, _ellipse_candidates, _rotation, _hub, _small_band


@dataclass
class ScaleFit:
    temperature: tuple      # 81 tick angles as read_gauge sees them: from the needle hub, minus its roll
    humidity: tuple         # 51
    roll: float             # the reader's roll (main hub -> humidity hub), degrees
    centre: tuple           # main hub in the original image
    majors: dict            # long ticks found per scale
    residual: dict          # rms of the ticks around a smooth fit, degrees
    ring: dict = None       # the same ticks around the printed band centres: {'temperature', 'humidity', 'roll'}


def scale_model(fit, model=DELI_9011):
    result = copy.deepcopy(model)
    for name in ('temperature', 'humidity'):
        table = tuple(float(v) for v in getattr(fit, name))
        result[name]['table'] = table
        result[name]['a0'] = table[0]
        result[name]['a1'] = table[-1]
    return result


def _sample(dark, centre, roll, angles, radii):
    a = np.deg2rad(angles + roll)
    x = centre[0] + np.sin(a)[:, None] * radii
    y = centre[1] - np.cos(a)[:, None] * radii
    return cv2.remap(dark, x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_LINEAR)


def _contrast(profile):
    background = cv2.GaussianBlur(profile.reshape(1, -1), (0, 0), 10)[0]
    return np.maximum(profile - background, 0)


def _register(angles, minor, major, reference, step):
    """Align a complete tick comb, with smooth spacing and long-mark anchors."""
    offsets = np.arange(-6., 6.001, .15)
    n, m = len(reference), len(offsets)
    values = reference[:, None] + offsets
    short = np.interp(values, angles, minor)
    long = np.interp(values, angles, major)
    # Normalization makes blurred and thin marks comparable without giving
    # an almost empty radial strip a large score.
    short /= max(.08, float(np.percentile(short.max(axis=1), 70)))
    long /= max(.08, float(np.percentile(long[::step].max(axis=1), 65)))
    emission = short.copy()
    emission[::step] += 2.5 * long[::step]
    emission -= .012 * offsets[None, :] ** 2
    history = np.zeros((n, m), np.int16)
    previous = emission[0] - .035 * offsets ** 2
    shifts = np.arange(-6, 7)
    for i in range(1, n):
        candidates = np.full((len(shifts), m), -1e9)
        for k, shift in enumerate(shifts):
            dest = np.arange(m)
            src = dest + shift
            valid = (src >= 0) & (src < m)
            candidates[k, valid] = previous[src[valid]] - .70 * (shift * .15) ** 2
        choices = np.argmax(candidates, axis=0)
        history[i] = np.arange(m) + shifts[choices]
        previous = emission[i] + candidates[choices, np.arange(m)]
    j = int(np.argmax(previous - .035 * offsets ** 2))
    path = np.empty(n)
    for i in range(n - 1, -1, -1):
        path[i] = reference[i] + offsets[j]
        j = int(history[i, j])
    return path, float(np.max(previous) / n)


def _measure(dark, centre, roll, unit, scale, humidity=False):
    n, step = (51, 5) if humidity else (81, 10)
    reference = np.asarray(scale.get('table', ()), float)
    if len(reference) != n:
        reference = np.linspace(scale['a0'], scale['a1'], n)
    angles = np.arange(reference[0] - 8., reference[-1] + 8., .1)
    radius = unit * (scale['r'] if humidity else 1.)
    outer = .86 if humidity else .96
    best = None
    for factor in (.94, .97, 1., 1.03, 1.06, 1.10):
        samples = _sample(
            dark, centre, roll, angles,
            radius * factor * np.linspace(outer - .115, outer - .005, 32))
        minor = samples[:, 18:].mean(axis=1)
        major = samples[:, :15].mean(axis=1)
        mc, lc = _contrast(minor), _contrast(major)
        path, score = _register(angles, mc, lc, reference, step)
        strengths = np.interp(path, angles, mc)
        long_strengths = np.interp(path[::step], angles, lc)
        quality = (float(np.mean(np.minimum(strengths, .35))) +
                   .7 * float(np.mean(np.minimum(long_strengths, .35))))
        if best is None or quality > best[0]:
            best = quality, path, minor, major, mc, lc
    quality, path, minor, major, mc, lc = best
    if quality < .035:
        return None
    measured = path.copy()
    detected = np.zeros(n, bool)
    for i, angle in enumerate(path):
        spacing = min(reference[i + 1] - reference[i] if i < n - 1 else 10,
                      reference[i] - reference[i - 1] if i else 10)
        ids = np.flatnonzero(np.abs(angles - angle) < min(1.3, .39 * spacing))
        if not len(ids):
            continue
        p = minor[ids]
        baseline = float(np.min(p))
        amplitude = float(np.max(p) - baseline)
        if amplitude < .025:
            continue
        weights = np.maximum(p - baseline - .25 * amplitude, 0)
        if weights.sum() > 0:
            measured[i] = float(np.dot(angles[ids], weights) / weights.sum())
            detected[i] = True
    if detected.sum() < .65 * n:
        return None
    # Interpolate missing marks in the displacement, not in the nonuniform
    # scale itself.
    ids = np.flatnonzero(detected)
    measured[~detected] = reference[~detected] + np.interp(
        np.flatnonzero(~detected), ids, measured[ids] - reference[ids])
    if np.any(np.diff(measured) <= .4):
        return None
    major_count = 0
    for angle in measured[::step]:
        ids = np.flatnonzero(np.abs(angles - angle) < 1.4)
        if len(ids) and float(np.max(lc[ids])) > .025:
            major_count += 1
    if major_count < (6 if humidity else 5):
        return None
    smooth = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - 4), min(n, i + 5)
        smooth[i] = np.polynomial.polynomial.polyfit(
            np.arange(lo, hi) - i, measured[lo:hi], 2)[0]
    residual = float(np.sqrt(np.mean((measured - smooth) ** 2) +
                             np.mean(~detected)))
    if residual > 1.25:
        return None
    return tuple(float(v) for v in measured), major_count, residual


def _attempt(image, ellipse, model):
    origin, axes, degrees = ellipse
    rotation = _rotation(degrees)
    radii = np.asarray(axes, float) / (2 * .787)
    linear = rotation.dot(np.diag(180 / radii)).dot(rotation.T)
    translation = np.array([240., 240.]) - linear.dot(origin)
    normalized = cv2.warpAffine(
        image, np.column_stack((linear, translation)), (480, 480),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255))
    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    main = _hub(gray, (240., 240.), 9.9, 23.)
    if main is None:
        return None
    hc = np.asarray(model['humidity']['c'], float)
    expected = main + hc * 180
    small = _hub(gray, expected, 7.2, 21.)
    band = _small_band(normalized, main, expected)
    if band is not None and (small is None or np.linalg.norm(small - band) > 5):
        refined = _hub(gray, band, 6.3, 8.)
        small = (refined if refined is not None and
                 np.linalg.norm(refined - band) <= 3 else band)
    if small is None:
        return None
    displacement = small - main
    separation = float(np.linalg.norm(displacement))
    nominal = float(np.linalg.norm(hc) * 180)
    if nominal <= 0 or not .65 * nominal < separation < 1.22 * nominal:
        return None
    roll = float(math.degrees(math.atan2(-displacement[0], displacement[1])) -
                 math.degrees(math.atan2(-hc[0], hc[1])))
    if abs(roll) > 23:
        return None
    white = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 12)
    white = np.maximum(white, np.percentile(gray[100:380, 100:380], 80) * .85)
    dark = np.clip((white - gray) / np.maximum(white, 1), 0, 1)
    hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)
    dark *= np.where(hsv[:, :, 1] > 100, .20, 1).astype(np.float32)
    unit = 180 * np.clip(separation / nominal, .75, 1.08)
    # the printed rings: around the band centres (the main band is the normalised circle), roll of the bands
    ring_t = np.array([240., 240.])
    ring_h = band if band is not None else small
    d = ring_h - ring_t
    ring_roll = float(math.degrees(math.atan2(-d[0], d[1])) - math.degrees(math.atan2(-hc[0], hc[1])))
    if abs(ring_roll - roll) > 12:
        return None
    t = _measure(dark, ring_t, ring_roll, unit, model['temperature'])
    if t is None:
        return None
    h = _measure(dark, ring_h, ring_roll, unit, model['humidity'], True)
    if h is None:
        return None

    def seen_from(hub, centre, angles, radius):
        a = np.deg2rad(np.asarray(angles) + ring_roll)
        x, y = centre[0] + radius * np.sin(a) - hub[0], centre[1] - radius * np.cos(a) - hub[1]
        b = np.degrees(np.arctan2(x, -y)) - roll
        ref = np.asarray(angles, float)
        return tuple(float(v) for v in ref + (b - ref + 180) % 360 - 180)          # no wrap at +-180
    temps = seen_from(main, ring_t, t[0], .90 * unit)
    hums = seen_from(small, ring_h, h[0], .80 * model['humidity']['r'] * unit)
    if np.any(np.diff(temps) <= 0) or np.any(np.diff(hums) <= 0):
        return None
    original = np.linalg.solve(linear, main - translation)
    return ScaleFit(
        temps, hums, roll, tuple(float(v) for v in original),
        {'temperature': t[1], 'humidity': h[1]},
        {'temperature': t[2], 'humidity': h[2]},
        {'temperature': t[0], 'humidity': h[0], 'roll': ring_roll})


def measure_scales(img, model=DELI_9011):
    """Measure both tick combs in the reader's normalized coordinate frame."""
    if (not isinstance(img, np.ndarray) or img.dtype != np.uint8 or
            img.ndim != 3 or img.shape[2] != 3):
        raise ValueError("img must be a three-channel uint8 BGR array")
    if min(img.shape[:2]) < 40:
        return None
    for _, ellipse in _ellipse_candidates(img)[:4]:
        fit = _attempt(img, ellipse, model)
        if fit is not None:
            return fit
    return None


def measure_many(images, model=DELI_9011):
    """Median of the fits of several photos (e.g. frames from the station); None when fewer than half of
    them can be measured. majors: the fewest found, residual: the largest plus the spread between photos."""
    fits = [f for f in (measure_scales(img, model) for img in images) if f is not None]
    if not fits or len(fits) < 0.5 * len(images):
        return None

    def median(rows):
        return tuple(float(v) for v in np.median(np.asarray(rows, float), axis=0))
    spread = {k: float(np.median(np.std([getattr(f, k) for f in fits], axis=0))) for k in ('temperature', 'humidity')}
    return ScaleFit(median([f.temperature for f in fits]), median([f.humidity for f in fits]),
                    float(np.median([f.roll for f in fits])), median([f.centre for f in fits]),
                    {k: min(f.majors[k] for f in fits) for k in ('temperature', 'humidity')},
                    {k: max(f.residual[k] for f in fits) + spread[k] for k in ('temperature', 'humidity')},
                    {'temperature': median([f.ring['temperature'] for f in fits]),
                     'humidity': median([f.ring['humidity'] for f in fits]),
                     'roll': float(np.median([f.ring['roll'] for f in fits]))})


def load_scale(path, model=DELI_9011):
    """read_gauge model from a scale file written by tools/calibrate.py gauge (JSON: temperature, humidity tables)."""
    import json
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    t, h = tuple(float(v) for v in d['temperature']), tuple(float(v) for v in d['humidity'])
    if len(t) != 81 or len(h) != 51 or any(b <= a for a, b in zip(t, t[1:])) or any(b <= a for a, b in zip(h, h[1:])):
        raise ValueError('%s: 81 and 51 increasing tick angles expected' % path)
    return scale_model(ScaleFit(t, h, float(d.get('roll', 0.0)), (0.0, 0.0), {}, {}, {}), model)
