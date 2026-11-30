"""Synthetic electricity-meter pictures for the meter reader tests (test data only).

Drawn after the station's real screen (11-08 photos, test/data/meter): a 4:3 light blue TFT screen in
a black bezel, right-aligned black digits in a seven-segment style with thin strokes and small gaps
between the segments, a small square decimal point on the baseline, "kWh" below; on a cluttered
background, then a small rotation and perspective, blur, noise and brightness change.
"""
import math

import cv2
import numpy as np

SEGMENTS = {'0': 'abcdef', '1': 'bc', '2': 'abdeg', '3': 'abcdg', '4': 'bcfg', '5': 'acdfg', '6': 'acdefg',
            '7': 'abc', '8': 'abcdefg', '9': 'abcdfg'}


def draw_digit(img, ch, x, y, w, h, thick, colour):
    t, m, b = y, y + h / 2, y + h
    ends = {'a': ((x, t), (x + w, t)), 'b': ((x + w, t), (x + w, m)), 'c': ((x + w, m), (x + w, b)),
            'd': ((x, b), (x + w, b)), 'e': ((x, m), (x, b)), 'f': ((x, t), (x, m)), 'g': ((x, m), (x + w, m))}
    gap = thick * 1.2
    for s in SEGMENTS[ch]:
        (x1, y1), (x2, y2) = ends[s]
        length = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        p = [(x1 + ux * gap, y1 + uy * gap), (x2 - ux * gap, y2 - uy * gap)]
        cv2.line(img, tuple(int(round(v)) for v in p[0]), tuple(int(round(v)) for v in p[1]), colour, thick, cv2.LINE_AA)


def render(raw_text, rng, blank=False):
    """raw_text: what the screen shows, e.g. '235.1'. Returns (BGR image 480x640, screen box)."""
    H, W = 480, 640
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = rng.integers(40, 200, 3)
    for _ in range(int(rng.integers(6, 14))):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(20, 160)), y + int(rng.integers(20, 120))),
                      tuple(int(v) for v in rng.integers(0, 256, 3)), -1)
    sw = int(rng.integers(180, 330))
    sh = int(sw * rng.uniform(0.72, 0.78))
    sx, sy = int(rng.integers(80, W - sw - 80)), int(rng.integers(70, H - sh - 70))
    bezel = tuple(int(v) for v in rng.integers(20, 50, 3))
    cv2.rectangle(img, (sx - sw // 4, sy - sh // 5), (sx + sw + sw // 4, sy + sh + sh // 3), bezel, -1)
    screen = np.array([rng.integers(225, 250), rng.integers(200, 225), rng.integers(150, 190)], np.float32)
    shade = np.linspace(rng.uniform(0.92, 1.0), rng.uniform(0.92, 1.0), sh)[:, None, None]
    img[sy:sy + sh, sx:sx + sw] = np.clip(screen * shade, 0, 255).astype(np.uint8)
    ink = tuple(int(v) for v in rng.integers(10, 45, 3))
    if not blank:
        digits = raw_text.replace('.', '')
        n = len(digits)
        dh = min(0.38 * sh, 0.86 * sw / n / 0.82)
        pitch, w = 0.82 * dh, 0.62 * dh                 # as measured on the photos
        thick = max(1, int(round(0.045 * dh)))
        right, top = sx + 0.94 * sw, sy + 0.14 * sh
        point_after = raw_text.index('.') - 1 if '.' in raw_text else None
        for i, c in enumerate(digits):
            x = right - (n - i) * pitch + (pitch - w)
            draw_digit(img, c, x, top, w, dh, thick, ink)
            if i == point_after:
                side = max(3, int(round(0.07 * dh)))
                clear = pitch - w - thick                       # between the strokes; the point about in the middle
                px = int(round(x + w + thick / 2 + (clear - side) * rng.uniform(0.35, 0.65)))
                py = int(round(top + dh))
                cv2.rectangle(img, (px, py - side + 1), (px + side - 1, py), ink, -1)
        scale = cv2.getFontScaleFromHeight(cv2.FONT_HERSHEY_SIMPLEX, max(6, int(0.4 * dh)), max(1, thick))
        (tw, th), _ = cv2.getTextSize('kWh', cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thick))
        cv2.putText(img, 'kWh', (int(right - tw), int(top + dh + 0.23 * dh + th)), cv2.FONT_HERSHEY_SIMPLEX, scale, ink,
                    max(1, thick), cv2.LINE_AA)
    corners = np.float32([[sx, sy], [sx + sw, sy], [sx + sw, sy + sh], [sx, sy + sh]])
    centre = np.float32([W / 2, H / 2])
    angle = math.radians(rng.uniform(-3, 3))
    rot = np.float32([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    moved = (corners - centre) @ rot.T + centre + rng.uniform(-0.03, 0.03, (4, 2)).astype(np.float32) * sw
    M = cv2.getPerspectiveTransform(corners, moved.astype(np.float32))
    img = cv2.warpPerspective(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    box = (int(moved[:, 0].min()), int(moved[:, 1].min()), int(moved[:, 0].max()) + 1, int(moved[:, 1].max()) + 1)
    sigma = rng.uniform(0, 1.0)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = img.astype(np.float32) * rng.uniform(0.8, 1.15) + rng.normal(0, rng.uniform(0, 5), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), box


def random_reading(rng):
    """(raw text as displayed, normalised text): 1-4 digits without leading zeros, one decimal place
    most of the time (the screen showed '123.4', the rules' example is '235.1kWh')."""
    n = int(rng.integers(1, 5))
    digits = str(int(rng.integers(1, 10))) + ''.join(str(int(v)) for v in rng.integers(0, 10, n - 1))
    if rng.random() < 0.8:
        frac = str(int(rng.integers(0, 10)))
        return digits + '.' + frac, digits + '.' + frac
    return digits, digits
