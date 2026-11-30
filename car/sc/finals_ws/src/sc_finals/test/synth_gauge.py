"""Synthetic 得力 No.9011 thermo-hygrometer pictures for the gauge reader tests (test data only).

Geometry measured on the photo in the rules (p15) and turned into the dial's own frame, in units of the face radius R, angles in
degrees clockwise from 12 o'clock, y down: temperature -30..50 degC from -120 to +113.6 around
the face centre, ticks outside the colour band; humidity 0..100 %RH from +43.2 to +313 (non-linear, HUM_TABLE) on a
sub-dial centred 0.46 R below the face centre, radius 0.41 R, with 'No.9011' printed above
and '%RH' below its needle hub. The whole picture is then rotated (+-8 deg),
slightly put in perspective, blurred, noised, re-lit and given a glare spot.
"""
import math

import cv2
import numpy as np

TEMP_TABLE = (
    -119.74, -117.14, -114.34, -111.74, -108.74, -106.14, -103.14, -100.34, -97.54, -94.94, -92.14, -89.54,
    -86.74, -83.94, -81.14, -78.34, -75.54, -72.74, -69.94, -67.14, -64.54, -61.54, -58.74, -55.74, -52.74,
    -49.54, -46.54, -43.54, -40.54, -37.54, -34.74, -31.74, -28.74, -25.74, -22.74, -19.54, -16.54, -13.54,
    -10.54, -7.54, -4.54, -1.54, 1.66, 4.86, 8.06, 11.26, 14.46, 17.46, 20.66, 23.66, 26.66, 29.66, 32.66,
    35.86, 38.86, 42.06, 45.26, 48.26, 51.46, 54.46, 57.46, 60.46, 63.46, 66.46, 69.66, 72.86, 76.06, 79.06,
    82.26, 85.26, 88.26, 91.26, 94.26, 97.46, 100.66, 103.66, 106.86, 110.06, 113.26, 116.26, 119.26)  # angle of every 1 degC tick (from the rules photo)
TEMP = dict(lo=-30.0, hi=50.0, a0=-119.74, a1=119.26, c=(0.0, 0.0), r=1.0, table=TEMP_TABLE)
HUM_TABLE = (
    46.26, 52.86, 60.26, 67.56, 74.86, 82.06, 88.56, 94.86, 101.26, 107.86, 113.06, 119.06, 125.06, 131.06,
    136.86, 142.86, 148.56, 154.26, 160.26, 166.06, 171.86, 177.56, 182.86, 189.06, 194.86, 200.26, 205.56,
    211.26, 217.06, 222.56, 227.86, 233.26, 238.56, 244.06, 249.26, 254.56, 259.56, 264.86, 270.06, 275.26,
    280.26, 284.56, 288.56, 292.86, 296.86, 300.86, 303.86, 306.86, 309.86, 313.06, 316.06)  # angle of every 2-percent tick (the humidity scale is not linear)
HUM = dict(lo=0.0, hi=100.0, a0=46.26, a1=316.06, c=(0.0, 0.46), r=0.41, table=HUM_TABLE)


def ang(scale, v):
    if scale.get('table'):
        return float(np.interp(v, np.linspace(scale['lo'], scale['hi'], len(scale['table'])), scale['table']))
    return scale['a0'] + (v - scale['lo']) / (scale['hi'] - scale['lo']) * (scale['a1'] - scale['a0'])


def pt(c, R, centre, r, a_deg):
    a = math.radians(a_deg)
    return (c[0] + R * (centre[0] + r * math.sin(a)), c[1] + R * (centre[1] - r * math.cos(a)))


def ip(p, s=16):
    return (int(round(p[0] * s)), int(round(p[1] * s)))


def arc(img, c, R, scale, v0, v1, r0, r1, colour):
    a0, a1 = ang(scale, v0), ang(scale, v1)
    r0, r1 = r0 * scale['r'], r1 * scale['r']                     # band radii relative to this dial
    pts = [pt(c, R, scale['c'], r1, a0 + (a1 - a0) * k / 40) for k in range(41)]
    pts += [pt(c, R, scale['c'], r0, a1 - (a1 - a0) * k / 40) for k in range(41)]
    cv2.fillPoly(img, [np.array([ip(p) for p in pts])], colour, cv2.LINE_AA, 4)


def dial(img, c, R, scale, step_minor, step_major, r_tick, label_r, font):
    v = scale['lo']
    while v <= scale['hi'] + 1e-6:
        major = abs((v - scale['lo']) % step_major) < 1e-6
        a = ang(scale, v)
        p0 = pt(c, R, scale['c'], r_tick, a)
        p1 = pt(c, R, scale['c'], r_tick - (0.12 if major else 0.06) * scale['r'], a)
        cv2.line(img, ip(p0), ip(p1), (30, 30, 30), max(1, int(R * (0.012 if major else 0.006))), cv2.LINE_AA, 4)
        if major:
            q = pt(c, R, scale['c'], label_r, a)
            text = '%d' % v
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
            cv2.putText(img, text, (int(q[0] - tw / 2), int(q[1] + th / 2)), cv2.FONT_HERSHEY_SIMPLEX, font,
                        (40, 40, 40), max(1, int(font * 2)), cv2.LINE_AA)
        v += step_minor


def needle(img, c, R, scale, v, length, tail, width, hub):
    a = ang(scale, v)
    tip, back = pt(c, R, scale['c'], length, a), pt(c, R, scale['c'], -tail, a)
    cv2.line(img, ip(back), ip(tip), (20, 20, 20), max(2, int(R * width)), cv2.LINE_AA, 4)
    cv2.circle(img, ip(pt(c, R, scale['c'], 0, 0)), int(R * hub * 16), (15, 15, 15), -1, cv2.LINE_AA, 4)
    return tip


def render(temp, hum, rng, size=(640, 480)):
    """Returns (BGR image, truth dict with temperature, humidity, centre, radius after warping)."""
    W, H = size
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = rng.integers(60, 200, 3)
    for _ in range(int(rng.integers(3, 9))):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(30, 200)), y + int(rng.integers(30, 150))),
                      tuple(int(v) for v in rng.integers(0, 256, 3)), -1)
    R = float(rng.uniform(80, 165))
    c = (W / 2 + rng.uniform(-W / 2 + R * 1.2, W / 2 - R * 1.2), H / 2 + rng.uniform(-max(0, H / 2 - R * 1.2), max(0, H / 2 - R * 1.2)))
    # the rim stands in front of the face: seen at an angle its centre is off the needle pivot (12 px of 285 on
    # the rules photo), so the rim is drawn shifted by up to 0.05 R
    k = rng.uniform(0, 0.05) * R
    t = rng.uniform(0, 2 * np.pi)
    rim = (c[0] + k * math.cos(t), c[1] + k * math.sin(t))
    cv2.circle(img, ip(rim), int(R * 1.10 * 16), (175, 178, 182), -1, cv2.LINE_AA, 4)        # chrome ring
    cv2.circle(img, ip(rim), int(R * 1.05 * 16), (215, 218, 222), -1, cv2.LINE_AA, 4)
    face = int(rng.integers(232, 250))
    cv2.circle(img, ip(c), int(R * 16), (face, face, face - 3), -1, cv2.LINE_AA, 4)
    arc(img, c, R, TEMP, -30, 15, 0.74, 0.83, (200, 110, 30))
    arc(img, c, R, TEMP, 15, 26, 0.74, 0.83, (90, 160, 40))
    arc(img, c, R, TEMP, 26, 50, 0.74, 0.83, (50, 50, 210))
    arc(img, c, R, HUM, 0, 35, 0.88, 1.0, (50, 50, 210))
    arc(img, c, R, HUM, 35, 75, 0.88, 1.0, (90, 160, 40))
    arc(img, c, R, HUM, 75, 100, 0.88, 1.0, (200, 110, 30))
    dial(img, c, R, TEMP, 1, 10, 0.96, 0.63, R / 190)
    dial(img, c, R, HUM, 2, 10, 0.41 * 0.86, 0.41 * 0.66, R / 330)
    for text, dy in (('No.9011', 0.30), ('%RH', 0.60)):                              # print near the hub
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, R / 300, 1)
        cv2.putText(img, text, (int(c[0] - tw / 2), int(c[1] + dy * R)), cv2.FONT_HERSHEY_SIMPLEX, R / 300,
                    (35, 35, 35), max(1, int(R / 160)), cv2.LINE_AA)
    cv2.putText(img, 'deli', (int(c[0] - 0.22 * R), int(c[1] - 0.25 * R)), cv2.FONT_HERSHEY_SIMPLEX, R / 160,
                (30, 30, 30), max(1, int(R / 70)), cv2.LINE_AA)
    needle(img, c, R, HUM, hum, 0.30, 0.07, 0.012, 0.04)
    needle(img, c, R, TEMP, temp, 0.93, 0.12, 0.02, 0.055)
    # in-plane rotation + mild perspective
    rot = rng.uniform(-8, 8)
    M = cv2.getRotationMatrix2D(c, rot, 1.0)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    jit = rng.uniform(-0.035, 0.035, (4, 2)) * [W, H]
    P = cv2.getPerspectiveTransform(src, np.float32(src + jit)) @ np.vstack([M, [0, 0, 1]])
    img = cv2.warpPerspective(img, P, (W, H), borderMode=cv2.BORDER_REPLICATE)
    cw = cv2.perspectiveTransform(np.float32([[c]]), P)[0, 0]
    if rng.random() < 0.5:                                                              # glare
        g = np.zeros((H, W), np.float32)
        cv2.ellipse(g, ip(cw + rng.uniform(-0.6, 0.6, 2) * R), (int(R * 0.3 * 16), int(R * 0.12 * 16)),
                    float(rng.uniform(0, 180)), 0, 360, 1.0, -1, cv2.LINE_AA, 4)
        g = cv2.GaussianBlur(g, (0, 0), R * 0.08) * rng.uniform(0.3, 0.7)
        img = (img * (1 - g[..., None]) + 255 * g[..., None]).astype(np.uint8)
    sigma = rng.uniform(0, 1.2)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = img.astype(np.float32) * rng.uniform(0.75, 1.15) + rng.normal(0, rng.uniform(0, 5), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), {'temperature': temp, 'humidity': hum,
                                                    'centre': (float(cw[0]), float(cw[1])), 'radius': R}
