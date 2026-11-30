"""Bin areas with the lid open or closed, as a station's bin area (point params 'bins') shows them.

Made from the eight bins of the two rules photos (p11; test/data/bins/, index.json says which bin and
whether it is open). Closed: a black lid sits on the coloured body. Open: the lid is flipped back
behind the bin (hidden), the rim of the body colour and the inside of the bin are seen. render()
recolours a bin to another bin colour (grey 'other', blue 'recyclable', green 'kitchen', red
'hazardous'), scales, turns and tilts it, shifts it inside the area and changes the light.
"""
import json
import os

import cv2
import numpy as np

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'bins')
HUES = {'recyclable': 112, 'kitchen': 62, 'hazardous': 177}       # OpenCV hue of the bodies


def _read(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def load():
    """key -> (BGR crop, open, bin)."""
    with open(os.path.join(DIR, 'index.json'), encoding='utf-8') as f:
        index = json.load(f)
    return {k: (_read(os.path.join(DIR, k + '.png')), v['open'], v['bin']) for k, v in sorted(index.items())}


def recolour(img, src, dst):
    """Paint the body (and rim) of bin colour src in bin colour dst; the black lid, white label and the
    background stay. Grey bodies (src 'other') are recognised by brightness, coloured ones by saturation."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    body = (s < 45) & (v > 95) & (v < 205) if src == 'other' else (s > 70) & (v > 40)
    if dst == src:
        return img.copy()
    if dst == 'other':
        s[body] *= 0.08
        v[body] = np.clip(v[body] * 0.6 + 75, 0, 235)
    else:
        h[body] = HUES[dst]
        if src == 'other':
            s[body], v[body] = 175, np.clip(v[body] * 1.05, 0, 255)
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def _mat(h, w, rng):
    base = rng.uniform(18, 60)
    g = np.full((h, w), base, np.float32) + rng.normal(0, 3, (h, w))
    for _ in range(int(rng.integers(0, 6))):
        p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.line(g, p, (int(p[0] + rng.normal(0, w / 3)), int(p[1] + rng.normal(0, h / 3))), float(base + rng.uniform(-10, 30)), 1)
    return np.dstack([g] * 3)


def render(key, rng, dst=None, crops=None):
    """One bin area: (BGR image, open, bin colour); grey bins stay grey."""
    crops = crops or load()
    img, is_open, src = crops[key]
    dst = 'other' if src == 'other' else (dst or src)          # a grey body cannot be painted convincingly
    img = recolour(img, src, dst).astype(np.float32)
    H, W = img.shape[:2]
    cut = (rng.uniform(0, 0.06, 4) * [W, H, W, H]).astype(int)                 # area a little off the bin
    img = img[cut[1]:H - cut[3], cut[0]:W - cut[2]]
    H, W = img.shape[:2]
    pad = (rng.uniform(0, 0.12, 4) * [W, H, W, H]).astype(int)
    canvas = _mat(H + pad[1] + pad[3], W + pad[0] + pad[2], rng)
    canvas[pad[1]:pad[1] + H, pad[0]:pad[0] + W] = img
    h0, w0 = canvas.shape[:2]
    src_q = np.float32([[0, 0], [w0, 0], [w0, h0], [0, h0]])
    dst_q = (src_q + rng.uniform(-0.04, 0.04, (4, 2)) * [w0, h0]).astype(np.float32)
    M = cv2.getPerspectiveTransform(src_q, dst_q)
    a = np.deg2rad(rng.uniform(-4, 4))
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    canvas = cv2.warpPerspective(canvas, R.dot(M), (w0, h0), borderMode=cv2.BORDER_REPLICATE)
    width = rng.uniform(48, 170)
    canvas = cv2.resize(canvas, (int(width), max(8, int(width * h0 / w0))), interpolation=cv2.INTER_AREA)
    canvas = canvas * rng.uniform(0.6, 1.3) + rng.uniform(-15, 15)
    canvas = 255 * (np.clip(canvas, 0, 255) / 255) ** rng.uniform(0.8, 1.25)
    canvas = canvas * (1 + rng.uniform(-0.06, 0.06, 3))
    if rng.random() < 0.4:
        canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(0.3, 1.2))
    out = np.clip(canvas + rng.normal(0, rng.uniform(1, 5), canvas.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        out = cv2.imdecode(cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 96))])[1], cv2.IMREAD_COLOR)
    return out, is_open, dst


def no_bin(rng):
    """An area without a bin: bare mat, mat with tape, or a white card on the mat."""
    w, h = int(rng.uniform(50, 160)), int(rng.uniform(60, 190))
    img = _mat(h, w, rng)
    kind = int(rng.integers(3))
    if kind == 1:
        y = int(rng.uniform(0.2, 0.8) * h)
        img[y:y + max(3, h // 12)] = rng.uniform(180, 240)
    elif kind == 2:
        x, y = int(rng.uniform(0.1, 0.5) * w), int(rng.uniform(0.2, 0.6) * h)
        img[y:y + h // 4, x:x + w // 3] = rng.uniform(200, 245)
    return np.clip(img, 0, 255).astype(np.uint8)
