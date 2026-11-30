"""Synthetic bin-front crops with one garbage sticker for the classifier tests (test data only).

The sticker is one of the 24 reference pictures (data/garbage/<name>.png, from the rules
p12) printed with a white paper border and stuck on a grey / blue / green / red plastic
bin front, often below a white printed bin symbol; then perspective, rotation, uneven
light, blur, noise and JPEG compression. `empty=True` gives a bin front without sticker.
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(HERE, '..', 'data', 'garbage')
BIN_BGR = [(128, 128, 125), (190, 95, 25), (60, 150, 45), (45, 45, 195)]


def load_refs(ref_dir=REF_DIR):
    refs = {}
    for f in sorted(os.listdir(ref_dir)):
        if f.endswith('.png'):
            refs[f[:-4]] = cv2.imdecode(np.fromfile(os.path.join(ref_dir, f), np.uint8), cv2.IMREAD_COLOR)
    return refs


def bin_front(w, h, rng):
    base = np.array(BIN_BGR[int(rng.integers(0, 4))], np.float32) * rng.uniform(0.8, 1.15)
    shade = 0.8 + 0.35 * np.sin(np.linspace(0, np.pi, w))[None, :, None] * rng.uniform(0.6, 1.0)
    img = np.clip(np.ones((h, w, 3), np.float32) * base * shade, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:                                   # printed bin symbol, white
        cx, cy, s = int(w * rng.uniform(0.3, 0.7)), int(h * rng.uniform(0.08, 0.25)), int(min(w, h) * rng.uniform(0.08, 0.16))
        pts = np.array([(cx, cy - s), (cx + s, cy + s), (cx - s, cy + s)], np.int32)
        cv2.polylines(img, [pts], True, (235, 235, 235), max(2, s // 4), cv2.LINE_AA)
    return img


def render(name, rng, refs, empty=False):
    """Returns (BGR crop, sticker box (x1, y1, x2, y2) or None)."""
    sw = int(rng.integers(50, 131))
    ref = refs[name] if not empty else None
    sh = int(sw * (ref.shape[0] / ref.shape[1] if ref is not None else 1.0))
    W, H = int(sw * rng.uniform(1.5, 2.6)), int(sh * rng.uniform(1.6, 2.6))
    img = bin_front(W, H, rng)
    if empty:
        box = None
    else:
        border = max(2, int(sw * rng.uniform(0.03, 0.07)))
        sticker = cv2.copyMakeBorder(cv2.resize(ref, (sw, sh), interpolation=cv2.INTER_AREA),
                                     border, border, border, border, cv2.BORDER_CONSTANT, value=(245, 245, 245))
        th, tw = sticker.shape[:2]
        x0, y0 = int(rng.integers(2, max(3, W - tw - 2))), int(rng.integers(int(H * 0.25), max(int(H * 0.25) + 1, H - th - 2)))
        src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
        ang = np.radians(rng.uniform(-10, 10))
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        dst = (src - [tw / 2, th / 2]) @ rot.T + [x0 + tw / 2, y0 + th / 2] + rng.uniform(-0.08, 0.08, (4, 2)) * [tw, th]
        P = cv2.getPerspectiveTransform(src, np.float32(dst))
        warped = cv2.warpPerspective(sticker, P, (W, H))
        mask = cv2.warpPerspective(np.full((th, tw), 255, np.uint8), P, (W, H)) > 127
        img[mask] = warped[mask]
        ys, xs = np.nonzero(mask)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    light = np.linspace(rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.25), W)[None, :, None]
    img = img.astype(np.float32) * light * rng.uniform(0.8, 1.1)
    sigma = rng.uniform(0, 1.5)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = np.clip(img + rng.normal(0, rng.uniform(0, 6), img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 96))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), box
