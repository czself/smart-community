"""Synthetic building facades with fire-hazard stickers for the flame counter tests (test data only).

Like the photo of 锦绣大厦 in the rules (p13): a light grey slatted facade with rows of dark
window slots and a white name plate on top, flame stickers = white square paper with a red
outer flame, orange middle and yellow core (see data/flame/). Decoys on the facade: plain red /
orange labels and blank white labels. Outside the facade (not to be counted): the edge of a
neighbouring building with its own flames and a red car. Then perspective, blur, noise, light.
"""
import cv2
import numpy as np


def flame_sticker(s, rng):
    """White square sticker of side s with a layered flame (BGR) and its mask."""
    img = np.full((s, s, 3), int(rng.integers(232, 252)), np.uint8)
    c = s / 2.0

    def flame(scale, colour, dy):
        k = scale * s
        pts = [(c, c + dy - 0.42 * k), (c + 0.12 * k, c + dy - 0.18 * k), (c + 0.30 * k, c + dy - 0.30 * k),
               (c + 0.34 * k, c + dy + 0.05 * k), (c + 0.22 * k, c + dy + 0.34 * k), (c - 0.22 * k, c + dy + 0.34 * k),
               (c - 0.34 * k, c + dy + 0.05 * k), (c - 0.24 * k, c + dy - 0.22 * k), (c - 0.10 * k, c + dy - 0.10 * k)]
        cv2.fillPoly(img, [np.int32(np.round(pts))], colour, cv2.LINE_AA)
    flame(0.85, (30, 40, int(rng.integers(190, 230))), 0.0)
    flame(0.58, (20, int(rng.integers(110, 150)), 245), 0.08 * s)
    flame(0.30, (40, int(rng.integers(200, 235)), 250), 0.18 * s)
    return img


def facade(img, x1, y1, x2, y2, rng, plate=True):
    g = int(rng.integers(190, 225))
    cv2.rectangle(img, (x1, y1), (x2, y2), (g, g, g - 4), -1)
    w, h = x2 - x1, y2 - y1
    step = int(rng.integers(26, 40))
    for y in range(y1 + 40, y2 - 10, step):                      # slats and window slots
        cv2.line(img, (x1, y), (x2, y), (g - 45, g - 45, g - 45), 2)
        for x in range(x1 + 8, x2 - 20, int(rng.integers(22, 34))):
            cv2.rectangle(img, (x, y + 4), (x + 12, y + 9), (60, 60, 60), -1)
    if plate:
        pw = int(w * 0.6)
        px = x1 + (w - pw) // 2
        cv2.rectangle(img, (px, y1 + 4), (px + pw, y1 + 34), (245, 245, 245), -1)
        for k in range(4):
            cx = px + int(pw * (k + 0.5) / 4)
            cv2.rectangle(img, (cx - 9, y1 + 10), (cx + 9, y1 + 28), (20, 20, 20), 2)


def free(box, taken, gap=6):
    return all(box[2] + gap < b[0] or b[2] + gap < box[0] or box[3] + gap < b[1] or b[3] + gap < box[1] for b in taken)


def render(n_flames, rng, decoys=True):
    """Returns (BGR image 640x480, list of flame boxes on the main building, roi = main building box)."""
    W, H = 640, 480
    img = np.full((H, W, 3), int(rng.integers(18, 45)), np.uint8)
    cv2.line(img, (0, int(H * 0.9)), (W, int(H * 0.88)), (220, 220, 220), 5)
    bw, bh = int(rng.integers(190, 300)), int(rng.integers(300, 440))
    x1 = int((W - bw) / 2 + rng.integers(-60, 61))
    y1 = int(rng.integers(5, max(6, H - bh - 5)))
    roi = (x1, y1, x1 + bw, y1 + bh)
    facade(img, *roi, rng)
    if rng.random() < 0.7:                                      # neighbour at the edge, with a flame
        left = rng.random() < 0.5
        nx1, nx2 = (0, max(10, x1 - 40)) if left else (min(W - 10, x1 + bw + 40), W)
        if nx2 - nx1 > 40:
            facade(img, nx1, y1 + 10, nx2, min(H - 1, y1 + bh), rng, plate=False)
            s = 34
            fx = nx1 + 5 if left else nx1 + 6
            if fx + s < nx2:
                img[y1 + 80:y1 + 80 + s, fx:fx + s] = flame_sticker(s, rng)
    if rng.random() < 0.5:                                      # red car below / beside
        cx = int(rng.integers(0, W - 120))
        cv2.rectangle(img, (cx, H - 70), (cx + 110, H - 20), (40, 40, 200), -1)
    taken, boxes = [(x1, y1, x1 + bw, y1 + 40)], []
    for i in range(n_flames + (int(rng.integers(1, 4)) if decoys else 0)):
        s = int(rng.integers(24, 56))
        for _ in range(60):
            bx, by = int(rng.integers(x1 + 4, x1 + bw - s - 4)), int(rng.integers(y1 + 44, y1 + bh - s - 4))
            if free((bx, by, bx + s, by + s), taken):
                break
        else:
            continue
        taken.append((bx, by, bx + s, by + s))
        if i < n_flames:
            img[by:by + s, bx:bx + s] = flame_sticker(s, rng)
            boxes.append((bx, by, bx + s, by + s))
        elif rng.random() < 0.5:                               # plain red / orange label
            cv2.rectangle(img, (bx, by), (bx + s, by + s), (30, int(rng.integers(30, 140)), 220), -1)
        else:                                                   # blank white label
            cv2.rectangle(img, (bx, by), (bx + s, by + int(s * 0.7)), (245, 245, 245), -1)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    P = cv2.getPerspectiveTransform(src, np.float32(src + rng.uniform(-0.02, 0.02, (4, 2)) * [W, H]))
    img = cv2.warpPerspective(img, P, (W, H), borderMode=cv2.BORDER_REPLICATE)

    def warp_box(b):
        p = cv2.perspectiveTransform(np.float32([[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]]), P)[0]
        return (int(p[:, 0].min()), int(p[:, 1].min()), int(np.ceil(p[:, 0].max())), int(np.ceil(p[:, 1].max())))
    sigma = rng.uniform(0, 1.2)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = img.astype(np.float32) * rng.uniform(0.75, 1.15) + rng.normal(0, rng.uniform(0, 5), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), [warp_box(b) for b in boxes], warp_box(roi)
