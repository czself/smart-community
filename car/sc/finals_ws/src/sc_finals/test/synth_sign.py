"""Synthetic pictures for the 禁止直行 sign detector tests (test data only).

no_straight: red ring, white disc, black straight-ahead arrow, red slash from upper left
to lower right (GB 5768). ring: red ring around a white disc and nothing inside.
Distractors: solid red disc, red box (hazardous-waste bin), orange-red flame blob,
blue 直行 sign (white arrow on blue). Everything is pasted with a small squeeze /
rotation onto a cluttered background, then blurred, noised and re-lit.
"""
import cv2
import numpy as np

RED, WHITE, BLACK, BLUE = (35, 30, 205), (240, 240, 240), (25, 25, 25), (180, 90, 20)


def arrow(img, c, r, colour):
    cx, cy = c
    cv2.line(img, (cx, int(cy + 0.5 * r)), (cx, int(cy - 0.15 * r)), colour, max(2, int(0.17 * r)))
    head = np.array([(cx, cy - 0.62 * r), (cx - 0.32 * r, cy - 0.15 * r), (cx + 0.32 * r, cy - 0.15 * r)], np.int32)
    cv2.fillConvexPoly(img, head, colour)


def patch(kind, r):
    size = 2 * r + 6
    p = np.zeros((size, size, 3), np.uint8)
    m = np.zeros((size, size), np.uint8)
    c = (size // 2, size // 2)
    if kind in ('no_straight', 'ring'):
        cv2.circle(p, c, r, RED, -1, cv2.LINE_AA)
        cv2.circle(p, c, int(r * 0.78), WHITE, -1, cv2.LINE_AA)
        if kind == 'no_straight':
            arrow(p, c, r, BLACK)
            d = int(0.55 * r)
            cv2.line(p, (c[0] - d, c[1] - d), (c[0] + d, c[1] + d), RED, max(2, int(0.14 * r)), cv2.LINE_AA)
        cv2.circle(m, c, r, 255, -1)
    elif kind == 'red_disc':
        cv2.circle(p, c, r, RED, -1, cv2.LINE_AA)
        cv2.circle(m, c, r, 255, -1)
    elif kind == 'blue_arrow':
        cv2.circle(p, c, r, BLUE, -1, cv2.LINE_AA)
        arrow(p, c, r, WHITE)
        cv2.circle(m, c, r, 255, -1)
    elif kind == 'red_bin':
        cv2.rectangle(p, (c[0] - int(0.7 * r), c[1] - r), (c[0] + int(0.7 * r), c[1] + r), RED, -1)
        cv2.rectangle(p, (c[0] - int(0.4 * r), c[1] - int(0.3 * r)), (c[0] + int(0.4 * r), c[1] + int(0.3 * r)), WHITE, -1)
        cv2.rectangle(m, (c[0] - int(0.7 * r), c[1] - r), (c[0] + int(0.7 * r), c[1] + r), 255, -1)
    elif kind == 'flame':
        pts = np.array([(c[0], c[1] - r), (c[0] + int(0.6 * r), c[1] + int(0.2 * r)), (c[0] + int(0.4 * r), c[1] + r),
                        (c[0] - int(0.4 * r), c[1] + r), (c[0] - int(0.6 * r), c[1] + int(0.2 * r))], np.int32)
        cv2.fillPoly(p, [pts], (20, 90, 235))
        cv2.circle(p, (c[0], c[1] + int(0.4 * r)), int(0.35 * r), (40, 200, 250), -1)
        cv2.fillPoly(m, [pts], 255)
    return p, m


def render(kind, rng, distractors=2, size=(640, 480), radius=(18, 70)):
    """Returns (BGR image of `size` (width, height), box of the main object). `radius`: range of the main
    object's radius, in pixels of this picture. Clutter, distractors and blur scale with the width
    (f = width / 640): a larger size is the same kind of scene seen by a camera with more pixels.
    The defaults give the same 640 x 480 pictures as before these parameters existed."""
    W, H = size
    f = W / 640
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = rng.integers(50, 210, 3)
    for _ in range(int(rng.integers(5, 12))):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(round(20 * f), round(150 * f))),
                                    y + int(rng.integers(round(20 * f), round(120 * f)))),
                      tuple(int(v) for v in rng.integers(0, 256, 3)), -1)
    kinds = [kind] + [str(rng.choice(['red_disc', 'red_bin', 'flame', 'blue_arrow'])) for _ in range(distractors)]
    taken, box = [], None
    for i, k in enumerate(kinds):
        r = int(rng.integers(*radius)) if i == 0 else int(rng.integers(round(12 * f), round(45 * f)))
        p, m = patch(k, r)
        sx, ang = rng.uniform(0.75, 1.0), rng.uniform(-8, 8)
        A = cv2.getRotationMatrix2D((p.shape[1] / 2, p.shape[0] / 2), ang, 1.0)
        A[0] *= sx
        size = p.shape[0]
        p, m = cv2.warpAffine(p, A, (size, size)), cv2.warpAffine(m, A, (size, size))
        for _ in range(50):                                     # keep the objects apart
            x, y = int(rng.integers(0, W - size)), int(rng.integers(0, H - size))
            if all(x + size < a or a + s < x or y + size < b or b + s < y for a, b, s in taken):
                break
        taken.append((x, y, size))
        roi = img[y:y + size, x:x + size]
        roi[m > 127] = p[m > 127]
        if i == 0:
            ys, xs = np.nonzero(m > 127)
            box = (x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1)
    sigma = rng.uniform(0, 1.0)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma * f)
    img = img.astype(np.float32) * rng.uniform(0.75, 1.2) + rng.normal(0, rng.uniform(0, 5), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), box
