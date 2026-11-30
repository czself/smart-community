"""Colour and geometric detection of circular prohibitory signs (禁止直行 / plain red ring).

Ring detector written by gpt-6-astra via /ds; core-colour check relaxed by Claude for small signs; pictures wider
than WORK_WIDTH scaled down first (Claude 2026-11-09). Near signs found by their stand, green base and yellow
pole, on the car's photos (Claude 2026-11-14): the ring detector found none of them.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Sign:
    kind: str
    box: tuple
    score: float


def _overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    intersection *= max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union else 0.0


# The pixel limits of _find_signs (ellipse 18-210 px, core >= 100 px, 3 x 3 kernels) were tuned on
# 640 x 480 pictures (test/synth_sign.py). Wider pictures are scaled down to this width first, so the
# limits stay the same distances whatever the camera's resolution: with the Dabai's 86 deg view the
# 30 cm sign face is 18-210 px wide at 640 from about 5.7 m to 0.5 m. Without the scaling a sign
# nearer than about 1.5 m was lost at 1920 wide, and nearer than about 1 m at 1280 (test_noentry.py).
WORK_WIDTH = 640


def find_signs(img):
    """Return distinct 禁止直行 signs and plain red rings, ordered by confidence; boxes in pixels of `img`.

    Two ways (Claude 2026-11-14): the red ring with the arrow and slash (_ring_signs, signs farther than about
    1.5 m), and the sign's stand (_stand_signs, signs nearer than that, whose ring is cut off by the top of the
    picture). A ring on a stand's pole is the same sign: only the stand's box is kept."""
    if (not isinstance(img, np.ndarray) or img.dtype != np.uint8
            or img.ndim != 3 or img.shape[2] != 3):
        raise ValueError("img must be a three-channel uint8 BGR array")
    height, width = img.shape[:2]
    if height < 8 or width < 8:
        return []
    stands = _stand_signs(img)
    signs = list(stands)
    for sign in _ring_signs(img):
        cx, cy = (sign.box[0] + sign.box[2]) / 2, (sign.box[1] + sign.box[3]) / 2
        same = [s for s in stands if s.box[0] <= cx <= s.box[2] and s.box[1] <= cy <= s.box[3]]
        if same:
            same[0].score = max(same[0].score, sign.score)
        else:
            signs.append(sign)
    signs.sort(key=lambda sign: sign.score, reverse=True)
    return signs


# The stand of the sign on the car's photos (test/data/noentry_real, 2026-11-13/14): a light green four-legged
# base on the floor (HSV hue about 56, saturation 150, value 155-215), wider than high, and a thin yellow pole (hue
# 22-26, saturation over 200) standing up from its middle to the sign face, whose red is pinkish (hue 0/178) or
# orange-red (hue 8). At the junction the sign is 0.45-0.6 m away: the base is 0.15-0.25 of the picture's width and
# in its lower half. Bases narrower than STAND_MIN_WIDTH (about 1.5 m away) are left to the ring detector, so the
# same sign far off at another station is not taken for a near one. The beige wall is hue 15-20 at saturation
# 70-85: the pole needs saturation >= 110. In 640-wide pictures the pole is 8-13 px wide, the base 80-170 px.
STAND_WIDTH = 640
STAND_MIN_WIDTH = 0.07


def _stand_signs(img):
    height, width = img.shape[:2]
    if width > STAND_WIDTH:
        small_h = max(8, round(height * STAND_WIDTH / width))
        small = cv2.resize(img, (STAND_WIDTH, small_h), interpolation=cv2.INTER_AREA)
    else:
        small = img
    sh, sw = small.shape[:2]
    fx, fy = width / sw, height / sh
    hue, sat, val = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    green = ((hue >= 38) & (hue <= 80) & (sat >= 70) & (val >= 90)).astype(np.uint8)
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    yellow = (hue >= 17) & (hue <= 34) & (sat >= 110) & (val >= 70)
    red = ((hue <= 11) | (hue >= 160)) & (sat >= 70) & (val >= 70)
    count, _, stats, _ = cv2.connectedComponentsWithStats(green)
    signs = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (STAND_MIN_WIDTH * sw <= w <= 0.6 * sw and w >= 1.3 * h and area >= 0.15 * w * h
                and y + h >= 0.5 * sh):
            continue
        # The pole: the yellow column nearest the middle of the base, from its top upwards (gaps <= 4 rows: blur,
        # a highlight). The base's hub hides the pole's foot, so the column may start up to 0.4 h above the top.
        bx0, bx1 = max(0, int(x + 0.2 * w)), min(sw, int(np.ceil(x + 0.8 * w)))
        foot = min(sh, y + int(0.2 * h))
        columns = np.count_nonzero(yellow[:foot, bx0:bx1], axis=0)
        if columns.max() == 0:
            continue
        px = bx0 + int(np.argmax(np.convolve(columns, np.ones(5), 'same')))
        rows = yellow[:foot, max(0, px - 6):px + 7].any(axis=1)
        start = [r for r in range(max(0, y - int(0.4 * h)), foot) if rows[r]]
        if not start:
            continue
        top, gap = start[0], 0
        for r in range(start[0], -1, -1):
            if rows[r]:
                top, gap = r, 0
            else:
                gap += 1
                if gap > 4:
                    break
        if y - top < h:
            continue
        thickness = np.count_nonzero(yellow[top:y, bx0:bx1], axis=1)
        if np.median(thickness) > 0.2 * w:              # a yellow surface, not a pole
            continue
        # The face: red above the pole's top, within the face's radius (the face is about 1.5 times the base's
        # width). Base and pole alone are a sign (0.70); red raises it to 0.95.
        radius = 0.75 * w
        face = red[max(0, int(top - 2 * radius)):top + 5, max(0, int(px - radius)):int(px + radius) + 1]
        redness = np.count_nonzero(face) / float(w * w)
        score = 0.70 + 0.25 * min(1.0, redness / 0.10)
        # Symmetric about the pole, whose place across the picture tells the lane (tasks._noentry).
        half = max(1.0, min(radius, px, sw - px))
        box = (max(0, int(np.floor((px - half) * fx))), max(0, int(np.floor((top - 2 * radius) * fy))),
               min(width, int(np.ceil((px + half) * fx))), min(height, int(np.ceil((y + h) * fy))))
        signs.append(Sign("no_straight", box, round(score, 3)))
    signs.sort(key=lambda sign: sign.score, reverse=True)
    kept = []
    for sign in signs:
        if not any(_overlap(sign.box, other.box) > 0.40 for other in kept):
            kept.append(sign)
    return kept


def _ring_signs(img):
    height, width = img.shape[:2]
    if width <= WORK_WIDTH:
        return _find_signs(img)
    small_h = max(8, round(height * WORK_WIDTH / width))
    small = cv2.resize(img, (WORK_WIDTH, small_h), interpolation=cv2.INTER_AREA)
    fx, fy = width / WORK_WIDTH, height / small_h
    signs = []
    for sign in _find_signs(small):
        x1, y1, x2, y2 = sign.box
        box = (max(0, int(np.floor(x1 * fx))), max(0, int(np.floor(y1 * fy))),
               min(width, int(np.ceil(x2 * fx))), min(height, int(np.ceil(y2 * fy))))
        signs.append(Sign(sign.kind, box, sign.score))
    return signs


def _find_signs(img):
    height, width = img.shape[:2]
    smooth = cv2.GaussianBlur(img, (3, 3), 0.55)
    blue, green, red = [c.astype(np.float32) for c in cv2.split(smooth)]
    other = np.maximum(blue, green)
    red_pixels = (red > 65) & (red > 1.5 * other + 8)
    candidates = []
    kernel = np.ones((3, 3), np.uint8)

    for ratio in (1.7, 2.4, 3.5, 4.5):
        mask = ((red > 75) & (red > ratio * other)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour) < 35 or cv2.contourArea(contour) < 220:
                continue
            (cx, cy), (ew, eh), angle = cv2.fitEllipse(contour)
            if min(ew, eh) < 18 or max(ew, eh) > 210:
                continue
            if min(ew, eh) / max(ew, eh) < 0.60:
                continue
            theta = np.deg2rad(angle)
            ct, st = float(np.cos(theta)), float(np.sin(theta))
            pts = contour[:, 0, :].astype(np.float32)
            dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
            radii = np.sqrt(((ct * dx + st * dy) / (ew / 2)) ** 2
                            + ((-st * dx + ct * dy) / (eh / 2)) ** 2)
            error = float(np.mean(np.abs(radii - 1)))
            if error > 0.075 or np.quantile(np.abs(radii - 1), 0.9) > 0.15:
                continue

            # Test both an outer boundary and a white-hole boundary.
            for scale in (1.0, 1.27):
                a, b = ew * scale / 2, eh * scale / 2
                rx = float(np.hypot(a * ct, b * st))
                ry = float(np.hypot(a * st, b * ct))
                x1 = max(0, int(np.floor(cx - rx)))
                y1 = max(0, int(np.floor(cy - ry)))
                x2 = min(width, int(np.ceil(cx + rx)) + 1)
                y2 = min(height, int(np.ceil(cy + ry)) + 1)
                if x2 <= x1 or y2 <= y1:
                    continue
                yy, xx = np.mgrid[y1:y2, x1:x2]
                dx, dy = xx - cx, yy - cy
                u = (ct * dx + st * dy) / a
                v = (-st * dx + ct * dy) / b
                rr = u * u + v * v
                rim = (rr > 0.82 ** 2) & (rr < 0.96 ** 2)
                core = rr < 0.69 ** 2
                if np.count_nonzero(core) < 100 or not np.any(rim):
                    continue
                local_red = red_pixels[y1:y2, x1:x2]
                rim_fraction = float(np.mean(local_red[rim]))
                if rim_fraction < 0.70:
                    continue

                angles = np.arctan2(v, u)
                covered = 0
                for k in range(12):
                    sector = rim & (angles >= -np.pi + k * np.pi / 6)
                    sector &= angles < -np.pi + (k + 1) * np.pi / 6
                    if np.any(sector) and np.mean(local_red[sector]) > 0.45:
                        covered += 1
                if covered < 10:
                    continue

                roi = smooth[y1:y2, x1:x2].astype(np.float32)
                high = roi.max(axis=2)
                low = roi.min(axis=2)
                white_level = float(np.percentile(high[core], 80))
                neutral = high - low < np.maximum(22, high * 0.25)
                white = neutral & (low > max(75, white_level * 0.63))
                white_fraction = float(np.mean(white[core]))

                # Relative luminance retains blurred thin black strokes
                # without confusing the red slash with the arrow.
                dark = (high < white_level * 0.57) & ~local_red & core
                dark_fraction = float(np.mean(dark[core]))
                slash = local_red & core
                slash_fraction = float(np.mean(slash[core]))
                # On a small, blurred 禁止直行 sign the arrow and the slash cover about a third of
                # the core (Claude 2026-11-02): the core must be white + black + red, mostly white.
                if white_fraction < 0.40 or white_fraction + dark_fraction + slash_fraction < 0.80:
                    continue
                kind = None
                if dark_fraction > 0.008 and slash_fraction > 0.020:
                    sy, sx = np.nonzero(slash)
                    by, bx = np.nonzero(dark)
                    if len(sx) >= 6 and len(bx) >= 4:
                        covariance = float(np.mean(
                            (sx - sx.mean()) * (sy - sy.mean())))
                        vertical_span = float(np.percentile(by, 95)
                                              - np.percentile(by, 5))
                        central = abs(float(bx.mean()) + x1 - cx) < rx * 0.40
                        if covariance > 0 and vertical_span > ry * 0.28 and central:
                            kind = "no_straight"
                elif (dark_fraction < 0.025 and slash_fraction < 0.065
                      and white_fraction >= 0.65):
                    kind = "ring"
                if kind is None:
                    continue
                quality = (0.45 * rim_fraction
                           + 0.30 * min(1.0, white_fraction / 0.8)
                           + 0.25 * max(0.0, 1.0 - error / 0.12))
                score = float(np.clip(0.55 + 0.44 * quality, 0.01, 0.99))
                candidates.append(Sign(kind, (x1, y1, x2, y2), score))

    candidates.sort(key=lambda sign: sign.score, reverse=True)
    result = []
    for candidate in candidates:
        if not any(_overlap(candidate.box, kept.box) > 0.40 for kept in result):
            result.append(candidate)
    return result
