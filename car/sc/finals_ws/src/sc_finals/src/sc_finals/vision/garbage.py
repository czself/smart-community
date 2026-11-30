"""Reference-based recognition of printed garbage stickers."""
import os
from dataclasses import dataclass

import cv2
import numpy as np

SURE = 0.7          # a sticker read at least this well is not looked at again
#                     (11-16/17 car photos: right 0.76-0.96; wrong <= 0.61)
OPEN = 0.032        # kernel of the opened masks, of the smaller side (the
#                     grey bin's area 344 px wide at 1920 x 1080: 11 px)
OPEN_MORE = 2       # quads at most from the opened masks
# A sticker of one long thin straight dark line (the thermometer): on the
# car's pictures only the line is left of it, its ticks, outline and bulb
# are lost, and the templates' scores were a guess between it and 用过纸巾
# (0.43-0.63; 11-18/19 6 of 23 grey bins, 11-20 10:36 in daylight). With no
# candidate SURE, a quad whose ink shows such a line (_line, _is_line) reads
# as the references whose own ink shows one (found at start: the
# thermometer), scored SURE. Thresholds: _line's measures on the 64 x 64
# patch. On the car's 23 rounds of 11-18 to 11-20, as they are and in 12
# kinds of light and blur, with single 0.25-0.4, length 0.45-0.55, width
# 4-5 px, cover 0.65-0.75 no bin read worse than without; the 24
# references rendered on bin fronts (576 times) read as without.
LINE = {"length": .5,   # of the patch's height, the rows the line spans
        "cover": .7,    # of those rows, the share with their peak on it
        "width": 4.5,   # px at half its peak, the median row
        "single": .3,   # a second peak 5 px or more away, of the line's
        "twin": .6,     # ... 3-8 px away, of the line's: the chopsticks'
        #                 two sticks (the 20 other stickers in front of the
        #                 car, 11-20: 0.79-0.99; the rounds' lines <= 0.40)
        "clean": .15,   # mean ink beside it, of the line's
        "tilt": 10.,    # degrees from upright at most
        "x": (.2, .8)}  # its middle, of the patch's width
LINE_SLOPES = np.linspace(-.18, .18, 19)    # tan of the tilts tried


@dataclass
class StickerMatch:
    name: str
    score: float
    box: tuple


def _order(points):
    p = np.asarray(points, np.float32).reshape(4, 2)
    c = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)


def _ink(image):
    a = image.astype(np.float32)
    h, w = a.shape[:2]
    k = max(2, h // 14)
    samples = np.concatenate((a[:k], a[-k:]), axis=0)
    white = np.percentile(samples, 90, axis=0).astype(np.float32)
    white = cv2.GaussianBlur(white[None], (0, 0), max(2, w / 8))[0]
    floor = np.percentile(a.reshape(-1, 3), 95, axis=0) * 0.8
    white = np.maximum(white, np.maximum(floor, 60))
    return np.ascontiguousarray(np.clip(1 - a / white[None], 0, 1),
                                dtype=np.float32)


def _cosine(a, b):
    denominator = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b) / denominator) if denominator > 1.e-9 else 0.0


def _edge(a):
    gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0.8), cv2.CV_32F)


def _line(ink, margin=6):
    """The straightest thin line of an ink map (H x W x 3) and its measures
    (LINE's keys; "x" its middle), or None. Per row the column of the peak of
    the ink less its blur (thin things only); the line most rows' peaks lie
    within 2 px of, of the slopes LINE_SLOPES."""
    g = cv2.GaussianBlur(ink.max(axis=2), (0, 0), 0.8)
    h, w = g.shape
    thin = np.clip(g - cv2.GaussianBlur(g, (0, 0), 6.), 0, None)
    band = thin[:, margin:w - margin]
    peak = band.max(axis=1)
    rows = np.flatnonzero(peak > .35 * (float(np.percentile(thin, 99.5))
                                        + 1.e-6))
    if len(rows) < 6:
        return None
    ys = rows.astype(np.float32)
    xs = (np.argmax(band, axis=1) + margin).astype(np.float32)[rows]
    at = xs[None, :] - LINE_SLOPES[:, None] * ys[None, :]
    near = np.abs(at[:, :, None] - at[:, None, :]) <= 2.
    counts = near.sum(axis=2)
    s, r = np.unravel_index(int(np.argmax(counts)), counts.shape)
    on_line = near[s, r]
    yi = ys[on_line]
    if np.ptp(yi) > 0:
        slope, x0 = np.polyfit(yi, xs[on_line], 1)
    else:
        slope, x0 = 0., float(xs[on_line].mean())
    y0, y1 = int(yi.min()), int(yi.max())
    yy = np.arange(y0, y1 + 1)
    xc = np.clip(np.round(x0 + slope * yy).astype(int), 0, w - 1)[:, None]
    cols = np.arange(w)[None, :]
    ink_rows = thin[yy]
    on = np.where(np.abs(cols - xc) <= 2, ink_rows, 0).max(axis=1)
    low = ink_rows < .5 * on[:, None]
    left = np.where(low & (cols < xc), cols, -1).max(axis=1)
    right = np.where(low & (cols > xc), cols, w).min(axis=1)
    beside = (np.abs(cols - xc) >= 5) & (cols >= margin) & (cols < w - margin)
    second = np.where(beside, ink_rows, 0).max(axis=1)
    close = (np.abs(cols - xc) >= 3) & (np.abs(cols - xc) <= 8)
    twin = np.where(close, ink_rows, 0).max(axis=1)
    mean_beside = ((ink_rows * beside).sum(axis=1)
                   / np.maximum(beside.sum(axis=1), 1))
    return {"x": float(x0 + slope * (y0 + y1) / 2.) / w,
            "tilt": float(np.degrees(np.arctan(slope))),
            "length": (y1 - y0 + 1.) / h,
            "cover": float(on_line.sum()) / (y1 - y0 + 1.),
            "width": float(np.median(right - left - 1)),
            "single": float(np.median(second / (on + 1.e-6))),
            "twin": float(np.median(twin / (on + 1.e-6))),
            "clean": float(mean_beside.mean() / (on.mean() + 1.e-6))}


def _is_line(m):
    """One long thin straight dark line and little else (LINE)."""
    return (m is not None and m["length"] >= LINE["length"]
            and m["cover"] >= LINE["cover"] and m["width"] <= LINE["width"]
            and m["single"] <= LINE["single"] and m["twin"] <= LINE["twin"]
            and m["clean"] <= LINE["clean"] and abs(m["tilt"]) <= LINE["tilt"]
            and LINE["x"][0] <= m["x"] <= LINE["x"][1])


class StickerClassifier:
    def __init__(self, ref_dir):
        files = sorted(f for f in os.listdir(ref_dir)
                       if f.lower().endswith(".png"))
        if not files:
            raise ValueError("No PNG reference images")
        self.names = []
        self._templates = []
        self._features = []
        self._plain = []
        self._sift = cv2.SIFT_create(nfeatures=650, contrastThreshold=0.015,
                                     edgeThreshold=15)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        for filename in files:
            image = cv2.imdecode(
                np.fromfile(os.path.join(ref_dir, filename), np.uint8),
                cv2.IMREAD_COLOR)
            if image is None:
                continue
            self.names.append(os.path.splitext(filename)[0])
            variants = []
            for size in (48, 52, 56, 60, 64):
                small = cv2.resize(image, (size, size),
                                   interpolation=cv2.INTER_AREA)
                variants.append(_ink(small))
            self._templates.append(variants)
            self._plain.append(_ink(cv2.resize(image, (64, 64),
                                               interpolation=cv2.INTER_AREA)))
            features = []
            for width in (100, 180):
                height = max(16, int(width * image.shape[0] / image.shape[1]))
                small = cv2.resize(image, (width, height),
                                   interpolation=cv2.INTER_AREA)
                keys, desc = self._sift.detectAndCompute(
                    cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
                points = np.float32([k.pt for k in keys]).reshape(-1, 2)
                if len(points):
                    points /= np.float32([width, height])
                features.append((points, desc))
            self._features.append(features)
        if not self.names:
            raise ValueError("No readable PNG reference images")
        self._line_refs = [index for index, plain in enumerate(self._plain)
                           if _is_line(_line(plain))]

    @staticmethod
    def _masks(image):
        low = cv2.GaussianBlur(np.min(image, axis=2), (3, 3), 0.7)
        otsu, _ = cv2.threshold(low, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        high = float(np.percentile(low, 97))
        return [np.uint8(low > max(45, t)) * 255
                for t in (otsu, high * .60, high * .70, high * .80, high * .89)]

    def _regions(self, image):
        """Quads of bright paper: the five thresholds' bright regions."""
        h, w = image.shape[:2]
        return self._quads(self._masks(image), h, w, [])[:5]

    def _opened_regions(self, image, have):
        """The same regions opened with a kernel of OPEN of the smaller side:
        at most OPEN_MORE more quads, largest first, none of `have`. A sticker
        touching thin white lines (the grey bin's label panel right above it,
        11-17) is one region with them; opened, the solid sticker is alone."""
        h, w = image.shape[:2]
        k = max(3, int(round(OPEN * min(h, w))) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        opened = [cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
                  for m in self._masks(image)]
        return self._quads(opened, h, w, have)[:OPEN_MORE]

    @staticmethod
    def _quads(masks, h, w, have):
        """Sticker-like quads of the masks' regions, largest first, none
        repeating one of `have` or an earlier one."""
        candidates = []
        for mask in masks:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < max(160, h * w * .012) or area > h * w * .90:
                    continue
                hull = cv2.convexHull(contour)
                perimeter = cv2.arcLength(hull, True)
                polygon = None
                for epsilon in (.018, .03, .045, .06):
                    approx = cv2.approxPolyDP(hull, perimeter * epsilon, True)
                    if len(approx) == 4:
                        polygon = approx
                        break
                if polygon is None:
                    continue
                quad = _order(polygon)
                edges = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
                if edges.min() < 15 or edges.max() / edges.min() > 2.8:
                    continue
                qa = abs(cv2.contourArea(quad))
                if area / max(qa, 1) < .80:
                    continue
                filled = np.zeros((h, w), np.uint8)
                cv2.fillConvexPoly(filled, quad.astype(np.int32), 1)
                occupancy = np.mean(mask[filled != 0] != 0)
                if occupancy < .38:
                    continue
                if any(np.mean(np.linalg.norm(quad - q, axis=1)) <
                       max(2, np.sqrt(qa) * .035)
                       for q in [q for _, q in candidates] + list(have)):
                    continue
                candidates.append((qa, quad))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [q for _, q in candidates]

    def _recognize(self, patch):
        query = _ink(patch)
        if float(np.mean(query)) < .003:
            return []
        ranked = []
        for index, variants in enumerate(self._templates):
            best = (-1., None)
            for template in variants:
                response = cv2.matchTemplate(query, template,
                                             cv2.TM_CCORR_NORMED)
                _, _, _, (x, y) = cv2.minMaxLoc(response)
                canvas = np.zeros_like(query)
                size = template.shape[0]
                canvas[y:y + size, x:x + size] = template
                value = _cosine(query, canvas)
                if value > best[0]:
                    best = (value, canvas)
            ranked.append((best[0], index, best[1]))
        ranked.sort(key=lambda item: item[0], reverse=True)
        qgray = cv2.cvtColor(query, cv2.COLOR_BGR2GRAY)
        qedge = _edge(query)
        results = []
        for initial, index, canvas in ranked[:6]:
            aligned = canvas
            matrix = np.eye(3, dtype=np.float32)
            try:
                _, matrix = cv2.findTransformECC(
                    qgray, cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY),
                    matrix, cv2.MOTION_HOMOGRAPHY,
                    (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                     40, .0003), None, 3)
                corners = cv2.perspectiveTransform(
                    np.float32([[[0, 0], [63, 0], [63, 63], [0, 63]]]),
                    matrix)[0]
                if np.max(np.abs(corners - np.float32(
                        [[0, 0], [63, 0], [63, 63], [0, 63]]))) < 17:
                    aligned = cv2.warpPerspective(
                        canvas, matrix, (64, 64),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            except cv2.error:
                pass
            colour = _cosine(query, aligned)
            edge = max(0., _cosine(qedge, _edge(aligned)))
            score = .72 * colour + .23 * edge + .05 * initial
            if colour >= .45 and score >= .39:
                results.append((score, index))
        return results

    def _feature_matches(self, image):
        h, w = image.shape[:2]
        factor = min(2.0, 650.0 / max(h, w))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=factor, fy=factor,
                          interpolation=cv2.INTER_CUBIC)
        keys, descriptors = self._sift.detectAndCompute(gray, None)
        if descriptors is None or len(keys) < 4:
            return []
        points = np.float32([k.pt for k in keys]) / factor
        unit = np.float32([[[0, 0], [1, 0], [1, 1], [0, 1]]])
        destination = np.float32([[0, 0], [63, 0], [63, 63], [0, 63]])
        results = []
        for index, features in enumerate(self._features):
            best = None
            for source, desc in features:
                if desc is None or len(desc) < 4:
                    continue
                pairs = self._matcher.knnMatch(desc, descriptors, k=2)
                good = [pair[0] for pair in pairs if len(pair) == 2
                        and pair[0].distance < .78 * pair[1].distance]
                # A destination keypoint must not vote more than once.
                unique = {}
                for match in good:
                    old = unique.get(match.trainIdx)
                    if old is None or match.distance < old.distance:
                        unique[match.trainIdx] = match
                good = list(unique.values())
                if len(good) < 4:
                    continue
                src = np.float32([source[m.queryIdx] for m in good])
                dst = np.float32([points[m.trainIdx] for m in good])
                matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC,
                                                     2.5, maxIters=500)
                if matrix is None or inliers is None:
                    continue
                count = int(inliers.sum())
                if count < 4:
                    continue
                quad = cv2.perspectiveTransform(unit, matrix)[0]
                if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
                    continue
                area = abs(cv2.contourArea(quad))
                edges = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
                if (area < 200 or area > h * w * .85 or
                        edges.min() < 16 or edges.max() / edges.min() > 2.8):
                    continue
                if (quad[:, 0].min() < -w * .15 or
                        quad[:, 1].min() < -h * .15 or
                        quad[:, 0].max() > w * 1.15 or
                        quad[:, 1].max() > h * 1.15):
                    continue
                transform = cv2.getPerspectiveTransform(quad, destination)
                patch = cv2.warpPerspective(image, transform, (64, 64),
                                            borderMode=cv2.BORDER_REPLICATE)
                ink = _ink(patch)
                colour = _cosine(ink, self._plain[index])
                edge = max(0., _cosine(_edge(ink), _edge(self._plain[index])))
                if colour < .56 or (count == 4 and colour < .72):
                    continue
                score = .75 * colour + .25 * edge
                score += min(.09, .012 * count)
                if best is None or score > best[0]:
                    # Include a modest allowance for the paper margin.
                    centre = quad.mean(axis=0)
                    best = (score, index, centre + (quad - centre) * 1.08)
            if best is not None:
                results.append(best)
        return results

    def classify(self, crop):
        if (not isinstance(crop, np.ndarray) or crop.dtype != np.uint8
                or crop.ndim != 3 or crop.shape[2] != 3):
            raise ValueError("crop must be a three-channel uint8 numpy array")
        h, w = crop.shape[:2]
        if h < 16 or w < 16:
            return None
        scale = min(1., 640. / max(h, w))
        image = crop if scale == 1 else cv2.resize(
            crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        destination = np.float32([[0, 0], [63, 0], [63, 63], [0, 63]])
        candidates = self._feature_matches(image)
        plain = self._regions(image)
        patches = []

        def recognise(quads):
            for quad in quads:
                transform = cv2.getPerspectiveTransform(quad, destination)
                patch = cv2.warpPerspective(image, transform, (64, 64),
                                            borderMode=cv2.BORDER_REPLICATE)
                patches.append((quad, patch))
                for score, index in self._recognize(patch):
                    candidates.append((score, index, quad))
        recognise(plain)
        if max((c[0] for c in candidates), default=0.) < SURE:
            recognise(self._opened_regions(image, plain))
            if self._line_refs:
                lines = [(m["length"] * m["cover"], quad) for quad, m in
                         ((q, _line(_ink(p))) for q, p in patches)
                         if _is_line(m)]
                if lines:
                    quad = max(lines, key=lambda item: item[0])[1]
                    candidates += [(SURE, index, quad)
                                   for index in self._line_refs]
        if not candidates:
            return None
        score, index, quad = max(candidates, key=lambda item: item[0])
        if score < .43:
            return None
        points = quad / scale
        box = (max(0, int(np.floor(points[:, 0].min()))),
               max(0, int(np.floor(points[:, 1].min()))),
               min(w, int(np.ceil(points[:, 0].max())) + 1),
               min(h, int(np.ceil(points[:, 1].max())) + 1))
        return StickerMatch(self.names[index], float(np.clip(score, 1.e-6, 1)),
                            box)
