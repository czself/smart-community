"""Traffic light state from the camera image (plain HSV rules, a few ms per frame).

Ported from the validated phase-0 engine (OLD/components/smart_community_traffic,
TrafficEngine): per colour, contours of saturated pixels in the red / yellow /
green hue bands are lamp candidates; a signal is a red-yellow-green triple in a
row (similar sizes, regular spacing, collinear). The lit lamp is the one whose
70th-percentile brightness, normalised by the unlit reference of that colour,
clearly exceeds the other two (on_ratio_min) while the two dark lamps agree
(off_agreement_max). Parameters live in models/traffic_parameters.json.

Added for the patrol: the lamp-housing box (lamp triple grown by a margin) for the
annotation, the number of bright lamp pixels (same rule as sc_nav light_watch,
so /vision/light_state keeps its "<colour> <pixels>" format) and a fallback that
reports the light_watch colour when no complete triple is found.
"""
import json
import time

import cv2
import numpy as np

COLORS = ('red', 'yellow', 'green')
NAMES = {'red': '红灯', 'yellow': '黄灯', 'green': '绿灯', 'unknown': '未知灯态'}


def iou(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union > 0 else 0.


def decision(brightness, parameters):
    normalized = {c: brightness[c] / parameters['reference_v70'][c] for c in COLORS}
    order = sorted(COLORS, key=normalized.get)
    n0, n1, n2 = (normalized[c] for c in order)
    scale = (n0 + n1) / 2
    ratio = n2 / scale if scale > 0 else 0.
    reason = 'single_lit'
    if n0 <= 0 or n1 / n0 > parameters['off_agreement_max']:
        reason = 'dark_lamps_disagree_or_multiple_lit'
    elif ratio < parameters['on_ratio_min']:
        reason = 'insufficient_single_lamp_contrast'
    elif brightness[order[2]] < parameters['raw_on_min']:
        reason = 'too_dark'
    state = order[2] if reason == 'single_lit' else 'unknown'
    return {'state': state, 'confidence': min(1., max(0., ratio - 1.)) if state != 'unknown' else 0.,
            'normalized_brightness': normalized, 'exposure_scale': scale, 'on_ratio': ratio, 'reason': reason}


def bright_pixels(hsv, box=None):
    """light_watch rule: saturated (S > 110) and bright (V > 190) pixels."""
    if box is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        hsv = hsv[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    if hsv.size == 0:
        return 0, None
    mask = (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 190)
    n = int(mask.sum())
    if not n:
        return 0, None
    hues = hsv[:, :, 0][mask]
    bands = (
        (hues < 12) | (hues > 165),
        (hues >= 12) & (hues < 35),
        (hues >= 35) & (hues < 95),
        (hues >= 95) & (hues <= 165),
    )
    counts = [int(band.sum()) for band in bands]
    dominant = int(np.argmax(counts))
    if counts[dominant] * 5 < n * 3:
        return n, 130.0
    selected = hues[bands[dominant]].astype(float)
    if dominant == 0:
        selected[selected > 165] -= 180
    hue = float(np.median(selected))
    if hue < 0:
        hue += 180
    return n, hue


def hue_name(h):
    return 'red' if (h < 12 or h > 165) else 'yellow' if h < 35 else 'green' if h < 95 else 'none'


class TrafficEngine:
    def __init__(self, parameters_path):
        with open(parameters_path, encoding='utf-8') as f:
            self.parameters = json.load(f)
        self.kernel = np.ones((5, 5), np.uint8)

    def candidates(self, hsv, color):
        h, s, v = cv2.split(hsv)
        valid = (s >= 70) & (v >= 15)
        if color == 'red':
            valid &= (h <= 15) | (h >= 170)
        elif color == 'yellow':
            valid &= (h >= 16) & (h <= 38)
        else:
            valid &= (h >= 39) & (h <= 95)
        mask = cv2.morphologyEx(valid.astype(np.uint8) * 255, cv2.MORPH_CLOSE, self.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if w < 8 or h < 8 or area < 30 or not .40 <= w / h <= 1.7 or area / (w * h) < .20:
                continue
            result.append({'bbox': [x, y, x + w, y + h], 'center': [x + w / 2, y + h / 2], 'height': h, 'area': area})
        return sorted(result, key=lambda r: r['area'], reverse=True)[:20]

    def infer(self, image):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('expected HxWx3 uint8 BGR')
        begin = time.monotonic()
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        candidates = {c: self.candidates(hsv, c) for c in COLORS}
        groups = []
        for red in candidates['red']:
            for yellow in candidates['yellow']:
                for green in candidates['green']:
                    heights = [r['height'] for r in (red, yellow, green)]
                    mean, top = sum(heights) / 3, max(heights)
                    a, b, c = (np.array(r['center'], float) for r in (red, yellow, green))
                    d1, d2 = b[0] - a[0], c[0] - b[0]
                    if min(heights) <= 0 or top / min(heights) > 2.5 or not .7 * mean <= d1 <= 3.5 * mean \
                            or not .7 * mean <= d2 <= 3.5 * mean:
                        continue
                    if not .5 <= d1 / d2 <= 2:
                        continue
                    line = c - a
                    distance = abs(line[0] * (b - a)[1] - line[1] * (b - a)[0]) / np.linalg.norm(line)
                    if distance > .25 * top:
                        continue
                    lamps = dict(zip(COLORS, (red, yellow, green)))
                    boxes = [r['bbox'] for r in lamps.values()]
                    box = [min(v[0] for v in boxes), min(v[1] for v in boxes), max(v[2] for v in boxes), max(v[3] for v in boxes)]
                    groups.append({'bbox_xyxy': box, 'lamps': lamps, 'area': (box[2] - box[0]) * (box[3] - box[1])})
        selected = []
        for group in sorted(groups, key=lambda g: g['area'], reverse=True):
            if all(iou(group['bbox_xyxy'], old['bbox_xyxy']) < .5 for old in selected):
                selected.append(group)
        ambiguous = len(selected) > 1 and selected[1]['area'] >= .5 * selected[0]['area']
        detections = []
        H, W = image.shape[:2]
        for group in selected[:5]:
            brightness, lamps = {}, []
            for color, region in group['lamps'].items():
                x1, y1, x2, y2 = region['bbox']
                dx, dy = .2 * (x2 - x1), .2 * (y2 - y1)
                crop = hsv[int(y1 + dy):int(y2 - dy), int(x1 + dx):int(x2 - dx), 2]
                brightness[color] = float(np.quantile(crop, .7)) if crop.size else 0.
                lamps.append({'color': color, 'bbox_xyxy': region['bbox'], 'brightness_v70': brightness[color]})
            detail = decision(brightness, self.parameters)
            if ambiguous:
                detail.update(state='unknown', confidence=0., reason='multiple_plausible_signal_boards')
            state = detail['state']
            x1, y1, x2, y2 = group['bbox_xyxy']
            m = .35 * (y2 - y1)
            housing = [max(0., x1 - m), max(0., y1 - m), min(float(W), x2 + m), min(float(H), y2 + m)]
            lit = next((l for l in lamps if l['color'] == state), None)
            npx = bright_pixels(hsv, lit['bbox_xyxy'])[0] if lit else 0
            detections.append({'bbox_xyxy': group['bbox_xyxy'], 'housing_xyxy': housing, 'category': state,
                               'label': 'traffic_light', 'name': NAMES[state], **detail, 'lamps': lamps,
                               'lit_pixels': npx})
        state = detections[0]['state'] if detections else 'unknown'
        out = {'detections': detections, 'state': state, 'confidence': detections[0]['confidence'] if detections else 0.,
               'reason': detections[0]['reason'] if detections else 'no_complete_signal_group',
               'lit_pixels': detections[0]['lit_pixels'] if detections else 0}
        # light_watch-style fallback (bright saturated pixels in the upper third)
        n, hue = bright_pixels(hsv[: H // 3])
        out['fallback'] = {'state': hue_name(hue) if n >= 50 else 'none', 'pixels': n}
        out['processing_wall_s'] = time.monotonic() - begin
        return out
