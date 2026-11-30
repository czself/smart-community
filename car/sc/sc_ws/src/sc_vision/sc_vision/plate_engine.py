"""Licence plate reading.

Ported from the validated phase-0 engine (OLD/components/smart_community_ocr,
PlateEngine): RapidOCR with local PP-OCRv6 det/rec + mobile cls ONNX models on
the whole image, NFKC upper-case normalisation, the Chinese plate pattern
(one Chinese character + letter + 5-6 alphanumerics) and a 0.85 confidence
threshold. The first character is any CJK ideograph, not only a province: the
finals sandbox plates start with 学 (学A·BCDEF, 学C·88K55, 学R·00136, 2026-11-07).
Added: an optional region of interest (the node passes a window around the
expected plate; text detection time scales with the pixel count, ~0.8 s for the
full 1280 x 960 frame on 2 CPU threads) with the detector's upscaling of small
inputs switched off (limit_type min, 480 px); Chinese plates never use the
letters I and O, so in the serial part they are read as 1 and 0 before the
pattern check. Manifests / hashes / receipts of the old protocol layer are gone.
"""
import math
import re
import time
import unicodedata
from pathlib import Path

import numpy as np

PLATE = re.compile('^[\u4e00-\u9fff][A-Z][A-Z0-9]{5,6}$')  # CJK ideograph, letter, 5-6 alphanumerics
MODELS = {'det': 'PP-OCRv6_det_small.onnx', 'rec': 'PP-OCRv6_rec_small.onnx',
          'cls': 'ch_ppocr_mobile_v2.0_cls_mobile.onnx'}


def normalize(text):
    value = unicodedata.normalize('NFKC', text).upper()
    value = ''.join(c for c in value if not c.isspace() and c not in '·•.-')
    if len(value) >= 3:  # serial part: no I / O on Chinese plates
        value = value[:2] + value[2:].replace('O', '0').replace('I', '1')
    return value


def pretty(text):
    """苏AB8Q62 -> 苏A·B8Q62"""
    return text[:2] + '·' + text[2:]


class PlateEngine:
    def __init__(self, models, threshold=.85, threads=2, det_min_side=480):
        from rapidocr import RapidOCR
        self.directory = Path(models).resolve()
        self.threshold = float(threshold)
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError('invalid OCR threshold')
        paths = {}
        for role, name in MODELS.items():
            p = self.directory / name
            if not p.is_file():
                raise FileNotFoundError(str(p))
            paths[role] = str(p)
        params = {
            'Det.model_path': paths['det'], 'Rec.model_path': paths['rec'], 'Cls.model_path': paths['cls'],
            'Global.model_root_dir': str(self.directory), 'Global.text_score': .1, 'Global.log_level': 'error',
            'EngineConfig.onnxruntime.intra_op_num_threads': int(threads),
            'EngineConfig.onnxruntime.inter_op_num_threads': 1}
        if det_min_side:
            # rapidocr upscales inputs whose smaller side is below limit_side_len (default 736):
            # keep ROI crops at their real size
            params.update({'Det.limit_side_len': int(det_min_side), 'Det.limit_type': 'min'})
        self.model = RapidOCR(params=params)

    def infer(self, image, roi=None):
        """roi: optional (x1, y1, x2, y2) window; boxes are returned in full-image pixels."""
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('expected HxWx3 uint8 BGR')
        height, width = image.shape[:2]
        begun = time.monotonic()
        ox = oy = 0
        if roi is not None:
            x1, y1, x2, y2 = (int(round(v)) for v in roi)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
            if x2 - x1 >= 32 and y2 - y1 >= 32:
                image, ox, oy = image[y1:y2, x1:x2], x1, y1
        result = self.model(np.ascontiguousarray(image))
        detections, rejected = [], []
        if result.boxes is not None:
            for polygon, raw, score in zip(result.boxes, result.txts, result.scores):
                text = normalize(str(raw))
                confidence = float(score)
                points = np.asarray(polygon, dtype=float)
                if points.shape != (4, 2) or not np.isfinite(points).all() or not math.isfinite(confidence):
                    continue
                points += (ox, oy)
                points[:, 0] = np.clip(points[:, 0], 0, width)
                points[:, 1] = np.clip(points[:, 1], 0, height)
                box = [float(points[:, 0].min()), float(points[:, 1].min()),
                       float(points[:, 0].max()), float(points[:, 1].max())]
                reason = 'format' if not PLATE.fullmatch(text) else 'confidence' if confidence < self.threshold else None
                row = {'bbox_xyxy': box, 'polygon': points.tolist(), 'label': 'plate', 'name': pretty(text),
                       'text_raw': str(raw), 'text_normalized': text, 'confidence': max(0., min(1., confidence))}
                if reason:
                    rejected.append({**row, 'reason': reason})
                elif box[2] > box[0] and box[3] > box[1]:
                    detections.append(row)
        return {'detections': detections, 'rejected': rejected, 'processing_wall_s': time.monotonic() - begun,
                'roi': [ox, oy, ox + image.shape[1], oy + image.shape[0]]}
