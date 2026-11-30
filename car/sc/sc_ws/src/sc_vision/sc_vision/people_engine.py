"""Person detection + community / outsider classification.

Ported from the validated phase-0 engine (OLD/components/smart_community_people,
PersonEngine): YOLO11n person boxes (conf 0.40, imgsz 1280) and, inside each box,
SIFT matching against the 18 official reference figures (16 community, F1/F2
outsiders; each also as a height-256 copy and a horizontal mirror). A reference
is accepted with >= 12 ratio-test matches (0.72), a RANSAC homography with
>= 12 inliers / ratio >= 0.5 / median error <= 2.5 px, a convex projected outline
>= 70 px tall overlapping the box (IoU >= 0.4); the best reference must beat the
runner-up by 1 / 0.85 in inliers, otherwise the box stays "unknown".

Changes against the old engine: the protocol layer (manifests, hashes, receipts)
is gone; when no reference passes, the crop is matched once more with a lower
SIFT contrast threshold (0.005 instead of 0.015, same references and rule) -
the dark hooded F2 print in the shade gave 10 inliers (< 12) with the original
keypoints and 18 (runner-up 8) with the fallback; and the template-to-crop nearest-neighbour search runs on the GPU when there is
one (torch.cdist, same L2 distances, same k=2 ratio test as cv2.BFMatcher): the
same decisions on all 25 person boxes of the phase-1 renders, 11 instead of 25 ms
per box; matcher='bf' keeps the original OpenCV path.

Each detection carries `confidence` = the YOLO person score and `match_score` =
YOLO score x min(1, inliers / 30) x inlier ratio of the accepted reference (None
when none passed; this product was `confidence` up to phase 4).

Two detector backends, chosen by the model file (sc_vision.assets.yolo_model()):
yolo11n.pt runs on ultralytics / torch (the original path, GPU when there is one);
yolo11n.onnx (scripts/finals_export_onnx.sh: same weights, dynamic height / width,
opset 17) runs on ONNX Runtime's CPU provider with no torch at all - the finals
robot (AMD R2314, no NVIDIA). OnnxDetector repeats ultralytics 8.4 predict() step
by step (letterbox, best-class NMS, box scaling), and the reference matching is
then the OpenCV BFMatcher path.
"""
import math
import os
import re
import time

import cv2
import numpy as np

REFERENCE_SCALE_HEIGHT = 256
ORIENTATION_PRIORITY = {'original': 0, 'horizontal_mirror': 1}
NAMES = {'community': '社区人员', 'non_community': '非社区人员', 'unknown': '待确认人员'}


def iou(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - area
    return area / union if union > 0 else 0.0


def fold_reference_directions(candidates):
    """One candidate per reference figure: most inliers, then smaller error, then original."""
    best = {}
    for c in candidates:
        rank = (-c['match_inliers'], c['reprojection_error'], ORIENTATION_PRIORITY[c['reference_orientation']])
        if c['template_id'] not in best or rank < best[c['template_id']][0]:
            best[c['template_id']] = (rank, c)
    return [c for _, c in best.values()]


def select_unambiguous_match(candidates):
    """Best reference by inliers; rejected when the runner-up reaches 85 % of it."""
    candidates.sort(key=lambda v: v['match_inliers'], reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[1]['match_inliers'] >= .85 * candidates[0]['match_inliers']):
        return None
    return candidates[0]


def figure_id(template_file):
    """community_7.png -> '7', non_community_F1.png -> 'F1'."""
    m = re.match(r'(?:non_)?community_(\w+)\.png$', template_file)
    return m.group(1) if m else template_file


def nms(boxes, scores, iou_thres):
    """Greedy NMS like torchvision.ops.nms: highest score first, a box is dropped when its
    IoU with a kept box is above iou_thres. Returns the kept indices, best first."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(-scores, kind='stable')
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        with np.errstate(divide='ignore', invalid='ignore'):
            overlap = inter / (areas[i] + areas[rest] - inter)
        order = rest[~(overlap > iou_thres)]
    return np.array(keep, dtype=int)


class OnnxDetector:
    """YOLO11n exported to ONNX on ONNX Runtime (CPU), with the pre- and post-processing of
    ultralytics 8.4 predict(): letterbox to imgsz keeping the aspect ratio, padded with 114 to
    the next multiple of the stride (a fixed-shape export: to its input size), BGR -> RGB, / 255;
    best class only, score > conf, class filter, NMS, at most max_det boxes; boxes scaled back
    to the image and clipped."""

    def __init__(self, path, imgsz=1280, threads=2):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(path, options, providers=['CPUExecutionProvider'])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        h, w = model_input.shape[2:]
        self.fixed = (h, w) if isinstance(h, int) and isinstance(w, int) else None
        self.stride = int(self.session.get_modelmeta().custom_metadata_map.get('stride', 32))
        self.imgsz = (imgsz, imgsz) if isinstance(imgsz, int) else tuple(imgsz)

    def letterbox(self, image):
        shape = image.shape[:2]
        new_shape = self.fixed or self.imgsz
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = round(shape[1] * r), round(shape[0] * r)
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        if not self.fixed:                       # minimum rectangle, as for the .pt model
            dw, dh = dw % self.stride, dh % self.stride
        dw, dh = dw / 2, dh / 2
        if shape[::-1] != new_unpad:
            image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom, left, right = round(dh - .1), round(dh + .1), round(dw - .1), round(dw + .1)
        return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

    def __call__(self, image, conf, iou_thres, classes, max_det):
        """BGR image -> (boxes N x 4 xyxy in image pixels, scores N), best first."""
        padded = self.letterbox(image)
        x = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        pred = self.session.run(None, {self.input_name: x})[0][0]          # 4 + classes x anchors
        scores_all = pred[4:]
        pred = pred[:, scores_all.max(0) > conf].T
        if not len(pred):
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        cls = pred[:, 4:].argmax(1)
        scores = pred[np.arange(len(pred)), 4 + cls]
        sel = (scores > conf) & np.isin(cls, classes)
        xy, half = pred[sel, :2], pred[sel, 2:4] / 2
        boxes, scores, cls = np.concatenate([xy - half, xy + half], 1), scores[sel], cls[sel]
        keep = nms(boxes + cls[:, None].astype(np.float32) * 7680, scores, iou_thres)[:max_det]
        boxes, scores = boxes[keep], scores[keep]
        (ih, iw), (h, w) = padded.shape[:2], image.shape[:2]
        gain = min(ih / h, iw / w)
        pad_x, pad_y = round((iw - round(w * gain)) / 2 - .1), round((ih - round(h * gain)) / 2 - .1)
        boxes = (boxes - np.float32([pad_x, pad_y, pad_x, pad_y])) / np.float32(gain)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return boxes, scores


class PersonEngine:
    def __init__(self, model_path, template_dir, device=None, matcher='auto', conf=0.40, imgsz=1280,
                 warmup=True, threads=2):
        cv2.setNumThreads(threads)
        self.conf, self.imgsz = conf, imgsz
        self.backend = 'onnx' if str(model_path).endswith('.onnx') else 'torch'
        if self.backend == 'onnx':                   # no torch on the robot: CPU detector, OpenCV matcher
            self.torch = None
            self.device = 'cpu'
            self.detector = OnnxDetector(str(model_path), imgsz, threads)
        else:
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(threads)
            self.torch = torch
            if device is None:
                device = 0 if torch.cuda.is_available() else 'cpu'
            self.device = device
            self.model = YOLO(model_path)
        self.sift = cv2.SIFT_create(nfeatures=1800, contrastThreshold=.015)
        # Fallback for dark, low-contrast prints (F2 in the shade): more target keypoints,
        # same references and the same acceptance rule.
        self.sift_dark = cv2.SIFT_create(nfeatures=1800, contrastThreshold=.005)
        self.matcher = cv2.BFMatcher()
        self.templates = self._load_templates(template_dir)
        use_torch = matcher == 'torch' or (matcher == 'auto' and self.device != 'cpu')
        self.matcher_kind = 'bf'
        if use_torch:
            self.enable_torch_matcher()
        if warmup:
            self.detect(np.zeros((960, 1280, 3), dtype=np.uint8))

    def enable_torch_matcher(self, device=None):
        """Reference matching with torch.cdist (GPU when there is one); needs torch."""
        import torch
        self.torch = torch
        if device is None:
            device = self.device if self.device != 'cpu' else (0 if torch.cuda.is_available() else 'cpu')
        self.tdev = 'cuda:%d' % device if isinstance(device, int) else str(device)
        self.all_desc = torch.from_numpy(np.concatenate([t['desc'] for t in self.templates])).to(self.tdev)
        sizes = [len(t['desc']) for t in self.templates]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)])
        self.matcher_kind = 'torch'

    def _load_templates(self, template_dir):
        files = sorted(f for f in os.listdir(template_dir) if f.endswith('.png'))
        if len(files) != 18:
            raise ValueError('expected the 18 official reference figures in %s, found %d' % (template_dir, len(files)))
        templates = []
        for name in files:
            category = 'non_community' if name.startswith('non_community') else 'community'
            image = cv2.imread(os.path.join(template_dir, name), cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim != 3:
                raise ValueError('invalid reference image ' + name)
            height, width = image.shape[:2]
            scales = [('native', image)]
            if height != REFERENCE_SCALE_HEIGHT:
                scales.append(('height256', cv2.resize(
                    image, (max(1, round(width * REFERENCE_SCALE_HEIGHT / height)), REFERENCE_SCALE_HEIGHT),
                    interpolation=cv2.INTER_AREA)))
            for scale, scaled in scales:
                for orientation, oriented in (('original', scaled), ('horizontal_mirror', cv2.flip(scaled, 1))):
                    mask = oriented[:, :, 3] if oriented.shape[2] == 4 else None
                    kp, desc = self.sift.detectAndCompute(cv2.cvtColor(oriented[:, :, :3], cv2.COLOR_BGR2GRAY), mask)
                    if desc is None or len(kp) < 12:
                        raise ValueError('insufficient reference features in ' + name)
                    templates.append({'file': name, 'category': category, 'figure': figure_id(name),
                                      'pts': np.float32([k.pt for k in kp]), 'desc': desc.astype(np.float32),
                                      'shape': oriented.shape[:2], 'orientation': orientation, 'scale': scale})
        return templates

    def predict(self, image):
        """ultralytics Results of the torch backend."""
        return self.model.predict(image, classes=[0], conf=self.conf, iou=.50, imgsz=self.imgsz, max_det=30,
                                  device=self.device, verbose=False)[0]

    def detect(self, image):
        """Person boxes [(xyxy in image pixels, YOLO score)], best first."""
        if self.backend == 'onnx':
            boxes, scores = self.detector(image, self.conf, .50, [0], 30)
            return [(b.astype(float).tolist(), float(s)) for b, s in zip(boxes, scores)]
        return [(region.xyxy[0].cpu().numpy().astype(float).tolist(), float(region.conf[0].item()))
                for region in self.predict(image).boxes]

    def _good_matches(self, target_desc):
        """Yield (template, template point idx, target idx) per reference: k=2 ratio test 0.72."""
        if self.matcher_kind == 'torch':
            torch = self.torch
            q = torch.from_numpy(target_desc.astype(np.float32)).to(self.tdev)
            dist = torch.cdist(self.all_desc, q)                          # N_templates_desc x M
            vals, idx = torch.topk(dist, k=2, dim=1, largest=False)
            good = (vals[:, 0] < .72 * vals[:, 1]).cpu().numpy()
            nearest = idx[:, 0].cpu().numpy()
            for i, t in enumerate(self.templates):
                a, b = self.offsets[i], self.offsets[i + 1]
                g = np.nonzero(good[a:b])[0]
                yield t, g, nearest[a:b][g]
        else:
            for t in self.templates:
                pairs = self.matcher.knnMatch(t['desc'], target_desc, k=2)
                good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .72 * p[1].distance]
                yield t, np.array([m.queryIdx for m in good], int), np.array([m.trainIdx for m in good], int)

    def classify(self, image, box):
        match = self._classify(image, box, self.sift)
        if match is None:
            match = self._classify(image, box, self.sift_dark)
            if match is not None:
                match['keypoints'] = 'dark'
        return match

    def _classify(self, image, box, sift):
        h, w = image.shape[:2]
        x1, y1, x2, y2 = box
        padx, pady = .1 * (x2 - x1), .1 * (y2 - y1)
        left, top = max(0, int(x1 - padx)), max(0, int(y1 - pady))
        right, bottom = min(w, math.ceil(x2 + padx)), min(h, math.ceil(y2 + pady))
        crop = image[top:bottom, left:right]
        if crop.size == 0:
            return None
        target_kp, target_desc = sift.detectAndCompute(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None)
        if target_desc is None or len(target_kp) < 12:
            return None
        target_pts = np.float32([k.pt for k in target_kp])
        candidates = []
        for t, qi, ti in self._good_matches(target_desc):
            if len(qi) < 12:
                continue
            source, target = t['pts'][qi], target_pts[ti]
            matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, 3.)
            if matrix is None or mask is None or not np.isfinite(matrix).all():
                continue
            inside = mask.ravel().astype(bool)
            count = int(inside.sum())
            ratio = count / len(qi)
            if count < 12 or ratio < .50:
                continue
            projected = cv2.perspectiveTransform(source.reshape(1, -1, 2), matrix)[0]
            error = float(np.median(np.linalg.norm(projected[inside] - target[inside], axis=1)))
            if not math.isfinite(error) or error > 2.5:
                continue
            height, width = t['shape']
            corners = cv2.perspectiveTransform(np.float32([[[0, 0], [width, 0], [width, height], [0, height]]]), matrix)[0]
            corners += np.float32([left, top])
            if not np.isfinite(corners).all() or not cv2.isContourConvex(corners):
                continue
            pbox = [float(corners[:, 0].min()), float(corners[:, 1].min()), float(corners[:, 0].max()), float(corners[:, 1].max())]
            if pbox[3] - pbox[1] < 70 or cv2.contourArea(corners) > .9 * h * w or iou(pbox, box) < .4:
                continue
            candidates.append({'category': t['category'], 'template_id': t['file'], 'figure': t['figure'],
                               'match_inliers': count, 'match_ratio': ratio, 'reprojection_error': error,
                               'projected_corners': corners.tolist(), 'reference_orientation': t['orientation']})
        return select_unambiguous_match(fold_reference_directions(candidates))

    def infer(self, image, select=None):
        """Detect and classify people in a BGR image.

        select(boxes) -> list of bool (called once with all person boxes) may skip the
        (slower) reference matching for boxes the caller will not count; those come back
        with classified=False.
        """
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('expected HxWx3 uint8 BGR')
        h, w = image.shape[:2]
        begin = time.monotonic()
        found = self.detect(image)
        t_det = time.monotonic() - begin
        boxes = []
        for box, confidence in found:
            box = [max(0., min(float(w), box[0])), max(0., min(float(h), box[1])),
                   max(0., min(float(w), box[2])), max(0., min(float(h), box[3]))]
            if box[2] > box[0] and box[3] > box[1]:
                boxes.append((box, confidence))
        wanted_all = select([b for b, _ in boxes]) if select else [True] * len(boxes)
        detections = []
        for (box, confidence), wanted in zip(boxes, wanted_all):
            match = self.classify(image, box) if wanted else None
            detail = match or {'category': 'unknown', 'template_id': None, 'figure': None, 'match_inliers': 0,
                               'match_ratio': 0., 'reprojection_error': None}
            # confidence: the YOLO person score (shown on the terminal and the images);
            # match_score: fit of the accepted reference, None when no reference passed
            score = confidence * min(1., detail['match_inliers'] / 30) * detail['match_ratio'] if match else None
            detections.append({'bbox_xyxy': box, 'label': 'person', 'name': NAMES[detail['category']],
                               'confidence': confidence, 'match_score': score, 'classified': wanted, **detail})
        return {'detections': detections, 'processing_wall_s': time.monotonic() - begin, 'detector_wall_s': t_det,
                'device': str(self.device), 'matcher': self.matcher_kind, 'backend': self.backend}
