"""E-bikes (and other non-motor vehicles) in one colour frame: standing or lying on the ground.

A YOLO11n detector trained by tools/bikes_train.py (data/bikes/bikes_yolo11n.onnx, or $SC_BIKES_MODEL),
run on ONNX Runtime on the CPU (the car has no NVIDIA GPU). Pre- and post-processing follow ultralytics
8.4 predict(): letterbox to imgsz keeping the aspect ratio, padded with 114 up to the next multiple of the
stride, BGR -> RGB, / 255; best class per anchor, score > conf, class-aware NMS, boxes scaled back to the
image and clipped. Class names come from the model's metadata; a class whose name ends in 'fallen' is a
bike lying on the ground, any other class a standing one.
merge_views(): one row of bikes from pictures taken at one stop turned to several headings (the parking area, 11-20),
each bike counted once.
"""
import ast
import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
DEFAULT_MODEL = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'data', 'bikes', 'bikes_yolo11n.onnx'))


@dataclass
class Bike:
    box: tuple          # x1, y1, x2, y2 image pixels
    score: float
    name: str           # class name of the model
    fallen: bool


def model_path():
    return os.environ.get('SC_BIKES_MODEL') or DEFAULT_MODEL


def nms(boxes, scores, iou):
    """Indices kept by greedy non-maximum suppression, best first."""
    order, keep = np.argsort(-scores, kind='stable'), []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i, order = order[0], order[1:]
        keep.append(int(i))
        if not len(order):
            break
        w = np.clip(np.minimum(boxes[i, 2], boxes[order, 2]) - np.maximum(boxes[i, 0], boxes[order, 0]), 0, None)
        h = np.clip(np.minimum(boxes[i, 3], boxes[order, 3]) - np.maximum(boxes[i, 1], boxes[order, 1]), 0, None)
        inter = w * h
        order = order[inter / np.maximum(area[i] + area[order] - inter, 1e-9) <= iou]
    return keep


class BikeDetector:
    def __init__(self, path=None, imgsz=640, conf=0.35, iou=0.5, threads=None, max_det=50):
        import onnxruntime as ort
        path = path or model_path()
        if not os.path.isfile(path):
            raise FileNotFoundError('电动车模型不存在：%s（tools/bikes_train.py 训练）' % path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads or os.environ.get('SC_VISION_THREADS') or min(4, os.cpu_count() or 2))
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(path, options, providers=['CPUExecutionProvider'])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        h, w = model_input.shape[2:]
        self.fixed = (h, w) if isinstance(h, int) and isinstance(w, int) else None
        meta = self.session.get_modelmeta().custom_metadata_map
        self.stride = int(meta.get('stride', 32))
        names = ast.literal_eval(meta['names']) if 'names' in meta else {0: 'standing', 1: 'fallen'}
        self.names = [str(names[k]) for k in sorted(names)]
        self.imgsz, self.conf, self.iou, self.max_det = imgsz, conf, iou, max_det
        self.path = path

    def letterbox(self, image):
        shape = image.shape[:2]
        new_shape = self.fixed or (self.imgsz, self.imgsz)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = round(shape[1] * r), round(shape[0] * r)
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        if not self.fixed:                                       # minimum rectangle, as ultralytics does
            dw, dh = dw % self.stride, dh % self.stride
        dw, dh = dw / 2, dh / 2
        if shape[::-1] != new_unpad:
            image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom, left, right = round(dh - .1), round(dh + .1), round(dw - .1), round(dw + .1)
        return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

    def __call__(self, image):
        """BGR uint8 image -> [Bike], best score first."""
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('expected an HxWx3 uint8 BGR image')
        padded = self.letterbox(image)
        x = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        pred = self.session.run(None, {self.input_name: x})[0][0]          # 4 + classes x anchors
        pred = pred[:, pred[4:].max(0) > self.conf].T
        if not len(pred):
            return []
        cls = pred[:, 4:].argmax(1)
        scores = pred[np.arange(len(pred)), 4 + cls]
        xy, half = pred[:, :2], pred[:, 2:4] / 2
        boxes = np.concatenate([xy - half, xy + half], 1)
        keep = nms(boxes + cls[:, None].astype(np.float32) * 7680, scores, self.iou)[:self.max_det]
        (ih, iw), (h, w) = padded.shape[:2], image.shape[:2]
        gain = min(ih / h, iw / w)
        pad = np.float32([round((iw - round(w * gain)) / 2 - .1), round((ih - round(h * gain)) / 2 - .1)] * 2)
        out = []
        for k in keep:
            b = (boxes[k] - pad) / np.float32(gain)
            box = (int(round(np.clip(b[0], 0, w))), int(round(np.clip(b[1], 0, h))),
                   int(round(np.clip(b[2], 0, w))), int(round(np.clip(b[3], 0, h))))
            name = self.names[int(cls[k])] if int(cls[k]) < len(self.names) else str(int(cls[k]))
            out.append(Bike(box, float(scores[k]), name, name.endswith('fallen')))
        return out


SAME_BIKE_IOU = 0.7
PART_OF_BIKE = 0.85


def one_per_bike(bikes, iou=SAME_BIKE_IOU, part=PART_OF_BIKE):
    """[Bike] with one box per bike: the detector suppresses overlapping boxes class by class (as ultralytics does),
    so one bike can come out both standing and fallen (11-16 11:31 at bike_park: the same lying bike as standing 0.82
    and as fallen 0.53, counted as two). Of boxes overlapping by iou or more, the best scoring one stays; so does it
    of two boxes one of which lies `part` or more inside the other: the smaller one is a piece of the same bike (11-19
    21:27 at bike_park: the far lying bike whole, 0.84, and its tail alone, 0.79, 99 % inside; 11-18 11:55 at
    A_street_s: the bike behind a figure and the part of it left of the figure, 92 % inside). Lying bikes in a heap
    overlap, but in the labelled photos of 11-14 to 11-19 no bike has more than half of its box inside another's."""
    out = []
    for b in sorted(bikes, key=lambda b: -b.score):
        x1, y1, x2, y2 = b.box
        area = (x2 - x1) * (y2 - y1)
        for k in out:
            ix = max(0, min(x2, k.box[2]) - max(x1, k.box[0]))
            iy = max(0, min(y2, k.box[3]) - max(y1, k.box[1]))
            area_k = (k.box[2] - k.box[0]) * (k.box[3] - k.box[1])
            union = area + area_k - ix * iy
            if union > 0 and ix * iy / float(union) >= iou:
                break
            if min(area, area_k) > 0 and ix * iy / float(min(area, area_k)) >= part:
                break
        else:
            out.append(b)
    return out


# One row from several pictures (11-20; offline check runs/finals/nav_tune_1116/bikepark_1120/README.md): at bike_park
# the row of 8 bikes takes 79-81.5 deg of the Dabai's 86, the nearest standing one cut by the right side in all four
# rounds aimed at -149 deg. The car turns on the spot and takes a second picture; each bike counted once by its bearing.
VIEW_MARGIN_DEG = 3.0       # the split between two pictures lies at least this far inside both
VIEW_EDGE_PX = 2            # a box this near a picture's side that faces another picture is cut there: not counted here


@dataclass
class View:
    """One picture of a row seen from one spot: the camera's heading (deg, map yaw, counter-clockwise: the left of the
    picture is the larger bearing), its width (px) and field of view (deg; the Dabai's colour camera 86), the bikes
    found in it; offset: where the camera was (map x, y, m) from the point the bearings are wanted from (the car's
    centre at the first picture), None: there."""
    heading: float
    width: int
    bikes: list
    hfov: float = 86.0
    offset: tuple = None

    def focal(self):
        return (self.width / 2.0) / math.tan(math.radians(self.hfov) / 2.0)

    def _parallax(self, bearing, depth):
        """deg between a bearing from the camera and the one from the common point, of a bike depth m from it."""
        if not depth or not self.offset:
            return 0.0
        l, phi = math.hypot(*self.offset), math.atan2(self.offset[1], self.offset[0])
        return math.degrees(math.asin(max(-1.0, min(1.0, l / depth * math.sin(math.radians(bearing) - phi)))))

    def bearing(self, u, depth=None):
        """The bearing (deg) of column u (pinhole) from the camera; with depth (m, the bike that far from the common
        point) from the common point instead."""
        b = self.heading - math.degrees(math.atan((u - self.width / 2.0) / self.focal()))
        return b - self._parallax(b, depth)

    def column(self, bearing, depth=None):
        """The column (px, maybe outside the picture) of a bearing (deg; with depth: from the common point)."""
        b = bearing
        for _ in range(3):                      # the camera's bearing of it: b - parallax(b) = bearing
            b = bearing + self._parallax(b, depth)
        return self.width / 2.0 + self.focal() * math.tan(math.radians(self.heading - b))


@dataclass
class Merged:
    bikes: list                 # [(view index, Bike)] counted, each bike once, left to right
    order: list                 # view indices left to right (the larger heading first)
    splits: list                # deg: between order[k] and order[k + 1]; order[k] counts the bikes left of it
    clear: list                 # deg: how far each split is from the nearest bike centre (None: no bike near)
    views: list = field(default_factory=list)       # the views merged
    depth: float = None                             # m: the bearings are from the views' common point (View.offset)


def _split(centres, lo, hi):
    """The bearing in [lo, hi] farthest from every centre (deg; ties: the smaller), and that distance (None: no
    centre). Pictures that do not overlap by twice the margin (lo > hi): the middle between their sides."""
    if lo > hi:
        s = (lo + hi) / 2.0
    else:
        mids = [(p + q) / 2.0 for p, q in zip(centres, centres[1:]) if lo < (p + q) / 2.0 < hi]
        s = max([lo, hi] + mids, key=lambda x: (min((abs(c - x) for c in centres), default=math.inf), -x))
    return s, min((abs(c - s) for c in centres), default=None)


def merge_views(views, margin=VIEW_MARGIN_DEG, edge=VIEW_EDGE_PX, depth=None):
    """The bikes of pictures of one row taken from one spot turned to different headings (views: [View]), each bike
    counted once: every box gets the bearing of its centre; a picture drops the boxes cut by a side that faces another
    picture (that one sees them whole); between two neighbour pictures the split is the bearing farthest from all
    bike centres where both see (margin inside both); a picture counts the bikes between its splits. No bike is
    matched to another, so the headings need only be right relative to each other (a degree or two).
    depth (m): the bearings from the views' common point (View.offset) for a bike that far from it, not from each
    camera: the camera is 0.10 m ahead of the car's turning centre, so a 22 deg turn moves it 3.8 cm, and the car
    drifts; a bike 0.7 m away then has bearings 3 deg apart in the two pictures (offline: runs/bikepark_two)."""
    order = sorted(range(len(views)), key=lambda i: -views[i].heading)
    kept = []
    for k, i in enumerate(order):
        v, rows = views[i], []
        for b in v.bikes:
            x1, _, x2, _ = b.box
            if (k > 0 and x1 <= edge) or (k < len(order) - 1 and x2 >= v.width - edge):
                continue
            rows.append((v.bearing((x1 + x2) / 2.0, depth), b))
        kept.append(rows)
    splits, clear = [], []
    for k in range(len(order) - 1):
        a, b = views[order[k]], views[order[k + 1]]
        lo = a.heading - a.hfov / 2.0 + margin           # the left picture's right side, the margin inside
        hi = b.heading + b.hfov / 2.0 - margin           # the right picture's left side
        s, d = _split(sorted(c for c, _ in kept[k] + kept[k + 1]), lo, hi)
        splits.append(s)
        clear.append(d)
    out = []
    for k, i in enumerate(order):
        left = splits[k - 1] if k > 0 else math.inf
        right = splits[k] if k < len(splits) else -math.inf
        out += [(i, b) for c, b in sorted(kept[k], key=lambda cb: -cb[0]) if right < c <= left]
    return Merged(out, order, splits, clear, list(views), depth)


_DETECTORS = {}


def detector(path=None):
    """The detector of this process (loaded on first use)."""
    path = path or model_path()
    if path not in _DETECTORS:
        _DETECTORS[path] = BikeDetector(path)
    return _DETECTORS[path]
