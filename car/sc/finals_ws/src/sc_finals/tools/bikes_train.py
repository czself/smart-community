"""Train the e-bike detector (YOLO11n, classes 0 standing / 1 fallen) and install it for the car.

  python bikes_train.py --data SYNTH/data.yaml [--data REAL/data.yaml ...] [--val REAL/data.yaml]
                        [--epochs 40] [--imgsz 640] [--batch 32] [--work DIR] [--weights yolo11n.pt]
                        [--device 0] [--install ../data/bikes/bikes_yolo11n.onnx]

Every --data set (YOLO format: images/{train,val}, labels/{train,val}, data.yaml with the same class
names) is trained on together, e.g. the synthetic set (tools/bikes_data.py synth) plus photos from the
car labelled in YOLO format; validation uses --val, else the val split of the last --data set. The best
weights are exported to ONNX (input size variable, opset 17: onnxruntime 1.19 on the car's Python 3.8),
compared on the validation images with ultralytics (sc_finals.vision.bikes must give the same boxes)
and copied to --install, with bikes_yolo11n.json next to it (data sets, epochs, mAP, agreement, date).
Needs ultralytics + torch (the vision venv in WSL); onnx / onnxslim for the export from --onnx-pkgs (a pip
--target directory, appended to sys.path only for the export: its own numpy must not shadow the venv's).
"""
import argparse
import datetime
import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, 'src'))
INSTALL = os.path.join(PKG, 'data', 'bikes', 'bikes_yolo11n.onnx')
WEIGHTS = os.path.normpath(os.path.join(PKG, '..', '..', '..', 'sc_ws', 'src', 'sc_vision', 'models', 'yolo11n.pt'))


def split_dirs(data_yaml):
    """(train dir, val dir or None, names) of one YOLO data.yaml, as absolute paths."""
    import yaml
    with open(data_yaml, encoding='utf-8') as f:
        d = yaml.safe_load(f)
    root = d.get('path') or '.'
    if not os.path.isabs(root):
        root = os.path.join(os.path.dirname(os.path.abspath(data_yaml)), root)
    names = d['names']
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    val = d.get('val')
    return os.path.join(root, d['train']), (os.path.join(root, val) if val else None), names


def combined_yaml(datas, val, work):
    trains, names, vals = [], None, []
    for path in datas:
        tr, va, nm = split_dirs(path)
        if names is not None and nm != names:
            raise SystemExit('class names differ: %s %s vs %s' % (path, nm, names))
        names = nm
        trains.append(tr)
        vals.append(va)
    if val:
        vals = [split_dirs(val)[1]]
    vdir = next((v for v in reversed(vals) if v), None)
    if vdir is None:
        raise SystemExit('no validation split')
    out = os.path.join(work, 'data_combined.yaml')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('train: %s\nval: %s\nnames:\n%s' % (json.dumps(trains), json.dumps(vdir),
                                                    ''.join('  %d: %s\n' % (i, n) for i, n in enumerate(names))))
    return out, vdir, names


def agreement(onnx_path, pt_path, images, imgsz, conf=0.35):
    """Fraction of ultralytics boxes that the ONNX runtime path reproduces (same class, IoU >= 0.9)."""
    import cv2
    from ultralytics import YOLO
    from sc_finals.vision.bikes import BikeDetector
    ref, det = YOLO(pt_path), BikeDetector(onnx_path, imgsz=imgsz, conf=conf)
    total = same = 0
    for path in images:
        img = cv2.imread(path)
        r = ref.predict(img, imgsz=imgsz, conf=conf, iou=0.5, verbose=False, device='cpu')[0]
        mine = det(img)
        for box, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            total += 1
            for b in mine:
                ix = max(0, min(box[2], b.box[2]) - max(box[0], b.box[0])) * max(0, min(box[3], b.box[3]) - max(box[1], b.box[1]))
                union = (box[2] - box[0]) * (box[3] - box[1]) + (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]) - ix
                if b.name == det.names[c] and ix / max(union, 1e-9) >= 0.9:
                    same += 1
                    break
    return same / max(total, 1), total


def export_onnx(pt_path, imgsz, onnx_pkgs=''):
    """ONNX for the car: input size variable, opset 17 (onnxruntime 1.19 on Python 3.8); returns its path."""
    if onnx_pkgs and onnx_pkgs not in sys.path:
        sys.path.append(onnx_pkgs)
    from ultralytics import YOLO
    return YOLO(pt_path).export(format='onnx', imgsz=imgsz, dynamic=True, simplify=True, opset=17, device='cpu')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--data', action='append', required=True)
    ap.add_argument('--val')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--device', default='0')
    ap.add_argument('--weights', default=WEIGHTS)
    ap.add_argument('--work', default=os.path.expanduser('~/sc_bikes/train'))
    ap.add_argument('--install', default=INSTALL)
    ap.add_argument('--onnx-pkgs', default='')
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    data, vdir, names = combined_yaml(a.data, a.val, a.work)
    from ultralytics import YOLO
    model = YOLO(a.weights)
    model.train(data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=a.device,
                project=a.work, name='bikes', exist_ok=True, plots=False, patience=15, seed=0, close_mosaic=5,
                hsv_h=0.05, degrees=3.0, fliplr=0.5, verbose=False)
    best = os.path.join(a.work, 'bikes', 'weights', 'best.pt')
    metrics = YOLO(best).val(data=data, imgsz=a.imgsz, batch=a.batch, device=a.device, plots=False, verbose=False)
    per_class = {names[int(c)]: round(float(m), 4) for c, m in zip(metrics.box.ap_class_index, metrics.box.maps[metrics.box.ap_class_index])}
    onnx_path = export_onnx(best, a.imgsz, a.onnx_pkgs)
    images = sorted(glob.glob(os.path.join(vdir, '*.jpg')) + glob.glob(os.path.join(vdir, '*.png')))[:40]
    agree, boxes = agreement(onnx_path, best, images, a.imgsz)
    os.makedirs(os.path.dirname(os.path.abspath(a.install)), exist_ok=True)
    shutil.copyfile(onnx_path, a.install)
    note = {'date': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), 'data': a.data, 'val': vdir, 'names': names,
            'epochs': a.epochs, 'imgsz': a.imgsz, 'weights': os.path.basename(a.weights),
            'map50': round(float(metrics.box.map50), 4), 'map50_95': round(float(metrics.box.map), 4),
            'map50_95_per_class': per_class, 'onnx_vs_ultralytics': {'boxes': boxes, 'same': round(agree, 4)}}
    with open(os.path.splitext(a.install)[0] + '.json', 'w', encoding='utf-8') as f:
        json.dump(note, f, ensure_ascii=False, indent=1)
    print(json.dumps(note, ensure_ascii=False))
    return 0 if agree >= 0.95 else 1


if __name__ == '__main__':
    sys.exit(main())
