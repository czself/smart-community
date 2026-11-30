"""Retrain the e-bike detector with labelled photos from the car (tools/bikes_label.py) mixed with synthetic
pictures (tools/bikes_data.py), test it on photos it has not seen, and install it only if it is clearly better.

  python bikes_real.py train --photos DIR [--photos DIR2 ...] [--out OUT] [--synth SYNTH/data.yaml] [--base PT]
                             [--epochs 30] [--repeat 10] [--n-synth 1500] [--holdout GROUP ...] [--device 0]
      one model on all 'checked' photos (except --holdout groups): OUT/bikes_yolo11n.onnx, .pt, .json
  python bikes_real.py cv --photos DIR ... --out OUT [--old MODEL] [same training options]
      leave one group out: for every group a model trained without it counts that group's photos; the old model
      counts all of them; OUT/cv.json and OUT/cv.md (per photo right or wrong, old and new), 'better' or not
  python bikes_real.py eval --photos DIR ... --model A.onnx [--model B.onnx]
      count the photos with given models (no training; also on the car's Python 3.8 with onnxruntime only)
  python bikes_real.py install --candidate OUT/bikes_yolo11n.onnx --report CV/cv.json [--force]
      copy the model into data/bikes/ only if the cv report says it is clearly better (old one backed up)

Counting is that of tasks._bikes over the whole picture: a parking photo is right when the standing and the
fallen counts are both right, any other photo when the number of bikes is. Detections centred in an 'ignore'
region are not counted. The detector threshold is the car's (vision/bikes.py, conf 0.35) and is not tuned here.
Data set: the training photos repeated --repeat times (so a few photos weigh against the synthetic set), their
ignore regions painted grey (114, the letterbox colour), --n-synth random synthetic training pictures; the
validation list (used by ultralytics only for its own numbers) is synthetic val pictures plus the training
photos, never a held-out group. The last weights are used (no picking the best epoch on any test photo).
Training needs ultralytics + torch (the vision venv in WSL); eval and install need only onnxruntime / nothing.
"""
import argparse
import datetime
import json
import math
import os
import posixpath
import shutil
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PKG, 'src'))
import bikes_label as L  # noqa: E402
from bikes_data import imread, imwrite  # noqa: E402

MODEL_NAME = 'bikes_yolo11n.onnx'
INSTALL = os.path.join(PKG, 'data', 'bikes', MODEL_NAME)
REPO = os.path.normpath(os.path.join(PKG, '..', '..', '..'))
COCO_WEIGHTS = os.path.join(REPO, 'sc_ws', 'src', 'sc_vision', 'models', 'yolo11n.pt')
SYNTH_BASE = os.path.expanduser('~/sc_bikes/train/bikes/weights/best.pt')        # the synthetic-only model of 11-02
SYNTH_DATA = os.path.expanduser('~/sc_bikes/synth/data.yaml')
BACKUP = os.path.join(REPO, 'runs', 'finals', 'bikes_backup')
GREY = 114


def default_base():
    return SYNTH_BASE if os.path.isfile(SYNTH_BASE) else COCO_WEIGHTS


# ------------------------------------------------------------------ photos
def collect(photo_dirs, use_auto=False):
    """{key: (root, rel, entry)} of the labelled photos; key = rel (one directory) or 'dirname/rel'."""
    out = {}
    for root in photo_dirs:
        doc = L.load_dir(root)
        for rel, e in doc['images'].items():
            if e['status'] == 'checked' or (use_auto and e['status'] == 'auto'):
                key = rel if len(photo_dirs) == 1 else posixpath.join(os.path.basename(os.path.normpath(root)), rel)
                out[key] = (root, rel, e)
    return out


def _link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _split(data_yaml):
    import bikes_train
    return bikes_train.split_dirs(data_yaml)


def _pictures(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(L.EXTS)) if d and os.path.isdir(d) else []


def build_dataset(photo_dirs, out, holdout=(), synth=None, n_synth=0, n_synth_val=200, repeat=1, seed=0, use_auto=False,
                  max_side=960):
    """YOLO data set in out/ (images/, labels/, train.txt, val.txt, data.yaml, manifest.json); returns the manifest.
    Photos larger than max_side pixels are scaled down (the labels are fractions of the picture)."""
    if os.path.isdir(out):
        shutil.rmtree(out)
    idir, ldir = os.path.join(out, 'images'), os.path.join(out, 'labels')
    os.makedirs(idir)
    os.makedirs(ldir)
    photos = collect(photo_dirs, use_auto)
    hold = set(holdout)
    train, val, used, held = [], [], [], []
    for key in sorted(photos):
        root, rel, e = photos[key]
        if e['group'] in hold:
            held.append(key)
            continue
        used.append(key)
        flat = L.flat_name(posixpath.splitext(key)[0])
        src = os.path.join(root, rel)
        ignore = [b['box'] for b in e['boxes'] if b['cls'] == 'ignore']
        img_path = os.path.join(idir, flat + '.jpg')
        w, h = e['size']
        if ignore or max(w, h) > max_side or not rel.lower().endswith(('.jpg', '.jpeg')):
            img = imread(src)
            for x1, y1, x2, y2 in ignore:
                img[y1:y2, x1:x2] = GREY
            if max(w, h) > max_side:                    # training is at 640: smaller files load much faster
                k = max_side / max(w, h)
                img = cv2.resize(img, (int(round(w * k)), int(round(h * k))), interpolation=cv2.INTER_AREA)
            imwrite(img_path, img, (cv2.IMWRITE_JPEG_QUALITY, 95))
        else:
            shutil.copyfile(src, img_path)
        lab_path = os.path.join(ldir, flat + '.txt')
        with open(lab_path, 'w') as f:
            f.write(''.join(line + '\n' for line in L.yolo_lines(e)))
        train.append(img_path)
        val.append(img_path)
        for k in range(1, repeat):
            _link(img_path, os.path.join(idir, '%s_r%d.jpg' % (flat, k)))
            _link(lab_path, os.path.join(ldir, '%s_r%d.txt' % (flat, k)))
            train.append(os.path.join(idir, '%s_r%d.jpg' % (flat, k)))
    n_tr = n_va = 0
    if synth:
        tr_dir, va_dir, names = _split(synth)
        if list(names) != list(L.NAMES):
            raise SystemExit('synthetic set classes %s, expected %s' % (names, list(L.NAMES)))
        rng = np.random.default_rng(seed)
        for pics, n, lst in ((_pictures(tr_dir), n_synth, train), (_pictures(va_dir), n_synth_val, val)):
            pick = sorted(rng.choice(len(pics), min(n, len(pics)), replace=False)) if pics and n else []
            lst[:0] = [os.path.abspath(pics[i]) for i in pick]
            if lst is train:
                n_tr = len(pick)
            else:
                n_va = len(pick)
    for name, lst in (('train.txt', train), ('val.txt', val)):
        with open(os.path.join(out, name), 'w') as f:
            f.write(''.join(p + '\n' for p in lst))
    with open(os.path.join(out, 'data.yaml'), 'w', encoding='utf-8') as f:
        f.write('# e-bike photos from the car + synthetic pictures (tools/bikes_real.py)\npath: %s\ntrain: train.txt\n'
                'val: val.txt\nnames:\n%s' % (os.path.abspath(out), ''.join('  %d: %s\n' % (i, n) for i, n in enumerate(L.NAMES))))
    manifest = {'photos': [os.path.abspath(p) for p in photo_dirs], 'train_real': used, 'holdout_real': held,
                'holdout': sorted(hold), 'repeat': repeat, 'synth': synth and os.path.abspath(synth),
                'synth_train': n_tr, 'synth_val': n_va, 'train_list': len(train)}
    with open(os.path.join(out, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    return manifest


# ------------------------------------------------------------------ training
def ultralytics_train(data_yaml, work, base, epochs=30, imgsz=640, batch=16, device='0', workers=4):
    os.environ.setdefault('YOLO_OFFLINE', 'true')
    from ultralytics import YOLO
    YOLO(base).train(data=data_yaml, epochs=epochs, imgsz=imgsz, batch=batch, workers=workers, device=device,
                     project=os.path.abspath(work), name='bikes', exist_ok=True, plots=False, seed=0, val=False,
                     close_mosaic=min(5, epochs), hsv_h=0.05, degrees=3.0, fliplr=0.5, verbose=False)
    return os.path.join(os.path.abspath(work), 'bikes', 'weights', 'last.pt')


def export_and_check(pt, imgsz, onnx_pkgs, images):
    import bikes_train
    onnx = bikes_train.export_onnx(pt, imgsz, onnx_pkgs)
    info = {}
    if images:
        agree, boxes = bikes_train.agreement(onnx, pt, images, imgsz)
        info['onnx_vs_ultralytics'] = {'boxes': boxes, 'same': round(agree, 4)}
    return onnx, info


def train_round(photo_dirs, out, synth=None, base=None, epochs=30, imgsz=640, batch=16, device='0', workers=4,
                holdout=(), n_synth=1500, n_synth_val=200, repeat=10, seed=0, use_auto=False, onnx_pkgs='',
                trainer=None, exporter=None):
    """Data set -> training -> ONNX in out/ (bikes_yolo11n.onnx / .pt / .json); returns the note (.json)."""
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    man = build_dataset(photo_dirs, os.path.join(out, 'data'), holdout, synth, n_synth, n_synth_val, repeat, seed, use_auto)
    t1 = time.time()
    base = base or default_base()
    pt = (trainer or ultralytics_train)(os.path.join(out, 'data', 'data.yaml'), os.path.join(out, 'train'), base,
                                        epochs=epochs, imgsz=imgsz, batch=batch, device=device, workers=workers)
    t2 = time.time()
    check = sorted(os.path.join(out, 'data', 'images', L.flat_name(posixpath.splitext(k)[0]) + '.jpg')
                   for k in man['train_real'])[:20]
    onnx, info = (exporter or export_and_check)(pt, imgsz, onnx_pkgs, check)
    stem = os.path.join(out, MODEL_NAME[:-5])
    shutil.copyfile(onnx, stem + '.onnx')
    shutil.copyfile(pt, stem + '.pt')
    t3 = time.time()
    note = {'date': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), 'base': os.path.abspath(base), 'epochs': epochs,
            'imgsz': imgsz, 'names': list(L.NAMES)}
    note.update({k: man[k] for k in ('photos', 'holdout', 'train_real', 'holdout_real', 'repeat', 'synth',
                                     'synth_train', 'synth_val')})
    note.update(info)
    note['seconds'] = {'data': round(t1 - t0, 1), 'train': round(t2 - t1, 1), 'export': round(t3 - t2, 1),
                       'total': round(t3 - t0, 1)}
    with open(stem + '.json', 'w', encoding='utf-8') as f:
        json.dump(note, f, ensure_ascii=False, indent=1)
    return note


# ------------------------------------------------------------------ counting
def _iou(a, b):
    inter = L._inter(a, b)
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def evaluate(entries, found):
    """entries {key: entry}, found {key: [detections with .box, .fallen]} -> (rows, total)."""
    rows = []
    total = {'photos': 0, 'right': 0, 'count_error': 0, 'boxes': {'truth': 0, 'found': 0, 'matched': 0, 'state_right': 0}}
    for key in sorted(entries):
        e = entries[key]
        ign = [b['box'] for b in e['boxes'] if b['cls'] == 'ignore']
        dets = [d for d in found.get(key, [])
                if not any(g[0] <= (d.box[0] + d.box[2]) / 2 <= g[2] and g[1] <= (d.box[1] + d.box[3]) / 2 <= g[3] for g in ign)]
        truth = list(L.counts(e))
        got = [sum(not d.fallen for d in dets), sum(bool(d.fallen) for d in dets)]
        area = L.area(key, e)
        if area == 'parking':
            right, err = truth == got, abs(truth[0] - got[0]) + abs(truth[1] - got[1])
        else:
            right, err = sum(truth) == sum(got), abs(sum(truth) - sum(got))
        tb = [b for b in e['boxes'] if b['cls'] != 'ignore']
        pairs = sorted(((_iou(t['box'], d.box), i, j) for i, t in enumerate(tb) for j, d in enumerate(dets)), reverse=True)
        ti, dj, matched, state = set(), set(), 0, 0
        for iou, i, j in pairs:
            if iou < 0.5:
                break
            if i in ti or j in dj:
                continue
            ti.add(i)
            dj.add(j)
            matched += 1
            state += (tb[i]['cls'] == 'fallen') == bool(dets[j].fallen)
        rows.append({'file': key, 'group': e['group'], 'area': area, 'truth': truth, 'found': got, 'right': right,
                     'error': err, 'matched': matched, 'state_right': state})
        total['photos'] += 1
        total['right'] += right
        total['count_error'] += err
        b = total['boxes']
        b['truth'] += len(tb)
        b['found'] += len(dets)
        b['matched'] += matched
        b['state_right'] += state
    return rows, total


def clearly_better(old, new):
    """(bool, why): on the same photos, at least max(2, 20 %) more photos counted right and fewer bikes miscounted."""
    if old.get('photos') != new.get('photos'):
        return False, '新旧模型测的照片数不同（%s / %s）' % (old.get('photos'), new.get('photos'))
    need = max(2, int(math.ceil(0.2 * new['photos'])))
    gain = new['right'] - old['right']
    if gain < need:
        return False, '新模型数对 %d/%d 张，旧模型 %d 张：多对 %d 张，不到 %d 张' % (new['right'], new['photos'], old['right'], gain, need)
    if new['count_error'] >= old['count_error']:
        return False, '数对的照片多了，但数错的车总数没有减少（%d vs %d）' % (new['count_error'], old['count_error'])
    return True, '新模型数对 %d/%d 张，旧模型 %d 张；数错的车 %d → %d' % (new['right'], new['photos'], old['right'],
                                                                 old['count_error'], new['count_error'])


def model_detector(path, conf=0.35):
    from sc_finals.vision.bikes import BikeDetector
    det = BikeDetector(path, conf=conf)
    return lambda image, key: det(image)


def detect(photos, keys, run):
    return {k: run(imread(os.path.join(photos[k][0], photos[k][1])), k) for k in keys}


def table(rows_by_model, names):
    """Markdown: one line per photo, the counts of each model (standing/fallen) with right or wrong."""
    first = rows_by_model[0]
    lines = ['| 照片 | 组 | 计数方式 | 真值 站/倒 | ' + ' | '.join(names) + ' |', '|---' * (4 + len(names)) + '|']
    for k, r in enumerate(first):
        cells = ['%d/%d %s' % (rows[k]['found'][0], rows[k]['found'][1], '对' if rows[k]['right'] else '错') for rows in rows_by_model]
        lines.append('| %s | %s | %s | %d/%d | %s |' % (r['file'], r['group'], '停车区' if r['area'] == 'parking' else '街区',
                                                        r['truth'][0], r['truth'][1], ' | '.join(cells)))
    return lines


def summary_line(name, t):
    b = t['boxes']
    return '%s：数对 %d/%d 张，数错的车共 %d 辆；框 %d 个真值里找到 %d 个（另多出 %d 个），找到的里站立 / 倒伏判对 %d 个' % (
        name, t['right'], t['photos'], t['count_error'], b['truth'], b['matched'], b['found'] - b['matched'], b['state_right'])


def cross_validate(photo_dirs, out, old_model=INSTALL, groups=None, detector_factory=None, use_auto=False, **train_kw):
    """Leave one group out; writes out/cv.json and out/cv.md; returns the report."""
    factory = detector_factory or model_detector
    photos = collect(photo_dirs, use_auto)
    entries = {k: v[2] for k, v in photos.items()}
    groups = sorted(groups or {e['group'] for e in entries.values()})
    entries = {k: e for k, e in entries.items() if e['group'] in groups}          # both models count the same photos
    os.makedirs(out, exist_ok=True)
    found_old = detect(photos, sorted(entries), factory(old_model))
    found_new, folds = {}, []
    for g in groups:
        keys = sorted(k for k, e in entries.items() if e['group'] == g)
        fold_dir = os.path.join(out, 'fold_' + L.flat_name(g))
        note = train_round(photo_dirs, fold_dir, holdout=[g], use_auto=use_auto, **train_kw)
        found_new.update(detect(photos, keys, factory(os.path.join(fold_dir, MODEL_NAME))))
        folds.append({'group': g, 'photos': keys, 'seconds': note['seconds']})
        print('fold %s: %d photos, %.0f s' % (g, len(keys), note['seconds']['total']), flush=True)
    rows_old, old = evaluate(entries, found_old)
    rows_new, new = evaluate(entries, found_new)
    better, why = clearly_better(old, new)
    report = {'date': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), 'photos': [os.path.abspath(p) for p in photo_dirs],
              'old_model': os.path.abspath(old_model), 'train': {k: v for k, v in train_kw.items() if k not in ('trainer', 'exporter')},
              'folds': folds, 'old': old, 'new': new, 'rows_old': rows_old, 'rows_new': rows_new, 'better': better, 'why': why}
    with open(os.path.join(out, 'cv.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=str)
    md = ['# 非机动车：留一组测试（%s）' % report['date'], '',
          '每组用"没见过这一组"的新模型数；旧模型是 %s。' % report['old_model'], '',
          '- ' + summary_line('旧模型', old), '- ' + summary_line('新模型（留一组）', new),
          '- 换不换：%s（%s）' % ('换' if better else '不换', why), ''] + table([rows_old, rows_new], ['旧模型', '新模型'])
    with open(os.path.join(out, 'cv.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    return report


def install(candidate, report, dest=INSTALL, force=False, backup_dir=BACKUP):
    with open(report, encoding='utf-8') as f:
        rep = json.load(f)
    if not rep.get('better') and not force:
        raise SystemExit('不换模型：%s（确实要换加 --force）' % rep.get('why'))
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(backup_dir, exist_ok=True)
    for ext in ('.onnx', '.json'):
        if os.path.isfile(dest[:-5] + ext):
            shutil.copyfile(dest[:-5] + ext, os.path.join(backup_dir, '%s_%s%s' % (os.path.basename(dest[:-5]), stamp, ext)))
    shutil.copyfile(candidate, dest)
    note = {}
    if os.path.isfile(candidate[:-5] + '.json'):
        with open(candidate[:-5] + '.json', encoding='utf-8') as f:
            note = json.load(f)
    note['cv'] = {'report': os.path.abspath(report), 'old': rep.get('old'), 'new': rep.get('new'), 'why': rep.get('why'),
                  'forced': bool(force and not rep.get('better'))}
    with open(dest[:-5] + '.json', 'w', encoding='utf-8') as f:
        json.dump(note, f, ensure_ascii=False, indent=1)
    return dest


# ------------------------------------------------------------------ command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd')
    for name in ('train', 'cv', 'eval', 'install'):
        p = sub.add_parser(name)
        if name != 'install':
            p.add_argument('--photos', action='append', required=True)
            p.add_argument('--use-auto', action='store_true', help="also photos whose boxes nobody checked ('auto')")
        if name in ('train', 'cv'):
            p.add_argument('--out', default=os.path.expanduser('~/sc_bikes/real_' + name))
            p.add_argument('--synth', default=SYNTH_DATA if os.path.isfile(SYNTH_DATA) else None)
            p.add_argument('--base', default=None, help='start weights (default: the synthetic model, else COCO yolo11n)')
            p.add_argument('--epochs', type=int, default=30)
            p.add_argument('--repeat', type=int, default=10)
            p.add_argument('--n-synth', type=int, default=1500)
            p.add_argument('--imgsz', type=int, default=640)
            p.add_argument('--batch', type=int, default=16)
            p.add_argument('--workers', type=int, default=8)
            p.add_argument('--device', default='0')
            p.add_argument('--onnx-pkgs', default=os.environ.get('SC_ONNX_PKGS', ''))
        if name == 'train':
            p.add_argument('--holdout', action='append', default=[])
        if name == 'cv':
            p.add_argument('--old', default=INSTALL)
            p.add_argument('--group', action='append', default=None, help='only these groups (default: every group)')
        if name == 'eval':
            p.add_argument('--model', action='append', default=None)
        if name == 'install':
            p.add_argument('--candidate', required=True)
            p.add_argument('--report', required=True)
            p.add_argument('--dest', default=INSTALL)
            p.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    if not a.cmd:
        ap.print_help()
        return 2
    if a.cmd in ('train', 'cv'):
        kw = dict(synth=a.synth, base=a.base, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                  workers=a.workers, n_synth=a.n_synth, repeat=a.repeat, onnx_pkgs=a.onnx_pkgs, use_auto=a.use_auto)
        if a.cmd == 'train':
            note = train_round(a.photos, a.out, holdout=a.holdout, **kw)
            print(json.dumps(note, ensure_ascii=False, indent=1))
        else:
            rep = cross_validate(a.photos, a.out, old_model=a.old, groups=a.group, **kw)
            with open(os.path.join(a.out, 'cv.md'), encoding='utf-8') as f:
                print(f.read())
            return 0 if rep['better'] else 3
    elif a.cmd == 'eval':
        photos = collect(a.photos, a.use_auto)
        entries = {k: v[2] for k, v in photos.items()}
        models = a.model or [INSTALL]
        rows = []
        for m in models:
            r, t = evaluate(entries, detect(photos, sorted(photos), model_detector(m)))
            rows.append(r)
            print(summary_line(m, t))
        print('\n'.join(table(rows, [os.path.basename(os.path.dirname(m)) + '/' + os.path.basename(m) for m in models])))
    elif a.cmd == 'install':
        print('已换：%s' % install(a.candidate, a.report, a.dest, a.force))
    return 0


if __name__ == '__main__':
    sys.exit(main())
