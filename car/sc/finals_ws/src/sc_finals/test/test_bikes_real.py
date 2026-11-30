"""Retraining the e-bike detector on labelled photos from the car (tools/bikes_real.py): the YOLO data set
(groups held out, photos repeated, ignore regions painted out, synthetic pictures mixed in), counting
right or wrong per photo the way tasks._bikes counts, the leave-one-group-out loop, the rule for installing
a new model, and a one-epoch training run (only where ultralytics is installed: the vision venv, not the car)."""
import glob
import json
import os
import sys

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
import bikes_label as L  # noqa: E402
import bikes_real as R  # noqa: E402

REAL = os.path.join(HERE, 'data', 'bikes_real')


def write_img(path, w=96, h=54, value=60):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode('.jpg', np.full((h, w, 3), value, np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 100])
    buf.tofile(path)


def photo_set(root, status='checked'):
    """g0: two photos (one with an ignore region), g1: one parking photo, g2: one photo without bikes,
    plus one photo the model labelled that nobody checked."""
    spec = {'g0/a.jpg': [('standing', (10, 10, 30, 50)), ('ignore', (60, 0, 90, 20))],
            'g0/b.jpg': [('fallen', (5, 30, 60, 50))],
            'bike_park_1.jpg': [('standing', (10, 10, 30, 50)), ('fallen', (40, 30, 90, 50))],
            'empty_2.jpg': [],
            'auto_3.jpg': [('standing', (1, 1, 20, 40))]}
    doc = L.new_doc()
    for rel, boxes in spec.items():
        write_img(os.path.join(root, rel))
    L.scan(doc, root)
    for rel, boxes in spec.items():
        e = doc['images'][rel]
        e['boxes'] = [{'cls': c, 'box': list(b)} for c, b in boxes]
        e['status'] = 'auto' if rel.startswith('auto') else status
    doc['images']['bike_park_1.jpg']['group'] = 'g1'
    doc['images']['empty_2.jpg']['group'] = 'g2'
    L.save(os.path.join(root, L.LABELS), doc)
    return doc


def synth_set(root, n_train=4, n_val=2):
    for split, n in (('train', n_train), ('val', n_val)):
        for i in range(n):
            write_img(os.path.join(root, 'images', split, '%s_%d.jpg' % (split, i)), 64, 48, 90)
            os.makedirs(os.path.join(root, 'labels', split), exist_ok=True)
            with open(os.path.join(root, 'labels', split, '%s_%d.txt' % (split, i)), 'w') as f:
                f.write('0 0.5 0.5 0.2 0.4\n')
    with open(os.path.join(root, 'data.yaml'), 'w') as f:
        f.write('path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: standing\n  1: fallen\n' % root)
    return os.path.join(root, 'data.yaml')


def read_list(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def test_dataset_holds_groups_out_repeats_photos_and_paints_ignore_regions(tmp_path):
    photos = str(tmp_path / 'photos')
    photo_set(photos)
    synth = synth_set(str(tmp_path / 'synth'))
    out = str(tmp_path / 'ds')
    man = R.build_dataset([photos], out, holdout=['g1'], synth=synth, n_synth=3, n_synth_val=1, repeat=3)
    train, val = read_list(os.path.join(out, 'train.txt')), read_list(os.path.join(out, 'val.txt'))
    names = [os.path.basename(p) for p in train]
    assert sum('bike_park_1' in n for n in names + [os.path.basename(p) for p in val]) == 0       # held out
    assert sum('auto_3' in n for n in names) == 0                                                    # not checked
    assert sum(n.startswith('g0__a') for n in names) == 3 and sum(n.startswith('empty_2') for n in names) == 3
    assert sum('/synth/' in p.replace(os.sep, '/') for p in train) == 3
    assert len(val) == 1 + 3                                     # synthetic val + each real training photo once
    assert man['train_real'] == ['empty_2.jpg', 'g0/a.jpg', 'g0/b.jpg'] and man['holdout_real'] == ['bike_park_1.jpg']
    img = R.imread(os.path.join(out, 'images', 'g0__a.jpg'))
    assert abs(int(img[2:18, 62:88].mean()) - 114) <= 2 and abs(int(img[30:50, 2:50].mean()) - 60) <= 2
    lab = os.path.join(out, 'labels', 'g0__b.txt')
    assert [line.split()[0] for line in read_list(lab)] == ['1']
    assert read_list(os.path.join(out, 'labels', 'empty_2.txt')) == []
    with open(os.path.join(out, 'data.yaml')) as f:
        text = f.read()
    assert 'train.txt' in text and '0: standing' in text and '1: fallen' in text
    R.build_dataset([photos], out, max_side=48)                    # big photos are scaled down, labels unchanged
    assert R.imread(os.path.join(out, 'images', 'g0__b.jpg')).shape[:2] == (27, 48)
    assert [line.split()[0] for line in read_list(lab)] == ['1']


class Det:
    def __init__(self, box, fallen=False):
        self.box, self.fallen = tuple(box), fallen
        self.name = 'fallen' if fallen else 'standing'


def test_counting_right_or_wrong_per_photo():
    entries = {
        'bike_park_1.jpg': {'size': [400, 200], 'group': 'p', 'status': 'checked', 'boxes': [
            {'cls': 'standing', 'box': [10, 10, 50, 90]}, {'cls': 'standing', 'box': [60, 10, 100, 90]},
            {'cls': 'fallen', 'box': [120, 60, 220, 90]}, {'cls': 'ignore', 'box': [300, 0, 400, 50]}]},
        'A_street_2.jpg': {'size': [400, 200], 'group': 'a', 'status': 'checked', 'boxes': [
            {'cls': 'standing', 'box': [10, 10, 50, 90]}, {'cls': 'fallen', 'box': [120, 60, 220, 90]}]},
        'fire_3.jpg': {'size': [400, 200], 'group': 'f', 'status': 'checked', 'boxes': []},
    }
    found = {
        'bike_park_1.jpg': [Det((12, 12, 50, 88)), Det((60, 12, 98, 90)), Det((120, 60, 220, 90), True),
                            Det((320, 5, 360, 40), True)],                          # in the ignore region: not counted
        'A_street_2.jpg': [Det((12, 12, 50, 88), True), Det((120, 60, 220, 90))],  # states swapped: a street counts all
        'fire_3.jpg': [Det((100, 100, 150, 150))],
    }
    rows, total = R.evaluate(entries, found)
    by = {r['file']: r for r in rows}
    assert by['bike_park_1.jpg']['truth'] == [2, 1] and by['bike_park_1.jpg']['found'] == [2, 1]
    assert by['bike_park_1.jpg']['right'] and by['bike_park_1.jpg']['area'] == 'parking'
    assert by['A_street_2.jpg']['right'] and by['A_street_2.jpg']['area'] == 'street'
    assert not by['fire_3.jpg']['right']
    assert total['photos'] == 3 and total['right'] == 2 and total['count_error'] == 1
    assert total['boxes'] == {'truth': 5, 'found': 6, 'matched': 5, 'state_right': 3}


def test_a_new_model_goes_in_only_when_clearly_better():
    old = {'photos': 20, 'right': 5, 'count_error': 40}
    assert R.clearly_better(old, {'photos': 20, 'right': 12, 'count_error': 10})[0]
    assert not R.clearly_better(old, {'photos': 20, 'right': 6, 'count_error': 10})[0]       # one photo more: chance
    assert not R.clearly_better(old, {'photos': 20, 'right': 12, 'count_error': 45})[0]      # more bikes miscounted
    assert not R.clearly_better(old, {'photos': 19, 'right': 12, 'count_error': 10})[0]      # not the same photos


def fake_trainer(calls):
    def train(data_yaml, work, base, **kw):
        calls.append({'data': data_yaml, 'train': read_list(os.path.join(os.path.dirname(data_yaml), 'train.txt')),
                      'base': base, 'kw': kw})
        os.makedirs(work, exist_ok=True)
        pt = os.path.join(work, 'last.pt')
        with open(pt, 'w') as f:
            f.write('weights %d' % len(calls))
        return pt

    def export(pt, imgsz, onnx_pkgs, images):
        onnx = pt[:-3] + '.onnx'
        with open(pt) as f, open(onnx, 'w') as g:
            g.write('ONNX ' + f.read())
        return onnx, {'checked_images': len(images)}
    return train, export


def test_one_training_round_with_a_fake_trainer(tmp_path):
    photos = str(tmp_path / 'photos')
    photo_set(photos)
    synth = synth_set(str(tmp_path / 'synth'))
    calls = []
    train, export = fake_trainer(calls)
    out = str(tmp_path / 'round')
    note = R.train_round([photos], out, synth=synth, base='base.pt', epochs=3, holdout=['g0'], n_synth=2, repeat=2,
                         trainer=train, exporter=export)
    assert len(calls) == 1 and calls[0]['base'] == 'base.pt' and calls[0]['kw']['epochs'] == 3
    assert not any('g0__' in p for p in calls[0]['train'])
    with open(os.path.join(out, R.MODEL_NAME)) as f:
        assert f.read() == 'ONNX weights 1'
    assert os.path.isfile(os.path.join(out, R.MODEL_NAME[:-5] + '.pt'))
    with open(os.path.join(out, R.MODEL_NAME[:-5] + '.json'), encoding='utf-8') as f:
        saved = json.load(f)
    assert saved == note
    assert note['holdout'] == ['g0'] and note['train_real'] == ['bike_park_1.jpg', 'empty_2.jpg']
    assert note['synth_train'] == 2 and note['repeat'] == 2 and set(note['seconds']) >= {'data', 'train', 'export', 'total'}


def test_leave_one_group_out_with_fakes(tmp_path):
    photos = str(tmp_path / 'photos')
    doc = photo_set(photos)
    synth = synth_set(str(tmp_path / 'synth'))
    calls = []
    train, export = fake_trainer(calls)
    truth = {rel: e for rel, e in doc['images'].items() if e['status'] == 'checked'}
    seen = []

    def detector(model):
        with open(model) as f:
            text = f.read()

        def run(image, rel):
            seen.append((text, rel))
            if text == 'OLD':                                  # the old model: one bike too many everywhere
                return [Det((0, 0, 20, 40))] + [Det(b['box'], b['cls'] == 'fallen') for b in truth[rel]['boxes'] if b['cls'] != 'ignore']
            return [Det(b['box'], b['cls'] == 'fallen') for b in truth[rel]['boxes'] if b['cls'] != 'ignore']
        return run
    old = str(tmp_path / 'old.onnx')
    with open(old, 'w') as f:
        f.write('OLD')
    report = R.cross_validate([photos], str(tmp_path / 'cv'), old_model=old, synth=synth, base='b.pt', epochs=1,
                              trainer=train, exporter=export, detector_factory=detector)
    assert [c['data'] for c in calls] and len(calls) == 3                       # groups g0, g1, g2
    folds = {f['group']: f for f in report['folds']}
    assert sorted(folds) == ['g0', 'g1', 'g2'] and folds['g0']['photos'] == ['g0/a.jpg', 'g0/b.jpg']
    for text, rel in seen:                                     # each fold's model only sees its own group
        if text != 'OLD':
            fold = int(text.split()[-1]) - 1
            assert truth[rel]['group'] == sorted(folds)[fold]
    assert report['old']['right'] == 0 and report['new']['right'] == 4 and report['new']['photos'] == 4
    assert report['better'] is True and report['why']
    assert os.path.isfile(os.path.join(str(tmp_path / 'cv'), 'cv.md'))


def test_install_refuses_without_a_clearly_better_report(tmp_path):
    cand, dest = str(tmp_path / 'new.onnx'), str(tmp_path / 'data' / 'bikes.onnx')
    with open(cand, 'w') as f:
        f.write('NEW')
    os.makedirs(os.path.dirname(dest))
    with open(dest, 'w') as f:
        f.write('OLD')
    with open(cand[:-5] + '.json', 'w') as f:
        json.dump({'date': 'x'}, f)
    report = str(tmp_path / 'cv.json')
    with open(report, 'w') as f:
        json.dump({'better': False, 'why': 'not enough'}, f)
    bak = str(tmp_path / 'bak')
    with pytest.raises(SystemExit):
        R.install(cand, report, dest, backup_dir=bak)
    with open(dest) as f:
        assert f.read() == 'OLD'
    with open(report, 'w') as f:
        json.dump({'better': True, 'why': 'ok', 'old': {}, 'new': {}}, f)
    R.install(cand, report, dest, backup_dir=bak)
    with open(dest) as f:
        assert f.read() == 'NEW'
    assert os.path.isfile(dest[:-5] + '.json') and len(glob.glob(os.path.join(bak, '*.onnx'))) == 1
    assert sorted(os.listdir(os.path.dirname(dest))) == ['bikes.json', 'bikes.onnx']           # backups stay out of the package


def test_labelled_photos_from_the_school_sandbox():
    doc = L.load(os.path.join(REAL, L.LABELS))
    with open(os.path.join(REAL, 'README.md'), encoding='utf-8') as f:
        readme = f.read()
    for rel, e in doc['images'].items():
        assert os.path.isfile(os.path.join(REAL, rel)), rel
        assert L.image_size(os.path.join(REAL, rel)) == tuple(e['size'])
        assert e['status'] == 'checked' and rel in readme
    counts = {rel: L.counts(e) for rel, e in doc['images'].items()}
    assert counts['bike_park_200846.jpg'] == (8, 0) and counts['bike_park_201632.jpg'] == (8, 0)
    assert counts['burst_bikes2_down3_5/210632.jpg'] == (6, 2)


def test_one_epoch_of_real_training(tmp_path):
    pytest.importorskip('ultralytics')
    pytest.importorskip('onnxruntime')
    if os.environ.get('SC_ONNX_PKGS'):
        sys.path.append(os.environ['SC_ONNX_PKGS'])
    pytest.importorskip('onnx')
    import bikes_data
    photos = str(tmp_path / 'photos')
    rng = np.random.default_rng(5)
    doc = L.new_doc()
    for i in range(4):
        img, labels = bikes_data.compose(160, 96, rng, 'parking', n=3, fallen=1)
        rel = 'g%d/p%d.jpg' % (i % 2, i)
        os.makedirs(os.path.join(photos, 'g%d' % (i % 2)), exist_ok=True)
        R.imwrite(os.path.join(photos, rel), img)
        doc['images'][rel] = {'size': [160, 96], 'group': 'g%d' % (i % 2), 'status': 'checked',
                              'boxes': [{'cls': L.NAMES[c], 'box': [x1, y1, x2, y2]} for c, x1, y1, x2, y2 in labels]}
    L.save(os.path.join(photos, L.LABELS), doc)
    note = R.train_round([photos], str(tmp_path / 'round'), base=R.COCO_WEIGHTS, epochs=1, imgsz=64, batch=4,
                         device='cpu', workers=0, holdout=['g1'], repeat=2,
                         onnx_pkgs=os.environ.get('SC_ONNX_PKGS', ''))
    from sc_finals.vision.bikes import BikeDetector
    det = BikeDetector(os.path.join(str(tmp_path / 'round'), R.MODEL_NAME), imgsz=64)
    assert det.names == ['standing', 'fallen']
    det(np.zeros((96, 160, 3), np.uint8))
    assert note['train_real'] == ['g0/p0.jpg', 'g0/p2.jpg']
