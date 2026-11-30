"""Labels of photos from the car for the e-bike detector (tools/bikes_label.py): the labels.json format,
scanning a photo directory, YOLO lines, the clean-up rules of the model's proposals, and the labelling web
server (stdlib only, so it also runs on the laptop's Windows Python)."""
import json
import os
import sys
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import bikes_label as L  # noqa: E402


def write_img(path, w, h, value=60):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(os.path.splitext(path)[1], np.full((h, w, 3), value, np.uint8))
    assert ok
    buf.tofile(path)


def entry(boxes, size=(640, 360), group='g', status='checked'):
    return {'size': list(size), 'group': group, 'status': status,
            'boxes': [{'cls': c, 'box': list(b)} for c, b in boxes]}


def test_image_size_reads_jpeg_and_png_headers(tmp_path):
    write_img(str(tmp_path / 'a.jpg'), 37, 21)
    write_img(str(tmp_path / 'b.png'), 5, 300)
    assert L.image_size(str(tmp_path / 'a.jpg')) == (37, 21)
    assert L.image_size(str(tmp_path / 'b.png')) == (5, 300)
    (tmp_path / 'c.jpg').write_bytes(b'not a picture')
    with pytest.raises(ValueError):
        L.image_size(str(tmp_path / 'c.jpg'))


def test_save_load_round_trip_keeps_everything(tmp_path):
    doc = L.new_doc()
    doc['images']['停车区/bike_park_1.jpg'] = entry([('standing', (10, 20, 50, 90)), ('fallen', (100, 60, 200, 100)),
                                                  ('ignore', (300, 10, 340, 30))], group='停车区')
    doc['images']['b.jpg'] = entry([], status='new')
    path = str(tmp_path / 'labels.json')
    L.save(path, doc)
    assert sorted(os.listdir(str(tmp_path))) == ['labels.json']            # no temporary file left
    with open(path, encoding='utf-8') as f:
        assert json.load(f)['format'] == L.FORMAT
    back = L.load(path)
    assert back == doc
    assert L.counts(back['images']['停车区/bike_park_1.jpg']) == (1, 1)


def test_load_puts_corners_in_order_and_clips_to_the_picture(tmp_path):
    doc = L.new_doc()
    doc['images']['a.jpg'] = entry([('standing', (50, 90, 10, 20)), ('fallen', (-5, 300, 700, 400))])
    path = str(tmp_path / 'labels.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(doc, f)
    boxes = L.load(path)['images']['a.jpg']['boxes']
    assert boxes[0]['box'] == [10, 20, 50, 90]
    assert boxes[1]['box'] == [0, 300, 640, 360]


@pytest.mark.parametrize('bad, word', [
    ({'format': 'something else', 'images': {}}, 'format'),
    ({'format': L.FORMAT}, 'images'),
    ({'format': L.FORMAT, 'images': {'x.jpg': entry([('bicycle', (1, 1, 9, 9))])}}, 'x.jpg'),
    ({'format': L.FORMAT, 'images': {'y.jpg': entry([('standing', (5, 5, 5, 40))])}}, 'y.jpg'),
    ({'format': L.FORMAT, 'images': {'z.jpg': entry([], status='maybe')}}, 'z.jpg'),
    ({'format': L.FORMAT, 'images': {'../up.jpg': entry([])}}, 'up.jpg'),
])
def test_load_rejects_broken_files_and_names_the_picture(tmp_path, bad, word):
    path = str(tmp_path / 'labels.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(bad, f)
    with pytest.raises(ValueError) as e:
        L.load(path)
    assert word in str(e.value)


def test_scan_adds_new_photos_with_groups_and_keeps_the_labelled_ones(tmp_path):
    root = str(tmp_path)
    write_img(os.path.join(root, 'bike_park_200719.jpg'), 64, 36)
    write_img(os.path.join(root, 'burst_down3_5', '210632.jpg'), 64, 36)
    write_img(os.path.join(root, 'burst_down3_5', '210635.jpg'), 64, 36)
    write_img(os.path.join(root, 'preview', 'x.jpg'), 64, 36)                # our own drawings: skipped
    doc = L.new_doc()
    doc['images']['bike_park_200719.jpg'] = entry([('standing', (1, 1, 20, 30))], size=(64, 36), group='mine')
    added = L.scan(doc, root)
    assert added == ['burst_down3_5/210632.jpg', 'burst_down3_5/210635.jpg']
    assert doc['images']['bike_park_200719.jpg']['group'] == 'mine'
    assert doc['images']['bike_park_200719.jpg']['boxes'][0]['box'] == [1, 1, 20, 30]
    new = doc['images']['burst_down3_5/210632.jpg']
    assert new == {'size': [64, 36], 'group': 'burst_down3_5', 'status': 'new', 'boxes': []}
    assert L.scan(doc, root) == []
    assert L.default_group('bike_park_200719.jpg') == 'bike_park_200719'


def test_yolo_lines_round_trip_without_the_ignore_regions():
    e = entry([('standing', (10, 20, 50, 90)), ('ignore', (0, 0, 30, 30)), ('fallen', (100, 60, 300, 100))])
    lines = L.yolo_lines(e)
    assert len(lines) == 2 and lines[0].startswith('0 ') and lines[1].startswith('1 ')
    back = L.from_yolo_lines(lines, (640, 360))
    assert [b['cls'] for b in back] == ['standing', 'fallen']
    for b, want in zip(back, ([10, 20, 50, 90], [100, 60, 300, 100])):
        assert max(abs(p - q) for p, q in zip(b['box'], want)) <= 1


def test_import_yolo_label_files(tmp_path):
    root = str(tmp_path / 'photos')
    write_img(os.path.join(root, 'a.jpg'), 200, 100)
    write_img(os.path.join(root, 'b.jpg'), 200, 100)
    ydir = tmp_path / 'yolo'
    ydir.mkdir()
    (ydir / 'a.txt').write_text('1 0.5 0.5 0.5 0.2\n')
    doc = L.new_doc()
    L.scan(doc, root)
    assert L.import_yolo(doc, str(ydir)) == ['a.jpg']
    a = doc['images']['a.jpg']
    assert a['status'] == 'checked' and a['boxes'] == [{'cls': 'fallen', 'box': [50, 40, 150, 60]}]
    assert doc['images']['b.jpg']['status'] == 'new'


class Det:
    def __init__(self, box, score=0.8, fallen=False):
        self.box, self.score, self.fallen = box, score, fallen
        self.name = 'fallen' if fallen else 'standing'


def test_clean_drops_parts_the_car_itself_and_tiny_boxes():
    W, H = 1920, 1080
    dets = [Det((350, 480, 520, 840)),                      # a bike
            Det((380, 480, 540, 540), 0.47, True),          # its handlebar, mostly inside it
            Det((690, 470, 870, 800), 0.83),                # the next bike
            Det((340, 465, 880, 850), 0.5, True),           # one wide box around both: two bikes side by side
            Det((775, 870, 1390, 1080), 0.55, True),        # the car's own lidar dome at the bottom
            Det((1500, 300, 1510, 312), 0.6)]               # a few pixels: nothing to label
    kept = L.clean(dets, (W, H))
    assert [d['box'] for d in kept] == [[350, 480, 520, 840], [690, 470, 870, 800]]
    assert kept[0]['cls'] == 'standing' and kept[0]['score'] == 0.8
    assert len(L.clean(dets, (W, H), dome=None, inside=1.01, min_height=0)) == 6
    alone = [Det((340, 465, 880, 850), 0.5, True)]          # the wide box alone is kept: it may be a bike lying down
    assert len(L.clean(alone, (W, H))) == 1


@pytest.fixture
def server(tmp_path):
    root = str(tmp_path)
    write_img(os.path.join(root, 'a.jpg'), 64, 36)
    write_img(os.path.join(root, 'sub', 'b.jpg'), 64, 36)
    srv = L.make_server(root, os.path.join(root, 'labels.json'), host='127.0.0.1', port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield root, 'http://127.0.0.1:%d' % srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.read()


def test_server_page_doc_and_pictures(server):
    root, base = server
    status, page = get(base + '/')
    assert status == 200 and b'<canvas' in page
    doc = json.loads(get(base + '/api/doc')[1].decode('utf-8'))
    assert sorted(doc['images']) == ['a.jpg', 'sub/b.jpg']
    with open(os.path.join(root, 'sub', 'b.jpg'), 'rb') as f:
        assert get(base + '/img?f=sub/b.jpg')[1] == f.read()
    for bad in ('/img?f=../labels.json', '/img?f=nothere.jpg', '/nothing'):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(base + bad)
        assert e.value.code == 404


def test_server_saves_one_picture_at_a_time(server):
    root, base = server
    body = {'file': 'sub/b.jpg', 'entry': {'group': 'park1', 'status': 'checked',
                                           'boxes': [{'cls': 'fallen', 'box': [70, 5, 10, 30]}]}}
    req = urllib.request.Request(base + '/api/save', json.dumps(body).encode('utf-8'), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=5) as r:
        saved = json.loads(r.read().decode('utf-8'))
    assert saved['entry']['boxes'] == [{'cls': 'fallen', 'box': [10, 5, 64, 30]}]
    doc = L.load(os.path.join(root, 'labels.json'))
    assert doc['images']['sub/b.jpg']['status'] == 'checked' and doc['images']['sub/b.jpg']['group'] == 'park1'
    assert doc['images']['a.jpg']['status'] == 'new'
    body['entry']['boxes'][0]['cls'] = 'unicycle'
    req = urllib.request.Request(base + '/api/save', json.dumps(body).encode('utf-8'), {'Content-Type': 'application/json'})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=5)
    assert e.value.code == 400
    assert L.load(os.path.join(root, 'labels.json'))['images']['sub/b.jpg']['boxes'][0]['cls'] == 'fallen'
