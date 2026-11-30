"""Label photos from the car for the e-bike detector: boxes 'standing', 'fallen' and 'ignore' (a region that is
neither taught as a bike nor as background: far bikes too small to tell, reflections), one labels.json per
photo directory.

  python bikes_label.py propose DIR [--model M] [--redo]   the model + clean-up rules give boxes to photos still
                                                           'new' (--redo: also 'auto'); never touches 'checked'
  python bikes_label.py serve DIR [--port 8765]            labelling page http://127.0.0.1:8765 (stdlib only:
                                                           the laptop's Windows Python works as well as WSL)
  python bikes_label.py status DIR                         one line per photo: group, status, standing / fallen
  python bikes_label.py group DIR --set 'burst_A*=A_street' [--area 'burst_A*=street']
  python bikes_label.py import DIR --yolo LABELDIR         YOLO txt (0 standing / 1 fallen) -> labels.json, 'checked'
  python bikes_label.py export DIR --yolo OUTDIR           labels.json -> one YOLO txt per photo
  python bikes_label.py show DIR --out PREVIEWDIR          the boxes drawn on the photos (for a quick look)

labels.json: {"format": "sc_bikes_labels/1", "names": [...], "images": {"sub/x.jpg": {"size": [w, h],
"group": "sub", "status": "new" | "auto" | "checked", "boxes": [{"cls": "standing", "box": [x1, y1, x2, y2]}],
optional "area": "parking" | "street", "note": "..."}}}. Paths are relative to DIR with '/'. The group is
the unit held out in tests (photos of one arrangement are nearly alike): by default the sub-directory, or the
file name without extension for photos at the top. The area decides how a photo is counted (tasks._bikes):
parking = standing and fallen counted apart; street = all bikes together; by default parking when the path
has 'bike_park', 'bikes' or 'parking' in it.
"""
import argparse
import fnmatch
import json
import os
import posixpath
import struct
import sys
import threading

HERE = os.path.dirname(os.path.realpath(__file__))
PKG = os.path.dirname(HERE)
FORMAT = 'sc_bikes_labels/1'
LABELS = 'labels.json'
NAMES = ('standing', 'fallen')
CLASSES = NAMES + ('ignore',)
STATUS = ('new', 'auto', 'checked')
AREAS = ('parking', 'street')
EXTS = ('.jpg', '.jpeg', '.png')
SKIP_DIRS = ('preview', 'previews', 'crops')
DOME = (0.30, 0.75, 0.72)          # the car's own lidar dome: box centre x in [0.30, 0.75] W and top below 0.72 H
PAGE = os.path.join(HERE, 'bikes_label.html')


# ------------------------------------------------------------------ format
def new_doc():
    return {'format': FORMAT, 'names': list(NAMES), 'images': {}}


def image_size(path):
    """(width, height) from the JPEG or PNG header."""
    with open(path, 'rb') as f:
        head = f.read(26)
        if head[:8] == b'\x89PNG\r\n\x1a\n' and head[12:16] == b'IHDR':
            return struct.unpack('>II', head[16:24])
        if head[:2] == b'\xff\xd8':
            f.seek(2)
            while True:
                b = f.read(1)
                while b and b != b'\xff':
                    b = f.read(1)
                while b == b'\xff':
                    b = f.read(1)
                if not b:
                    break
                marker = b[0]
                if marker in (0xd8, 0x01) or 0xd0 <= marker <= 0xd7:
                    continue
                seg = f.read(2)
                if len(seg) < 2:
                    break
                n = struct.unpack('>H', seg)[0]
                if marker in (0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf):
                    h, w = struct.unpack('>xHH', f.read(5))
                    return w, h
                f.seek(n - 2, 1)
    raise ValueError('not a JPEG or PNG picture: %s' % path)


def safe_rel(rel):
    return (isinstance(rel, str) and rel and '\\' not in rel and ':' not in rel and not rel.startswith('/')
            and posixpath.normpath(rel) == rel and '..' not in rel.split('/'))


def default_group(rel):
    d = posixpath.dirname(rel)
    return d if d else posixpath.splitext(rel)[0]


def area(rel, entry):
    if entry.get('area') in AREAS:
        return entry['area']
    low = rel.lower()
    return 'parking' if any(k in low for k in ('bike_park', 'bikes', 'parking')) else 'street'


def normalise(rel, e):
    """A clean copy of one entry; ValueError (naming the photo) if it is broken."""
    def bad(why):
        return ValueError('%s: %s' % (rel, why))
    if not safe_rel(rel):
        raise bad('not a relative path inside the photo directory')
    if not isinstance(e, dict):
        raise bad('entry is not an object')
    try:
        w, h = (int(v) for v in e['size'])
    except (KeyError, TypeError, ValueError):
        raise bad('size must be [width, height]')
    if w <= 0 or h <= 0:
        raise bad('size must be positive')
    status = e.get('status', 'new')
    if status not in STATUS:
        raise bad('status %r is not one of %s' % (status, '/'.join(STATUS)))
    out = {'size': [w, h], 'group': str(e.get('group') or default_group(rel)), 'status': status, 'boxes': []}
    for b in e.get('boxes') or []:
        if not isinstance(b, dict) or b.get('cls') not in CLASSES:
            raise bad('box class %r is not one of %s' % (b.get('cls') if isinstance(b, dict) else b, '/'.join(CLASSES)))
        try:
            x1, y1, x2, y2 = (float(v) for v in b['box'])
        except (KeyError, TypeError, ValueError):
            raise bad('box must be [x1, y1, x2, y2]')
        x1, x2 = sorted((min(max(x1, 0), w), min(max(x2, 0), w)))
        y1, y2 = sorted((min(max(y1, 0), h), min(max(y2, 0), h)))
        box = [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]
        if box[2] - box[0] < 1 or box[3] - box[1] < 1:
            raise bad('empty box %s' % b['box'])
        nb = {'cls': b['cls'], 'box': box}
        if b.get('score') is not None:
            nb['score'] = round(float(b['score']), 3)
        out['boxes'].append(nb)
    if e.get('area'):
        if e['area'] not in AREAS:
            raise bad('area %r is not one of %s' % (e['area'], '/'.join(AREAS)))
        out['area'] = e['area']
    if e.get('note'):
        out['note'] = str(e['note'])
    return out


def check_doc(doc):
    if not isinstance(doc, dict) or doc.get('format') != FORMAT:
        raise ValueError('not a labels file: format must be %r' % FORMAT)
    if not isinstance(doc.get('images'), dict):
        raise ValueError('labels file has no "images" object')
    return {'format': FORMAT, 'names': list(NAMES),
            'images': {rel: normalise(rel, e) for rel, e in sorted(doc['images'].items())}}


def load(path):
    with open(path, encoding='utf-8') as f:
        try:
            doc = json.load(f)
        except ValueError as e:
            raise ValueError('%s: not JSON (%s)' % (path, e))
    return check_doc(doc)


def save(path, doc):
    doc = check_doc(doc)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(doc, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write('\n')
    os.replace(tmp, path)


def load_dir(root):
    path = os.path.join(root, LABELS)
    return load(path) if os.path.isfile(path) else new_doc()


def counts(entry):
    return (sum(b['cls'] == 'standing' for b in entry['boxes']), sum(b['cls'] == 'fallen' for b in entry['boxes']))


def list_images(root):
    out = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if not x.startswith(('.', '_')) and x.lower() not in SKIP_DIRS)
        for name in files:
            if name.lower().endswith(EXTS) and not name.startswith('.'):
                out.append(os.path.relpath(os.path.join(d, name), root).replace(os.sep, '/'))
    return sorted(out)


def scan(doc, root):
    """Add the photos under root that are not in doc yet ('new', no boxes); returns their paths."""
    added = []
    for rel in list_images(root):
        if rel not in doc['images']:
            w, h = image_size(os.path.join(root, rel))
            doc['images'][rel] = {'size': [w, h], 'group': default_group(rel), 'status': 'new', 'boxes': []}
            added.append(rel)
    return added


# ------------------------------------------------------------------ YOLO txt
def yolo_lines(entry):
    w, h = entry['size']
    return ['%d %.6f %.6f %.6f %.6f' % (NAMES.index(b['cls']), (b['box'][0] + b['box'][2]) / 2 / w,
                                        (b['box'][1] + b['box'][3]) / 2 / h, (b['box'][2] - b['box'][0]) / w,
                                        (b['box'][3] - b['box'][1]) / h)
            for b in entry['boxes'] if b['cls'] in NAMES]


def from_yolo_lines(lines, size):
    w, h = size
    out = []
    for line in lines:
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), float(p[1]) * w, float(p[2]) * h, float(p[3]) * w, float(p[4]) * h
        out.append({'cls': NAMES[c], 'box': [int(round(cx - bw / 2)), int(round(cy - bh / 2)),
                                             int(round(cx + bw / 2)), int(round(cy + bh / 2))]})
    return out


def flat_name(rel):
    return rel.replace('/', '__')


def import_yolo(doc, ydir):
    done = []
    for rel, e in sorted(doc['images'].items()):
        stem = posixpath.splitext(rel)[0]
        for cand in (stem + '.txt', flat_name(stem) + '.txt', posixpath.basename(stem) + '.txt'):
            path = os.path.join(ydir, cand)
            if os.path.isfile(path):
                with open(path) as f:
                    e['boxes'] = from_yolo_lines(f.read().splitlines(), e['size'])
                e['status'] = 'checked'
                done.append(rel)
                break
    return done


def export_yolo(doc, out):
    os.makedirs(out, exist_ok=True)
    for rel, e in doc['images'].items():
        if e['status'] == 'checked':
            with open(os.path.join(out, flat_name(posixpath.splitext(rel)[0]) + '.txt'), 'w') as f:
                f.write(''.join(line + '\n' for line in yolo_lines(e)))


# ------------------------------------------------------------------ proposals
def _inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def clean(dets, size, dome=DOME, inside=0.7, min_height=0.02, part=0.6):
    """The model's boxes as proposals, without what it got wrong on the first photos from the car: boxes on the
    car's own lidar dome (dome = (x from, x to, top below) as fractions of the picture, None: keep), boxes lower
    than min_height of the picture, parts of a bike (a box mostly inside a taller one: handlebar, basket) and
    one wide box around two or more bikes side by side."""
    W, H = size
    boxes = []
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        if y2 - y1 < min_height * H:
            continue
        if dome and dome[0] * W <= (x1 + x2) / 2 <= dome[1] * W and y1 >= dome[2] * H:
            continue
        boxes.append({'cls': 'fallen' if d.fallen else 'standing', 'box': [x1, y1, x2, y2], 'score': round(float(d.score), 3)})

    def area(b):
        return max(1, (b[2] - b[0]) * (b[3] - b[1]))

    def within(a, b):
        return a is not b and _inter(a['box'], b['box']) >= inside * area(a['box'])

    def height(b):
        return b['box'][3] - b['box'][1]
    boxes = [a for a in boxes if not any(within(a, b) and height(a) < part * height(b) for b in boxes)]
    return [c for c in boxes if sum(within(x, c) and height(x) >= part * height(c) for x in boxes) < 2]


def propose(doc, root, detector, redo=False, **rules):
    done = []
    import cv2
    import numpy as np
    for rel, e in sorted(doc['images'].items()):
        if e['status'] == 'new' or (redo and e['status'] == 'auto'):
            img = cv2.imdecode(np.fromfile(os.path.join(root, rel), np.uint8), cv2.IMREAD_COLOR)
            e['boxes'] = clean(detector(img), (img.shape[1], img.shape[0]), **rules)
            e['status'] = 'auto'
            done.append(rel)
    return done


# ------------------------------------------------------------------ web page
class Store:
    def __init__(self, root, path):
        self.root, self.path, self.lock = root, path, threading.Lock()
        self.doc = load(path) if os.path.isfile(path) else new_doc()
        if scan(self.doc, root) or not os.path.isfile(path):
            save(path, self.doc)

    def update(self, rel, entry):
        with self.lock:
            if rel not in self.doc['images']:
                raise KeyError(rel)
            e = dict(entry)
            e['size'] = self.doc['images'][rel]['size']
            e = normalise(rel, e)
            self.doc['images'][rel] = e
            save(self.path, self.doc)
            return e


def make_server(root, path=None, host='127.0.0.1', port=8765):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse
    store = Store(root, path or os.path.join(root, LABELS))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body, ctype='application/json; charset=utf-8'):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False).encode('utf-8')
            elif isinstance(body, str):
                body = body.encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ('/', '/index.html'):
                with open(PAGE, encoding='utf-8') as f:
                    return self.reply(200, f.read(), 'text/html; charset=utf-8')
            if u.path == '/api/doc':
                with store.lock:
                    return self.reply(200, store.doc)
            if u.path == '/img':
                rel = (parse_qs(u.query).get('f') or [''])[0]
                if rel in store.doc['images']:
                    with open(os.path.join(root, rel), 'rb') as f:
                        data = f.read()
                    return self.reply(200, data, 'image/png' if rel.lower().endswith('.png') else 'image/jpeg')
            self.reply(404, {'error': 'not found'})

        def do_POST(self):
            if urlparse(self.path).path != '/api/save':
                return self.reply(404, {'error': 'not found'})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)).decode('utf-8'))
                e = store.update(body['file'], body['entry'])
            except KeyError as e:
                return self.reply(404, {'error': 'no such photo %s' % e})
            except (ValueError, TypeError) as e:
                return self.reply(400, {'error': str(e)})
            self.reply(200, {'ok': True, 'entry': e})

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


# ------------------------------------------------------------------ command line
def _pairs(items):
    out = []
    for item in items or ():
        if '=' not in item:
            raise SystemExit('expected PATTERN=VALUE, got %r' % item)
        out.append(item.split('=', 1))
    return out


def status_lines(doc):
    lines, tot = [], [0, 0, 0]
    for rel, e in sorted(doc['images'].items()):
        s, f = counts(e)
        ign = sum(b['cls'] == 'ignore' for b in e['boxes'])
        lines.append('%-8s %-18s %-7s 站立 %d 倒伏 %d 忽略 %d  %s%s' % (e['status'], e['group'], area(rel, e), s, f, ign, rel,
                                                                 ('  [' + e['note'] + ']') if e.get('note') else ''))
        tot[STATUS.index(e['status'])] += 1
    lines.append('共 %d 张：new %d、auto %d、checked %d' % (len(doc['images']), tot[0], tot[1], tot[2]))
    return lines


def draw(img, entry):
    import cv2
    colours = {'standing': (0, 200, 0), 'fallen': (0, 0, 255), 'ignore': (150, 150, 150)}
    out = img.copy()
    t = max(2, img.shape[1] // 640)
    for b in entry['boxes']:
        x1, y1, x2, y2 = b['box']
        cv2.rectangle(out, (x1, y1), (x2, y2), colours[b['cls']], t)
        cv2.putText(out, b['cls'][0], (x1 + 2, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, colours[b['cls']], t)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd')
    for name in ('propose', 'serve', 'status', 'group', 'import', 'export', 'show'):
        p = sub.add_parser(name)
        p.add_argument('dir')
        if name == 'propose':
            p.add_argument('--model', help='ONNX model (default: the installed one, or $SC_BIKES_MODEL)')
            p.add_argument('--redo', action='store_true')
        if name == 'serve':
            p.add_argument('--port', type=int, default=8765)
            p.add_argument('--host', default='127.0.0.1')
        if name == 'group':
            p.add_argument('--set', action='append', help="PATTERN=GROUP (fnmatch on the relative path)")
            p.add_argument('--area', action='append', help='PATTERN=parking|street')
        if name in ('import', 'export'):
            p.add_argument('--yolo', required=True)
        if name == 'show':
            p.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if not a.cmd:
        ap.print_help()
        return 2
    root = a.dir
    path = os.path.join(root, LABELS)
    if a.cmd == 'serve':
        srv = make_server(root, path, a.host, a.port)
        print('标注网页：http://%s:%d （Ctrl+C 结束；每改一下就存进 %s）' % (a.host, srv.server_address[1], path), flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    doc = load_dir(root)
    added = scan(doc, root)
    if added:
        print('新照片 %d 张' % len(added))
    if a.cmd == 'propose':
        sys.path.insert(0, os.path.join(PKG, 'src'))
        from sc_finals.vision.bikes import BikeDetector
        det = BikeDetector(a.model) if a.model else BikeDetector()
        done = propose(doc, root, det, redo=a.redo)
        print('模型给出候选框：%d 张（%s）' % (len(done), det.path))
    elif a.cmd == 'group':
        for pat, g in _pairs(a.set):
            for rel, e in doc['images'].items():
                if fnmatch.fnmatch(rel, pat):
                    e['group'] = g
        for pat, v in _pairs(a.area):
            for rel, e in doc['images'].items():
                if fnmatch.fnmatch(rel, pat):
                    e['area'] = v
    elif a.cmd == 'import':
        print('导入 %d 张' % len(import_yolo(doc, a.yolo)))
    elif a.cmd == 'export':
        export_yolo(doc, a.yolo)
    elif a.cmd == 'show':
        import cv2
        import numpy as np
        os.makedirs(a.out, exist_ok=True)
        for rel, e in doc['images'].items():
            img = cv2.imdecode(np.fromfile(os.path.join(root, rel), np.uint8), cv2.IMREAD_COLOR)
            ok, buf = cv2.imencode('.jpg', draw(img, e))
            buf.tofile(os.path.join(a.out, flat_name(rel)))
    save(path, doc)
    print('\n'.join(status_lines(doc)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
