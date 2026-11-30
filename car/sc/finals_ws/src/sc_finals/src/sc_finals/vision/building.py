"""Name of a building from its roof name plate (a white sign with black characters, e.g. 锦绣大厦 in the
rules photo p13), read with the semi-final OCR (legacy.engine('plate'): RapidOCR, PP-OCRv6 models).

Searched in the top of the building box (the fire station's 'roi'): from 0.25 box heights above it to 0.3
into it, 0.1 widths wider on each side; when nothing is found there (e.g. the roi is not calibrated yet and
spans the whole picture), in the upper 60 % of the roi. A name is 3-8 Chinese characters ending in one of
SUFFIXES; the most common one over the frames counts (stops after two frames agree).
"""
import re
import unicodedata

SUFFIXES = ('大厦', '大楼', '中心', '公寓', '广场', '楼', '馆')
NAME = re.compile('^[\u4e00-\u9fff]{1,6}(%s)$' % '|'.join(SUFFIXES))
# the OCR model sometimes answers in traditional characters (晨光大廈): the ones common in building names
TRAD = str.maketrans('廈樓館廣場錦繡華陽藝術豐龍鳳發東國會興寶鴻遠達灣門園環寧雲聯億橋',
                     '厦楼馆广场锦绣华阳艺术丰龙凤发东国会兴宝鸿远达湾门园环宁云联亿桥')


def clean(text):
    """Chinese characters of an OCR text (spaces, punctuation, letters and digits dropped), in simplified form."""
    text = unicodedata.normalize('NFKC', str(text)).translate(TRAD)
    return ''.join(c for c in text if '\u4e00' <= c <= '\u9fff')


def plate_area(shape, roi):
    H, W = shape[:2]
    x1, y1, x2, y2 = roi
    bw, bh = x2 - x1, y2 - y1
    return (max(0, int(x1 - 0.1 * bw)), max(0, int(y1 - 0.25 * bh)), min(W, int(x2 + 0.1 * bw)), min(H, int(y1 + 0.3 * bh)))


def wide_area(shape, roi):
    H, W = shape[:2]
    x1, y1, x2, y2 = roi
    return (max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y1 + 0.6 * (y2 - y1))))


def names_in(result):
    """(name, box, confidence) of every OCR line in a PlateEngine.infer() result that reads as a building name."""
    out = []
    for d in list(result.get('detections', [])) + list(result.get('rejected', [])):
        name = clean(d.get('text_raw', d.get('text_normalized', '')))
        if 3 <= len(name) <= 8 and NAME.match(name):
            out.append((name, tuple(int(round(v)) for v in d['bbox_xyxy']), float(d['confidence'])))
    return out


def read_name(frames, roi, engine=None, min_conf=0.5):
    """(name, box in pixels, mean confidence) read on the frames (sc_finals Frame list) or None. roi: the
    building box (x1, y1, x2, y2) in pixels."""
    if engine is None:
        from .. import legacy
        engine = legacy.engine('plate')
    per = []
    for f in frames:
        found = []
        for area in (plate_area(f.image.shape, roi), wide_area(f.image.shape, roi)):
            found = [n for n in names_in(engine.infer(f.image, roi=area)) if n[2] >= min_conf]
            if found:
                break
        per.append(max(found, key=lambda n: n[2]) if found else None)
        texts = [n[0] for n in per if n]
        if len(texts) >= 2 and texts[-1] == texts[-2]:
            break
    texts = [n[0] for n in per if n]
    if not texts:
        return None
    name = max(reversed(texts), key=texts.count)
    hits = [n for n in per if n and n[0] == name]
    best = max(hits, key=lambda n: n[2])
    return name, best[1], sum(n[2] for n in hits) / len(hits)


NAMES_TOP = 0.6                                        # of the height: the roof plates seen from a street station


def _engine():
    from .. import legacy
    return legacy.engine('plate')


def _assign(found, hints):
    """{key: (name, box, conf)} giving the names found (one per text) to the buildings by where they are: hints
    {key: x of the building in pixels}. As many or more names than buildings: the names in left-to-right order go
    to the buildings in that order (the subsequence nearest the hints); fewer: each to the nearest building left."""
    keys = sorted(hints, key=lambda k: hints[k])
    found = sorted(found, key=lambda n: (n[1][0] + n[1][2]) / 2.0)
    xs = [(n[1][0] + n[1][2]) / 2.0 for n in found]
    out = {k: None for k in keys}
    if not found:
        return out
    if len(found) >= len(keys):
        from itertools import combinations
        pick = min(combinations(range(len(found)), len(keys)),
                   key=lambda c: sum(abs(xs[i] - hints[k]) for i, k in zip(c, keys)))
        for i, k in zip(pick, keys):
            out[k] = found[i]
        return out
    free = list(keys)
    for i in sorted(range(len(found)), key=lambda i: min(abs(xs[i] - hints[k]) for k in free)):
        if not free:
            break
        k = min(free, key=lambda k: abs(xs[i] - hints[k]))
        out[k] = found[i]
        free.remove(k)
    return out


def read_names(frames, hints, engine=None, min_conf=0.5, top=NAMES_TOP):
    """{key: (name, box in pixels, mean confidence) or None}: the roof plates read in the upper `top` of the picture
    (one OCR call a frame, 0.35 s at 1920 x 1080 on the car's 4 cores for the upper 0.6), given to the buildings by
    where they are (_assign; hints {key: x of the building in pixels}: which is left of which, not where the plate
    must be). The most common name per building over the frames; stops after two frames agree."""
    if engine is None:
        engine = _engine()
    per = []
    for f in frames:
        H, W = f.image.shape[:2]
        found = {}
        for n in names_in(engine.infer(f.image, roi=(0, 0, W, int(top * H)))):
            if n[2] >= min_conf and (n[0] not in found or n[2] > found[n[0]][2]):
                found[n[0]] = n
        per.append(_assign(list(found.values()), hints))
        if len(per) >= 2 and {k: v and v[0] for k, v in per[-1].items()} == {k: v and v[0] for k, v in per[-2].items()}:
            break
    out = {}
    for k in hints:
        texts = [p[k][0] for p in per if p[k]]
        if not texts:
            out[k] = None
            continue
        name = max(reversed(texts), key=texts.count)
        hits = [p[k] for p in per if p[k] and p[k][0] == name]
        best = max(hits, key=lambda n: n[2])
        out[k] = (name, best[1], sum(n[2] for n in hits) / len(hits))
    return out
