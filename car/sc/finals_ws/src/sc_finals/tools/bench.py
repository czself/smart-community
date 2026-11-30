"""How long each recogniser takes per frame on this computer's CPU (the finals car: AMD R2314,
4 cores / 4 threads, no NVIDIA, so the people detector runs on ONNX Runtime).

  python3 bench.py [--threads 4] [--size 1920x1080] [--repeat 10] [--images DIR] [--out FILE]
                   [--only people,plate,...] [--quick]

Each recogniser runs the way a station runs it (tasks.run / tasks.light_state), one frame per
call: people (YOLO11n + reference figure matching), plate (the station path: OCR in a window round
plate_xy first; and RapidOCR on the whole frame), traffic light, thermo-hygrometer, electricity meter,
flame stickers + the building's name plate (OCR), garbage stickers + lids (4 bins), the no-entry sign,
e-bikes in a street block and in the parking area (YOLO11n, ONNX); thermal = one 80 x 62 temperature
frame (a raw P2 Pro frame is decoded first): hot spot and floor. The frames are synthetic at --size (the Dabai colour stream
is 1920 x 1080): reference figures, drawn plates / lights, bikes cut out of the rules photos, the bins
of the rules photos, and the generators of test/synth_*.py. --images DIR takes DIR/<name>*.png|jpg instead
(thermal: DIR/thermal*.npy, temperatures or raw P2 Pro frames), e.g. photos from the car. Each result is checked against the
synthetic truth ("ok"), so a recogniser that silently finds nothing is not reported as fast.
Writes the table, and the recognition time of each station of config/mission.yaml (frames per
station x ms per frame, against its work_s), to --out (default
~/sc_finals_out/bench_<host>_<threads>t.txt) and the same numbers as JSON next to it.
--quick: one timed call each (a smoke test that everything loads and runs).
"""
import argparse
import glob
import json
import os
import platform
import socket
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
PKG = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(PKG, 'src'), os.path.join(PKG, 'test'), HERE]    # HERE: python -I drops the script's dir

LABELS = {'people': '人物', 'plate': '车牌（站点：先开窗）', 'plate_full': '车牌（整帧）', 'light': '红绿灯',
          'gauge': '温湿度表', 'meter': '电表', 'fire': '火焰 + 楼名', 'garbage': '垃圾贴纸 + 桶盖（4 个桶）',
          'noentry': '禁止直行牌', 'thermal': '红外处理', 'bikes': '电动车（街区）', 'bikes_parking': '电动车（停车区）'}
STATION_TASK = {'people': 'people', 'plate': 'plate', 'gauge': 'gauge', 'meter': 'meter', 'fire': 'fire',
                'garbage': 'garbage', 'noentry': 'noentry', 'thermal': 'thermal', 'bikes': 'bikes'}


# ------------------------------------------------------------------ synthetic frames
def _noisy(img, rng, sigma=4.0):
    import numpy as np
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def _room(W, H, rng, horizon=0.55, wall=(150, 205), floor=(55, 110)):
    """Greyish wall and floor (slightly tinted, unsaturated like the sand table's walls and mat)."""
    import numpy as np
    img = np.empty((H, W, 3), np.float32)
    img[:int(horizon * H)] = rng.integers(*wall) + rng.integers(-8, 9, 3)
    img[int(horizon * H):] = rng.integers(*floor) + rng.integers(-8, 9, 3)
    return _noisy(img, rng)


def _paste(img, fig, x, y):
    import numpy as np
    h, w = fig.shape[:2]
    roi = img[y:y + h, x:x + w]
    if fig.shape[2] == 4:
        a = fig[:, :, 3:4].astype(np.float32) / 255
        roi[:] = (fig[:, :, :3] * a + roi * (1 - a)).astype(np.uint8)
    else:
        roi[:] = fig


def _embed(small, W, H, rng):
    """A 640 x 480 test picture scaled to fill the frame height (or width, if narrower), centred on a
    plain background. Returns (image, scale, x offset, y offset)."""
    import cv2
    s = min(H / small.shape[0], W / small.shape[1])
    w, h = min(W, round(small.shape[1] * s)), min(H, round(small.shape[0] * s))
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    canvas = _room(W, H, rng, horizon=1.0)
    x, y = (W - w) // 2, (H - h) // 2
    canvas[y:y + h, x:x + w] = big
    return canvas, s, x, y


def people_scene(W, H, rng, img=None, xs=(0.12, 0.88)):
    """Five of the official figures (one outsider) standing in a row, 0.28 of the frame tall, between xs
    (fractions of the width); on `img` if given."""
    import cv2
    from sc_finals import legacy
    assets, _ = legacy._sc_vision()
    img = _room(W, H, rng) if img is None else img
    names = ('community_1', 'community_5', 'non_community_F1', 'community_9', 'community_13')
    h = int(0.28 * H)
    for i, name in enumerate(names):
        fig = cv2.imread(os.path.join(assets.template_dir(), name + '.png'), cv2.IMREAD_UNCHANGED)
        w = max(1, round(fig.shape[1] * h / fig.shape[0]))
        fig = cv2.resize(fig, (w, h), interpolation=cv2.INTER_AREA)
        cx = int((xs[0] + (xs[1] - xs[0]) * i / (len(names) - 1)) * W)
        _paste(img, fig, cx - w // 2, int(0.85 * H) - h)
    return img, {'total': len(names), 'non_community': 1}


def street_scene(W, H, rng, bikes=2, fallen=1):
    """A street block: the five figures of people_scene on the right, e-bikes parked on the left (all of them
    parked illegally). Returns (image, {'total', 'non_community', 'illegal'})."""
    import bikes_data
    img, labels = bikes_data.compose(W, H, rng, 'street', n=bikes, fallen=fallen, figures=0, xs=(0.05, 0.38), ys=(0.6, 0.95))
    img, people = people_scene(W, H, rng, img, xs=(0.52, 0.92))
    return img, dict(people, illegal=len(labels))


def parking_scene(W, H, rng, n=7, fallen=2):
    """The e-bike parking area: a row of bikes, heads to the camera. Returns (image, (normal, fallen)) as labelled."""
    import bikes_data
    img, labels = bikes_data.compose(W, H, rng, 'parking', n=n, fallen=fallen, figures=0)
    down = sum(1 for lab in labels if lab[0] == 1)
    return img, (len(labels) - down, down)


def plate_scene(W, H, rng, text='苏A·B8Q62'):
    """A 100 x 32 mm plate (blue, white characters) on the back of a car, 0.11 of the frame wide."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from sc_finals import legacy
    assets, _ = legacy._sc_vision()
    img = _room(W, H, rng)
    cx, cy = W // 2, int(0.55 * H)
    cw, ch = int(0.42 * W), int(0.42 * H)
    cv2.rectangle(img, (cx - cw // 2, cy - ch // 2), (cx + cw // 2, cy + ch // 2), (40, 40, 150), -1)
    pw = int(0.11 * W)
    ph = int(pw * 32 / 100)
    x1, y1 = cx - pw // 2, cy + ch // 6
    cv2.rectangle(img, (x1, y1), (x1 + pw, y1 + ph), (175, 85, 15), -1)
    cv2.rectangle(img, (x1 + 3, y1 + 3), (x1 + pw - 4, y1 + ph - 4), (235, 235, 235), 2)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype(assets.font(), int(ph * 0.66))
    bx1, by1, bx2, by2 = draw.textbbox((0, 0), text, font=font)
    draw.text((x1 + (pw - (bx2 - bx1)) / 2 - bx1, y1 + (ph - (by2 - by1)) / 2 - by1), text, fill=(255, 255, 255), font=font)
    img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return img, text.replace('·', ''), (x1 + pw / 2, y1 + ph / 2)


LAMPS = (('red', (40, 40, 255), (10, 10, 68), (60, 60, 200)),        # lit, unlit (~0.9 of the engine's
          ('yellow', (20, 210, 255), (0, 76, 85), (40, 170, 210)),   # reference V70), glow
          ('green', (60, 255, 40), (8, 57, 0), (60, 200, 50)))


def light_scene(W, H, rng, lit='red'):
    """Red-yellow-green lamp housing seen from the stop line, one lamp lit."""
    import cv2
    img = _room(W, H, rng)
    hw, hh = int(0.32 * W), int(0.075 * W)
    x1, y1 = (W - hw) // 2, int(0.12 * H)
    for lx in (x1 + hw // 8, x1 + hw - hw // 8):                       # legs
        cv2.rectangle(img, (lx - 6, y1 + hh), (lx + 6, int(0.8 * H)), (30, 30, 30), -1)
    cv2.rectangle(img, (x1, y1), (x1 + hw, y1 + hh), (25, 25, 25), -1)
    r = int(0.33 * hh)
    for k, (name, on, off, glow) in enumerate(LAMPS):
        c = (int(x1 + hw * (0.22 + 0.28 * k)), y1 + hh // 2)
        if name == lit:
            cv2.circle(img, c, int(r * 1.25), glow, -1, cv2.LINE_AA)
        cv2.circle(img, c, r, on if name == lit else off, -1, cv2.LINE_AA)
    return img, lit


def gauge_scene(W, H, rng):
    import synth_gauge
    img, _ = synth_gauge.render(23, 54, rng, size=(W, H))
    return img, (23, 54)


def meter_scene(W, H, rng, raw='235.1'):
    import synth_lcd
    from sc_finals.vision.lcd import normalise
    small, _ = synth_lcd.render(raw, rng)
    return _embed(small, W, H, rng)[0], normalise(raw)


def fire_scene(W, H, rng, n=4, decoys=True, name=None):
    """Returns (image, flame count, building roi as fractions of the frame). decoys: neighbouring
    buildings with stickers too (only the roi then gives the right count). name: written on the roof
    name plate in black characters (as 锦绣大厦 in the rules photo, p13)."""
    import synth_fire
    small, _, roi = synth_fire.render(n, rng, decoys=decoys)
    img, s, x, y = _embed(small, W, H, rng)
    box = ((x + roi[0] * s) / W, (y + roi[1] * s) / H, (x + roi[2] * s) / W, (y + roi[3] * s) / H)
    if name:
        img = name_plate(img, box, name)
    return img, n, box


def name_plate(img, roi, text):
    """White plate with black characters across the top of the building box roi (fractions)."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from sc_finals import legacy
    assets, _ = legacy._sc_vision()
    H, W = img.shape[:2]
    bx1, by1, bx2 = roi[0] * W, roi[1] * H, roi[2] * W
    bw = bx2 - bx1
    pw, ph = 0.66 * bw, 0.16 * bw
    px1, py1 = int(bx1 + (bw - pw) / 2), int(by1 + 0.01 * bw)
    cv2.rectangle(img, (px1, py1), (int(px1 + pw), int(py1 + ph)), (246, 246, 246), -1)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype(assets.font(), int(ph * 0.7))
    tx1, ty1, tx2, ty2 = draw.textbbox((0, 0), text, font=font, stroke_width=1)
    draw.text((px1 + (pw - (tx2 - tx1)) / 2 - tx1, py1 + (ph - (ty2 - ty1)) / 2 - ty1), text, fill=(15, 15, 15),
              font=font, stroke_width=1, stroke_fill=(15, 15, 15))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


GARBAGE = (('other', '烟头'), ('recyclable', '塑料瓶'), ('kitchen', '鱼骨'), ('hazardous', '纽扣电池'))
LIDS = (False, True, False, True)          # open lid per bin of GARBAGE


def garbage_scene(W, H, rng, items=GARBAGE, lids=LIDS):
    """Four bins side by side in the order of `items` ((bin, garbage) pairs), one in each default bin area of tasks.py
    (quarters, lower 55 %): the bins of the rules photos (test/synth_bins.py) recoloured to each bin's colour with its
    lid open or closed, a garbage sticker on the front. Returns (image, [roi fractions, ...] as point params 'bins':
    the places only, the items, the lids)."""
    import cv2
    import numpy as np
    import synth_bins
    import synth_garbage
    from sc_finals.vision.bins import find_body
    refs, crops = synth_garbage.load_refs(), synth_bins.load()
    img = _room(W, H, rng, wall=(20, 50), floor=(25, 60))       # behind the bins: the black boards and mat
    bins = []
    for k, ((name, item), is_open) in enumerate(zip(items, lids)):
        keys = [key for key, (_, o, colour) in sorted(crops.items()) if o == is_open and (colour != 'other' or name == 'other')]
        crop = None
        for _ in range(20):                                 # a picture where the body is found (rarely not)
            crop = synth_bins.render(keys[int(rng.integers(len(keys)))], rng, name, crops)[0]
            if find_body(crop) is not None:
                break
        ax1, ay1, ax2, ay2 = int(k * W / 4), int(0.45 * H), int((k + 1) * W / 4), H
        sc = min(0.92 * (ax2 - ax1) / crop.shape[1], 0.92 * (ay2 - ay1) / crop.shape[0])
        crop = cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)), interpolation=cv2.INTER_LINEAR)
        found = find_body(crop)
        if found is not None:                               # the sticker on the lower front of the body
            bx1, by1, bx2, by2 = found[1]
            ref = refs[item]
            sw = int(0.5 * (bx2 - bx1))
            sh = int(sw * ref.shape[0] / ref.shape[1])
            border = max(2, sw // 20)
            sticker = cv2.copyMakeBorder(cv2.resize(ref, (sw, sh), interpolation=cv2.INTER_AREA),
                                         border, border, border, border, cv2.BORDER_CONSTANT, value=(245, 245, 245))
            th, tw = sticker.shape[:2]
            sx, sy = (bx1 + bx2 - tw) // 2, min(crop.shape[0] - th, int(by1 + 0.58 * (by2 - by1)))
            crop[sy:sy + th, sx:sx + tw] = sticker
        ox, oy = ax1 + (ax2 - ax1 - crop.shape[1]) // 2, ay2 - crop.shape[0] - int(0.02 * H)
        img[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        bins.append([ax1 / W, ay1 / H, ax2 / W, ay2 / H])
    return img, bins, [i for _, i in items], list(lids)


def sign_scene(W, H, rng, kind='no_straight'):
    import synth_sign
    small, _ = synth_sign.render(kind, rng)
    return _embed(small, W, H, rng)[0], kind


# ------------------------------------------------------------------ cases
class Case:
    def __init__(self, name, frames, run, check, expect=''):
        self.name, self.frames, self.run, self.check, self.expect = name, frames, run, check, expect


def build_cases(W, H, rng, images=None):
    import cv2
    import numpy as np
    from sc_finals import legacy, tasks as T
    from sc_finals.types import Frame, Point
    from sc_finals.vision.thermal import parse_p2pro

    def colour(img):
        return [Frame(img, 0.0, 'color')]

    def station(task, params):
        return Point('bench_' + task, 'station', (0.0, 0.0, 0.0), [task], params)

    cases = []
    img, truth = people_scene(W, H, rng)
    p = station('people', {'street': 'A'})
    cases.append(Case('people', [img], lambda im, p=p: T.run('people', colour(im), p),
                      lambda r, t=truth: r.facts.get('total') == t['total'] and r.facts.get('non_community') == t['non_community'],
                      '%d 人，%d 名非社区' % (truth['total'], truth['non_community'])))

    img, text, (cx, cy) = plate_scene(W, H, rng)
    p = station('plate', {'slot': 1, 'plate_xy': (cx / W, cy / H)})
    cases.append(Case('plate', [img], lambda im, p=p: T.run('plate', colour(im), p), lambda r, t=text: r.facts.get('plate') == t, text))
    cases.append(Case('plate_full', [img], lambda im: legacy.engine('plate').infer(im),
                      lambda r, t=text: any(d['text_normalized'] == t for d in r['detections']), text))

    img, state = light_scene(W, H, rng)
    cases.append(Case('light', [img], lambda im: T.light_state(Frame(im, 0.0, 'color')), lambda r, t=state: r == t, state))

    img, (temp, hum) = gauge_scene(W, H, rng)
    p = station('gauge', {})
    cases.append(Case('gauge', [img], lambda im, p=p: T.run('gauge', colour(im), p),
                      lambda r: r.facts.get('temperature') is not None and abs(r.facts['temperature'] - temp) <= 1
                      and r.facts.get('humidity') is not None and abs(r.facts['humidity'] - hum) <= 2, '%d 度 %d%%' % (temp, hum)))

    img, reading = meter_scene(W, H, rng)
    p = station('meter', {})
    cases.append(Case('meter', [img], lambda im, p=p: T.run('meter', colour(im), p),
                      lambda r, t=reading: r.facts.get('reading') == t, reading))

    img, n, roi = fire_scene(W, H, rng, name='锦绣大厦')
    p = station('fire', {'building': '楼宇A', 'roi': roi})
    cases.append(Case('fire', [img], lambda im, p=p: T.run('fire', colour(im), p),
                      lambda r, n=n: r.facts.get('count') == n and r.facts.get('building') == '锦绣大厦', '锦绣大厦 %d 个' % n))

    img, bins, items, lids = garbage_scene(W, H, rng)
    p = station('garbage', {'bins': bins})
    cases.append(Case('garbage', [img], lambda im, p=p: T.run('garbage', colour(im), p),
                      lambda r, t=items, o=lids: [b['item'] for b in r.facts.get('bins', [])] == t
                      and [b['open'] for b in r.facts.get('bins', [])] == o
                      and [b['bin'] for b in r.facts.get('bins', [])] == [n for n, _ in GARBAGE],
                      '/'.join('%s%s' % (i, '开' if o else '关') for i, o in zip(items, lids))))

    img, truth = street_scene(W, H, rng)
    p = station('bikes', {'street': 'A'})
    cases.append(Case('bikes', [img], lambda im, p=p: T.run('bikes', colour(im), p),
                      lambda r, t=truth: r.facts.get('illegal') == t['illegal'], '违停 %d 辆' % truth['illegal']))
    img, (normal, down) = parking_scene(W, H, rng)
    p = station('bikes', {'area': 'parking'})
    cases.append(Case('bikes_parking', [img], lambda im, p=p: T.run('bikes', colour(im), p),
                      lambda r, t=(normal, down): (r.facts.get('normal'), r.facts.get('fallen')) == t, '正常 %d 倒伏 %d' % (normal, down)))

    img, _ = sign_scene(W, H, rng)
    p = station('noentry', {'ahead_x': (0.0, 1.0)})
    cases.append(Case('noentry', [img], lambda im, p=p: T.run('noentry', colour(im), p), lambda r: r.facts.get('present') is True, '有'))

    from sc_finals.backends import fake_thermal
    temps = fake_thermal.tower_temps(rng, 2)                                   # 62 x 80, the LSM8062
    p = station('thermal', {'building': 'D', 'floors': 4, 'building_rows': list(fake_thermal.tower_rows())})
    cases.append(Case('thermal', [temps], lambda fr, p=p: T.run('thermal', [Frame(
        parse_p2pro(fr)[1] if fr.dtype == np.uint8 else fr, 0.0, 'thermal')], p), lambda r: r.facts.get('floor') == 2, '2 楼'))

    if images:                                   # real pictures replace the synthetic frames (no truth then)
        for c in cases:
            pattern = 'thermal*.npy' if c.name == 'thermal' else (c.name.split('_')[0] + '*')
            files = sorted(f for f in glob.glob(os.path.join(images, pattern))
                           if c.name == 'thermal' or f.lower().endswith(('.png', '.jpg', '.jpeg')))
            frames = [np.load(f) if f.endswith('.npy') else cv2.imread(f) for f in files]
            frames = [f for f in frames if f is not None]
            if frames:
                c.frames, c.check, c.expect = frames, None, '%d 张实拍' % len(frames)
    return cases


# ------------------------------------------------------------------ timing
def stats(ms):
    s = sorted(ms)
    return {'median': s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2,
            'mean': sum(s) / len(s), 'p90': s[min(len(s) - 1, int(0.9 * len(s) + 0.5) - 1)], 'min': s[0], 'max': s[-1], 'n': len(s)}


def describe(result):
    """Short text of what a recogniser returned (shown when the check fails)."""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):                         # PlateEngine.infer
        return ','.join(d['text_normalized'] for d in result.get('detections', [])) or '无'
    facts = dict(result.facts)
    if 'bins' in facts:
        facts['bins'] = '/'.join(str(b['item']) for b in facts['bins'])
    return ' '.join('%s=%s' % kv for kv in facts.items()) + (' 错误:%s' % result.error if result.error else '')


def time_case(case, repeat):
    t0 = time.perf_counter()
    result = case.run(case.frames[0])                    # first call: loads the engine
    first = (time.perf_counter() - t0) * 1e3
    ms = []
    for i in range(repeat):
        frame = case.frames[i % len(case.frames)]
        t0 = time.perf_counter()
        result = case.run(frame)
        ms.append((time.perf_counter() - t0) * 1e3)
    return first, ms, result


def machine(threads):
    import cv2
    import numpy
    info = {'host': socket.gethostname(), 'python': platform.python_version(), 'numpy': numpy.__version__,
            'opencv': cv2.__version__, 'threads': threads, 'logical_cpus': os.cpu_count()}
    try:
        info['affinity_cpus'] = len(os.sched_getaffinity(0))
    except AttributeError:
        pass
    try:
        with open('/proc/cpuinfo') as f:
            info['cpu'] = next(l.split(':', 1)[1].strip() for l in f if l.startswith('model name'))
    except (OSError, StopIteration):
        info['cpu'] = platform.processor()
    for mod in ('onnxruntime', 'rapidocr'):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, '__version__', '')
            if not info[mod]:
                from importlib.metadata import version
                info[mod] = version(mod)
        except Exception:
            info[mod] = 'missing'
    return info


def station_table(rows, frames_per_station):
    """Recognition time per station of config/mission.yaml: frames x sum of its tasks' median ms."""
    from sc_finals.plan import load
    try:
        mission = load(os.path.join(PKG, 'config', 'mission.yaml'))
    except Exception as e:                     # e.g. PyYAML missing
        return [], str(e)
    out = []
    for name, pt in mission.points.items():
        if pt.kind != 'station':
            continue
        ms, missing = 0.0, []
        for task in pt.tasks:
            row = rows.get(STATION_TASK.get(task, ''))
            if row is None:
                missing.append(task)
            else:
                ms += row['stats']['median']
        out.append({'station': name, 'tasks': pt.tasks, 'recognition_s': frames_per_station * ms / 1e3,
                    'work_s': pt.work_s, 'not_timed': missing})
    return out, ''


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--size', default='1920x1080')
    ap.add_argument('--repeat', type=int, default=10)
    ap.add_argument('--frames', type=int, default=3, help='frames per station (finals_node _frames)')
    ap.add_argument('--images')
    ap.add_argument('--only')
    ap.add_argument('--out')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'SC_VISION_THREADS'):
        os.environ[k] = str(a.threads)
    import cv2
    import numpy as np
    cv2.setNumThreads(a.threads)
    W, H = (int(v) for v in a.size.lower().split('x'))
    repeat = 1 if a.quick else a.repeat
    info = machine(a.threads)
    info.update({'size': [W, H], 'repeat': repeat, 'images': a.images or 'synthetic', 'date': time.strftime('%Y-%m-%d %H:%M')})
    cases = build_cases(W, H, np.random.default_rng(a.seed), a.images)
    if a.only:
        keep = a.only.split(',')
        cases = [c for c in cases if c.name in keep]
    rows, lines = {}, []
    for c in cases:
        try:
            first, ms, result = time_case(c, repeat)
        except Exception as e:                  # report and go on with the others
            rows[c.name] = None
            lines.append('%-22s 出错：%s: %s' % (LABELS[c.name], type(e).__name__, e))
            print(lines[-1], flush=True)
            continue
        ok = None if c.check is None else bool(c.check(result))
        row = {'stats': stats(ms), 'first_ms': first, 'ok': ok, 'expect': c.expect, 'got': describe(result)}
        if c.name == 'people':
            from sc_finals import legacy
            r = legacy.engine('people').infer(c.frames[0])
            row['detector_ms'] = r['detector_wall_s'] * 1e3
            row['matching_ms'] = (r['processing_wall_s'] - r['detector_wall_s']) * 1e3
            row['boxes'] = len(r['detections'])
            row['backend'] = r.get('backend', 'torch')
        rows[c.name] = row
        s = row['stats']
        note = {True: 'ok（%s）' % c.expect, False: '不对（应为 %s，得到 %s）' % (c.expect, row['got']),
                None: '%s：%s' % (c.expect, row['got'])}[ok]
        if c.name == 'people':
            note += '；YOLO(%s) %.0f + 参考图匹配 %.0f ms，%d 个框' % (row['backend'], row['detector_ms'], row['matching_ms'], row['boxes'])
        lines.append('%-22s %8.1f %8.1f %8.1f %8.1f %10.0f   %s' % (LABELS[c.name], s['median'], s['mean'], s['p90'], s['min'], first, note))
        print(lines[-1], flush=True)
    timed = {k: v for k, v in rows.items() if v}
    stations, err = station_table(timed, a.frames)
    head = ['识别测速 %s  %s' % (info['date'], info['host']),
            'CPU %s；可用 %s / %s 个逻辑核；线程 %d；Python %s，numpy %s，OpenCV %s，onnxruntime %s，rapidocr %s' % (
                info['cpu'], info.get('affinity_cpus', '?'), info['logical_cpus'], a.threads, info['python'], info['numpy'],
                info['opencv'], info['onnxruntime'], info['rapidocr']),
            '画面 %dx%d（%s），每项计时 %d 次（另有 1 次首次调用，含加载模型）' % (W, H, info['images'], repeat), '',
            '%-22s %8s %8s %8s %8s %10s   %s' % ('识别项', '中位数ms', '平均ms', 'p90ms', '最快ms', '首次ms', '结果')]
    tail = ['', '各站识别耗时估计（每站 %d 帧 × 每帧中位数；work_s 还包括停稳、转向等）：' % a.frames]
    for st in stations:
        flag = '  ← 超过 work_s' if st['recognition_s'] > st['work_s'] else ''
        tail.append('  %-14s %-22s %6.1f s / work_s %4.1f s%s%s' % (
            st['station'], ','.join(st['tasks']), st['recognition_s'], st['work_s'], flag,
            ('（%s 未计时）' % ','.join(st['not_timed'])) if st['not_timed'] else ''))
    if err:
        tail.append('  （读不了 mission.yaml：%s）' % err)
    text = '\n'.join(head + lines + tail) + '\n'
    print('\n'.join(tail))
    out = a.out or os.path.expanduser('~/sc_finals_out/bench_%s_%dt.txt' % (info['host'], a.threads))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        f.write(text)
    with open(os.path.splitext(out)[0] + '.json', 'w', encoding='utf-8') as f:
        json.dump({'machine': info, 'recognisers': rows, 'stations': stations}, f, ensure_ascii=False, indent=1)
    print('结果写到 %s' % out)
    bad = [k for k, v in rows.items() if v is None or v['ok'] is False]
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
