"""Train the lid classifier of vision/bins.py: a logistic regression on vision.bins.features().

  python3 bins_train.py [--real DIR]... [--rounds DIR]... [--lids grey=closed,green=open,red=closed,blue=open]
                        [--hold-out G[,G]] [--leave-one-group-out] [--group-models DIR] [--jobs 1] [--synth 3000]
                        [--per-photo 20] [--recolour 0] [--light 0] [--round-copies 0] [--round-light 0] [--lam 3]
                        [--seed 5]
                        [--out ../data/bins/lid_model.npz]

Training pictures: the eight bins of the rules photos (test/data/bins/), recoloured, scaled, tilted and
re-lit by test/synth_bins.py (--synth pictures; 0 = none; half of them with a garbage sticker on the
front, half of them inside a larger area with a wall or the mat above, as at the station), and real bin
areas, each used as it is and in transformed copies:
- --real DIR (or --photos DIR, each may be given more than once): bin areas cut from the car's pictures (one bin
  per file, the name says the colour and the state: GROUP_COLOUR_open|closed_..., e.g. g4_grey_open_193417.png),
  each in --per-photo copies;
- --rounds DIR (more than once too): the car's raw frames of a round (DIR/raw/index.jsonl, the frames at point
  'bins'; or every round_* in DIR), the bins cut as the station cuts them (tasks._garbage: of each look's frames
  the one showing the most bins, the latest of those, its bins' located_areas cut from every frame; a bin cut by
  a side of the picture is left out), their lids as --lids says, the same in every round given. Their group is
  the round (round_2245L: 2245l), their names ROUND_COLOUR_STATE_LOOK_FRAME, each in --round-copies copies (none
  by default: the same four bins in the same place round after round; with 20 copies each and recoloured, as the
  other photos, they outweighed them and the red bins of the 11-16/17 test pictures, farther and with a thinner
  lid, were taken for open, 11-20). --round-light N: each look's frames
  also in N other lights (relight(): darker or brighter, a cast, a blur; the same for the frames of a look), the bins
  cut from those frames as the station would cut them there (in a cast or a dark frame the bodies found and so the
  areas differ: 11-20, a warm cast took the red bin's reflection on the mat into its body), used as they are.
--recolour N: each real red, green or blue bin also in N transformed copies painted in each other bin colour
(synth_bins.recolour; a grey body cannot be painted), so that no colour comes with one state only: 11-17 to 11-19
the car saw the grey and red bins closed and the green and blue ones open in every round. --light P: each transformed
copy of a real picture with chance P also in other light (relit(): darker or brighter, a warm or cool cast).
A tenth is held out to report the accuracy; the model is then fitted on all of it.

The group of a real picture is its name up to the first '_' (g4: one placement of the bins, its frames
nearly alike). --hold-out G leaves those groups out of the training and reports the model on them;
--leave-one-group-out first trains once without each group and reports it on that group (each picture,
and each bin by the vote of its first three frames, as a station does), then trains on all of it
(--group-models DIR: each of those models also written to DIR/G.npz; --jobs N: N of them fitted at a time, in
processes forked from this one). The copies of each real picture are
drawn once, with random numbers of its own, so they are the same whichever groups are left out.
The packaged model (2026-11-20, 1a7bb615): --real runs/finals/bins_1117/lids_all (the 68 bins photographed by the car at
the school sandbox on 11-14 evening, as runs/finals/map_20261113/pts/lids/crops, and 128 cut from its photos of
11-16 / 11-17 at the bins station: grey and red closed, green and blue open) --rounds runs/finals/nav_tune_1116/car
(the 22 rounds of 11-18 to 11-19 with raw frames) --lids grey=closed,green=open,red=closed,blue=open
--hold-out 2245l (left out to check the model on: lights off) --synth 4500 --recolour 3 --light 0.5 --round-light 8
--lam 15, all other options as default (with --synth 3000 --lam 3 a closed red bin of test_tasks' synthetic scenes was
taken for open, 11-20).
The model before (2026-11-14, 01503f4e): --real runs/finals/map_20261113/pts/lids/crops, all other options as default.
"""
import argparse
import datetime
import glob
import json
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
PKG = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(PKG, 'src'), os.path.join(PKG, 'test')]

from sc_finals.vision.bins import BIN_OF_COLOUR, DEFAULT_MODEL, features  # noqa: E402

BINS = ('other', 'recyclable', 'kitchen', 'hazardous')
PAINTED = ('recyclable', 'kitchen', 'hazardous')          # bodies synth_bins.recolour can paint in another colour


def synth_samples(n_synth, rng):
    """Features of n_synth transformed bins of the rules photos: (X, y) lists."""
    import synth_bins
    X, y = [], []
    crops = synth_bins.load() if n_synth else {}
    keys = sorted(crops)
    stickers = list(load_stickers().values()) if n_synth else []
    for i in range(n_synth):
        key = keys[i % len(keys)]
        img, is_open, _ = synth_bins.render(key, rng, BINS[int(rng.integers(4))], crops)
        if stickers and rng.random() < 0.5:
            img = with_sticker(img, stickers[int(rng.integers(len(stickers)))], rng)
        if rng.random() < 0.5:
            img = in_area(img, rng)
        _add(X, y, img, is_open)
    return X, y


def _bin_of(name):
    """The bin (synth_bins' name) of a real picture by the colour in its name, 'photo' when it names none."""
    parts = name.split('_')
    return BIN_OF_COLOUR.get(parts[1], 'photo') if len(parts) > 1 else 'photo'


def read_real(directory):
    """name (lower case, with extension) -> (BGR picture, open, bin) of the bin areas in directory."""
    import cv2
    real = {}
    for path in sorted(glob.glob(os.path.join(directory, '*.png')) + glob.glob(os.path.join(directory, '*.jpg'))):
        name = os.path.basename(path).lower()
        state = 'open' in name.replace('opened', 'open') if ('open' in name) != ('closed' in name) else None
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if state is None or img is None:
            print('skipped (name must contain open or closed):', path)
            continue
        real[name] = (img, state, _bin_of(name))
    return real


def parse_lids(text):
    """'grey=closed,green=open' -> {'grey': False, 'green': True}."""
    lids = {}
    for part in [p for p in text.split(',') if p.strip()]:
        colour, _, state = part.strip().partition('=')
        if colour not in BIN_OF_COLOUR or state not in ('open', 'closed'):
            raise SystemExit('--lids: COLOUR=open|closed, COLOUR one of %s (got %r)' % (', '.join(BIN_OF_COLOUR), part))
        lids[colour] = state == 'open'
    return lids


def _looks(round_dir):
    """The frames (file names) of each look at point 'bins' of a round's raw/index.jsonl: a look is a run of k 0, 1, 2."""
    looks = []
    with open(os.path.join(round_dir, 'raw', 'index.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line) if line.strip() else {}
            if r.get('point') != 'bins' or r.get('source', 'color') != 'color':
                continue
            if r.get('k', 0) == 0 or not looks:
                looks.append([])
            looks[-1].append(r['file'])
    return looks


def light_of(rng):
    """Another light for the frames of a look (relight()): (gain, gamma, channel gains, blur sigma, motion blur px)."""
    by_gain = rng.random() < 0.5
    return (rng.uniform(0.4, 1.6) if by_gain else 1.0, 1.0 if by_gain else rng.uniform(0.6, 1.6),
            rng.uniform(0.85, 1.15, 3), rng.uniform(0.8, 3.0) if rng.random() < 0.25 else 0.0,
            int(rng.integers(5, 16)) if rng.random() < 0.1 else 0)


def relight(img, light):
    """A whole frame in another light: brighter or darker by a gain (0.4-1.6) or a gamma (0.6-1.6), a warm, cool or
    green cast (each channel 0.85-1.15), now and then blurred (sigma 0.8-3) or blurred by a motion (5-15 px)."""
    import cv2
    gain, gamma, cast, sigma, motion = light
    out = np.clip(img.astype(np.float32) * (gain * np.asarray(cast)).astype(np.float32), 0, 255)
    if gamma != 1.0:
        out = 255.0 * (out / 255.0) ** np.float32(gamma)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if sigma:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    if motion:
        kernel = np.zeros((motion, motion), np.float32)
        kernel[motion // 2] = 1.0 / motion
        out = cv2.filter2D(out, -1, kernel)
    return out


def read_rounds(directory, lids, light_copies=0, seed=5):
    """(real, relit): name -> (BGR picture, open, bin) of the bins in the raw frames of the rounds of directory, cut as
    the station cuts them; open as lids ({colour: open}) says, bins of other colours left out. relit: the same cut
    from each look's frames in light_copies other lights (relight()), names ending in _lN."""
    import cv2
    from sc_finals.tasks import located_areas
    from sc_finals.vision.bins import locate
    if os.path.exists(os.path.join(directory, 'raw', 'index.jsonl')):
        rounds = [directory]
    else:
        rounds = sorted(d for d in glob.glob(os.path.join(directory, 'round_*'))
                        if os.path.exists(os.path.join(d, 'raw', 'index.jsonl')))
    real, relit = {}, {}

    def cut(name, li, imgs, tag, out):
        rows = [locate(img) for img in imgs]
        if not imgs or all(r is None for r in rows):
            return
        k = max(range(len(imgs)), key=lambda i: (len(rows[i].bins) if rows[i] is not None else -1, i))
        H, W = imgs[k].shape[:2]
        for b, (x1, y1, x2, y2) in zip(rows[k].bins, located_areas(rows[k], W, H)):
            if b.cut or b.colour not in lids:
                continue
            for fi, img in enumerate(imgs):
                key = '%s_%s_%s_%d_%d%s.png' % (name, b.colour, 'open' if lids[b.colour] else 'closed', li, fi, tag)
                out[key] = (img[y1:y2, x1:x2].copy(), lids[b.colour], BIN_OF_COLOUR[b.colour])
    for rd in rounds:
        name = os.path.basename(os.path.normpath(rd))
        name = (name[len('round_'):] if name.startswith('round_') else name).lower().replace('_', '-')
        for li, files in enumerate(_looks(rd)):
            imgs = [cv2.imdecode(np.fromfile(os.path.join(rd, 'raw', f), np.uint8), cv2.IMREAD_COLOR) for f in files]
            imgs = [img for img in imgs if img is not None]
            cut(name, li, imgs, '', real)
            for n in range(light_copies):
                light = light_of(np.random.default_rng([seed, zlib.crc32(name.encode('utf-8')), li, n]))
                cut(name, li, [relight(img, light) for img in imgs], '_l%d' % n, relit)
    return real, relit


def group(name):
    return name.split('_')[0]


def relit(img, rng):
    """The bin area in other light: 0.45-1.6 times as bright, each channel 0.82-1.18 times more (a warm or cool
    cast); synth_bins.render alone changes the light by 0.6-1.3 and the channels by 0.94-1.06."""
    gain = rng.uniform(0.45, 1.6) * rng.uniform(0.82, 1.18, 3)
    return np.clip(img.astype(np.float32) * gain.astype(np.float32), 0, 255).astype(np.uint8)


def real_samples(real, per_photo, recolour, seed, light=0.0):
    """name -> (X, y) lists: the features of each real bin area as it is, in per_photo transformed copies and, of a
    red, green or blue bin, in recolour transformed copies painted in each other bin colour; each copy with chance
    `light` also relit(); each picture with random numbers of its own (from seed and its name)."""
    import synth_bins
    out = {}
    for name in sorted(real):
        rng = np.random.default_rng([seed, zlib.crc32(name.encode('utf-8'))])
        X, y = [], []
        _add(X, y, real[name][0], real[name][1])

        def copy(dst):
            img, is_open, _ = synth_bins.render(name, rng, dst, real)
            if light and rng.random() < light:
                img = relit(img, rng)
            _add(X, y, img, is_open)
        for _ in range(per_photo):
            copy(None)
        if recolour and real[name][2] in PAINTED:
            for dst in BINS:
                for _ in range(recolour if dst != real[name][2] else 0):
                    copy(dst)
        out[name] = (X, y)
    return out


def _add(X, y, img, is_open):
    x, _ = features(img)
    if x is not None:
        X.append(x)
        y.append(1.0 if is_open else 0.0)


def as_is_samples(crops):
    """name -> (X, y) lists: the features of each bin area as it is."""
    out = {}
    for name in sorted(crops):
        X, y = [], []
        _add(X, y, crops[name][0], crops[name][1])
        out[name] = (X, y)
    return out


def load_stickers():
    import cv2
    ref = os.path.join(PKG, 'data', 'garbage')
    return {f: cv2.imdecode(np.fromfile(os.path.join(ref, f), np.uint8), cv2.IMREAD_COLOR)
            for f in sorted(os.listdir(ref)) if f.endswith('.png')}


def with_sticker(img, sticker, rng):
    """A white-bordered garbage sticker on the lower front of the bin body (left as it is without a body)."""
    import cv2
    from sc_finals.vision.bins import find_body
    found = find_body(img)
    if found is None:
        return img
    x1, y1, x2, y2 = found[1]
    sw = max(8, int((x2 - x1) * rng.uniform(0.35, 0.6)))
    sh = max(8, int(sw * sticker.shape[0] / sticker.shape[1]))
    b = max(1, sw // 20)
    s = cv2.copyMakeBorder(cv2.resize(sticker, (sw, sh), interpolation=cv2.INTER_AREA), b, b, b, b, cv2.BORDER_CONSTANT,
                           value=(245, 245, 245))
    th, tw = s.shape[:2]
    sx = int((x1 + x2 - tw) / 2 + rng.uniform(-0.1, 0.1) * (x2 - x1))
    sy = int(y1 + rng.uniform(0.5, 0.65) * (y2 - y1))
    if sx < 0 or sy < 0 or sx + tw > img.shape[1] or sy + th > img.shape[0]:
        return img
    out = img.copy()
    out[sy:sy + th, sx:sx + tw] = s
    return out


def in_area(img, rng):
    """The bin at the bottom of a larger bin area, with what is behind it above: a grey or white wall, or the
    black boards and mat (as a station's bin area shows it)."""
    h, w = img.shape[:2]
    H, W = int(h * rng.uniform(1.1, 1.6)), int(w * rng.uniform(1.0, 1.3))
    out = np.empty((H, W, 3), np.float32)
    out[:] = rng.uniform(15, 55) + rng.normal(0, 3, (H, W, 3))
    horizon = int(H * rng.uniform(0.1, 0.4))
    if rng.random() < 0.4:
        out[:horizon] = rng.uniform(110, 215) + rng.uniform(-8, 8, 3) + rng.normal(0, 3, (horizon, W, 3))
    x = int(rng.integers(0, W - w + 1))
    out[H - h:, x:x + w] = img
    return np.clip(out, 0, 255).astype(np.uint8)


def fit(X, y, lam=3.0, steps=30):
    """L2-regularised logistic regression. Returns (w, b, mean, std). With scipy by L-BFGS on the loss and its
    gradient: a Newton step needs the d x d Hessian, and numpy's matrix product of 13000 pictures' features took
    30 s in the vision environment (11-20); without scipy by Newton steps."""
    mean, std = X.mean(0), X.std(0) + 1e-3
    Z = (X - mean) / std
    n, d = Z.shape
    A = np.hstack([Z, np.ones((n, 1), np.float32)]).astype(np.float64)
    y = np.asarray(y, np.float64)
    reg = np.full(d + 1, lam)
    reg[-1] = 1e-6
    try:
        from scipy.optimize import minimize
    except ImportError:
        minimize = None
    if minimize is not None:
        def loss(theta):
            z = A.dot(theta)
            p = 0.5 * (1.0 + np.tanh(0.5 * z))
            return (float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * np.dot(reg * theta, theta)),
                    A.T.dot(p - y) + reg * theta)
        theta = minimize(loss, np.zeros(d + 1), jac=True, method='L-BFGS-B',
                         options={'maxiter': 20000, 'maxcor': 30, 'gtol': 1e-7, 'ftol': 1e-15}).x
    else:
        theta = np.zeros(d + 1)
        for _ in range(steps):
            p = 1 / (1 + np.exp(-np.clip(A.dot(theta), -30, 30)))
            g = A.T.dot(p - y) + reg * theta
            H = (A * (p * (1 - p))[:, None]).T.dot(A) + np.diag(reg)
            step = np.linalg.solve(H, g)
            theta -= step
            if np.abs(step).max() < 1e-6:
                break
    return theta[:-1].astype(np.float32), float(theta[-1]), mean.astype(np.float32), std.astype(np.float32)


def accuracy(model, X, y):
    w, b, mean, std = model
    return float(np.mean(((((X - mean) / std).dot(w) + b) > 0) == (y > 0.5)))


def p_open(model, img):
    """p(open) of one bin area by a fitted model, None without a bin (as vision.bins.lid_state decides)."""
    x, _ = features(img)
    if x is None:
        return None
    w, b, mean, std = model
    z = float(np.dot((x - mean) / std, w) + b)
    return 1.0 / (1.0 + np.exp(-max(-30.0, min(30.0, z))))


def judge(model, real):
    """How a model does on real bin areas: {'right', 'pictures', 'wrong' [name p], 'bins_right', 'bins'}; a bin is
    the pictures of one group and colour with one state (name GROUP_COLOUR_STATE_FRAME), decided by the vote of
    its first three pictures (ties to the latest, as tasks._mode), undecided pictures not voting."""
    ps = {name: p_open(model, img) for name, (img, _, _) in sorted(real.items())}
    wrong = [[name, None if p is None else round(p, 3)] for name, p in sorted(ps.items())
             if p is None or (p >= 0.5) != real[name][1]]
    per_bin = {}
    for name in sorted(ps):
        per_bin.setdefault(tuple(name.split('_')[:3]), []).append(name)
    bins_right = 0
    for names in per_bin.values():
        votes = [ps[n] >= 0.5 for n in names[:3] if ps[n] is not None]
        bins_right += bool(votes) and max(reversed(votes), key=votes.count) == real[names[0]][1]
    return {'right': len(ps) - len(wrong), 'pictures': len(ps), 'wrong': wrong, 'bins_right': bins_right,
            'bins': len(per_bin)}


def _line(label, r):
    return '%s: %d/%d pictures, %d/%d bins right%s' % (label, r['right'], r['pictures'], r['bins_right'], r['bins'],
                                                         '; wrong: ' + ' '.join('%s %s' % tuple(w) for w in r['wrong'])
                                                         if r['wrong'] else '')


def _save(path, model, meta):
    w, b, mean, std = model
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, w=w, b=np.float32(b), mean=mean, std=std, meta=np.array(json.dumps(meta)))


_SHARED = {}            # the training pictures for _fit_without, set before the worker processes are forked


def _fit_without(g):
    return g, fit(*_SHARED['training']([n for n in _SHARED['names'] if group(n) != g]), lam=_SHARED['lam'])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--real', '--photos', dest='real', action='append', default=[],
                    help='bin areas cut from the car\'s pictures')
    ap.add_argument('--rounds', action='append', default=[], help='a round of raw frames, or a folder of round_*')
    ap.add_argument('--lids', default='', help='the lids in --rounds: grey=closed,green=open,...')
    ap.add_argument('--hold-out', default='', help='groups (comma separated) of --real left out and reported')
    ap.add_argument('--leave-one-group-out', action='store_true')
    ap.add_argument('--group-models', help='with --leave-one-group-out: each model without a group to DIR/GROUP.npz')
    ap.add_argument('--jobs', type=int, default=1, help='with --leave-one-group-out: models fitted this many at a time')
    ap.add_argument('--synth', type=int, default=3000)
    ap.add_argument('--per-photo', type=int, default=20)
    ap.add_argument('--recolour', type=int, default=0)
    ap.add_argument('--light', type=float, default=0.0, help='chance of a real copy relit (relit())')
    ap.add_argument('--round-copies', type=int, default=0, help='transformed copies of each bin of --rounds')
    ap.add_argument('--round-light', type=int, default=0, help='each look of --rounds also in N other lights')
    ap.add_argument('--lam', type=float, default=3.0, help='L2 regularisation of the logistic regression')
    ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--out', default=DEFAULT_MODEL)
    a = ap.parse_args()
    real, round_crops, relit_crops = {}, {}, {}
    for d in a.real:
        real.update(read_real(d))
    if a.rounds:
        if not a.lids:
            raise SystemExit('--rounds needs --lids')
        lids = parse_lids(a.lids)
        for d in a.rounds:
            plain, other = read_rounds(d, lids, a.round_light, a.seed)
            real.update(plain)
            round_crops.update(plain)
            relit_crops.update(other)
    held_groups = [g for g in a.hold_out.lower().split(',') if g]
    if held_groups and not real:
        raise SystemExit('--hold-out needs --real or --rounds')
    held = {n: v for n, v in real.items() if group(n) in held_groups}
    train = {n: v for n, v in real.items() if n not in held}
    if held_groups and not held:
        raise SystemExit('no real pictures of the groups %s' % ','.join(held_groups))
    rng = np.random.default_rng(a.seed)
    Xs, ys = synth_samples(a.synth, rng)
    rows = real_samples({n: v for n, v in train.items() if n not in round_crops}, a.per_photo, a.recolour, a.seed, a.light)
    rows.update(real_samples({n: v for n, v in train.items() if n in round_crops}, a.round_copies, 0, a.seed, a.light))
    rows.update(as_is_samples({n: v for n, v in relit_crops.items() if group(n) not in held_groups}))
    names = sorted(rows)

    def training(names):
        X = Xs + [x for n in names for x in rows[n][0]]
        y = ys + [v for n in names for v in rows[n][1]]
        return np.array(X, np.float32), np.array(y, np.float32)

    meta = {}
    if a.leave_one_group_out:
        groups = sorted({group(n) for n in train})
        if len(groups) < 2:
            raise SystemExit('--leave-one-group-out needs real pictures of two groups or more')
        total = {'right': 0, 'pictures': 0, 'wrong': [], 'bins_right': 0, 'bins': 0}
        _SHARED.update(names=names, training=training, lam=a.lam)
        if a.jobs > 1 and hasattr(os, 'fork'):
            import multiprocessing
            with multiprocessing.get_context('fork').Pool(min(a.jobs, len(groups))) as pool:
                models = dict(pool.map(_fit_without, groups))
        else:
            models = dict(map(_fit_without, groups))
        for g in groups:
            model = models[g]
            r = judge(model, {n: v for n, v in train.items() if group(n) == g})
            print(_line('without %s, on %s' % (g, g), r), flush=True)
            if a.group_models:
                _save(os.path.join(a.group_models, g + '.npz'), model, {'without': g, 'on_it': _line(g, r)})
            for k in total:
                total[k] += r[k]
        print(_line('leave one group out', total), flush=True)
        meta['leave_one_group_out'] = '%d/%d pictures, %d/%d bins' % (total['right'], total['pictures'],
                                                                      total['bins_right'], total['bins'])
    X, y = training(names)
    if len(X) < 20 or y.min() == y.max():
        raise SystemExit('need both states and at least 20 pictures with a bin (got %d)' % len(X))
    order = rng.permutation(len(X))
    check = accuracy(fit(X[order[len(X) // 10:]], y[order[len(X) // 10:]], lam=a.lam), X[order[:len(X) // 10]],
                     y[order[:len(X) // 10]])
    model = fit(X, y, lam=a.lam)
    meta = dict({'date': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), 'pictures': len(X), 'open': int(y.sum()),
                 'synthetic': a.synth, 'photos': ' '.join(a.real), 'rounds': ' '.join(a.rounds), 'lids': a.lids,
                 'real': len(train), 'per_photo': a.per_photo, 'recolour': a.recolour, 'light': a.light,
                 'round_copies': a.round_copies, 'round_light': a.round_light, 'relit': len(names) - len(train),
                 'lam': a.lam, 'seed': a.seed,
                 'held_out_accuracy': round(check, 4), 'train_accuracy': round(accuracy(model, X, y), 4)}, **meta)
    if held:
        r = judge(model, held)
        print(_line('on the held-out groups %s' % ','.join(held_groups), r), flush=True)
        meta['held_out_groups'] = '%s: %d/%d pictures, %d/%d bins' % (','.join(held_groups), r['right'], r['pictures'],
                                                                      r['bins_right'], r['bins'])
    _save(a.out, model, meta)
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
