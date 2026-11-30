#!/usr/bin/env python3
"""Phase 5a-1 checks: person confidence = YOLO score, identities unchanged (scripts/p5_conf_check.sh).

  conf_check.py compare <label> <old run> <new run>   old code vs new code on the same input:
                every person record (station, box, identity / reference, class, counted,
                duplicate), the record sequence, summary lines / registry, the masked person
                terminal lines; new confidence = old detector_confidence, new match_score =
                old confidence (None for unknown).
  conf_check.py terminal <run> [<run> ...]            records.jsonl confidence (and match_score)
                == the numbers printed on the terminal line of the same box.
  conf_check.py ocr <run> [<run> ...]                  OCR (the package RapidOCR models) of the
                annotated people images: the number after every "NN-k <名称>" label == the
                terminal number of that box.
  conf_check.py fusion <old fusion.py> <new fusion.py> [--n N]
                fuse_people / PeopleRegistry of both versions on N random multi-frame
                observations (jittered / dropped / misclassified frames, ties, identical
                frames): same tracks, boxes, classes, references, ground points, duplicates.
Prints "PASS|FAIL  <name> <detail>" lines (counted by p5_conf_check.sh); exit 1 on a FAIL.
"""
import argparse
import importlib.util
import json
import os
import random
import re
import sys

ok_all = True
PERSON_LINE = re.compile(r'^\s+(\d\d-\d+) 人物：\S+\s+置信度 (\d+\.\d\d)(?: 参考图\S+?（匹配度 (\d+\.\d\d)）)?')


def check(name, ok, detail=''):
    global ok_all
    ok_all = ok_all and bool(ok)
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail))
    sys.stdout.flush()


def load(run):
    recs = [json.loads(s) for s in open(os.path.join(run, 'records.jsonl'), encoding='utf-8') if s.strip()]
    p = os.path.join(run, 'summary.json')
    summ = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None
    log = open(os.path.join(run, 'terminal.log'), encoding='utf-8').read().splitlines()
    return recs, summ, log


def close(a, b, tol):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) <= tol


def maxdiff(a, b):
    if a is None or b is None:
        return 0.
    if isinstance(a, (list, tuple)):
        return max([maxdiff(x, y) for x, y in zip(a, b)] or [0.])
    return abs(a - b)


def people(recs):
    return [(r, p) for r in recs if r.get('kind') == 'people' for p in r['people']]


def mask_people_lines(log):
    """Person terminal lines without the numbers this change touches (and the timing)."""
    out = []
    for s in log:
        if re.match(r'^\[\d\d\] 人物识别', s):
            out.append(re.sub(r'（\d+ 帧融合，[\d.]+ s）', '（# 帧融合）', s))
        elif PERSON_LINE.match(s):
            s = re.sub(r'（匹配度 \d+\.\d\d）', '', s)
            out.append(re.sub(r'置信度 \d+\.\d\d', '置信度 #', s))
        elif s.startswith('     （另有') or s.startswith('     （') and '位姿' in s:
            out.append(s)
    return out


def summary_lines(summ, people_only=False):
    if summ is None:
        return None
    if people_only:
        return [s for s in summ['lines'] if s.startswith(('社区内共有', '（识别到人偶', '非社区人员位置'))]
    lines = [re.sub(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d', '#', s) for s in summ['lines']]
    lines = [re.sub(r'停车等待 -?[\d.]+ s', '停车等待 # s', s) for s in lines]    # measured stop time: replay timing
    return [s for s in lines if not s.startswith('图片与记录保存在')]


def renumber(recs, log, summ, new_recs):
    """--people-only: old people record numbers -> the new ones (observation order), other records dropped.

    For two runs whose light / plate records may differ (timing of another launch path): the person
    comparison then ignores the record numbering."""
    m = dict(zip([r['record'] for r in recs if r.get('kind') == 'people'],
                 [r['record'] for r in new_recs if r.get('kind') == 'people']))

    def sub(text):
        return re.sub(r'(?<![\d.])(\d\d)(?=[-_\]])', lambda g: m.get(g.group(1), g.group(1)), text) if text else text
    recs = [r for r in recs if r.get('kind') == 'people']
    for r in recs:
        r['record'], r['image'] = m.get(r['record'], r['record']), sub(r['image'])
        for p in r['people']:
            p['box'], p['duplicate_of'] = sub(p['box']), sub(p.get('duplicate_of'))
    if summ:
        summ['lines'] = [sub(x) if x.startswith('非社区人员位置') else x for x in summ['lines']]
        for e in summ.get('registry', []):
            e['box'] = sub(e.get('box'))
    return recs, [sub(x) for x in log], summ


def cmd_compare(a):
    old_recs, old_sum, old_log = load(a.old)
    new_recs, new_sum, new_log = load(a.new)
    if a.people_only:
        old_recs, old_log, old_sum = renumber(old_recs, old_log, old_sum, new_recs)
        new_recs = [r for r in new_recs if r.get('kind') == 'people']
    seq = [(r['record'], r['kind'], r.get('station') or r.get('light'), r.get('state'), r.get('plate'), r['image'])
           for r in old_recs]
    check('%s: 记录序列（编号 / 类型 / 站点 / 灯态 / 车牌 / 图片名）' % a.label,
          seq == [(r['record'], r['kind'], r.get('station') or r.get('light'), r.get('state'), r.get('plate'), r['image'])
                  for r in new_recs], '%d 条记录' % len(seq))
    keys = ('box', 'category', 'name', 'figure', 'duplicate_of')
    obs_keys = ('record', 'station', 'block', 'image', 'others', 'pose_source')
    po, pn = people(old_recs), people(new_recs)
    bad, dbox, dground = [], 0., 0.
    obs_old = [tuple(r.get(k) for k in obs_keys) + (len(r['people']),) for r in old_recs if r.get('kind') == 'people']
    obs_new = [tuple(r.get(k) for k in obs_keys) + (len(r['people']),) for r in new_recs if r.get('kind') == 'people']
    if obs_old != obs_new:
        bad.append('观测记录不同')
    if len(po) != len(pn):
        bad.append('人数 %d -> %d' % (len(po), len(pn)))
    for (ro, o), (rn, n) in zip(po, pn):
        if any(o.get(k) != n.get(k) for k in keys):
            bad.append('%s: %s -> %s' % (o['box'], [o.get(k) for k in keys], [n.get(k) for k in keys]))
        if not close(o['bbox_xyxy'], n['bbox_xyxy'], 0.05) or not close(o.get('ground'), n.get('ground'), 1e-4):
            bad.append('%s 框/地面点不同' % o['box'])
        dbox = max(dbox, maxdiff(o['bbox_xyxy'], n['bbox_xyxy']))
        dground = max(dground, maxdiff(o.get('ground'), n.get('ground')))
    n_out = sum(p['category'] == 'non_community' for _, p in pn)
    n_dup = sum(p.get('duplicate_of') is not None for _, p in pn)
    check('%s: 人物逐条一致（站 / 框 / 类别 / 参考图 / 是否计数 / 重复）' % a.label, not bad,
          '%d 条观测 %d 人（非社区 %d，重复 %d），框最大差 %.2g px，地面点最大差 %.2g m%s' % (
              len(obs_new), len(pn), n_out, n_dup, dbox, dground, ('；' + '；'.join(bad[:4])) if bad else ''))
    # the two numbers: new confidence = old detector_confidence (YOLO), new match_score = old confidence
    d_conf = d_match = 0.
    vbad = []
    if not all('detector_confidence' in o and 'match_score' not in o for _, o in po):
        vbad.append('基线记录不是旧格式（应有 detector_confidence、无 match_score）')
    if not all('match_score' in n and 'detector_confidence' not in n for _, n in pn):
        vbad.append('新记录缺 match_score')
    for (_, o), (_, n) in zip(po, pn):
        if o['category'] == 'unknown':
            if n.get('match_score') is not None:
                vbad.append('%s 待确认却有匹配度' % o['box'])
            d_match = max(d_match, abs(n['confidence'] - o['confidence']))
        else:
            d_match = max(d_match, abs(n['match_score'] - o['confidence']))
        d_conf = max(d_conf, abs(n['confidence'] - o['detector_confidence']))
    tol = 1e-4
    check('%s: 新 confidence = 旧 detector_confidence，新 match_score = 旧 confidence（基线为旧格式）' % a.label,
          not vbad and d_conf <= tol and d_match <= tol and len(po) == len(pn),
          '最大差 %.2g / %.2g%s' % (d_conf, d_match, ('；' + '；'.join(vbad[:3])) if vbad else ''))
    lo, ln = mask_people_lines(old_log), mask_people_lines(new_log)
    diff = [(x, y) for x, y in zip(lo, ln) if x != y]
    check('%s: 终端人物行（去掉置信度 / 匹配度 / 用时后）逐行相同' % a.label, lo == ln and lo,
          '%d 行%s' % (len(ln), ('；例 %s | %s' % diff[0]) if diff else ''))
    if (old_sum is None) != (new_sum is None):
        check('%s: 汇总文字 / 计数 / 登记表相同' % a.label, False, 'summary.json 只有一边有')
    elif old_sum is not None:
        reg = ('box', 'station', 'block', 'category', 'figure')
        ro_ = [[p.get(k) for k in reg] + [p.get('ground')] for p in (old_sum or {}).get('registry', [])]
        rn_ = [[p.get(k) for k in reg] + [p.get('ground')] for p in (new_sum or {}).get('registry', [])]
        same_reg = len(ro_) == len(rn_) and all(x[:-1] == y[:-1] and close(x[-1], y[-1], 1e-4) for x, y in zip(ro_, rn_))
        nums = ('people', 'residents', 'total_reported', 'non_community', 'unknown') + (() if a.people_only else ('plates',))
        same_num = all(old_sum.get(k) == new_sum.get(k) for k in nums) and (a.people_only or (
            [x['states'] for x in old_sum['lights']] == [x['states'] for x in new_sum['lights']]))
        same_lines = summary_lines(old_sum, a.people_only) == summary_lines(new_sum, a.people_only)
        check('%s: 汇总文字 / 计数 / 登记表相同' % a.label, same_lines and same_reg and same_num,
              '%s' % next((s for s in new_sum['lines'] if s.startswith('社区内共有')), ''))


def terminal_numbers(log):
    shown = {}
    for s in log:
        m = PERSON_LINE.match(s)
        if m:
            shown[m.group(1)] = (m.group(2), m.group(3))
    return shown


def cmd_terminal(a):
    for run in a.runs:
        recs, _, log = load(run)
        shown = terminal_numbers(log)
        ps = [p for _, p in people(recs)]
        new = any('match_score' in p for p in ps)
        bad = []
        for p in ps:
            want = ('%.2f' % p['confidence'], '%.2f' % p['match_score'] if p.get('match_score') is not None else None)
            got = shown.get(p['box'])
            if got is None or got[0] != want[0] or (new and got[1] != want[1]):
                bad.append('%s 终端 %s 记录 %s' % (p['box'], got, want))
        confs = [p['confidence'] for p in ps] or [0]
        problems = ('；' + '；'.join(bad[:3])) if bad else ''
        check('终端 = records.jsonl（%s）' % os.path.basename(run.rstrip('/')), ps and not bad and len(shown) == len(ps),
              '%d 人，%s %.2f–%.2f%s' % (len(ps), '置信度' if new else '旧格式置信度', min(confs), max(confs), problems))


def cmd_ocr(a):
    import cv2
    from sc_vision import assets
    from sc_vision.plate_engine import PlateEngine
    eng = PlateEngine(assets.ocr_dir(), threads=2)
    dash = str.maketrans({c: '-' for c in '‐‑‒–—―一－~'})
    for run in a.runs:
        recs, _, log = load(run)
        shown = terminal_numbers(log)
        total = read = 0
        bad, miss = [], []
        for r in recs:
            if r.get('kind') != 'people' or not r['people']:
                continue
            res = eng.infer(cv2.imread(os.path.join(run, r['image'])))
            texts = [d['text_raw'].translate(dash) for d in res['detections'] + res['rejected']]
            for p in r['people']:
                total += 1
                want = shown.get(p['box'], (None,))[0]
                pat = re.compile(re.escape(p['box']) + r'[^\d\n]{0,14}?(\d)\s*[.．,，·]?\s*(\d\d)')
                got = next(('%s.%s' % m.groups() for m in (pat.search(t) for t in texts) if m), None)
                if got is None:
                    miss.append(p['box'])
                    continue
                read += 1
                if got != want:
                    bad.append('%s 图上 %s 终端 %s' % (p['box'], got, want))
        problems = ('；' + '；'.join(bad[:3])) if bad else ''
        missing = ('；未读出 ' + ','.join(miss[:6])) if miss else ''
        check('图上标签数值 = 终端（OCR 抽查 %s）' % os.path.basename(run.rstrip('/')),
              total and not bad and read >= 0.9 * total,
              '读出 %d/%d 个标签，不符 %d%s%s' % (read, total, len(bad), problems, missing))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FIGS = {'community': [str(i) for i in range(1, 17)], 'non_community': ['F1', 'F2']}


def random_observation(rng):
    """(frames_new, frames_old): per frame detection dicts, new format and phase-4 format."""
    k = rng.choice([1, 2, 3, 3, 3, 3, 4, 5])
    persons, x = [], rng.uniform(0, 300)
    for _ in range(rng.randint(1, 5)):
        w = rng.uniform(50, 150)
        cat = 'non_community' if rng.random() < 0.2 else 'community'
        persons.append({'box': [x, rng.uniform(500, 600), x + w, rng.uniform(880, 950)], 'cat': cat,
                        'fig': rng.choice(FIGS[cat]), 'yolo': rng.uniform(0.4, 0.95),
                        'ground': (round(rng.uniform(-2, 2), 2), round(rng.uniform(-2, 2), 2))})
        x += rng.uniform(20, 220)               # sometimes overlapping neighbours
    identical = rng.random() < 0.2               # robot still, same image: identical frames (ties)
    frames_new, frames_old, first = [], [], None
    for _ in range(k):
        if identical and first is not None:
            frames_new.append([dict(d) for d in first[0]])
            frames_old.append([dict(d) for d in first[1]])
            continue
        fn, fo = [], []
        for p in persons + ([{'box': [rng.uniform(0, 1100), 500, 0, 0], 'cat': None, 'fig': None,
                              'yolo': rng.uniform(0.4, 0.6), 'ground': None}] if rng.random() < 0.2 else []):
            if rng.random() < 0.15:
                continue
            j = 40 if rng.random() < 0.05 else 3
            b = [v + rng.gauss(0, j) for v in p['box']]
            if p['cat'] is None:                 # spurious box
                b[2], b[3] = b[0] + rng.uniform(40, 120), b[1] + rng.uniform(100, 300)
            yolo = min(0.99, max(0.4, p['yolo'] + rng.gauss(0, 0.03)))
            if rng.random() < 0.05:
                yolo = round(yolo, 1)            # equal scores across frames / boxes
            cat, fig, score, inl = 'unknown', None, None, 0
            if p['cat'] and rng.random() < 0.8:
                cat = p['cat'] if rng.random() < 0.9 else rng.choice(['community', 'non_community'])
                fig = p['fig'] if rng.random() < 0.9 else rng.choice(FIGS[cat])
                inl, ratio = rng.randint(12, 80), rng.uniform(0.5, 1.0)
                score = yolo * min(1., inl / 30) * ratio
            g = None if p['ground'] is None or rng.random() < 0.1 else \
                (p['ground'][0] + rng.gauss(0, 0.01), p['ground'][1] + rng.gauss(0, 0.01))
            base = {'bbox_xyxy': b, 'label': 'person', 'category': cat, 'figure': fig, 'match_inliers': inl,
                    'template_id': fig, 'ground': g, 'counted': True, 'owner': 'X', 'classified': True}
            fn.append(dict(base, confidence=yolo, match_score=score))
            fo.append(dict(base, confidence=score if score is not None else yolo, detector_confidence=yolo))
        frames_new.append(fn)
        frames_old.append(fo)
        first = first or (fn, fo)
    return frames_new, frames_old


def cmd_fusion(a):
    old, new = load_module(a.old, 'fusion_old'), load_module(a.new, 'fusion_new')
    rng = random.Random(a.seed)
    bad, n_people, n_multi, n_dup = [], 0, 0, 0
    keys = ('bbox_xyxy', 'category', 'figure', 'ground', 'frames_seen', 'frames_total', 'votes', 'best_frame',
            'match_inliers', 'template_id')
    for patrol in range(a.n // 6):
        reg_old, reg_new = old.PeopleRegistry(), new.PeopleRegistry()
        for obs in range(1, 7):
            fn, fo = random_observation(rng)
            n_multi += len(fn) > 1
            po, pn = old.fuse_people(fo), new.fuse_people(fn)
            if len(po) != len(pn):
                bad.append('patrol %d obs %d: %d vs %d tracks' % (patrol, obs, len(po), len(pn)))
                continue
            for i, (o, n) in enumerate(zip(po, pn), 1):
                n_people += 1
                if any(o.get(k) != n.get(k) for k in keys):
                    bad.append('patrol %d obs %d #%d: %s' % (patrol, obs, i, [k for k in keys if o.get(k) != n.get(k)]))
                if (o['category'] == 'unknown' and (n['match_score'] is not None or o['confidence'] != n['confidence'])) or \
                        (o['category'] != 'unknown' and n['match_score'] != o['confidence']):
                    bad.append('patrol %d obs %d #%d: score' % (patrol, obs, i))
                block = 'AB'[obs % 2]
                for p in (o, n):
                    p.update(block=block, station='S%d' % obs, record='%02d' % obs, box='%02d-%d' % (obs, i))
                eo, new_o = reg_old.add(o, obs)
                en, new_n = reg_new.add(n, obs)
                n_dup += not new_n
                if new_o != new_n or eo['box'] != en['box'] or eo['category'] != en['category']:
                    bad.append('patrol %d obs %d #%d: registry' % (patrol, obs, i))
        if reg_old.counts() != reg_new.counts():
            bad.append('patrol %d: counts' % patrol)
    check('fusion: 旧 / 新 fuse_people + PeopleRegistry 判定逐位相同（随机观测）', not bad and n_people,
          '%d 次观测（%d 次多帧），%d 个融合人物，%d 次判重复%s' % (
              6 * (a.n // 6), n_multi, n_people, n_dup, ('；' + '；'.join(bad[:3])) if bad else ''))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('compare')
    c.add_argument('label')
    c.add_argument('old')
    c.add_argument('new')
    c.add_argument('--people-only', action='store_true', help='renumber: compare the people records only')
    for name in ('terminal', 'ocr'):
        sub.add_parser(name).add_argument('runs', nargs='+')
    f = sub.add_parser('fusion')
    f.add_argument('old')
    f.add_argument('new')
    f.add_argument('--n', type=int, default=3000)
    f.add_argument('--seed', type=int, default=5)
    a = ap.parse_args()
    {'compare': cmd_compare, 'terminal': cmd_terminal, 'ocr': cmd_ocr, 'fusion': cmd_fusion}[a.cmd](a)
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
