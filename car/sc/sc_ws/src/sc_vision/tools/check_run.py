#!/usr/bin/env python3
"""Check one patrol run of the vision node against the scene truth (sc_sim layout / plates.json).

  check_run.py <run dir> [--events events.jsonl] [--gt gt.json] [--log launch.log]
               [--phases upper:7.0,lower:20.0] [--plates plates.json]

<run dir> holds what patrol_vision wrote (summary.json / summary.txt, records.jsonl,
terminal.log, images/). Truth: the 18 figures of sc_sim.layout.PEOPLE (16 community,
F1 in street A, F2 in street B), the plates of plates.json, and the light cycle of
sc_sim.layout with the phase offsets of the run. --events (gt_track.py --events: patrol
/ vision events with their sim time), --gt (gt_track.py JSON: true standing time at the
stop lines) and --log (ros2 launch output) add the timing checks; --gt also the phase 3
navigation acceptance (lateral offset, footprint, red-light stops, AMCL, start box).
Person confidences: every terminal line prints the record's number (old and new format).
System python, ROS sourced (sc_sim importable). Prints PASS / FAIL lines and "RESULT n/m".
"""
import argparse
import json
import math
import os
import re
import sys

from sc_sim import layout as L

LIGHT_LABEL = {'upper': '上路口', 'lower': '下路口'}
STATION_OF = {'a_n': 'A_north', 'a_w': 'A_west', 'a_s': 'A_south', 'b_n': 'B_north', 'b_e': 'B_east'}
results = []


def check(name, ok, detail=''):
    results.append((name, bool(ok)))
    print('%s %s%s' % ('PASS' if ok else 'FAIL', name, (' — ' + detail) if detail else ''))


def plates_json(path):
    if path:
        return path
    try:
        from ament_index_python.packages import get_package_share_directory
        p = os.path.join(get_package_share_directory('sc_sim'), 'models', 'community_assets', 'plates.json')
        if os.path.exists(p):
            return p
    except Exception:  # noqa: BLE001
        pass
    return os.path.join(os.path.dirname(L.__file__), '..', 'models', 'community_assets', 'plates.json')


def plain(text):
    return (text or '').replace('·', '').replace(' ', '')


def truth_seq(t0, t1, offset, step=0.05):
    seq, t = [], t0
    while t <= t1 + 1e-9:
        st = L.light_state_at(t, offset)[0]
        if not seq or seq[-1][0] != st:
            seq.append([st, t])
        t += step
    return seq


def compress(states):
    out = []
    for s in states:
        if not out or out[-1] != s:
            out.append(s)
    return out


def subsequence(sub, seq):
    it = iter(seq)
    return all(x in it for x in sub)


def people_checks(data, recs):
    people = {p[0]: p for p in L.PEOPLE}
    res = {b: sum(1 for p in L.PEOPLE if p[2] == b and L.is_community(p[1])) for b in 'AB'}
    outs = {b: sum(1 for p in L.PEOPLE if p[2] == b and not L.is_community(p[1])) for b in 'AB'}
    sentence = '社区内共有%d人，其中A街人数%d人，B街人数%d人，发现%d名非社区人员（%s），图片已保存' % (
        res['A'] + res['B'], res['A'], res['B'], outs['A'] + outs['B'],
        '，'.join('%s街%d名' % (b, outs[b]) for b in 'AB' if outs[b]))
    lines = data.get('lines', [])
    check('汇总句', sentence in lines, sentence if sentence in lines else '期望 %s；实际 %s' % (
        sentence, next((s for s in lines if s.startswith('社区内共有')), '无')))
    check('汇总数字（社区人员 / 非社区 / 待确认）',
          data.get('residents') == res and data.get('non_community') == outs and not data.get('unknown'),
          'residents %s non_community %s unknown %s' % (data.get('residents'), data.get('non_community'), data.get('unknown')))
    # every registered person <-> one layout figure (ground point within 0.15 m)
    hits = {pid: [] for pid in people}
    stray = []
    for e in data.get('registry', []):
        g = e.get('ground')
        if g:
            pid, d = min(((pid, math.hypot(p[3] - g[0], p[4] - g[1])) for pid, p in people.items()), key=lambda v: v[1])
            if d > 0.15:
                stray.append('%s (%.2f, %.2f) 最近 %s %.2f m' % (e.get('box'), g[0], g[1], pid, d))
                continue
        else:
            cand = [pid for pid, p in people.items() if p[1] == e.get('figure') and p[2] == e.get('block')]
            if not cand:
                stray.append('%s 无地面坐标，参考图 %s' % (e.get('box'), e.get('figure')))
                continue
            pid, d = cand[0], float('nan')
        hits[pid].append((e, d))
    bad = []
    for pid, p in people.items():
        h = hits[pid]
        want = 'community' if L.is_community(p[1]) else 'non_community'
        if len(h) != 1:
            bad.append('%s(%s) 计 %d 次' % (pid, p[1], len(h)))
            continue
        e, d = h[0]
        if e.get('category') != want or (e.get('figure') and e.get('figure') != p[1]):
            bad.append('%s(%s) 判为 %s/参考图 %s' % (pid, p[1], e.get('category'), e.get('figure')))
        elif e.get('station') != STATION_OF[pid[:3]]:
            bad.append('%s 记在 %s' % (pid, e.get('station')))
    errs = [d for h in hits.values() for _, d in h if d == d]
    check('18 个人偶逐个核对（各计 1 次、类别与参考图正确、归属站点正确）', not bad and not stray,
          '%d 人登记，地面投影误差 平均 %.1f / 最大 %.1f cm%s' % (
              len(data.get('registry', [])), 100 * sum(errs) / max(1, len(errs)), 100 * max(errs or [0]),
              ('；问题：' + '；'.join(bad + stray)) if bad or stray else ''))
    # outsiders: which record / image, drawn as non_community (red)
    shown = []
    for r in recs:
        for p in r.get('people') or []:
            if p.get('category') == 'non_community' and not p.get('duplicate_of'):
                gx, gy = p.get('ground') or (float('nan'), float('nan'))
                shown.append('%s %s 参考图%s 地面(%.2f, %.2f) → %s' % (p['box'], r['station'], p.get('figure'), gx, gy, r['image']))
    want = sorted(p[1] for p in L.PEOPLE if not L.is_community(p[1]))
    got = sorted(e.get('figure') or '?' for e in data.get('registry', []) if e.get('category') == 'non_community')
    check('非社区人员位置（F1 在 A街南排，F2 在 B街北排，红框）', got == want and len(shown) == len(want), '；'.join(shown))
    return shown


def plate_checks(data, plates_path):
    want = {k: v['text'] for k, v in json.load(open(plates_path, encoding='utf-8')).items()}
    got = data.get('plates', {})
    ok = all(plain(got.get(k)) == plain(v) for k, v in want.items())
    detail = ['%s号 %s%s' % (k, got.get(k), '' if plain(got.get(k)) == plain(v) else '（应为 %s）' % v)
              for k, v in sorted(want.items())]
    check('3 块车牌', ok, '；'.join(detail))


def numbering_checks(run):
    log = open(os.path.join(run, 'terminal.log'), encoding='utf-8').read().splitlines()
    rec_lines = [s for s in log if re.match(r'^\[\d\d\]', s)]
    images = sorted(f for f in os.listdir(os.path.join(run, 'images')) if f.endswith('.jpg'))
    pairs = [(re.match(r'^\[(\d\d)\]', s).group(1), re.search(r'(\d\d_[A-Za-z0-9_]+\.jpg)', s)) for s in rec_lines]
    nums = [r for r, _ in pairs]
    named = all(m and m.group(1) in images and m.group(1).startswith(r + '_') for r, m in pairs)
    ok = len(pairs) == len(images) and nums == ['%02d' % i for i in range(1, len(pairs) + 1)] and named
    check('终端 [NN] 编号连续且与 images/NN_*.jpg 一一对应', ok, '%d 条记录，%d 张图（%s … %s）' % (
        len(pairs), len(images), images[0] if images else '-', images[-1] if images else '-'))
    others = [s for s in log if s.startswith('[') and not re.match(r'^\[\d\d\]', s)]
    check('终端没有未编号的异常记录（[--] / [!!]）', not others, '；'.join(others[:3]))


PERSON_LINE = re.compile(r'^\s+(\d\d-\d+) 人物：\S+\s+置信度 (\d+\.\d\d)(?: 参考图\S+?（匹配度 (\d+\.\d\d)）)?')


def confidence_checks(run, recs):
    """Person lines "NN-k 人物：… 置信度 x.xx" print the record's confidence, the same string as the
    image label (core.py formats it once); new format: also "（匹配度 y.yy）" = match_score.
    Old runs (confidence = match score, no match_score key) pass on the main number alone."""
    shown = {}
    for s in open(os.path.join(run, 'terminal.log'), encoding='utf-8').read().splitlines():
        m = PERSON_LINE.match(s)
        if m:
            shown[m.group(1)] = (m.group(2), m.group(3))
    people = [p for r in recs for p in r.get('people') or []]
    new = any('match_score' in p for p in people)
    bad = []
    for p in people:
        want = ('%.2f' % p['confidence'], '%.2f' % p['match_score'] if p.get('match_score') is not None else None)
        got = shown.get(p['box'])
        if got is None or got[0] != want[0] or (new and got[1] != want[1]):
            bad.append('%s 终端 %s 记录 %s' % (p['box'], got, want))
    confs = [p['confidence'] for p in people] or [0]
    detail = '%d 人%s，置信度 %.2f–%.2f' % (len(people), '' if new else '（旧格式：置信度即匹配分）', min(confs), max(confs))
    if new:
        scores = [p['match_score'] for p in people if p.get('match_score') is not None] or [0]
        detail += '（YOLO 检测），匹配度 %.2f–%.2f' % (min(scores), max(scores))
    check('人物置信度：终端与 records.jsonl 一致（与图上标签同一数值）', not bad and len(shown) == len(people),
          detail + ('；问题：' + '；'.join(bad[:4]) if bad else ''))


def light_checks(data, phases, events, gt):
    sessions = data.get('lights', [])
    ev_t = {}
    for e in events:
        if e['topic'] == '/patrol/event' and isinstance(e['data'], dict) and e['data'].get('event', '').startswith('light_'):
            ev_t.setdefault((e['data']['light'], e['data']['event']), e['t'])
    for light in ('upper', 'lower'):
        mine = [s for s in sessions if s['light'] == light]
        label = LIGHT_LABEL[light]
        if len(mine) != 1:
            check('%s红绿灯：一段识别记录' % label, False, '%d 段' % len(mine))
            continue
        s = mine[0]
        off = phases.get(light, 0.0)
        times = s.get('times') or []
        if not s['states'] or None in times or s.get('t_go') is None:
            check('%s红绿灯记录' % label, False, '记录 %s 时间 %s go %s' % (s['states'], times, s.get('t_go')))
            continue
        # each record: the colour the light had at that image (the lamp swap lags up to ~0.3 s)
        per = []
        for st, t in zip(s['states'], times):
            now, before = L.light_state_at(t, off)[0], L.light_state_at(t - 0.5, off)[0]
            per.append((st, t, st in (now, before), now))
        stops = (gt or {}).get('lines', {}).get(light, {}).get('stops', [])
        t_check = s.get('t_check') if s.get('t_check') is not None else times[0]
        stop_t, go_t = s.get('t_stop'), s['t_go']
        # blind windows: standing at an observation station before the line (B_east, about 9 cm
        # before it) the camera turns to the figures and cannot see the light
        blind = [(w['still_from'], w['moving_at']) for w in stops if w['gap_cm'] > 6.0 and w['moving_at']]
        seq = truth_seq(t_check, go_t, off)
        ends = [t for _, t in seq[1:]] + [go_t]
        need = []                   # truth states in view for >= 1 s: the vision must report them
        for (st, t0), t1 in zip(seq, ends):
            hidden = sum(max(0.0, min(t1, b1) - max(t0, b0)) for b0, b1 in blind)
            if t1 - t0 - hidden >= 1.0:
                need.append(st)
        want = [st for st, _ in seq]
        got = compress(s['states'])
        truth_go = L.light_state_at(go_t, off)[0]
        good = all(p[2] for p in per) and subsequence(got, want) and subsequence(compress(need), got)
        good = good and got[-1] == 'green' == truth_go
        check('%s红绿灯颜色变化与真值一致（看得到灯的时段）' % label, good,
              '视觉 %s；真值 %s（t=%.1f–%.1f%s）；逐条 %s' % (
                  '→'.join(got), '→'.join('%s@%.1f' % (st, t) for st, t in seq), t_check, go_t,
                  '，看不到灯的时段 ' + '、'.join('%.1f–%.1f' % b for b in blind) if blind else '',
                  ', '.join('%s@%.1f%s' % (st, t, '' if ok else '(真值%s)' % now) for st, t, ok, now in per)))
        # stop -> go wait against the true standing time at the line
        ev_stop = ev_t.get((light, 'light_stop'))
        if stop_t is None:
            stood = [w for w in stops if w['moving_at'] and w['gap_cm'] < 6.0]
            check('%s红绿灯：行进中判绿通过（无停车）' % label, not stood, '真值停车 %s' % stood)
            continue
        cand = [w for w in stops if w['moving_at'] and ev_stop is not None]
        cand = [w for w in cand if w['still_from'] - 0.5 <= ev_stop <= w['moving_at'] + 0.5]
        if not cand:
            check('%s红绿灯停车等待时间' % label, False, '视觉 %.1f s；真值没有对应的停车（gt %s）' % (s['wait_s'], stops))
            continue
        w = min(cand, key=lambda w: w['gap_cm'])
        true_wait = w['moving_at'] - w['still_from']
        truth_stop = L.light_state_at(stop_t, off)[0]
        check('%s红绿灯停车等待时间与真值一致（±1 s）' % label,
              abs(s['wait_s'] - true_wait) <= 1.0 and truth_stop in ('red', 'yellow'),
              '视觉 %.1f s（light_stop t=%.1f 真值 %s → light_go t=%.1f 真值 %s）；真值静止 %.1f s（t=%.1f–%.1f，车头距线 %.1f cm）' % (
                  s['wait_s'], stop_t, truth_stop, go_t, truth_go, true_wait, w['still_from'], w['moving_at'], w['gap_cm']))


def event_checks(events, recs, logtext):
    obs = [e for e in events if e['topic'] == '/patrol/event' and isinstance(e['data'], dict)]
    obs = [e for e in obs if e['data'].get('event') == 'observe']
    done = [e for e in events if e['topic'] == '/vision/observe_done']
    lat = []
    for e in obs:
        st = e['data']['station']
        d = next((x for x in done if isinstance(x['data'], dict) and x['data'].get('station') == st and x['t'] >= e['t']), None)
        lat.append((st, d['t'] - e['t'] if d else None))
    if obs:
        check('每个观察站都有视觉应答（observe → observe_done，sim 时间）', all(v is not None for _, v in lat) and len(obs) == 9,
              '%d 站：%s' % (len(obs), ', '.join('%s %s' % (s, '%.1f s' % v if v is not None else '无') for s, v in lat)))
    if logtext:
        answered = len(re.findall(r'观察站 \S+：视觉已应答', logtext))
        timeout = len(re.findall(r'观察站 \S+：超时继续', logtext))
        check('巡检日志：9 站视觉应答，0 站超时', answered == 9 and timeout == 0, '应答 %d，超时 %d' % (answered, timeout))
    base = [re.sub(r'_\d+$', '', e['data']['station']) if not e['data']['station'].startswith('car') else e['data']['station']
            for e in obs]
    got = [r['station'] for r in recs if r['kind'] in ('people', 'plate')]
    check('每站一条识别记录，顺序与巡检一致', got == base, '记录 %s' % ' '.join(got))
    frames = [r.get('frames') for r in recs if r['kind'] in ('people', 'plate')]
    print('INFO 每站融合帧数 %s；人物记录位姿来源 %s' % (frames, sorted({r.get('pose_source') for r in recs if r['kind'] == 'people'})))


def nav_checks(gt, phases, logtext):
    """Navigation acceptance as in phase 3, from the gt_track.py JSON (ground truth)."""
    err = gt['max_err_cm']
    check('导航：真值最大横向偏差 ≤5 cm', max(err.values()) <= 5.0, '直道 %.1f / 弯道 %.1f cm' % (err['line'], err['arc']))
    check('导航：车身出界 0（含原地转向）', gt['outside'] == 0 and gt['spin']['outside'] == 0,
          '出界样本 %d，原地转向 %d 个样本中出界 %d，最小余量 %.1f cm' % (
              gt['outside'], gt['spin']['n'], gt['spin']['outside'], gt['min_margin_cm']))
    for light, label in (('upper', '上灯'), ('lower', '下灯')):
        ln = gt['lines'].get(light)
        if not ln:
            check('导航：%s停车与越线' % label, False, '无真值')
            continue
        cross = ln['cross']
        before = [w for w in ln['stops'] if cross and w['t'] < cross['t']]
        last = before[-1] if before else None
        red = False
        if last and last['moving_at']:
            t = last['still_from']
            while t <= last['moving_at'] and not red:
                red = L.light_state_at(t, phases.get(light, 0.0))[0] == 'red'
                t += 0.1
        ok = bool(cross and cross['state'] == 'green' and last and 0.0 <= last['gap_cm'] <= 10.0 and red)
        stood = '车头距线 %.1f cm，静止 %.1f–%.1f s（其间%s红灯）' % (
            last['gap_cm'], last['still_from'], last['moving_at'] or -1, '有' if red else '无') if last else '无'
        check('导航：%s遇红灯停在线前 0–10 cm，越线时刻真值 green' % label, ok, '停车 %s；越线 %s' % (
            stood, 't=%.1f %s' % (cross['t'], cross['state']) if cross else '未越线'))
    if logtext:
        arrived = len(re.findall(r'到达观察站 \d+/9', logtext))
        done = re.search(r'巡检完成.*观察站 (\d+)/(\d+)', logtext)
        check('导航：9/9 观察站，巡检完成', arrived == 9 and done and done.group(1) == done.group(2) == '9',
              '到达 %d 站；%s' % (arrived, done.group(0)[:60] if done else '无"巡检完成"'))
    am = gt.get('amcl') or {}
    fin = am.get('final_tf_cm')
    check('导航：AMCL 结束误差 ≤3 cm', fin is not None and fin <= 3.0, '结束 %s cm，全程最大 %.1f cm' % (
        '%.1f' % fin if fin is not None else '?', am.get('max_cm', float('nan'))))
    f = gt.get('final')
    if f:
        bx, by = L.START_BOX['x'], L.START_BOX['y']
        inside = bx[0] + 0.16 <= f['x'] <= bx[1] - 0.16 and by[0] + 0.16 <= f['y'] <= by[1] - 0.16
        yaw = abs((math.degrees(f['th'] - L.START_POSE[2]) + 180) % 360 - 180)
        check('导航：回到起点框（车身在框内，朝向差 ≤5°）', inside and yaw <= 5.0, '(%.3f, %.3f)，离起点 %.1f cm，朝向差 %.1f°' % (
            f['x'], f['y'], 100 * math.hypot(f['x'] - L.START_POSE[0], f['y'] - L.START_POSE[1]), yaw))


def timing_info(logtext):
    def wall(line):
        m = re.search(r'\[(\d{9,}\.\d+)\]', line)
        return float(m.group(1)) if m else None
    lines = logtext.splitlines()
    go = next((s for s in lines if '[patrol]' in s and '出发：' in s), None)
    end = next((s for s in lines if '[patrol]' in s and '巡检完成' in s), None)
    ready = next((s for s in lines if '视觉节点就绪' in s), None)
    if go and end:
        lap = float(re.search(r'一圈用时 ([\d.]+) s', end).group(1))
        w = wall(end) - wall(go)
        t0 = float(re.search(r'sim t=([\d.]+)', go).group(1))
        print('INFO 一圈 sim %.1f s / wall %.1f s → RTF %.2f；出发 sim t=%.1f' % (lap, w, lap / w if w else 0, t0))
    if ready:
        print('INFO %s' % re.sub(r'^.*?视觉节点就绪', '视觉节点就绪', ready))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--events', default='')
    ap.add_argument('--gt', default='')
    ap.add_argument('--log', default='')
    ap.add_argument('--phases', default='')
    ap.add_argument('--plates', default='')
    a = ap.parse_args()
    phases = {k: float(v) for k, v in (kv.split(':') for kv in a.phases.split(',') if ':' in kv)}
    summ = os.path.join(a.run, 'summary.json')
    if not os.path.exists(summ):
        check('视觉汇总 summary.json 已写出', False, summ)
        print('RESULT 0/1')
        return 1
    data = json.load(open(summ, encoding='utf-8'))
    recs = [json.loads(s) for s in open(os.path.join(a.run, 'records.jsonl'), encoding='utf-8') if s.strip()]
    events = [json.loads(s) for s in open(a.events, encoding='utf-8') if s.strip()] if a.events and os.path.exists(a.events) else []
    gt = json.load(open(a.gt, encoding='utf-8')) if a.gt and os.path.exists(a.gt) else None
    logtext = open(a.log, encoding='utf-8', errors='replace').read() if a.log and os.path.exists(a.log) else ''
    people_checks(data, recs)
    plate_checks(data, plates_json(a.plates))
    numbering_checks(a.run)
    confidence_checks(a.run, recs)
    light_checks(data, phases, events, gt)
    if events or logtext:
        event_checks(events, recs, logtext)
    if gt:
        nav_checks(gt, phases, logtext)
    if logtext:
        timing_info(logtext)
    n = sum(ok for _, ok in results)
    print('RESULT %d/%d' % (n, len(results)))
    return 0 if n == len(results) else 1


if __name__ == '__main__':
    sys.exit(main())
