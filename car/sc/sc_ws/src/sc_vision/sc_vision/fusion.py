"""Multi-frame fusion and patrol-wide de-duplication.

* fuse_people(): the robot stands still during an observation, so detections of
  the K frames are associated by image IoU; a person is kept when seen in a
  majority of the frames, its class is the majority vote of the classified frames
  (unknown only when no frame classified it) and its box is taken from the best
  frame. confidence = mean YOLO score of the frames that saw the person,
  match_score = mean reference-match score of the frames of the voted class (None
  for unknown). The association order and the best frame use match_rank(), the
  phase-4 `confidence` (match score, YOLO score without a match): same decisions.
* PeopleRegistry: everyone counted during the patrol. A person of a later
  observation is the same figure as an earlier one when their ground points are
  within `merge_radius`, or within `same_id_radius` with the same reference
  figure (all 18 references are different prints). Within one observation boxes
  are never merged. Together with the station ground strips (regions.py) this
  makes a figure count once even when it is seen from two stations or the same
  station is observed twice.
* vote_plate(): majority text over frames, ties broken by mean confidence.
* LightDebounce: a light state is reported after `need` consecutive frames.
"""
import math
from collections import Counter, defaultdict


def iou(a, b):
    area = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union > 0 else 0.


def match_rank(d):
    """Ranking score of a detection: its match score, the YOLO score when no reference matched."""
    s = d.get('match_score')
    return d['confidence'] if s is None else s


def fuse_people(frames, min_iou=0.5):
    """frames: list (per frame) of detection dicts with bbox_xyxy, category, figure,
    confidence, match_score, ground (x, y) or None. Returns fused tracks sorted left to right."""
    tracks = []
    for fi, dets in enumerate(frames):
        used = set()
        for d in sorted(dets, key=lambda d: -match_rank(d)):
            best, best_iou = None, min_iou
            for ti, t in enumerate(tracks):
                if ti in used or fi in t['frames']:
                    continue
                v = iou(t['bbox_xyxy'], d['bbox_xyxy'])
                if v >= best_iou:
                    best, best_iou = ti, v
            if best is None:
                tracks.append({'bbox_xyxy': d['bbox_xyxy'], 'frames': {fi: d}})
                used.add(len(tracks) - 1)
            else:
                tracks[best]['frames'][fi] = d
                used.add(best)
    n = max(1, len(frames))
    need = n // 2 + 1
    fused = []
    for t in tracks:
        obs = list(t['frames'].values())
        if len(obs) < need:
            continue
        votes = Counter(o['category'] for o in obs if o['category'] != 'unknown')
        category = votes.most_common(1)[0][0] if votes else 'unknown'
        same = [o for o in obs if o['category'] == category] or obs
        best_fi, best = max(((fi, o) for fi, o in t['frames'].items() if o in same), key=lambda p: match_rank(p[1]))
        figures = Counter(o.get('figure') for o in same if o.get('figure'))
        grounds = [o['ground'] for o in obs if o.get('ground')]
        ground = (sum(g[0] for g in grounds) / len(grounds), sum(g[1] for g in grounds) / len(grounds)) if grounds else None
        score = sum(match_rank(o) for o in same) / len(same) if category != 'unknown' else None
        fused.append({**best, 'category': category, 'figure': figures.most_common(1)[0][0] if figures else None,
                      'confidence': sum(o['confidence'] for o in obs) / len(obs), 'match_score': score, 'ground': ground,
                      'frames_seen': len(obs), 'frames_total': n, 'votes': dict(votes), 'best_frame': best_fi})
    fused.sort(key=lambda d: (d['bbox_xyxy'][0] + d['bbox_xyxy'][2]) / 2)
    return fused


class PeopleRegistry:
    def __init__(self, merge_radius=0.06, same_id_radius=0.25):
        self.merge_radius, self.same_id_radius = merge_radius, same_id_radius
        self.people = []

    def add(self, person, observation):
        """person: fused dict (+ block, station, record, box); returns (entry, is_new)."""
        g = person.get('ground')
        best, best_distance = None, float('inf')
        fallback = None
        for p in self.people:
            if p['observation'] == observation or ('matched_in' in p and p['matched_in'] == observation):
                continue
            same_fig = person.get('figure') and person.get('figure') == p.get('figure')
            if g and p.get('ground'):
                d = math.dist(g, p['ground'])
                if d < self.merge_radius or (same_fig and d < self.same_id_radius):
                    if d < best_distance:
                        best, best_distance = p, d
            elif same_fig and person.get('block') == p.get('block'):
                if fallback is None:
                    fallback = p
        if best is None:
            best = fallback
        if best is not None:
            best['matched_in'] = observation
            self._upgrade(best, person)
            return best, False
        entry = dict(person, observation=observation)
        self.people.append(entry)
        return entry, True

    @staticmethod
    def _upgrade(p, person):
        if p['category'] == 'unknown' and person['category'] != 'unknown':
            p.update(category=person['category'], figure=person.get('figure'), confidence=person['confidence'],
                     match_score=person.get('match_score'), name=person.get('name'))
            p['upgraded_record'] = person.get('record')
            p['upgraded_box'] = person.get('box')

    def counts(self):
        c = defaultdict(lambda: Counter())
        for p in self.people:
            c[p.get('block') or '?'][p['category']] += 1
        return c


def vote_plate(frames):
    """frames: list of plate detections (one best per frame or None). Returns the fused one."""
    rows = [f for f in frames if f]
    if not rows:
        return None
    texts = Counter(r['text_normalized'] for r in rows)
    top = max(texts.values())
    cands = [t for t, k in texts.items() if k == top]
    conf = {t: sum(r['confidence'] for r in rows if r['text_normalized'] == t) / texts[t] for t in cands}
    text = max(cands, key=conf.get)
    best = max((r for r in rows if r['text_normalized'] == text), key=lambda r: r['confidence'])
    return {**best, 'confidence': conf[text], 'frames_agree': texts[text], 'frames_total': len(frames)}


class LightDebounce:
    def __init__(self, need=2):
        self.need, self.reported, self.candidate, self.count = need, None, None, 0

    def update(self, state):
        """Feed one frame state; returns the state when it becomes reportable, else None."""
        if state in (None, 'unknown', 'none'):
            self.candidate, self.count = None, 0
            return None
        if state == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = state, 1
        if self.count >= self.need and state != self.reported:
            self.reported = state
            return state
        return None
