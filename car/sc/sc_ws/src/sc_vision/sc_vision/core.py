"""ROS-independent patrol vision: engines, per-event pipelines, records and summary.

The ROS node (patrol_vision.py) feeds it frames + camera poses; the offline tools
call it directly with saved images. Every result is one numbered record
"[NN] ..." on the terminal (emit) and one annotated image NN_<what>.jpg whose
boxes carry the same numbers "NN-k", so terminal lines and images match one to
one. Records also go to terminal.log and records.jsonl, the summary to
summary.txt / summary.json, all under the run directory. A person's "置信度" (terminal,
image label, records `confidence`) is the YOLO person score averaged over the fused
frames; the reference-match score is printed after the reference figure ("匹配度",
records `match_score`). Identity decisions do not use the shown number.
"""
import datetime
import json
import math
import os
import re
import time

import cv2

from . import assets, regions
from .annotate import Annotator
from .fusion import LightDebounce, PeopleRegistry, fuse_people, vote_plate
from .traffic_engine import NAMES as LIGHT_NAMES, TrafficEngine, bright_pixels, hue_name

PERSON_NAMES = {'community': '社区人员', 'non_community': '非社区人员', 'unknown': '待确认人员'}
# car slot centres (field frame) from the ground picture: plate centre x 1.47, z 0.10
SLOT_Y = {1: -1.6865, 2: -1.082, 3: -0.485}
PLATE_X, PLATE_Z = 1.47, 0.10


def now_text():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


class VisionCore:
    def __init__(self, out_root='~/sc_vision_out', device=None, people=True, plates=True,
                 roi_min_height=0.25, roi_min_foot=0.86, count_mode='community', save_raw=True,
                 ocr_threads=2, torch_threads=2, emit=print, log=None, jpeg_quality=92, light_need=2, edge_px=2):
        self.out_root, self.save_raw, self.count_mode = out_root, save_raw, count_mode
        self.roi_min_height, self.roi_min_foot = roi_min_height, roi_min_foot
        self.edge_px = edge_px
        self.emit_fn, self.log = emit, log or (lambda s: None)
        self.jpeg_quality, self.light_need = jpeg_quality, light_need
        t0 = time.monotonic()
        self.people_engine = self.plate_engine = None
        if people:
            from .people_engine import PersonEngine
            self.people_engine = PersonEngine(assets.yolo_model(), assets.template_dir(), device=device,
                                              threads=torch_threads)
        if plates:
            from .plate_engine import PlateEngine
            self.plate_engine = PlateEngine(assets.ocr_dir(), threads=ocr_threads)
        self.traffic = TrafficEngine(assets.traffic_parameters())
        self.annotator = Annotator(assets.font())
        self.load_s = time.monotonic() - t0
        self.out_dir = None
        self.reset()

    # ------------------------------------------------------------------ run state
    def reset(self):
        self.record_no = 0
        self.registry = PeopleRegistry()
        self.observations = []      # people observations (station, record, counts)
        self.plates = {}            # slot -> plate record
        self.light_sessions = []
        self.session = None
        self.observation_no = 0

    def start(self, out_dir=None):
        self.reset()
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        self.out_dir = os.path.expanduser(out_dir) if out_dir else os.path.join(os.path.expanduser(self.out_root), stamp)
        for sub in ('', 'images', 'raw'):
            os.makedirs(os.path.join(self.out_dir, sub), exist_ok=True)
        self.emit('巡检开始（%s），图片与记录保存到 %s' % (now_text(), self.out_dir))
        return self.out_dir

    def _ensure_run(self):
        if self.out_dir is None:
            self.start()

    def emit(self, line):
        self.emit_fn(line)
        if self.out_dir:
            with open(os.path.join(self.out_dir, 'terminal.log'), 'a', encoding='utf-8') as f:
                f.write(line + '\n')

    def _next(self, tag):
        self.record_no += 1
        rec = '%02d' % self.record_no
        return rec, '%s_%s.jpg' % (rec, re.sub(r'[^A-Za-z0-9_]+', '_', tag))

    def _save(self, name, raw, annotated, record):
        path = os.path.join(self.out_dir, 'images', name)
        record['image_saved'] = bool(cv2.imwrite(path, annotated, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]))
        if not record['image_saved']:
            self.log('图片保存失败：%s' % path)
        if self.save_raw and not cv2.imwrite(os.path.join(self.out_dir, 'raw', name[:-4] + '.png'), raw):
            self.log('原图保存失败：%s' % name)
        with open(os.path.join(self.out_dir, 'records.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False, default=float) + '\n')

    # ------------------------------------------------------------------ people
    def _roi_ok(self, box, shape):
        """Image-only rule: the station's own row is the nearest one. In the phase-1 renders its
        boxes are 322-356 px tall with the feet at rows 892-917 (of 960); the row behind is
        <= 172 px tall with the feet at <= 766, so: height >= 25 % and feet below 86 %."""
        x1, y1, x2, y2 = box
        return (y2 - y1) >= self.roi_min_height * shape[0] and y2 >= self.roi_min_foot * shape[0]

    def _ownership(self, box, cam, station, shape):
        """(counted here, ground point, owner station) for a person box."""
        if cam is not None and station in regions.STATIONS:
            x1, y1, x2, y2 = box
            g = cam.ground_point((x1 + x2) / 2.0, y2)
            if g is None:
                return False, None, None
            own = regions.owner(*g)
            return own == station, g, own
        ok = self._roi_ok(box, shape)
        return ok, None, (station if ok else None)

    def _cut(self, box, shape):
        """The box touches the left / right image border: the figure is only partly in view.

        Its box (and so its foot point and ground projection) is incomplete and the reference
        match fails. The stations are placed so that every figure is wholly in view from the
        station of its own group (B north row: the edge figures of one half are complete in
        the other half's view), so such a box is drawn but never counted.
        """
        return box[0] <= self.edge_px or box[2] >= shape[1] - self.edge_px

    def _select(self, boxes, cam, station, shape, info):
        """Ownership of all boxes of one frame, with a guard against a wrong camera pose.

        If at least two boxes look like the station's own near row (image rule) and the
        pose-based rule gives at least half of them to other places, the pose does not fit
        the picture (stale / wrong TF): this frame falls back to the image rule. Boxes cut by
        the image border are not counted (owner 'edge').
        """
        cut = [self._cut(b, shape) for b in boxes]
        rule = [self._ownership(b, cam, station, shape) for b in boxes]
        if cam is not None:
            near = [i for i, b in enumerate(boxes) if self._roi_ok(b, shape) and not cut[i]]
            off = [i for i in near if not rule[i][0]]
            if len(near) >= 2 and 2 * len(off) >= len(near):
                info['pose_rejected'] = 1
                rule = [self._ownership(b, None, station, shape) for b in boxes]
        rule = [(False, g, 'edge') if c and counted else (counted, g, own) for (counted, g, own), c in zip(rule, cut)]
        info['rule'] = rule
        return [r[0] for r in rule]

    def observe_people(self, event, frames):
        """frames: list of (bgr image, Camera or None). Returns the record."""
        self._ensure_run()
        self.observation_no += 1
        station = regions.base_station(event.get('station') or '?')
        block = event.get('block') or regions.block_of(station)
        label = regions.station_label(station)
        t0 = time.monotonic()
        per_frame, rejected = [], 0
        for img, cam in frames:
            info = {}
            r = self.people_engine.infer(img, select=lambda boxes, img=img, cam=cam, info=info:
                                         self._select(boxes, cam, station, img.shape, info))
            for d, (counted, ground, owner) in zip(r['detections'], info.get('rule', [])):
                d.update(counted=counted, ground=ground, owner=owner)
            rejected += info.get('pose_rejected', 0)
            per_frame.append(r['detections'])
        cams = [c for _, c in frames if c is not None]
        pose_source = 'roi' if not cams else 'tf_rejected' if rejected else 'tf'
        mine = fuse_people([[d for d in dets if d['counted']] for dets in per_frame])
        others = fuse_people([[d for d in dets if not d['counted'] and d['owner']] for dets in per_frame])
        rep = max(range(len(frames)), key=lambda i: (sum(d['counted'] for d in per_frame[i]), i)) if frames else None
        rec, name = self._next(station)
        lines, items, people = [], [], []
        for k, p in enumerate(mine, 1):
            p.update(block=block, station=station, record=rec, box='%s-%d' % (rec, k),
                     name=PERSON_NAMES[p['category']])
            entry, new = self.registry.add(p, self.observation_no)
            dup = None if new else entry['box']
            tag = '' if new else '（重复，同 %s）' % dup
            # one string for the image label and the terminal line: the YOLO person score
            conf = '%.2f' % p['confidence']
            items.append({'xyxy': p['bbox_xyxy'], 'colour': p['category'], 'width': 5 if p['category'] == 'non_community' else 3,
                          'label': '%s-%d %s %s%s' % (rec, k, p['name'], conf, '（重复）' if dup else '')})
            ground = ' 地面(%.2f, %.2f)' % p['ground'] if p.get('ground') else ''
            ref = ' 参考图%s' % p['figure'] if p.get('figure') else ''
            if p.get('match_score') is not None:
                ref += '（匹配度 %.2f）' % p['match_score']
            warn = '  ← 外来人员' if p['category'] == 'non_community' else ''
            lines.append('     %s-%d 人物：%s  置信度 %s%s%s%s%s' % (rec, k, p['name'], conf, ref, ground, tag, warn))
            people.append(dict({k2: p.get(k2) for k2 in ('box', 'category', 'name', 'confidence', 'match_score', 'figure',
                                                          'ground', 'bbox_xyxy', 'frames_seen', 'match_inliers')},
                               duplicate_of=dup))
        for p in others:
            edge = p['owner'] == 'edge'
            items.append({'xyxy': p['bbox_xyxy'], 'colour': 'other', 'width': 1, 'small': True,
                          'label': '画面边缘不计' if edge else
                          '属%s' % regions.station_label(p['owner']) if p['owner'] in regions.STATIONS else None})
        n_edge = sum(p['owner'] == 'edge' for p in others)
        n_out = sum(p['category'] == 'non_community' for p in mine)
        n_unk = sum(p['category'] == 'unknown' for p in mine)
        n_com = len(mine) - n_out - n_unk
        summary = '本站 %d 人：社区人员 %d，非社区人员 %d%s' % (len(mine), n_com, n_out, '，待确认 %d' % n_unk if n_unk else '')
        wall = time.monotonic() - t0
        head = '[%s] 人物识别 · %s · %s · 图片 %s（%d 帧融合，%.2f s）' % (rec, label, summary, name, len(frames), wall)
        record = {'record': rec, 'kind': 'people', 'time': now_text(), 'seq': event.get('seq'), 'station': station,
                  'block': block, 'image': 'images/' + name, 'frames': len(frames), 'people': people,
                  'others': len(others), 'wall_s': wall, 'pose_source': pose_source,
                  'cameras': [[round(float(c.t[0]), 3), round(float(c.t[1]), 3), round(math.degrees(c.yaw()), 1)]
                              if c is not None else None for _, c in frames]}
        if frames:
            img = frames[rep][0]
            ann = self.annotator.draw(img, items, banner=['[%s] %s 人物识别' % (rec, label), summary],
                                      footer='%s  %d 帧融合  灰框：属其他观测点或被画面边缘截断的人偶，不在本站计数' % (now_text(), len(frames)))
            self._save(name, img, ann, record)
        else:
            head = '[%s] 人物识别 · %s · 没有收到相机画面' % (rec, label)
        self.emit(head)
        for line in lines:
            self.emit(line)
        if others:
            parts = (['%d 个被画面边缘截断' % n_edge] if n_edge else []) + (
                ['%d 个属于其他观测点' % (len(others) - n_edge)] if len(others) > n_edge else [])
            self.emit('     （另有 %s的人偶，图中灰框标出，不在本站计数）' % '、'.join(parts))
        if rejected:
            self.emit('     （%d 帧的机器人位姿与画面不符，这些帧改用图像区域规则计数）' % rejected)
        self.observations.append({'record': rec, 'station': station, 'block': block, 'count': len(mine),
                                  'non_community': n_out, 'unknown': n_unk, 'image': name})
        return record

    # ------------------------------------------------------------------ plates
    @staticmethod
    def _plate_target(shape, cam, slot):
        """Expected plate centre in pixels: projected slot plate (TF pose) or the lower image centre."""
        H, W = shape[:2]
        if cam is not None and slot in SLOT_Y:
            uv, depth = cam.project([[PLATE_X, SLOT_Y[slot], PLATE_Z]])
            if depth[0] > 0 and -0.2 * W < uv[0, 0] < 1.2 * W and -0.2 * H < uv[0, 1] < 1.2 * H:
                return float(uv[0, 0]), float(uv[0, 1])
        return W / 2.0, 0.70 * H

    @staticmethod
    def _plate_roi(shape, target, size=(800, 560)):
        H, W = shape[:2]
        w, h = min(size[0], W), min(size[1], H)
        x1 = int(min(max(0, target[0] - w / 2), W - w))
        y1 = int(min(max(0, target[1] - h / 2), H - h))
        return x1, y1, x1 + w, y1 + h

    @staticmethod
    def _pick_plate(dets, target):
        if not dets:
            return None

        def dist(d):
            b = d['bbox_xyxy']
            return abs((b[0] + b[2]) / 2 - target[0]) + 0.3 * abs((b[1] + b[3]) / 2 - target[1])
        return min(dets, key=dist)

    def observe_plate(self, event, frames, early_stop=True):
        self._ensure_run()
        station = event.get('station') or '?'
        slot = event.get('slot')
        if slot is None:
            m = re.search(r'(\d+)', station)
            slot = int(m.group(1)) if m else None
        t0 = time.monotonic()
        per, rejected, used, use_roi = [], [], 0, True
        for img, cam in frames:
            target = self._plate_target(img.shape, cam, slot)
            r = self.plate_engine.infer(img, roi=self._plate_roi(img.shape, target) if use_roi else None)
            if use_roi and not r['detections']:      # plate not in the window: whole frame from now on
                use_roi = False
                r = self.plate_engine.infer(img)
            used += 1
            per.append(self._pick_plate(r['detections'], target))
            rejected += r['rejected']
            texts = [p['text_normalized'] for p in per if p]
            # the newest frame must itself have a plate (it may be None while texts[-2:] agree)
            if early_stop and per[-1] and len(texts) >= 2 and texts[-1] == texts[-2] and per[-1]['confidence'] >= 0.9:
                break
        fused = vote_plate(per)
        rec, name = self._next(station)
        wall = time.monotonic() - t0
        if fused:
            plate, conf = fused['name'], fused['confidence']
            head = '[%s] 车牌识别 · %s号停车场 · %s · 置信度 %.3f（%d/%d 帧一致）· 图片 %s（%.2f s）' % (
                rec, slot, plate, conf, fused['frames_agree'], used, name, wall)
            items = [{'xyxy': fused['bbox_xyxy'], 'polygon': fused['polygon'], 'colour': 'plate', 'width': 3,
                      'label': '%s 车牌 %s %.2f' % (rec, plate, conf)}]
            banner = ['[%s] %s号停车场 车牌识别' % (rec, slot), '%s号停车场车牌号为%s' % (slot, plate)]
        else:
            plate, conf = None, 0.
            cands = sorted(rejected, key=lambda r: -r['confidence'])[:3]
            hint = '，候选：' + '、'.join('%s(%.2f,%s)' % (c['text_normalized'], c['confidence'], c['reason']) for c in cands) if cands else ''
            head = '[%s] 车牌识别 · %s号停车场 · 未识别出合规车牌%s · 图片 %s' % (rec, slot, hint, name)
            items, banner = [], ['[%s] %s号停车场 车牌识别' % (rec, slot), '未识别出合规车牌']
        record = {'record': rec, 'kind': 'plate', 'time': now_text(), 'seq': event.get('seq'), 'station': station,
                  'slot': slot, 'plate': plate, 'confidence': conf, 'image': 'images/' + name, 'frames': used,
                  'frames_agree': fused['frames_agree'] if fused else 0, 'wall_s': wall,
                  'bbox_xyxy': fused['bbox_xyxy'] if fused else None}
        if frames:
            img = frames[min(used, len(frames)) - 1][0]
            ann = self.annotator.draw(img, items, banner=banner, footer='%s  %d 帧投票' % (now_text(), used))
            self._save(name, img, ann, record)
        self.emit(head)
        if slot is not None:
            self.plates[slot] = record
        return record

    # ------------------------------------------------------------------ traffic lights
    # Times t: the ROS node passes event / image stamps on its clock (sim time in the patrol),
    # so the stop -> go wait and the record times compare with the simulated light cycle;
    # without t the monotonic wall clock is used (offline tools).
    def light_begin(self, light, event_name='light_check', t=None):
        self._ensure_run()
        t = time.monotonic() if t is None else t
        if self.session and self.session['light'] != light:
            self.light_end()
        last = self.light_sessions[-1] if self.light_sessions else None
        if self.session is None and event_name == 'light_stop' and last and last['light'] == light:
            # stopped again at the same light right after light_go (released on green, then the
            # light turned yellow before the line): one session, the wait runs from the first stop
            self.light_sessions.pop()
            self.session = last['session']
            self.session['go'] = None
        if self.session is None:
            self.session = {'light': light, 'begin': t, 'stop': None, 'go': None, 'records': [],
                            'debounce': LightDebounce(self.light_need), 'last': None, 'frames': 0}
        if event_name == 'light_stop' and self.session['stop'] is None:
            self.session['stop'] = t

    def light_frame(self, img, force=False, t=None):
        """Process one frame of the open light session; returns the record when one is made."""
        s = self.session
        if s is None:
            return None
        r = self.traffic.infer(img)
        s['frames'] += 1
        s['last'] = (img, r)
        state = r['state']
        report = s['debounce'].update(state)
        if report is None and force and state not in ('unknown', None) and state != s['debounce'].reported:
            s['debounce'].reported = report = state
        if report is None:
            return None
        return self._light_record(img, r, report, t)

    def _light_record(self, img, r, state, t=None):
        s = self.session
        where = regions.LIGHT_LABEL.get(s['light'], s['light'])
        rec, name = self._next('light_%s_%s' % (s['light'], state))
        det = r['detections'][0] if r['detections'] else None
        conf = det['confidence'] if det else 0.
        items = []
        if det:
            items.append({'xyxy': det['housing_xyxy'], 'colour': state, 'width': 4,
                          'label': '%s 红绿灯（%s）%s %.2f' % (rec, where, LIGHT_NAMES.get(state, state), conf)})
            lit = next((l for l in det['lamps'] if l['color'] == state), None)
            if lit:
                items.append({'xyxy': lit['bbox_xyxy'], 'colour': state, 'width': 2})
        text = '红绿灯（%s）：%s' % (where, LIGHT_NAMES.get(state, state))
        head = '[%s] %s 置信度 %.2f · 图片 %s' % (rec, text, conf, name)
        record = {'record': rec, 'kind': 'light', 'time': now_text(), 't': t, 'light': s['light'], 'state': state,
                  'confidence': conf, 'image': 'images/' + name, 'bbox_xyxy': det['housing_xyxy'] if det else None,
                  'reason': r['reason'], 'wall_s': r['processing_wall_s']}
        ann = self.annotator.draw(img, items, banner=['[%s] %s' % (rec, text)], footer=now_text())
        self._save(name, img, ann, record)
        self.emit(head)
        s['records'].append((rec, state, conf, t))
        return record

    def light_event(self, event_name, t=None):
        if self.session is None:
            return
        t = time.monotonic() if t is None else t
        if event_name == 'light_stop' and self.session['stop'] is None:
            self.session['stop'] = t
        elif event_name == 'light_go':
            self.session['go'] = t
            self.light_end()

    def light_end(self):
        s = self.session
        if s is None:
            return
        if not s['records']:
            where = regions.LIGHT_LABEL.get(s['light'], s['light'])
            fb = s['last'][1]['fallback'] if s['last'] else None
            self.emit('[--] 红绿灯（%s）：未识别出完整灯组（%d 帧%s）' % (
                where, s['frames'], '，亮灯像素判读为 %s' % fb['state'] if fb else ''))
        wait = (s['go'] - s['stop']) if (s['go'] is not None and s['stop'] is not None) else None
        self.light_sessions.append({'light': s['light'], 'records': list(s['records']), 'wait_s': wait,
                                    'frames': s['frames'], 't_check': s['begin'], 't_stop': s['stop'], 't_go': s['go'],
                                    'session': s})
        self.session = None

    def light_state_message(self, img, roi=0.5):
        """/vision/light_state text in the sc_nav light_watch format: "<colour> <pixels>".

        Same window as light_watch (the top `roi` of the image: 1/3 in phase 2, 0.5 since
        phase 3; the gantry lamp box is there near the stop line, distant lights sit around
        the horizon) and the same pixel count (half resolution, S > 110, V > 190, >= 15 px);
        the colour is the TrafficEngine decision on that window, or the light_watch hue rule
        when no complete lamp triple is found.
        """
        top = img[: int(img.shape[0] * roi)]
        half = img[::2, ::2]
        n, hue = bright_pixels(cv2.cvtColor(half[: int(half.shape[0] * roi)], cv2.COLOR_BGR2HSV))
        watch = hue_name(hue) if n >= 15 else 'none'
        state = self.traffic.infer(top)['state']
        return '%s %d' % (state if state in ('red', 'yellow', 'green') else watch, n)

    # ------------------------------------------------------------------ summary
    def summary(self):
        self._ensure_run()
        if self.session:
            self.light_end()
        by_block = self.registry.counts()
        a, b = by_block.get('A'), by_block.get('B')

        def n(c, cat=None):
            if not c:
                return 0
            return sum(c.values()) if cat is None else c.get(cat, 0)
        out_a, out_b = n(a, 'non_community'), n(b, 'non_community')
        unk = n(a, 'unknown') + n(b, 'unknown')
        all_a, all_b = n(a), n(b)
        if self.count_mode == 'all':
            tot_a, tot_b = all_a, all_b
        else:   # residents: everyone not confirmed as an outsider
            tot_a, tot_b = all_a - out_a, all_b - out_b
        where = '，'.join('%s街%d名' % (k, v) for k, v in (('A', out_a), ('B', out_b)) if v)
        found = ('发现%d名非社区人员（%s）' % (out_a + out_b, where)) if out_a + out_b else '未发现非社区人员'
        lines = ['========== 巡检汇总（%s）==========' % now_text(),
                 '社区内共有%d人，其中A街人数%d人，B街人数%d人，%s，图片已保存' % (tot_a + tot_b, tot_a, tot_b, found),
                 '（识别到人偶共%d个：A街%d个、B街%d个，其中非社区人员%d名%s；同一人偶在多处画面出现只计一次）' % (
                     all_a + all_b, all_a, all_b, out_a + out_b, '，待确认%d个' % unk if unk else '')]
        outs = [p for p in self.registry.people if p['category'] == 'non_community']
        if outs:
            lines.append('非社区人员位置：' + '；'.join('%s（图片 %s，框 %s）' % (
                regions.station_label(p['station']), self._image_of(p['record']), p['box']) for p in outs))
        for slot in sorted(set(SLOT_Y) | set(self.plates)):
            r = self.plates.get(slot)
            if r and r['plate']:
                lines.append('%d号停车场车牌号为%s（[%s] %s）' % (slot, r['plate'], r['record'], r['image'][7:]))
            elif r:
                lines.append('%d号停车场车牌未识别（[%s]）' % (slot, r['record']))
            else:
                lines.append('%d号停车场未观测' % slot)
        if self.light_sessions:
            parts = []
            for s in self.light_sessions:
                seq = '→'.join('%s[%s]' % (LIGHT_NAMES.get(st, st), rec) for rec, st, _, _ in s['records']) or '未识别'
                wait = '，停车等待 %.1f s' % s['wait_s'] if s['wait_s'] else ''
                parts.append('%s %s%s' % (regions.LIGHT_LABEL.get(s['light'], s['light']), seq, wait))
            lines.append('红绿灯识别记录：' + '；'.join(parts))
        else:
            lines.append('红绿灯识别记录：无')
        lines.append('图片与记录保存在：%s' % self.out_dir)
        lines.append('=' * 36)
        for line in lines:
            self.emit(line)
        data = {'time': now_text(), 'out_dir': self.out_dir, 'count_mode': self.count_mode,
                'people': {'A': dict(a or {}), 'B': dict(b or {})}, 'residents': {'A': tot_a, 'B': tot_b} if self.count_mode != 'all' else None,
                'total_reported': tot_a + tot_b, 'non_community': {'A': out_a, 'B': out_b}, 'unknown': unk,
                'registry': [{k: p.get(k) for k in ('box', 'station', 'block', 'category', 'figure', 'ground', 'confidence',
                                                    'match_score')}
                             for p in self.registry.people],
                'plates': {str(k): (v['plate'] if v else None) for k, v in ((s, self.plates.get(s)) for s in sorted(set(SLOT_Y) | set(self.plates)))},
                'lights': [{'light': s['light'], 'states': [st for _, st, _, _ in s['records']],
                            'records': [r for r, _, _, _ in s['records']], 'times': [t for _, _, _, t in s['records']],
                            'wait_s': s['wait_s'], 't_check': s['t_check'], 't_stop': s['t_stop'], 't_go': s['t_go']}
                           for s in self.light_sessions],
                'observations': self.observations, 'lines': lines}
        with open(os.path.join(self.out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        with open(os.path.join(self.out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=1, default=float)
        return data

    def _image_of(self, rec):
        for o in self.observations:
            if o['record'] == rec:
                return o['image']
        return rec
