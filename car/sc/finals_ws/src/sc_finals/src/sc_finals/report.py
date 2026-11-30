"""Terminal output and evidence images of one round.

Every task result becomes one numbered record: "[NN] <official sentence>" on the
terminal (further sentences of the same result indented below it) and one image
images/NN_<task>_<point>.jpg with every recognised object boxed and the same
sentences in the banner, so terminal lines and images match one to one. Records
also go to terminal.log and records.jsonl (with the facts, so a resumed round can
rebuild the summary), the closing summary to summary.txt; all under the run directory.
"""
import datetime
import json
import os
import re

import cv2
import numpy as np

from . import sentences as S
from .annotate import Annotator

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = [
    os.environ.get('SC_FONT', ''),
    os.path.join(HERE, 'fonts', 'NotoSansSC.otf'),
    os.path.normpath(os.path.join(HERE, '..', '..', '..', '..', '..', 'sc_ws', 'src', 'sc_vision', 'fonts', 'NotoSansSC.otf')),
    '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
    '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    'C:/Windows/Fonts/msyh.ttc',
]
TASK_NAMES = {'people': '人群数量', 'garbage': '垃圾桶', 'fire': '楼宇火灾', 'plate': '车牌', 'thermal': '异常温度',
              'gauge': '温湿度表', 'meter': '电表', 'bikes': '非机动车', 'noentry': '指示牌'}


def find_font():
    return next((f for f in FONTS if f and os.path.isfile(f)), None)


def now_text():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def wrap(line, width):
    """Split a banner line into pieces of at most `width` characters, at a comma when possible."""
    out = []
    while len(line) > width:
        cut = max(line.rfind('，', 0, width), line.rfind('。', 0, width))
        cut = cut + 1 if cut >= width // 2 else width
        out.append(line[:cut])
        line = '  ' + line[cut:]
    return out + [line]


def lines_for(result):
    """Official sentences of one task result (the cross-station totals come from sentences.Summary)."""
    f, task = result.facts, result.task
    if result.error:
        return ['%s识别失败：%s' % (TASK_NAMES.get(task, task), result.error)]
    if task == 'people':
        if not f['non_community']:                # organisers 11-13: a count of 0 is written as 未发现…
            return ['%s街人数%d人，未发现非社区人员' % (f['street'], f['total'])]
        return ['%s街人数%d人，其中非社区人员%d名' % (f['street'], f['total'], f['non_community'])]
    if task == 'bikes':
        if f.get('area') == 'parking':
            return [S.bikes_line({}, {'normal': f['normal'], 'fallen': f['fallen']})]
        return ['%s街区有%d辆非机动车违停' % (f['street'], f['illegal']) if f['illegal'] else S.bikes_line({f['street']: 0}, None)]
    if task == 'garbage':                       # + how the bins were told apart by their colour (not uploaded)
        lines = [S.garbage_line(b['bin'], b.get('open'), b.get('item')) for b in f['bins']]
        return lines + ([S.bins_note(f['bins'])] if f['bins'] and all('colour' in b for b in f['bins']) else [])
    if task == 'fire':
        return [S.fire_line(f['building'], f['count'])]
    if task == 'plate':
        return [S.plate_line(f['slot'], f.get('plate'))]
    if task == 'thermal':
        return [S.thermal_line(f.get('building', 'D'), f.get('floor'))]
    if task == 'gauge':
        return [S.gauge_line(f.get('temperature'), f.get('humidity'))]
    if task == 'meter':
        return [S.meter_line(f.get('reading'))]
    if task == 'noentry':
        return [S.noentry_line(bool(f.get('present')))]
    raise ValueError('unknown task %r' % task)


SUMMARY_TASKS = ('noentry', 'garbage', 'fire', 'thermal', 'gauge', 'meter', 'plate')   # between the crowd and the e-bikes


def summary_lines(rows, totals, lights=(), parking='', end=''):
    """summary.txt: every result of the round in its official sentence, in the order of the organisers' table of
    sentences (rules p22; 11-21, user: the summary file had only the two totals): the traffic lights as said, the
    crowd total, the no-entry sign as concluded (the look that saw it, else the last look), each bin, each building,
    the D tower, the station room's dial and meter, the plates by slot, the e-bike total, the parking and the closing
    line. rows: records.jsonl (a resumed round's too); totals: [task, line] of the cross-street totals (people,
    bikes). A record's notes in brackets, the street looks and failed results stay in terminal.log."""
    def said(r):
        return [line for line in r['lines'] if not line.startswith('（')]
    ok = [r for r in rows if not r.get('error')]
    by_task = {task: [r for r in ok if r['task'] == task] for task in SUMMARY_TASKS}
    signs = by_task['noentry']
    by_task['noentry'] = [r for r in signs if r['facts'].get('present')][:1] or signs[-1:]
    by_task['plate'].sort(key=lambda r: r['facts'].get('slot', 0))
    out = list(lights) + [line for task, line in totals if task == 'people']
    for task in SUMMARY_TASKS:
        for r in by_task[task]:
            out += said(r)
    out += [line for task, line in totals if task == 'bikes']
    return out + [line for line in (parking, end) if line]


class Reporter:
    def __init__(self, out_root='~/sc_finals_out', emit=print, jpeg_quality=92):
        self.out_root, self.emit_fn, self.jpeg_quality = os.path.expanduser(out_root), emit, jpeg_quality
        font = find_font()
        self.annotator = Annotator(font) if font else None
        self.out_dir, self.record_no = None, 0
        self.last_row = {}                      # the records.jsonl row of the latest record (its picture for the referee)

    def start(self, out_dir=None, note=''):
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        self.out_dir = os.path.expanduser(out_dir) if out_dir else os.path.join(self.out_root, stamp)
        os.makedirs(os.path.join(self.out_dir, 'images'), exist_ok=True)
        self.record_no = self._last_record()
        self.say('比赛开始（%s）%s，图片与记录保存到 %s' % (now_text(), note, self.out_dir))
        return self.out_dir

    def _last_record(self):
        """Numbering continues after a resumed round (records.jsonl of the same run directory)."""
        return max((r['record'] for r in self.records()), default=0)

    def records(self):
        path = os.path.join(self.out_dir, 'records.jsonl') if self.out_dir else ''
        if not path or not os.path.isfile(path):
            return []
        with open(path, encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]

    def say(self, line):
        self.emit_fn(line)
        if self.out_dir:
            with open(os.path.join(self.out_dir, 'terminal.log'), 'a', encoding='utf-8') as f:
                f.write(line + '\n')

    def record(self, result, lines, elapsed):
        """Print and save one result; returns the record number."""
        self.record_no += 1
        rec = self.record_no
        name = '%02d_%s_%s.jpg' % (rec, result.task, re.sub(r'[^A-Za-z0-9_]+', '_', result.point))
        image = self._image(result, rec, lines)
        saved = image is not None and bool(cv2.imwrite(os.path.join(self.out_dir, 'images', name), image,
                                                       [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]))
        for k, line in enumerate(lines):
            self.say(('[%02d] ' % rec if k == 0 else '     ') + line)
        if image is None:                                           # e.g. no thermal camera: nothing to save
            self.say('     图片：无（没有图像，%.1f s）' % elapsed)
        else:
            self.say('     图片：%s%s（%.1f s）' % (name, '' if saved else ' 保存失败', elapsed))
        row = {'record': rec, 'time': now_text(), 'elapsed_s': round(elapsed, 2), 'task': result.task,
               'point': result.point, 'facts': result.facts, 'lines': lines, 'error': result.error,
               'image': 'images/' + name if saved else None}
        with open(os.path.join(self.out_dir, 'records.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
        self.last_row = row
        return rec

    def _image(self, result, rec, lines):
        frame = result.frame
        if frame is None or frame.image is None:
            return None
        img, k = frame.image, 1
        if img.ndim == 2 or img.dtype != np.uint8:                  # thermal temperatures -> false colour, ~640 wide
            from .vision.thermal import colorize
            k = max(1, int(round(640 / img.shape[1])))
            img = cv2.resize(colorize(img), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        img = img.copy()
        items = [{'xyxy': tuple(v * k for v in m.box), 'colour': m.colour, 'label': '%02d-%d %s' % (rec, i, m.label),
                  'width': 3, 'polygon': [(x * k, y * k) for x, y in m.polygon] if m.polygon else None}
                 for i, m in enumerate(result.marks, 1)]
        width = max(10, (img.shape[1] - 30) // 27)                 # banner font is 26 px
        banner = [w for line in (['[%02d] %s' % (rec, lines[0])] + list(lines[1:]) if lines else [])
                  for w in wrap(line, width)]
        if self.annotator:
            return self.annotator.draw(img, items, banner=banner)
        for it in items:                                            # no CJK font: boxes and numbers only
            x1, y1, x2, y2 = (int(v) for v in it['xyxy'])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(img, it['label'].split()[0], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        return img

    def finish(self, lines):
        with open(os.path.join(self.out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
