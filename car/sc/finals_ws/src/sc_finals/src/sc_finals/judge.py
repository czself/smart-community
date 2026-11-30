"""Referee system ("裁判系统", organisers' training of 2026-11-09): results go to the referee machine's big screen.

POST <host>/api/report as multipart/form-data: team, task (one of TASKS), sub_id (which point of the task,
e.g. "1号停车位"), result (the official sentence; the big screen shows it as it is), extra (a small orange
note) and the pictures, each a JPEG file field named "images"; the answer says how many pictures arrived
("image_count"). POST <host>/api/hello with json {"team": ...} checks the connection and does not start the
clock ({"ok": true, "message": "通信正常", ...}). Traffic lights and parking are judged on the field and not
reported. Interface as the organisers' 选手接入说明 and example scripts
(competition_materials/finals/upload_example_20261111).

Judge sends the uploads one after the other on a background thread, so a slow or missing network never
holds up the round: a connection error or timeout is retried; 403 (the referee desk is locked to another
team: maybe the referees have not switched to us yet, maybe the team name is wrong) is tried again
locked_retries times, locked_wait_s apart; other HTTP error answers are not retried. Every finished
upload goes to judge.jsonl of the run directory, and news() hands them to the mission, which prints them
between stations (the background thread never prints). Feed turns the results of a station, and the
cross-street totals, into uploads.
"""
import datetime
import json
import os
import queue
import threading
import time

from . import sentences as S

TASKS = ('crowd', 'sign', 'trash', 'fire', 'plate', 'temperature', 'meter', 'ebike')


def said(text):
    """What a referee machine answer says: its "message" when it is json with one, else the answer as it is."""
    try:
        body = json.loads(text)
    except ValueError:
        return text
    if isinstance(body, dict) and (body.get('message') or body.get('msg')):
        return str(body.get('message') or body.get('msg'))
    return text


class Judge:
    def __init__(self, host, team, connect_s=3.0, timeout_s=6.0, retries=1, retry_wait_s=1.0, jpeg_quality=85,
                 locked_retries=3, locked_wait_s=5.0):
        host = (host or '').strip().rstrip('/')
        self.host = host if not host or '://' in host else 'http://' + host
        self.team = (team or '').strip()
        self.connect_s, self.timeout_s, self.retries, self.retry_wait_s = connect_s, timeout_s, retries, retry_wait_s
        self.locked_retries, self.locked_wait_s = locked_retries, locked_wait_s
        self.jpeg_quality = jpeg_quality
        self.log_path = None                    # judge.jsonl, set by start()
        self.counts = {'ok': 0, 'failed': 0}
        self._queue = queue.Queue()
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._pending, self._news, self._thread = 0, [], None

    @property
    def enabled(self):
        return bool(self.host)

    def start(self, out_dir):
        self.log_path = os.path.join(out_dir, 'judge.jsonl')

    def hello(self, timeout_s=3.0):
        """Check the connection before the round: (ok, what the referee machine said, or the error).
        ok: HTTP 2xx and the answer not "ok": false."""
        if not self.enabled:
            return False, '没有设置裁判机地址'
        try:
            import requests
            r = requests.post(self.host + '/api/hello', json={'team': self.team}, timeout=timeout_s)
        except Exception as e:                                  # no network, no requests: say so, never raise
            return False, '%s: %s' % (type(e).__name__, e)
        body = _json(r)
        ok = 200 <= r.status_code < 300 and not (isinstance(body, dict) and body.get('ok') is False)
        text = 'HTTP %d %s' % (r.status_code, said(r.text[:300]))
        if isinstance(body, dict) and body.get('team') not in (None, self.team):
            text += '（裁判机回的队名是 %s）' % body['team']
        if r.status_code == 403:
            text += '——%s，请裁判切到本队，或核对 launch 的 team' % self._locked()
        return ok, text

    def _locked(self):
        return '裁判台锁定的不是本队（%s）' % self.team

    def report(self, task, result, images=(), sub_id='', extra=''):
        """Queue one upload and return at once (False when no referee machine is set).
        images: JPEG file paths, JPEG bytes or BGR arrays, or one of them alone; the big screen numbers them
        in this order."""
        if task not in TASKS:
            raise ValueError('unknown referee task %r' % (task,))
        if not isinstance(result, str) or not result.strip():
            raise ValueError('empty result')
        if not self.enabled:
            return False
        if images is None or isinstance(images, (str, bytes, bytearray)) or hasattr(images, 'shape'):
            images = [images]
        item = {'task': task, 'sub_id': sub_id or '', 'result': result, 'extra': extra or '',
                'images': [i for i in images if i is not None], 'queued': time.time()}
        with self._lock:
            self._pending += 1
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, name='judge', daemon=True)
                self._thread.start()
        self._queue.put(item)
        return True

    def flush(self, timeout_s=15.0):
        """Wait until the uploads made so far are finished or timeout_s passed; returns how many are still pending."""
        end = time.monotonic() + timeout_s
        with self._lock:
            while self._pending and time.monotonic() < end:
                self._idle.wait(max(0.01, end - time.monotonic()))
            return self._pending

    def news(self):
        """The uploads finished since the last call (dicts as in judge.jsonl)."""
        with self._lock:
            out, self._news = self._news, []
        return out

    # ------------------------------------------------------------------ background thread
    def _work(self):
        while True:
            item = self._queue.get()
            try:
                done = self._send(item)
            except Exception as e:                              # whatever happens, the round goes on
                done = dict(self._row(item, 0, 0), error='%s: %s' % (type(e).__name__, e))
            self._write(done)
            with self._lock:
                self._news.append(done)
                self.counts['ok' if done['ok'] else 'failed'] += 1
                self._pending -= 1
                self._idle.notify_all()

    def _row(self, item, n_images, attempts):
        """images: pictures sent; image_count: how many the referee machine says it got (None: it did not say)."""
        return {'time': datetime.datetime.now().strftime('%H:%M:%S'), 'task': item['task'], 'sub_id': item['sub_id'],
                'result': item['result'], 'extra': item['extra'], 'images': n_images, 'ok': False, 'status': None,
                'answer': '', 'error': '', 'attempts': attempts, 'wait_s': round(time.time() - item['queued'], 2),
                'image_count': None, 'warning': ''}

    def _files(self, images):
        files = []
        for one in images:
            data = None
            if isinstance(one, (bytes, bytearray)):
                data = bytes(one)
            elif isinstance(one, str):
                if os.path.isfile(one):
                    with open(one, 'rb') as f:
                        data = f.read()
            else:
                import cv2
                ok, buf = cv2.imencode('.jpg', one, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                data = buf.tobytes() if ok else None
            if data:
                files.append(('images', ('%d.jpg' % (len(files) + 1), data, 'image/jpeg')))
        return files

    def _send(self, item):
        import requests
        files = self._files(item['images'])
        data = {'team': self.team, 'task': item['task'], 'sub_id': item['sub_id'], 'result': item['result'],
                'extra': item['extra']}
        attempts = lost = locked = 0
        while True:
            attempts += 1
            row = self._row(item, len(files), attempts)
            try:
                r = requests.post(self.host + '/api/report', data=data, files=files or None,
                                  timeout=(self.connect_s, self.timeout_s))
            except (requests.ConnectionError, requests.Timeout) as e:
                row['error'] = '%s: %s' % (type(e).__name__, e)
                lost += 1
                if lost > self.retries:
                    return row
                time.sleep(self.retry_wait_s)
                continue
            if r.status_code == 403 and locked < self.locked_retries:
                locked += 1
                time.sleep(self.locked_wait_s)
                continue
            body = _json(r)
            row.update(status=r.status_code, answer=r.text[:300], ok=200 <= r.status_code < 300
                       and not (isinstance(body, dict) and body.get('ok') is False))
            if r.status_code == 403:
                row['error'] = self._locked()
            if isinstance(body, dict) and isinstance(body.get('image_count'), int):
                row['image_count'] = body['image_count']
                if row['ok'] and row['image_count'] != len(files):
                    row['warning'] = '裁判机只收到 %d 张图（发了 %d 张）' % (row['image_count'], len(files))
            return row

    def _write(self, row):
        if not self.log_path:
            return
        try:
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        except OSError:
            pass


def _json(r):
    try:
        return r.json()
    except ValueError:
        return None


def news_line(row):
    """One terminal line for a finished upload."""
    what = row['task'] + (' · ' + row['sub_id'] if row['sub_id'] else '')
    if row['ok']:
        return '[裁判] 已上报 %s（HTTP %d，%d 张图）%s' % (what, row['status'], row['images'],
                                                     '；' + row['warning'] if row.get('warning') else '')
    why = 'HTTP %d %s' % (row['status'], said(row['answer'])) if row['status'] is not None else row['error']
    if row['status'] == 403:
        return '[裁判] ！！！%s：%s 没有上报（%s，试了 %d 次）。请裁判切到本队，或核对 launch 的 team' % (
            row['error'], what, why, row['attempts'])
    return '[裁判] 上报失败 %s：%s（试了 %d 次）' % (what, why, row['attempts'])


class Feed:
    """What goes to the referee machine, in the official sentences of the terminal records:
    trash one upload per bin, fire per building, plate per slot (an unread plate is not sent), temperature
    once, meter once per station with the meter and the dial in the organisers' sentence
    ('电表读数为235.1kWh+温度26度、湿度54%', sentences.station_line; the pictures in the same order: the meter's,
    then the dial's), sign only when the sign was seen, crowd and ebike as the cross-street totals with the
    pictures of every look at every street (and the bike park). Results with an error and results with nothing recognised are
    not sent (the station room only when none of its three readings came)."""

    def __init__(self, judge):
        self.judge = judge
        self.pictures = {'people': {}, 'bikes': {}}     # (street or 'parking', point) -> picture of its latest record

    def remember(self, task, facts, image, point=''):
        """point: the look at the street (a street seen from two sides sends both pictures)."""
        if task in self.pictures and image:
            key = 'parking' if facts.get('area') == 'parking' else facts.get('street')
            if key:
                self.pictures[task][(key, point or '')] = image

    def station(self, point, done):
        """done: [(Result, lines, record number, picture path or None)] of one station, in task order."""
        room = {}                                       # 'gauge' / 'meter' -> (facts, record number, picture) read here
        for res, lines, rec, image in done:
            if not res.error:
                self.remember(res.task, res.facts, image, res.point)
            if res.error or not lines:
                continue
            f, pics, extra = res.facts, [image] if image else [], '[%02d] %s' % (rec, point.name)
            if res.task == 'garbage':
                for b, line in zip(f['bins'], lines):
                    if b.get('open') is not None or b.get('item') is not None:
                        note = ''                           # extra: which place and how the bin was told by its colour
                        if b.get('colour') in S.COLOUR_NAMES:
                            note = ' %s号位%s%s' % (b.get('place', ''), S.COLOUR_NAMES[b['colour']], S.HOW_NAMES[b.get('by', 'colour')])
                        self.judge.report('trash', line, pics, sub_id=S.BINS[b['bin']] + '垃圾桶', extra=extra + note)
            elif res.task == 'fire':
                self.judge.report('fire', lines[0], pics, sub_id=f['building'], extra=extra)
            elif res.task == 'plate' and f.get('plate'):
                self.judge.report('plate', lines[0], pics, sub_id='%d号停车位' % f['slot'], extra=extra)
            elif res.task == 'thermal':
                self.judge.report('temperature', lines[0], pics, extra=extra)
            elif res.task == 'noentry' and f.get('present'):
                self.judge.report('sign', lines[0], pics, extra=extra)
            elif res.task == 'gauge' and (f.get('temperature') is not None or f.get('humidity') is not None):
                room['gauge'] = (f, rec, image)
            elif res.task == 'meter' and f.get('reading') is not None:
                room['meter'] = (f, rec, image)
        if room:
            g, m = room.get('gauge', ({},))[0], room.get('meter', ({},))[0]
            parts = [room[k] for k in ('meter', 'gauge') if k in room]        # the meter first, as in the sentence
            self.judge.report('meter', S.station_line(g.get('temperature'), g.get('humidity'), m.get('reading')),
                              [i for _, _, i in parts if i], sub_id='站房',
                              extra=''.join('[%02d]' % r for _, r, _ in parts) + ' ' + point.name)

    def total(self, task, line):
        """A cross-street total of sentences.Summary (people -> crowd, bikes -> ebike)."""
        pics = self.pictures.get(task, {})
        order = sorted(k for k in pics if k[0] != 'parking') + sorted(k for k in pics if k[0] == 'parking')
        if task == 'people':
            self.judge.report('crowd', line, [pics[k] for k in order], extra='汇总')
        elif task == 'bikes':
            self.judge.report('ebike', line, [pics[k] for k in order], extra='汇总')
