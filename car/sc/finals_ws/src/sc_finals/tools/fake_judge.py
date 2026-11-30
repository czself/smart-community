"""A stand-in for the referee machine (裁判机) of the finals, for tests and rehearsals at school.

  python3 fake_judge.py [--host 0.0.0.0] [--port 8080] [--out ~/fake_judge] [--team 神临]

Same interface as the organisers' 选手接入说明 and example scripts (competition_materials/finals/
upload_example_20261111):
  POST /api/hello   json {"team": ...}           -> {"ok": true, "message": "通信正常（假裁判机）", "team": ...}
  POST /api/report  multipart/form-data (or urlencoded): team, task, sub_id, result, extra, pictures in "images"
                    (several) or "image" (one), JPEG or PNG  -> {"ok": true, "id": n, "image_count": pictures}
GET / is a "big screen" page (newest first, refreshes every 2 s), GET /api/reports the reports as json.
Reports go to <out>/reports.jsonl, pictures to <out>/images/. A team that is not the --team given gets HTTP 403
(接入说明: the referee desk is locked to another team); bad uploads HTTP 400 with the reason in "message": no
team, task not one of the eight, empty result, a picture that is neither JPEG nor PNG.
The real referee machine is not handed out; this one only checks what the 接入说明 and the example scripts show.
Standard library only (Python 3.8+), so it runs on the laptop or on the car.
"""
import argparse
import datetime
import html
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

TASKS = ('crowd', 'sign', 'trash', 'fire', 'plate', 'temperature', 'meter', 'ebike')
NAMES = {'crowd': '人群数量', 'sign': '指示牌', 'trash': '垃圾桶', 'fire': '楼宇火灾', 'plate': '车辆车牌',
         'temperature': '异常温度', 'meter': '站房仪表', 'ebike': '非机动车'}
PICTURES = ((b'\xff\xd8', '.jpg', 'image/jpeg'), (b'\x89PNG\r\n\x1a\n', '.png', 'image/png'))


def picture_kind(data):
    """(file extension, content type) of a JPEG or PNG picture, None for anything else."""
    for magic, ext, ctype in PICTURES:
        if data.startswith(magic):
            return ext, ctype
    return None


def parse_form(content_type, body):
    """(fields, files) of a POST body; files are (field name, file name, content type, bytes)."""
    if content_type.startswith('multipart/form-data'):
        from email import policy
        from email.parser import BytesParser
        msg = BytesParser(policy=policy.HTTP).parsebytes(
            b'Content-Type: ' + content_type.encode('latin-1') + b'\r\n\r\n' + body)
        fields, files = {}, []
        for part in msg.iter_parts():
            name = part.get_param('name', header='content-disposition')
            data = part.get_payload(decode=True) or b''
            if part.get_filename() is None:
                fields[name] = data.decode('utf-8')
            else:
                files.append((name, part.get_filename(), part.get_content_type(), data))
        return fields, files
    if content_type.startswith('application/x-www-form-urlencoded'):
        return {k: v[-1] for k, v in parse_qs(body.decode('utf-8'), keep_blank_values=True).items()}, []
    raise ValueError('不支持的 Content-Type：%s' % content_type)


class FakeJudge:
    def __init__(self, out_dir, host='127.0.0.1', port=0, team=None, quiet=True):
        self.out_dir, self.team, self.quiet = os.path.expanduser(out_dir), team, quiet
        os.makedirs(os.path.join(self.out_dir, 'images'), exist_ok=True)
        self.reports, self.hellos, self.lock = [], [], threading.Lock()
        self.server = ThreadingHTTPServer((host, port), _handler(self))
        self.url = 'http://%s:%d' % ('127.0.0.1' if host in ('0.0.0.0', '') else host, self.server.server_address[1])
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self.server.serve_forever, name='fake-judge', daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()

    def refused(self, team):
        """(HTTP code, answer) when this team may not upload, None when it may."""
        if not team:
            return 400, {'ok': False, 'message': '缺少 team'}
        if self.team and team != self.team:
            return 403, {'ok': False, 'message': '裁判台已锁定其它队伍：现在是 %s，不是 %s' % (self.team, team)}
        return None

    def hello(self, data):
        team = (data or {}).get('team') if isinstance(data, dict) else None
        no = self.refused(team)
        if no:
            return no
        with self.lock:
            self.hellos.append(team)
        return 200, {'ok': True, 'message': '通信正常（假裁判机）', 'team': team}

    def report(self, fields, files, kind):
        team, task, result = fields.get('team', ''), fields.get('task', ''), fields.get('result', '')
        no = self.refused(team)
        if no:
            return no
        if task not in TASKS:
            return 400, {'ok': False, 'message': 'task 不是 8 个之一：%s' % task}
        if not result.strip():
            return 400, {'ok': False, 'message': '缺少 result'}
        pics = [f for f in files if f[0] in ('images', 'image')]
        if any(picture_kind(f[3]) is None for f in pics):
            return 400, {'ok': False, 'message': '图片不是 JPEG 或 PNG'}
        with self.lock:
            rid = len(self.reports) + 1
            names = []
            for k, (_, _, _, data) in enumerate(pics, 1):
                name = '%03d_%d%s' % (rid, k, picture_kind(data)[0])
                with open(os.path.join(self.out_dir, 'images', name), 'wb') as f:
                    f.write(data)
                names.append(name)
            row = {'id': rid, 'time': datetime.datetime.now().strftime('%H:%M:%S'), 'team': team, 'task': task,
                   'sub_id': fields.get('sub_id', ''), 'result': result, 'extra': fields.get('extra', ''),
                   'images': names, 'form': kind, 'fields': sorted(fields)}
            self.reports.append(row)
            with open(os.path.join(self.out_dir, 'reports.jsonl'), 'a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        if not self.quiet:
            print('[%s] %s %s %s（%d 张图）' % (row['time'], task, row['sub_id'], result, len(names)), flush=True)
        return 200, {'ok': True, 'id': rid, 'image_count': len(names)}

    def page(self):
        with self.lock:
            rows = list(reversed(self.reports))
        out = ['<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="2">',
               '<title>假裁判机</title><body style="font-family:sans-serif;background:#111;color:#eee">',
               '<h2>假裁判机 · 收到 %d 条（最新在上）</h2>' % len(rows)]
        for r in rows:
            imgs = ''.join('<a href="/images/%s"><img src="/images/%s" height="160" style="margin:4px"></a>' % (n, n)
                           for n in r['images'])
            out.append('<div style="border-top:1px solid #444;padding:8px"><b>#%d %s %s</b> %s %s<br>'
                       '<span style="font-size:24px">%s</span><br><span style="color:orange">%s</span><br>%s</div>' % (
                           r['id'], html.escape(r['task']), NAMES.get(r['task'], ''), html.escape(r['sub_id']),
                           r['time'], html.escape(r['result']), html.escape(r['extra']), imgs))
        return '\n'.join(out).encode('utf-8')


def _handler(judge):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if not judge.quiet:
                BaseHTTPRequestHandler.log_message(self, fmt, *args)

        def _send(self, code, body, ctype='application/json; charset=utf-8'):
            if isinstance(body, dict):
                body = json.dumps(body, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get('Content-Length') or 0))
            ctype = self.headers.get('Content-Type', '')
            try:
                if self.path == '/api/hello':
                    self._send(*judge.hello(json.loads(body.decode('utf-8') or 'null')))
                elif self.path == '/api/report':
                    fields, files = parse_form(ctype, body)
                    self._send(*judge.report(fields, files, 'multipart' if ctype.startswith('multipart') else 'urlencoded'))
                else:
                    self._send(404, {'ok': False, 'message': '没有这个接口：%s' % self.path})
            except Exception as e:                      # a malformed request is the sender's problem: say why
                self._send(400, {'ok': False, 'message': '%s: %s' % (type(e).__name__, e)})

        def do_GET(self):
            if self.path == '/':
                self._send(200, judge.page(), 'text/html; charset=utf-8')
            elif self.path == '/api/reports':
                with judge.lock:
                    self._send(200, json.dumps(judge.reports, ensure_ascii=False).encode('utf-8'))
            elif self.path.startswith('/images/') and '/' not in self.path[8:] and '..' not in self.path:
                path = os.path.join(judge.out_dir, 'images', self.path[8:])
                if os.path.isfile(path):
                    with open(path, 'rb') as f:
                        data = f.read()
                    self._send(200, data, (picture_kind(data) or ('', 'application/octet-stream'))[1])
                    return
                self._send(404, {'ok': False})
            else:
                self._send(404, {'ok': False})
    return Handler


def main():
    ap = argparse.ArgumentParser(description='假裁判机（收上报、存图、浏览器看大屏）')
    ap.add_argument('--host', default='0.0.0.0', help='监听地址，默认所有网卡（车和笔记本在同一个局域网时车能连上）')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--out', default='~/fake_judge')
    ap.add_argument('--team', help='裁判台锁定的队名：别的队名回 403（不给就都收）')
    a = ap.parse_args()
    judge = FakeJudge(a.out, a.host, a.port, a.team, quiet=False)
    print('假裁判机：%s，结果存到 %s；浏览器打开 http://<这台机器的 IP>:%d/ 看大屏，Ctrl-C 退出' % (
        judge.url, judge.out_dir, a.port), flush=True)
    try:
        judge.server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        judge.server.server_close()


if __name__ == '__main__':
    main()
