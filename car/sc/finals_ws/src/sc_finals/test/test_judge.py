"""Referee system uploads (judge.py) against the stand-in referee machine (tools/fake_judge.py):
the fields and pictures of the organisers' example script, order, failures, what each task sends, whole rounds."""
import json
import os
import socket
import sys
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
pytest.importorskip('requests')
import cv2  # noqa: E402
from fake_judge import FakeJudge  # noqa: E402
from sc_finals.judge import Feed, Judge, news_line  # noqa: E402
from sc_finals.types import Point, Result  # noqa: E402


@pytest.fixture
def server(tmp_path):
    s = FakeJudge(str(tmp_path / 'judge')).start()
    yield s
    s.stop()


def free_port():
    with socket.socket() as k:
        k.bind(('127.0.0.1', 0))
        return k.getsockname()[1]


def picture(w, h, value):
    img = np.full((h, w, 3), value, np.uint8)
    cv2.rectangle(img, (5, 5), (w // 2, h // 2), (0, 0, 255), 3)
    return img


def test_hello_and_one_report_as_the_example_script(server, tmp_path):
    import requests
    r = requests.post(server.url + '/api/hello', json={'team': '神临'}, timeout=3)      # 接入说明 section 2
    assert r.status_code == 200 and r.json() == {'ok': True, 'message': '通信正常（假裁判机）', 'team': '神临'}
    j = Judge(server.url, '神临')
    ok, text = j.hello()
    assert ok and text == 'HTTP 200 通信正常（假裁判机）' and server.hellos == ['神临', '神临']
    path = str(tmp_path / 'a.jpg')
    cv2.imwrite(path, picture(64, 48, 90))
    raw = cv2.imencode('.jpg', picture(32, 24, 150))[1].tobytes()
    assert j.report('plate', '1号停车场车牌号为学ABCDEF', [picture(80, 60, 30), path, raw, None],
                    sub_id='1号停车位', extra='[07] car_1')
    assert j.flush(10) == 0 and j.counts == {'ok': 1, 'failed': 0}
    (r,) = server.reports
    assert r['fields'] == ['extra', 'result', 'sub_id', 'task', 'team'] and r['form'] == 'multipart'
    assert (r['team'], r['task'], r['sub_id'], r['result'], r['extra']) == (
        '神临', 'plate', '1号停车位', '1号停车场车牌号为学ABCDEF', '[07] car_1')
    shapes = [cv2.imread(os.path.join(server.out_dir, 'images', n)).shape for n in r['images']]
    assert shapes == [(60, 80, 3), (48, 64, 3), (24, 32, 3)]             # in the given order, None left out
    (row,) = j.news()
    assert row['ok'] and row['status'] == 200 and row['images'] == 3 and row['attempts'] == 1
    assert row['image_count'] == 3 and row['warning'] == ''                  # what the referee machine says it got
    assert news_line(row) == '[裁判] 已上报 plate · 1号停车位（HTTP 200，3 张图）' and j.news() == []


def test_png_pictures_as_the_official_test_script(server):
    """The organisers' 测试代码.py sends PNG pictures, one in "image" and three in "images", and reads image_count."""
    import requests
    png = cv2.imencode('.png', picture(64, 48, 90))[1].tobytes()
    data = {'team': '神临', 'task': 'plate', 'sub_id': '1号停车位', 'result': '1号停车场车牌号为苏A12341', 'extra': ''}
    r = requests.post(server.url + '/api/report', data=data, files={'image': ('capture.png', png, 'image/png')}, timeout=5)
    assert r.status_code == 200 and r.json()['ok'] and r.json()['image_count'] == 1
    files = [('images', ('view%d.png' % k, png, 'image/png')) for k in (1, 2, 3)]
    r = requests.post(server.url + '/api/report', data=dict(data, task='crowd', sub_id='A街区'), files=files, timeout=5)
    assert r.status_code == 200 and r.json()['image_count'] == 3
    names = [n for row in server.reports for n in row['images']]
    assert len(names) == 4 and all(n.endswith('.png') for n in names)
    assert all(cv2.imread(os.path.join(server.out_dir, 'images', n)).shape == (48, 64, 3) for n in names)
    bad = requests.post(server.url + '/api/report', data=data, files={'image': ('a.gif', b'GIF89a', 'image/gif')}, timeout=5)
    assert bad.status_code == 400 and 'JPEG' in bad.json()['message'] and len(server.reports) == 2


def test_the_referee_machine_got_fewer_pictures(tmp_path):
    """image_count of the answer below the pictures sent: still uploaded, the terminal says so."""
    class Lossy(FakeJudge):
        def report(self, fields, files, kind):
            code, body = FakeJudge.report(self, fields, files, kind)
            return code, dict(body, image_count=body['image_count'] - 1)
    s = Lossy(str(tmp_path / 'judge')).start()
    try:
        j = Judge(s.url, '神临')
        j.report('crowd', '社区内共有3人', [picture(40, 30, 0), picture(40, 30, 99)])
        assert j.flush(10) == 0
        (row,) = j.news()
        assert row['ok'] and row['image_count'] == 1 and row['warning'] == '裁判机只收到 1 张图（发了 2 张）'
        assert news_line(row) == '[裁判] 已上报 crowd（HTTP 200，2 张图）；裁判机只收到 1 张图（发了 2 张）'
    finally:
        s.stop()


def test_hello_reads_ok_and_message(tmp_path):
    class Closed(FakeJudge):
        def hello(self, data):
            return 200, {'ok': False, 'message': '比赛未开放'}
    s = Closed(str(tmp_path / 'judge')).start()
    try:
        assert Judge(s.url, '神临').hello() == (False, 'HTTP 200 比赛未开放')
    finally:
        s.stop()


def test_one_picture_alone_as_the_example_allows(server, tmp_path):
    j = Judge(server.url, '神临')
    path = str(tmp_path / 'a.jpg')
    cv2.imwrite(path, picture(64, 48, 90))
    j.report('sign', '前方是禁止直行指示牌', picture(80, 60, 30))
    j.report('sign', '前方是禁止直行指示牌', path)
    j.report('sign', '前方是禁止直行指示牌', None)
    assert j.flush(10) == 0
    assert [len(r['images']) for r in server.reports] == [1, 1, 0]


def test_text_only_order_and_log(server, tmp_path):
    j = Judge(server.url.replace('http://', ''), '神临')                # "192.0.2.10:8080" works too
    j.start(str(tmp_path))
    lines = ['前方是禁止直行指示牌'] + ['%d号停车场车牌号为苏A1234%d' % (k, k) for k in range(1, 6)]
    for k, line in enumerate(lines):
        j.report('sign' if k == 0 else 'plate', line)
    assert j.flush(10) == 0
    assert [r['result'] for r in server.reports] == lines                # one after the other, never reordered
    assert {r['form'] for r in server.reports} == {'urlencoded'} and all(r['images'] == [] for r in server.reports)
    rows = [json.loads(x) for x in open(str(tmp_path / 'judge.jsonl'), encoding='utf-8')]
    assert [r['result'] for r in rows] == lines and all(r['ok'] for r in rows)


def test_not_configured_sends_nothing():
    j = Judge('', '神临')
    assert not j.enabled and j.hello() == (False, '没有设置裁判机地址')
    assert j.report('crowd', '社区内共有0人') is False and j.flush(0.1) == 0 and j.news() == []
    for bad in [('lights', '第1处红绿灯为绿灯，通行'), ('parking', '泊车完成'), ('plate', ''), ('plate', '  ')]:
        with pytest.raises(ValueError):
            Judge('http://127.0.0.1:1', '神临').report(*bad)


def test_no_referee_machine_does_not_hold_up_the_round():
    j = Judge('http://127.0.0.1:%d' % free_port(), '神临', retries=1, retry_wait_s=0.05)
    assert j.hello()[0] is False
    t0 = time.monotonic()
    assert j.report('fire', '晨光大厦发现火灾隐患2个', [picture(40, 30, 0)])
    assert time.monotonic() - t0 < 0.5                                   # report() never waits for the network
    assert j.flush(10) == 0
    (row,) = j.news()
    assert not row['ok'] and row['status'] is None and row['attempts'] == 2 and 'ConnectionError' in row['error']
    assert news_line(row).startswith('[裁判] 上报失败 fire：ConnectionError') and j.counts['failed'] == 1


def test_a_refused_upload_is_not_retried(server):
    j = Judge(server.url, '')
    ok, text = j.hello()
    assert not ok and text == 'HTTP 400 缺少 team'
    j.report('sign', '前方是禁止直行指示牌')
    assert j.flush(10) == 0
    (row,) = j.news()
    assert row['status'] == 400 and row['attempts'] == 1 and not row['ok'] and server.reports == []
    assert news_line(row) == '[裁判] 上报失败 sign：HTTP 400 缺少 team（试了 1 次）'


def test_the_referee_desk_locked_to_another_team(tmp_path):
    """403 (接入说明: the desk is locked to another team): maybe the referees have not switched to us yet, so the
    upload is tried again a few times, then the terminal says so loudly."""
    s = FakeJudge(str(tmp_path / 'judge'), team='神临').start()
    try:
        j = Judge(s.url, '别的队', locked_retries=2, locked_wait_s=0.05)
        ok, text = j.hello()
        assert not ok and text.startswith('HTTP 403 ') and '裁判台锁定的不是本队（别的队）' in text
        j.report('sign', '前方是禁止直行指示牌')
        assert j.flush(10) == 0
        (row,) = j.news()
        assert row['status'] == 403 and row['attempts'] == 3 and not row['ok'] and s.reports == []
        line = news_line(row)
        assert line.startswith('[裁判] ！！！裁判台锁定的不是本队（别的队）：sign 没有上报（HTTP 403 ') and '试了 3 次' in line
        assert line.endswith('请裁判切到本队，或核对 launch 的 team')
    finally:
        s.stop()


def test_the_referees_switch_to_us_while_it_is_tried_again(tmp_path):
    s = FakeJudge(str(tmp_path / 'judge'), team='上一队').start()
    try:
        j = Judge(s.url, '神临', locked_retries=20, locked_wait_s=0.05)
        j.report('sign', '前方是禁止直行指示牌')
        time.sleep(0.3)
        s.team = '神临'
        assert j.flush(10) == 0
        (row,) = j.news()
        assert row['ok'] and row['attempts'] > 1 and [r['team'] for r in s.reports] == ['神临']
    finally:
        s.stop()


class Stub:
    def __init__(self):
        self.calls = []

    def report(self, task, result, images=(), sub_id='', extra=''):
        self.calls.append((task, result, list(images), sub_id))
        return True


P = Point('station_room', 'station', (0.0, 0.0, 0.0))


def test_feed_station_per_task():
    stub = Stub()
    feed = Feed(stub)
    bins = [{'bin': 'recyclable', 'open': True, 'item': '易拉罐'}, {'bin': 'other', 'open': None, 'item': None},
            {'bin': 'kitchen', 'open': False, 'item': None}, {'bin': 'hazardous', 'open': None, 'item': '油漆'}]
    lines = ['可回收垃圾桶状态为打开，垃圾桶里的垃圾为易拉罐，投放正确', '其他垃圾桶状态未识别，垃圾桶里的垃圾未识别',
             '厨余垃圾桶状态为关闭，垃圾桶里的垃圾未识别', '有害垃圾桶状态未识别，垃圾桶里的垃圾为油漆，投放正确']
    feed.station(P, [(Result('garbage', 'bins', {'bins': bins}), lines, 3, 'g.jpg')])
    assert stub.calls == [('trash', lines[0], ['g.jpg'], '可回收垃圾桶'), ('trash', lines[2], ['g.jpg'], '厨余垃圾桶'),
                          ('trash', lines[3], ['g.jpg'], '有害垃圾桶')]      # nothing at all recognised: not sent
    stub.calls = []
    feed.station(P, [(Result('gauge', 'station_room', {'temperature': 26, 'humidity': 54}), ['温度表读数为26度。湿度表读数为54%。'], 5, 'a.jpg'),
                     (Result('meter', 'station_room', {'reading': '235.1'}), ['电表读数为235.1kWh。'], 6, 'b.jpg')])
    # the organisers' format: the meter first, '+', temperature and humidity; the pictures in the same order
    assert stub.calls == [('meter', '电表读数为235.1kWh+温度26度、湿度54%', ['b.jpg', 'a.jpg'], '站房')]
    stub.calls = []
    feed.station(P, [(Result('gauge', 'station_room', {'temperature': None, 'humidity': None}), ['温度表读数未识别。湿度表读数未识别。'], 5, 'a.jpg'),
                     (Result('meter', 'station_room', {'reading': '123.4'}), ['电表读数为123.4kWh。'], 6, 'b.jpg')])
    assert stub.calls == [('meter', '电表读数为123.4kWh+温度未识别、湿度未识别', ['b.jpg'], '站房')]
    stub.calls = []
    feed.station(P, [(Result('gauge', 'station_room', {'temperature': 23, 'humidity': None}), ['温度表读数为23度。湿度表读数未识别。'], 5, 'a.jpg'),
                     (Result('meter', 'station_room', {'reading': None}), ['电表读数未识别。'], 6, 'b.jpg')])
    assert stub.calls == [('meter', '电表读数未识别+温度23度、湿度未识别', ['a.jpg'], '站房')]
    stub.calls = []
    feed.station(P, [(Result('gauge', 'station_room', {'temperature': None, 'humidity': None}), ['温度表读数未识别。湿度表读数未识别。'], 5, 'a.jpg'),
                     (Result('meter', 'station_room', error='boom'), ['电表识别失败：boom'], 6, 'b.jpg')])
    assert stub.calls == []                                     # nothing read at the station room: not sent
    stub.calls = []
    feed.station(P, [(Result('plate', 'car_2', {'slot': 2, 'plate': None}), ['2号停车场未识别出车牌'], 8, 'p.jpg'),
                     (Result('plate', 'car_3', {'slot': 3, 'plate': '学C88K55'}), ['3号停车场车牌号为学C88K55'], 9, None),
                     (Result('noentry', 'junction', {'present': False}), ['前方未发现禁止通行指示牌'], 10, 'n.jpg'),
                     (Result('noentry', 'junction', {'present': True}), ['前方是禁止直行指示牌'], 11, 'n.jpg'),
                     (Result('thermal', 'D_tower', {'building': 'D', 'floor': 3}), ['D座大厦在3楼处发现高温情况'], 12, 't.jpg'),
                     (Result('fire', 'fire_A', {'building': '锦绣大厦', 'count': 2}), ['锦绣大厦发现火灾隐患2个'], 13, 'f.jpg'),
                     (Result('fire', 'fire_B', error='boom'), ['楼宇火灾识别失败：boom'], 14, 'e.jpg'),
                     (Result('people', 'A_street', {'street': 'A', 'total': 8, 'non_community': 1}), ['A街人数8人，其中非社区人员1名'], 15, 'pa.jpg')])
    assert stub.calls == [('plate', '3号停车场车牌号为学C88K55', [], '3号停车位'), ('sign', '前方是禁止直行指示牌', ['n.jpg'], ''),
                          ('temperature', 'D座大厦在3楼处发现高温情况', ['t.jpg'], ''), ('fire', '锦绣大厦发现火灾隐患2个', ['f.jpg'], '锦绣大厦')]


def test_feed_totals_carry_every_street():
    stub = Stub()
    feed = Feed(stub)
    feed.remember('people', {'street': 'B', 'total': 10, 'non_community': 1}, 'pb.jpg')
    feed.remember('people', {'street': 'A', 'total': 8, 'non_community': 1}, 'pa.jpg')
    feed.remember('bikes', {'area': 'parking', 'normal': 5, 'fallen': 2}, 'bp.jpg')
    feed.remember('bikes', {'street': 'B', 'illegal': 0}, 'bb.jpg')
    feed.remember('bikes', {'street': 'A', 'illegal': 2}, 'ba.jpg')
    feed.remember('bikes', {'street': 'A', 'illegal': 2}, 'ba2.jpg')               # the latest picture of a street
    feed.total('people', 'L1')
    feed.total('bikes', 'L2')
    assert stub.calls == [('crowd', 'L1', ['pa.jpg', 'pb.jpg'], ''), ('ebike', 'L2', ['ba2.jpg', 'bb.jpg', 'bp.jpg'], '')]


# ------------------------------------------------------------------ whole rounds (tools/offline_run.py, known answers)
pytest.importorskip('yaml')
import offline_run as R  # noqa: E402

WANT = {'crowd': ['社区内共有18人，其中A街人数8人，B街人数10人，发现1名非社区人员在A街，1名非社区人员在B街'],
        'ebike': ['A街区有2辆非机动车违停，B街区未发现非机动车违停，停车区内非机动车正常5辆，倒伏2辆'],
        'fire': ['楼宇A发现火灾隐患2个', '楼宇B未发现火灾隐患', '楼宇C发现火灾隐患3个'],
        'trash': ['可回收垃圾桶状态为打开，垃圾桶里的垃圾为塑料瓶，投放正确', '其他垃圾桶状态为关闭，垃圾桶里的垃圾为烟头，投放正确',
                  '厨余垃圾桶状态为打开，垃圾桶里的垃圾为药片，投放错误', '有害垃圾桶状态为关闭，垃圾桶里的垃圾为油漆，投放正确'],
        'temperature': ['D座大厦在2楼处发现高温情况'],
        'meter': ['电表读数为235.1kWh+温度26度、湿度54%'],
        'plate': ['1号停车场车牌号为苏AN325J', '2号停车场车牌号为苏E7K29B', '3号停车场车牌号为豫A3C77D'],
        'sign': ['前方是禁止直行指示牌']}
PICTURES = {'crowd': 4, 'ebike': 4, 'meter': 2}     # crowd: both sides of A and B; ebike: A, both of B, the park


def received(server):
    got = {}
    for r in server.reports:
        got.setdefault(r['task'], []).append(r)
    return got


@pytest.mark.parametrize('sign', ['ahead', 'side', 'none'])
def test_a_whole_round_reaches_the_big_screen(server, tmp_path, sign):
    out = str(tmp_path / 'r')
    result, robot, out = R.run(out=out, emit=lambda s: None, sign=sign, judge=Judge(server.url, '神临'))
    assert result['parked']
    got = received(server)
    want = dict(WANT) if sign != 'none' else {k: v for k, v in WANT.items() if k != 'sign'}    # sent once, when seen
    assert {k: sorted(r['result'] for r in v) for k, v in got.items()} == {k: sorted(v) for k, v in want.items()}
    assert all(len(r['images']) == PICTURES.get(r['task'], 1) and r['team'] == '神临' for r in server.reports)
    assert sorted(r['sub_id'] for r in got['plate']) == ['1号停车位', '2号停车位', '3号停车位']
    n = sum(len(v) for v in want.values())
    log = open(os.path.join(out, 'terminal.log'), encoding='utf-8').read()
    assert '[裁判] 本轮上报 %d 条：成功 %d，失败 0' % (n, n) in log and log.count('[裁判] 已上报') == n
    assert log.index('本轮结束：用时') < log.index('[裁判] 本轮上报')
    rows = [json.loads(x) for x in open(os.path.join(out, 'judge.jsonl'), encoding='utf-8')]
    assert len(rows) == n and all(r['ok'] for r in rows)


def test_a_broken_feed_does_not_stop_the_round(server, tmp_path, monkeypatch):
    def broken(self, point, done):
        raise KeyError('bins')
    monkeypatch.setattr(Feed, 'station', broken)
    result, robot, out = R.run(out=str(tmp_path / 'r'), emit=lambda s: None, judge=Judge(server.url, '神临'))
    assert result['parked'] and len(result['done']) == 15
    log = open(os.path.join(out, 'terminal.log'), encoding='utf-8').read()
    assert log.count("[裁判] 组织上报出错（KeyError: 'bins'），这条没有上报") == 15
    assert sorted(r['task'] for r in server.reports) == ['crowd', 'ebike']   # the totals still go


def test_rescue_sends_nothing_twice(server, tmp_path):
    out = str(tmp_path / 'r')
    first = Judge(server.url, '神临')
    with pytest.raises(RuntimeError):
        R.run(out=out, emit=lambda s: None, crash=['light_2'], judge=first)
    assert first.flush(10) == 0
    before = len(server.reports)
    tasks = [r['task'] for r in server.reports]     # fire_A, fire_C wait for their names, the crowd for B's west side
    assert tasks[:2] == ['sign', 'fire'] and 'crowd' not in tasks and tasks.count('fire') == 1
    result, robot, out2, = R.run(out=out, emit=lambda s: None, resume=out, judge=Judge(server.url, '神临'))
    assert result['parked'] and len(server.reports) > before
    got = received(server)
    assert {k: sorted(r['result'] for r in v) for k, v in got.items()} == {k: sorted(v) for k, v in WANT.items()}
    (ebike,) = got['ebike']                         # A and B's north side from before the rescue, B's west side after it
    assert len(ebike['images']) == 4
