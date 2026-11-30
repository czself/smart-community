"""tools/calibrate.py: values from the command line, the mouse marking flow (window replaced by fixed answers),
write-back into a copy of mission.yaml, previews, the thermal rows, and the gauge scale tables."""
import os
import shutil
import sys

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
yaml = pytest.importorskip('yaml')

import calibrate as C  # noqa: E402
from sc_finals.backends import fake_thermal  # noqa: E402
from sc_finals.backends.mono import MonoCamera  # noqa: E402

MISSION = os.path.join(HERE, '..', 'config', 'mission.yaml')


@pytest.fixture
def mission(tmp_path):
    path = str(tmp_path / 'mission.yaml')
    shutil.copyfile(MISSION, path)
    return path


def photo(tmp_path, name='frame.png', size=(720, 1280)):
    img = np.full(size + (3,), 90, np.uint8)
    path = str(tmp_path / name)
    cv2.imencode('.png', img)[1].tofile(path)
    return path


def points(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)['points']


def test_parse_and_check_values():
    assert C.parse_value('roi', '0.1,0.4,0.9,1.0') == [0.1, 0.4, 0.9, 1.0]
    assert C.parse_value('roi', '[0.1, 0.4, 0.9, 1]') == [0.1, 0.4, 0.9, 1.0]
    assert C.parse_value('min_height', '0.123456') == 0.1235
    assert C.parse_value('plate_xy', '0.52,0.61') == [0.52, 0.61]
    assert C.parse_value('building_rows', '19.6,172') == [20, 172]
    assert C.parse_value('building_rows', '-2,57') == [-2, 57]          # the tower a little out of the picture
    assert C.parse_value('ahead_x_2', '0.1,0.5') == [0.1, 0.5] and C.parse_value('yaw_2', '-1.5708') == -1.5708
    assert C.parse_value('bins', '0,0.45,0.25,1;0.25,0.45,0.5,1') == [[0.0, 0.45, 0.25, 1.0], [0.25, 0.45, 0.5, 1.0]]
    assert C.parse_value('bins', '[[0, 0.45, 0.25, 1], [0.25, 0.45, 0.5, 1]]') == [[0.0, 0.45, 0.25, 1.0], [0.25, 0.45, 0.5, 1.0]]
    # the old form with bin names: only the places are kept (which bin stands there is told by its colour)
    assert C.parse_value('bins', 'other:0,0.45,0.25,1;recyclable:0.25,0.45,0.5,1') == [[0.0, 0.45, 0.25, 1.0], [0.25, 0.45, 0.5, 1.0]]
    for key, bad in (('roi', '0.5,0.4,0.2,1'), ('roi', '0.1,0.2,1.3,1'), ('roi', '0.1,0.2'), ('min_height', '1.5'),
                     ('ahead_x', '0.7,0.3'), ('building_rows', '172,20'), ('building_rows', '-5000,20'), ('building_rows', '0,5000'),
                     ('bins', 'lid:0,0,1,1'), ('bins', '0,0,0.2,1;0.2,0,0.4,1;0.4,0,0.6,1;0.6,0,0.8,1;0.8,0,1,1'),
                     ('bins', '0,0,0.2'), ('ahead_x_2', '0.6,0.2'), ('yaw_2', '4'), ('yaw_2', '0,1'), ('colour', '1')):
        with pytest.raises(ValueError):
            C.parse_value(key, bad)


def test_set_writes_only_that_point_and_saves_a_preview(tmp_path, mission, capsys):
    with open(mission, encoding='utf-8') as f:
        before = f.read()
    out = str(tmp_path / 'previews')
    rc = C.main(['A_street', '--image', photo(tmp_path), '--set', 'roi=0.05,0.35,0.95,1.0', '--set', 'min_height=0.12',
                 '--set', 'bikes_min_height=0.05', '--mission', mission, '--out', out])
    assert rc == 0
    with open(mission, encoding='utf-8') as f:
        after = f.read()
    changed = [(a, b) for a, b in zip(before.splitlines(), after.splitlines()) if a != b]
    assert len(changed) == 1 and changed[0][1].lstrip().startswith('A_street:')
    assert before.count('#') == after.count('#')                                  # comments kept
    assert points(mission)['A_street']['params'] == {'street': 'A', 'roi': [0.05, 0.35, 0.95, 1.0], 'min_height': 0.12,
                                                     'bikes_min_height': 0.05}
    shots = os.listdir(out)
    assert len(shots) == 1 and shots[0].startswith('calib_A_street_') and shots[0].endswith('.jpg')
    assert 'new: A_street:' in capsys.readouterr().out
    from sc_finals.plan import load
    assert load(mission).points['A_street'].params['roi'] == [0.05, 0.35, 0.95, 1.0]   # still a valid mission


def test_dry_run_changes_nothing(tmp_path, mission):
    with open(mission, encoding='utf-8') as f:
        before = f.read()
    C.main(['car_1', '--set', 'plate_xy=0.4,0.6', '--mission', mission, '--dry-run', '--out', str(tmp_path)])
    with open(mission, encoding='utf-8') as f:
        assert f.read() == before


def test_marking_flow_for_the_bins(tmp_path, mission, monkeypatch):
    boxes = iter([[0.0, 0.4, 0.25, 1.0], [0.25, 0.4, 0.5, 1.0], [0.5, 0.4, 0.75, 1.0], [0.75, 0.4, 1.0, 1.0]])
    asked = []
    monkeypatch.setattr(C, 'mark_rect', lambda view, prompt: asked.append(prompt) or next(boxes))
    monkeypatch.setattr(C.cv2, 'destroyAllWindows', lambda: None)
    assert C.main(['bins', '--image', photo(tmp_path), '--mission', mission, '--out', str(tmp_path / 'p')]) == 0
    assert points(mission)['bins']['params']['bins'] == [[0.0, 0.4, 0.25, 1.0], [0.25, 0.4, 0.5, 1.0], [0.5, 0.4, 0.75, 1.0],
                                                         [0.75, 0.4, 1.0, 1.0]]
    assert len(asked) == 4 and all('place %d' % k in a for k, a in enumerate(asked, 1))


def test_thermal_rows_on_a_temperature_frame(tmp_path, mission, monkeypatch):
    path = str(tmp_path / 'thermal.npy')
    np.save(path, fake_thermal.tower_temps(np.random.default_rng(1), floor=3))          # 62 x 80
    monkeypatch.setattr(C, 'mark_points', lambda view, prompt, n: [(0.4, 8 / 62), (0.6, 54 / 62)])
    monkeypatch.setattr(C.cv2, 'destroyAllWindows', lambda: None)
    assert C.main(['D_tower', '--image', path, '--mission', mission, '--out', str(tmp_path / 'p')]) == 0
    assert points(mission)['D_tower']['params']['building_rows'] == [8, 54]
    assert len(os.listdir(str(tmp_path / 'p'))) == 1
    raw = str(tmp_path / 'p2pro.npy')                                                   # a raw P2 Pro frame works too
    np.save(raw, fake_thermal.encode(fake_thermal.tower_temps(np.random.default_rng(1), shape=fake_thermal.P2PRO)))
    monkeypatch.setattr(C, 'mark_points', lambda view, prompt, n: [(0.4, 20 / 192), (0.6, 172 / 192)])
    assert C.main(['D_tower', '--image', raw, '--mission', mission, '--out', str(tmp_path / 'p')]) == 0
    assert points(mission)['D_tower']['params']['building_rows'] == [20, 172]


def test_a_missing_serial_module_stops_with_a_message(tmp_path, mission):
    with pytest.raises(SystemExit, match='串口红外'):
        C.main(['D_tower', '--thermal-serial', '/nonexistent/ttyACM9', '--mission', mission, '--out', str(tmp_path)])
    with pytest.raises(SystemExit, match='串口红外'):
        C.main(['D_tower', '--floors-by-heat', '--thermal-serial', '/nonexistent/ttyACM9', '--mission', mission,
                '--out', str(tmp_path)], ask=lambda prompt='': '')


# ------------------------------------------------------------------ the D tower's rows from its floors heated in turn
def floor_files(tmp_path, frames):
    paths = []
    for k, t in enumerate(frames, 1):
        paths.append(str(tmp_path / ('floor%d.npy' % k)))
        np.save(paths[-1], t)
    return ['--image', paths[0]] + [x for p in paths[1:] for x in ('--more', p)]


def spot_at(row, rng, col=40):
    """An 80 x 62 room with a heater of 3 rows x 4 columns centred on `row`."""
    t = fake_thermal.room_temps(rng)
    t[row - 1:row + 2, col - 2:col + 2] = 45.0
    return t


def test_floors_by_heat_from_saved_frames(tmp_path, mission, capsys):
    """One saved thermal frame per floor (floor 1 first): the tower's rows come from the hot spots, as the station
    finds them (tasks.thermal_spots); the rows are written, the preview shows the four spots."""
    rng = np.random.default_rng(3)
    files = floor_files(tmp_path, [fake_thermal.tower_temps(rng, floor=k) for k in (1, 2, 3, 4)])   # tower rows 6-56
    out = str(tmp_path / 'p')
    assert C.main(['D_tower', '--floors-by-heat', '--mission', mission, '--out', out] + files) == 0
    assert points(mission)['D_tower']['params']['building_rows'] == [5, 56]
    text = capsys.readouterr().out
    for line in ('1 楼（遥控 A）：热点在第 49.5 行', '4 楼（遥控 D）：热点在第 11.5 行', '层高 12.7 行',
                 'building_rows = [5, 56]', '4 层都落回本层', 'written to'):
        assert line in text, line
    assert '比画面中位高' in text and 'hot_delta' in text                # what the peaks say about hot_delta
    assert [f for f in os.listdir(out) if f.endswith('.jpg')] and not [f for f in os.listdir(out) if f.endswith('.npy')]
    # a smeared picture (a small sensor) and the tower elsewhere in the picture: the floors still come back
    frames = [fake_thermal.tower_temps(rng, floor=k, rows=(14, 50), blur=0.8) for k in (1, 2, 3, 4)]
    assert C.main(['D_tower', '--floors-by-heat', '--dry-run', '--mission', mission, '--out', out]
                  + floor_files(tmp_path, frames)) == 0
    assert points(mission)['D_tower']['params']['building_rows'] == [5, 56]          # --dry-run: not written
    text = capsys.readouterr().out
    import re
    top, bottom = (int(v) for v in re.search(r'building_rows = \[(-?\d+), (\d+)\]', text).groups())
    assert '4 层都落回本层' in text and abs(top - 14) <= 1 and abs(bottom - 50) <= 1, text


def test_floors_by_heat_does_not_write_what_does_not_add_up(tmp_path, mission, capsys):
    rng = np.random.default_rng(4)
    before = open(mission, encoding='utf-8').read()
    cases = [([47, 45, 35, 29], '2 楼的热点（第 45.0 行）落在 1 楼'),            # uneven: in the 1st floor's band
             ([29, 35, 41, 47], '1 楼的热点要在最下面'),                          # upside down
             ([47, 47, 35, 29], '2 楼的热点和 1 楼在同一行')]                     # the 1st floor still the hottest
    for rows, why in cases:
        files = floor_files(tmp_path, [spot_at(r, rng) for r in rows])
        assert C.main(['D_tower', '--floors-by-heat', '--mission', mission, '--out', str(tmp_path / 'p')] + files) == 1
        text = capsys.readouterr().out
        assert why in text and '没有写 building_rows' in text, (rows, text)
    files = floor_files(tmp_path, [spot_at(r, rng) for r in (47, 41, 35)])
    assert C.main(['D_tower', '--floors-by-heat', '--mission', mission] + files) == 1   # D_tower has 4 floors
    assert '要 4 张' in capsys.readouterr().out
    with open(mission, encoding='utf-8') as f:
        assert f.read() == before


def test_floors_by_heat_uses_the_station_threshold(tmp_path, mission, capsys):
    """hot_delta of the station: a heater 22.5 deg C above the room is no hot spot with hot_delta 30."""
    from sc_finals.yaml_params import set_params
    with open(mission, encoding='utf-8') as f:
        text = f.read()
    with open(mission, 'w', encoding='utf-8', newline='') as f:
        f.write(set_params(text, 'D_tower', {'hot_delta': 30}))
    rng = np.random.default_rng(5)
    files = floor_files(tmp_path, [spot_at(r, rng) for r in (47, 41, 35, 29)])
    assert C.main(['D_tower', '--floors-by-heat', '--mission', mission, '--out', str(tmp_path / 'p')] + files) == 1
    assert '1 楼没找到热点（比画面中位高 30 ℃ 以上' in capsys.readouterr().out


class Heater:
    """The thermal module on the car while the referees' remote heats one floor after the other: frames of
    `shown()` (the floor that is hottest now, None: nothing hot yet)."""

    def __init__(self, shown):
        self.shown, self.reads, self.closed = shown, 0, False
        self.rng = np.random.default_rng(6)

    def read(self, fresh=False):
        self.reads += 1
        floor = self.shown()
        return (fake_thermal.room_temps(self.rng) if floor is None
                else fake_thermal.tower_temps(self.rng, floor=floor))

    def close(self):
        self.closed = True


def test_floors_by_heat_on_the_live_module(tmp_path, mission, monkeypatch, capsys):
    """Press A, wait, Enter; ... up to D. After a switch the floor below may still be the hottest, or nothing is hot
    yet: it says so and reads again after the next Enter. The frames used are kept for a later run on saved frames."""
    answers = []
    # what the module shows after each Enter: floor 1; for floor 2 first floor 1 (still hot), then 2;
    # for floor 3 first nothing (the room after a pause), then 3; then 4
    plan = iter([1, 1, 2, None, 3, 4])
    state = {'floor': None}

    def ask(prompt=''):
        answers.append(prompt)
        state['floor'] = next(plan)
        return ''
    heater = Heater(lambda: state['floor'])
    monkeypatch.setattr(C, 'open_source', lambda spec: heater)
    out = str(tmp_path / 'p')
    assert C.main(['D_tower', '--floors-by-heat', '--thermal-serial', '/dev/ttyACM0', '--frames', '3',
                   '--mission', mission, '--out', out], ask=ask) == 0
    assert points(mission)['D_tower']['params']['building_rows'] == [5, 56]
    assert len(answers) == 6 and heater.closed and heater.reads == 1 + 6 * 3      # one first: does the module answer
    text = capsys.readouterr().out
    for line in ('按遥控 A（1 楼）', '按遥控 D（4 楼）', '最热的还在 1 楼的位置', '没找到热点', '再等一会儿'):
        assert line in text, line
    saved = sorted(f for f in os.listdir(out) if f.endswith('.npy'))
    assert len(saved) == 4 and saved[0].startswith('calib_D_tower_floor1_')
    assert 'calibrate.py D_tower --floors-by-heat --image' in text                      # how to run it again on them
    # q gives up: nothing written
    plan, state['floor'] = iter([1]), None
    with pytest.raises(SystemExit, match='没有写 building_rows'):
        C.main(['D_tower', '--floors-by-heat', '--thermal-serial', '/dev/ttyACM0', '--mission', mission, '--out', out],
               ask=lambda prompt='': 'q')
    with pytest.raises(SystemExit, match='thermal'):                                      # fire_A has no thermal task
        C.main(['fire_A', '--floors-by-heat', '--image', str(tmp_path / 'floor1.npy'), '--mission', mission])


def fake_mono(monkeypatch, opened=True):
    """MonoCamera on the fake UVC capture of test_mono; returns the captures handed out."""
    import test_mono
    from sc_finals.backends import mono
    clock, made = test_mono.Clock(), []

    def capture(device, api):
        made.append(test_mono.FakeCapture(clock, opened=opened))
        return made[-1]

    class Fake(MonoCamera):
        def __init__(self, device, *args, **kw):
            super().__init__(device, *args, capture=capture, clock=clock, **kw)
    monkeypatch.setattr(mono, 'MonoCamera', Fake)
    monkeypatch.setattr(C.time, 'sleep', lambda s: None)
    return made


def test_camera_choice_and_a_mono_picture(tmp_path, mission, monkeypatch, capsys):
    made = fake_mono(monkeypatch)
    out = str(tmp_path / 'p')
    assert C.main(['car_1', '--mono-device', '/dev/video4', '--mono-width', '1920', '--mono-height', '1080',
                   '--mono-controls', 'auto_wb=0,wb_temperature=4600', '--set', 'plate_xy=0.5,0.6',
                   '--mission', mission, '--out', out]) == 0
    assert '注意：car_1 用的是 dabai 相机' in capsys.readouterr().out          # marked on the mono, station on the Dabai
    assert made[0].calls[:3] == [('fourcc', cv2.VideoWriter_fourcc(*'MJPG')), ('width', 1920), ('height', 1080)]
    assert ('wb_temperature', 4600.0) in made[0].calls
    img = cv2.imdecode(np.fromfile(os.path.join(out, os.listdir(out)[0]), np.uint8), cv2.IMREAD_COLOR)
    assert img is not None
    assert C.main(['car_1', '--mono-device', '/dev/video4', '--set', 'camera=mono', '--set', 'plate_xy=0.5,0.6',
                   '--mission', mission, '--out', out]) == 0
    assert points(mission)['car_1']['params'] == {'slot': 1, 'plate_xy': [0.5, 0.6], 'camera': 'mono'}
    assert '注意' not in capsys.readouterr().out
    from sc_finals.plan import load
    assert load(mission).points['car_1'].params['camera'] == 'mono'
    with pytest.raises(ValueError):
        C.parse_value('camera', 'usb')


def test_mono_gauge_frames_and_a_missing_mono(tmp_path, mission, monkeypatch):
    made = fake_mono(monkeypatch)
    pictures = []
    monkeypatch.setattr('sc_finals.vision.gauge_calib.measure_many', lambda images: pictures.extend(images))
    with pytest.raises(SystemExit, match='could not be measured'):
        C.main(['gauge', '--mono-device', '/dev/video4', '--frames', '3', '--mission', mission])
    assert len(pictures) == 3 and len(made) == 1 and made[0].released            # one camera for all frames
    fake_mono(monkeypatch, opened=False)
    with pytest.raises(SystemExit, match='no frame from the mono camera'):
        C.main(['car_1', '--mono-device', '/dev/video9', '--mark', 'plate_xy', '--mission', mission])
    with pytest.raises(SystemExit, match='unknown mono control'):
        C.main(['car_1', '--mono-device', '/dev/video4', '--mono-controls', 'brigtness=3', '--mark', 'plate_xy',
                '--mission', mission])


def test_a_point_without_such_a_key(tmp_path, mission):
    with pytest.raises(SystemExit):
        C.main(['nowhere', '--set', 'roi=0,0,1,1', '--mission', mission])
    with pytest.raises(SystemExit):
        C.main(['D_tower', '--mark', 'building_rows', '--mission', mission])          # no picture to mark on


def test_gauge_scale_tables(tmp_path, mission):
    import synth_gauge
    from sc_finals import tasks as T
    from sc_finals.types import Frame, Point
    rng = np.random.default_rng(12)
    files = []
    for k in range(3):
        img, _ = synth_gauge.render(float(rng.uniform(-20, 40)), float(rng.uniform(10, 90)), rng)
        files.append(str(tmp_path / ('g%d.png' % k)))
        cv2.imencode('.png', img)[1].tofile(files[-1])
    assert C.main(['gauge', '--image', files[0], '--more', files[1], '--more', files[2], '--mission', mission]) == 0
    scale = os.path.join(os.path.dirname(mission), 'gauge_scale.json')
    assert os.path.isfile(scale) and points(mission)['station_room']['params']['gauge_scale'] == 'gauge_scale.json'
    img, _ = synth_gauge.render(26.0, 54.0, rng)
    p = Point('station_room', 'station', (0, 0, 0), ['gauge'], {'gauge_scale': scale})
    r = T.run('gauge', [Frame(img, 0, 'color')] * 3, p)
    assert abs(r.facts['temperature'] - 26) <= 1 and abs(r.facts['humidity'] - 54) <= 2, r.facts


def test_second_place_of_the_sign(tmp_path, mission, monkeypatch):
    """The lane at the sign's second place is marked on a picture taken turned to yaw_2 (--mark ahead_x_2); yaw_2 is
    given with --set. Marking the junction without --mark asks only for the first place."""
    asked = []
    monkeypatch.setattr(C, 'mark_points', lambda view, prompt, n: asked.append(prompt) or [(0.6, 0.5), (0.2, 0.5)])
    monkeypatch.setattr(C.cv2, 'destroyAllWindows', lambda: None)
    out = str(tmp_path / 'p')
    assert C.main(['junction', '--image', photo(tmp_path), '--mark', 'ahead_x_2', '--set', 'yaw_2=0.05',
                   '--mission', mission, '--out', out]) == 0
    p = points(mission)['junction']['params']
    assert p['ahead_x_2'] == [0.2, 0.6] and p['yaw_2'] == 0.05 and p['ahead_x'] == [0.25, 0.75]
    assert len(asked) == 1 and 'second place' in asked[0]
    asked.clear()
    assert C.main(['junction', '--image', photo(tmp_path), '--mission', mission, '--out', out]) == 0
    assert len(asked) == 1 and 'first place' in asked[0] and points(mission)['junction']['params']['ahead_x'] == [0.2, 0.6]
    from sc_finals.plan import load
    assert load(mission).points['junction'].params['yaw_2'] == 0.05


def test_names_values():
    """params names {fire point: [x1, y1, x2, y2]}: --set as 'fire_A:x1,y1,x2,y2;fire_C:...' or JSON."""
    want = {'fire_A': [0.26, 0.25, 0.34, 0.44], 'fire_C': [0.46, 0.22, 0.54, 0.43]}
    assert C.parse_value('names', 'fire_A:0.26,0.25,0.34,0.44; fire_C:0.46,0.22,0.54,0.43') == want
    assert C.parse_value('names', '{"fire_A": [0.26, 0.25, 0.34, 0.44], "fire_C": [0.46, 0.22, 0.54, 0.43]}') == want
    assert C.check('names', {'fire_B': [0.123456, 0, 1, 1]}) == {'fire_B': [0.1235, 0.0, 1.0, 1.0]}
    for bad in ('0.26,0.25,0.34,0.44', 'fire_A:0.3,0.25,0.2,0.44', 'fire_A:0.1,0.2', 'fire_A:0,0,1.5,1', '', '{}'):
        with pytest.raises(ValueError):
            C.parse_value('names', bad)


def test_set_names_writes_that_line(tmp_path, mission):
    with open(mission, encoding='utf-8') as f:
        before = f.read()
    assert C.main(['B_street_w', '--mark', 'names', '--set', 'names=fire_A:0.26,0.25,0.34,0.44;fire_C:0.46,0.22,0.54,0.43',
                   '--mission', mission, '--out', str(tmp_path / 'p')]) == 0
    with open(mission, encoding='utf-8') as f:
        after = f.read()
    changed = [(a, b) for a, b in zip(before.splitlines(), after.splitlines()) if a != b]
    assert len(changed) == 1 and changed[0][1].lstrip().startswith('B_street_w:')
    from sc_finals.plan import load
    m = load(mission)
    assert m.points['B_street_w'].params['names'] == {'fire_A': [0.26, 0.25, 0.34, 0.44], 'fire_C': [0.46, 0.22, 0.54, 0.43]}
    assert m.points['B_street_w'].params['roi'] == [0.0, 0.35, 1.0, 1.0]                  # the rest of its params kept
    for bad in ('names=fire_X:0,0,1,1', 'names=bins:0,0,1,1'):                            # not a fire station
        with pytest.raises(SystemExit):
            C.main(['B_street_w', '--mark', 'names', '--set', bad, '--mission', mission])


def test_marking_the_names(tmp_path, mission, monkeypatch):
    """--mark names: one rectangle per building whose name is read here (those in params names, else every fire
    station); a building skipped (Esc) keeps its old box, or is left out."""
    asked = []
    boxes = iter([None, [0.7, 0.1, 0.9, 0.45]])
    monkeypatch.setattr(C, 'mark_rect', lambda view, prompt: asked.append(prompt) or next(boxes))
    monkeypatch.setattr(C.cv2, 'destroyAllWindows', lambda: None)
    out = str(tmp_path / 'p')
    assert C.main(['B_street_w', '--image', photo(tmp_path), '--mark', 'names', '--mission', mission, '--out', out]) == 0
    assert len(asked) == 2 and 'fire_A' in asked[0] and 'fire_C' in asked[1]
    assert points(mission)['B_street_w']['params']['names'] == {'fire_A': [0.08, 0.06, 0.28, 0.4], 'fire_C': [0.7, 0.1, 0.9, 0.45]}
    asked.clear()
    boxes = iter([None, [0.4, 0.0, 0.6, 0.5], None])
    assert C.main(['light_2', '--image', photo(tmp_path), '--mark', 'names', '--mission', mission, '--out', out]) == 0
    assert [a.split()[0] for a in asked] == ['names:'] * 3
    assert ['fire_A' in asked[0], 'fire_B' in asked[1], 'fire_C' in asked[2]] == [True] * 3
    from sc_finals.plan import load
    assert load(mission).points['light_2'].params['names'] == {'fire_B': [0.4, 0.0, 0.6, 0.5]}
    asked.clear()
    boxes = iter([None, None, None])
    assert C.main(['A_street', '--image', photo(tmp_path), '--mark', 'names', '--mission', mission, '--out', out]) == 0
    assert 'names' not in points(mission)['A_street'].get('params', {})                   # all skipped: nothing written


def test_names_on_the_preview():
    img = np.full((100, 200, 3), 90, np.uint8)
    view = C.preview('color', img, {'names': {'fire_A': [0.1, 0.2, 0.4, 0.8]}})
    assert (view != 90).any(axis=2)[20, 20:80].any()                                       # the box's top edge drawn
