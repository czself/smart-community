"""Station calibration: mark the image areas a station's tasks need and write them into config/mission.yaml
(only that point's params change; comments and everything else stay as they are). Each run saves a preview.

  calibrate.py POINT SOURCE [--set KEY=VALUE ...] [--mark KEY,KEY] [--mission FILE] [--out DIR] [--dry-run]
  calibrate.py gauge SOURCE [--frames 5] [--scale gauge_scale.json]

SOURCE: --image FILE (a photo or a saved frame; .npy = a thermal frame: temperatures (rows, cols) or a raw P2 Pro
frame), --topic TOPIC (one frame of a ROS camera, e.g. /camera/color/image_raw), --thermal-device /dev/videoN (the
P2 Pro), --thermal-serial /dev/ttyACM0 (the LSM8062 on its USB serial port), --thermal-topic TOPIC
(32FC1 temperatures or raw P2 Pro frames on ROS, the fake car's /fake/thermal), --mono-device /dev/videoN (the team's
mono camera JR DF500, read as the finals node reads it: --mono-width / --mono-height, default 1280 x 720, and
--mono-controls as the launch file's mono_controls). Mark a station on the camera it uses (params camera: mono
-> --mono-device, else the Dabai's --topic); --set camera=mono|dabai switches it. Values on the command line (--set)
are fractions of the colour image, except building_rows (rows of the thermal picture, 62 high on the LSM8062):
  --set roi=0.1,0.4,0.9,1.0        people / fire / bikes: area (x1, y1, x2, y2); people & bikes: foot points in it
  --set min_height=0.12             people: smallest figure, of the image height (bikes: bikes_min_height)
  --set plate_xy=0.52,0.61          plate: where the plate is (centre)
  --set ahead_x=0.3,0.7             no-entry sign: the lane where it would stand at its first place, of the width
  --set ahead_x_2=0.2,0.6           the same at its second place, the car turned to yaw_2 (take that picture turned)
  --set yaw_2=0.0                   no-entry sign: which way to turn to see the second place (radians, map frame, as
                                    record_points.py prints it)
  --set building_rows=6,56          thermal: top and bottom row of the D tower (not visible on the LSM8062:
                                    --floors-by-heat, below)
  --set "bins=0,0.45,0.25,1;0.25,0.45,0.5,1;0.5,0.45,0.75,1;0.75,0.45,1,1"
                                    garbage: the places of the (up to 4) bins, left to right; which bin stands where
                                    is told by its colour every round (the order is random), so no bin names
  --set "names=fire_A:0.20,0.18,0.40,0.46;fire_C:0.42,0.15,0.60,0.45"
                                    the roof plates of these fire stations' buildings are read at this point (a station
                                    or a light): each building's box in this point's picture, its plate near the top;
                                    --mark names drags them one by one (those already in names, else every fire station)
Without --set the keys of the point's tasks are marked with the mouse in an OpenCV window (works over
NoMachine): rectangles by dragging (Enter/Space accepts, c cancels), points and rows by clicking (Enter
accepts, Backspace takes the last click back, Esc skips the key). --mark picks the keys to mark.
gauge: measures the tick tables of the thermo-hygrometer (vision/gauge_calib.py, median over --frames
frames or every --image), writes config/<--scale> and sets params gauge_scale of the gauge point.

  calibrate.py D_tower --floors-by-heat --thermal-serial /dev/serial/by-id/usb-Nuvoton_USB_Virtual_COM-if00
  calibrate.py D_tower --floors-by-heat --image floor1.npy --more floor2.npy --more floor3.npy --more floor4.npy

--floors-by-heat: building_rows from the floors heated one after the other, for a thermal picture in which the tower
itself does not show (the LSM8062's 80 x 62: the tower is no warmer than the room). The car stands at the point; it
asks for the remote's A (floor 1), Enter after about a minute, then B, C, D (training 11-09: A..D heat the middle
column of floors 1..4). Per floor the median of --frames frames, its hottest spot as the station finds it
(tasks.thermal_spots: the point's hot_delta and hot_min_area); a spot on an earlier floor's row (still warm after
the switch) or no spot: wait and Enter again. The floors are taken as evenly spaced (vision/thermal.rows_from_floors);
written only when each floor's spot comes back on its own floor (floor_of). Prints each floor's row and peak (for
hot_delta), saves the frames (.npy, to run it again on them with --image / --more, floor 1 first) and a preview.

  calibrate.py D_tower --thermal-map --topic /camera/color/image_raw
               --thermal-serial /dev/serial/by-id/usb-Nuvoton_USB_Virtual_COM-if00 --mission config/mission_school_lanes.yaml
  calibrate.py D_tower --thermal-map --image colour.jpg --more thermal0.npy --more thermal1.npy --more thermal2.npy

--thermal-map: whether the D tower's floors, found by its windows in the colour picture and carried into the thermal
one (vision/thermal.py THERMAL_MAP; the point's params thermal_map when it has one), still hold the heaters, for the
infrared module knocked or moved (11-20 19:53: two floors off). The car stands at the point with every floor heated
at once (about a minute after switching them on); finals_node must not run (it holds the module's serial port). One
colour picture and --frames thermal frames (their median); the heaters are searched for over the whole height of the
thermal picture and 6 columns either side of the tower, all floors' together, one floor apart, in one column. It
prints each floor's heater against the floor's middle and whether the car's front shows (front_pixels: the module's
higher resting place is THERMAL_MAP's 'raised' rows lower and needs no correction). Within MAP_OK nothing changes;
else the corrected map (its rows moved, its columns too past 2 columns; 'raised' kept) is written as the point's
params thermal_map, but only when the thermal task with it then says every floor. Saves the pictures (to run it again
on them with --image, the colour one, and --more, each thermal frame) and a preview (white: the floors as they were;
green: corrected; yellow: the heaters).
"""
import argparse
import datetime
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, 'src'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sc_finals.yaml_params import set_params  # noqa: E402

MISSION = os.path.join(PKG, 'config', 'mission.yaml')
BINS = ('other', 'recyclable', 'kitchen', 'hazardous')
KEYS = {'garbage': ['bins'], 'fire': ['roi'], 'people': ['roi', 'min_height'], 'bikes': ['roi', 'bikes_min_height'],
        'plate': ['plate_xy'], 'thermal': ['building_rows'], 'noentry': ['ahead_x']}
# the no-entry sign's second place: ahead_x_2 on a picture taken turned to yaw_2 (--mark ahead_x_2), yaw_2 with --set;
# names: the buildings whose roof plates are read at this point (--mark names), at any station or light
EXTRA_KEYS = ('ahead_x_2', 'yaw_2', 'names')
THERMAL_KEYS = ('building_rows',)
CAMERAS = ('dabai', 'mono')                               # params camera (sc_finals.plan.CAMERAS)
REMOTE = 'ABCD'                                           # the D tower's remote: A..D heat floors 1..4
SAME_ROW = 1.5                                            # rows: a hot spot this close to an earlier floor's is that floor
MAP_OK = (0.3, 2.0)       # --thermal-map: heaters this close to their floors' middles (floors) and the tower's middle
                          # column (columns) need no correction (the 13 rounds the map was fitted on: 0.3 floor, 1 column)


# ------------------------------------------------------------------ values
def parse_value(key, text):
    """--set value: JSON, 'x1,y1,x2,y2;...' for bins (the old 'name:x1,y1,x2,y2;...' too), a comma list or one number."""
    text = text.strip()
    if key == 'camera':
        return check(key, text)
    if key == 'names' and not text.startswith('{'):
        out = {}
        for part in filter(None, (p.strip() for p in text.split(';'))):
            name, sep, nums = part.partition(':')
            if not sep or not name.strip():
                raise ValueError('names: fire_A:x1,y1,x2,y2;fire_C:... expected')
            out[name.strip()] = [float(v) for v in nums.split(',')]
        return check(key, out)
    if key == 'bins' and not text.startswith('['):
        out = []
        for part in filter(None, (p.strip() for p in text.split(';'))):
            name, nums = part.split(':', 1) if ':' in part else (None, part)
            box = [float(v) for v in nums.split(',')]
            out.append(box if name is None else [name.strip(), box])
        return check(key, out)
    try:
        value = json.loads(text)
    except ValueError:
        value = [float(v) for v in text.split(',')] if ',' in text else float(text)
    return check(key, value)


def _fractions(v, n, label):
    if not isinstance(v, (list, tuple)) or len(v) != n or not all(isinstance(x, (int, float)) for x in v):
        raise ValueError('%s: %d numbers expected' % (label, n))
    v = [round(float(x), 4) for x in v]
    if not all(0.0 <= x <= 1.0 for x in v):
        raise ValueError('%s: fractions of the image (0..1) expected' % label)
    return v


def _box(v, label):
    v = _fractions(v, 4, label)
    if v[2] <= v[0] or v[3] <= v[1]:
        raise ValueError('%s: x2 > x1 and y2 > y1 expected' % label)
    return v


def check(key, value):
    """The value in the form mission.yaml keeps; ValueError when it does not fit the key."""
    if key == 'roi':
        return _box(value, key)
    if key == 'camera':
        if value not in CAMERAS:
            raise ValueError('camera: one of %s expected' % ', '.join(CAMERAS))
        return value
    if key in ('min_height', 'bikes_min_height'):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
            raise ValueError('%s: a fraction of the image height (0..1) expected' % key)
        return round(float(value), 4)
    if key == 'plate_xy':
        return _fractions(value, 2, key)
    if key in ('ahead_x', 'ahead_x_2'):
        v = _fractions(value, 2, key)
        if v[1] <= v[0]:
            raise ValueError('%s: left < right expected' % key)
        return v
    if key == 'yaw_2':
        if isinstance(value, bool) or not isinstance(value, (int, float)) or abs(value) > 3.1416:
            raise ValueError('yaw_2: one angle in radians (-pi..pi) expected')
        return round(float(value), 4)
    if key == 'building_rows':
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError('building_rows: two rows expected')
        top, bottom = (int(round(float(x))) for x in value)
        if not -4096 <= top < bottom <= 4096:           # may reach out of the picture (--floors-by-heat)
            raise ValueError('building_rows: top < bottom (rows of the thermal picture) expected')
        return [top, bottom]
    if key == 'names':                                  # which fire points is checked against the mission on writing
        if not isinstance(value, dict) or not value or not all(isinstance(k, str) and k for k in value):
            raise ValueError('names: {fire point: [x1, y1, x2, y2], ...} expected')
        return {k: _box(v, 'names ' + k) for k, v in value.items()}
    if key == 'bins':                                   # the places only; the old [bin, box] entries lose the name
        if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 4:
            raise ValueError('bins: [[x1, y1, x2, y2], ...] for 1 to 4 bins expected')
        out = []
        for k, item in enumerate(value, 1):
            if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str):
                if item[0] not in BINS:
                    raise ValueError('bins: an old [bin, box] entry with bin one of %s expected' % ', '.join(BINS))
                item = item[1]
            out.append(_box(item, 'bins place %d' % k))
        return out
    raise ValueError('unknown key %r (keys: %s)' % (key, ', '.join(sorted({k for v in KEYS.values() for k in v} | set(EXTRA_KEYS)))))


# ------------------------------------------------------------------ frames
def read_image(path):
    """BGR colour image, or ('thermal', temperatures) for a raw P2 Pro frame (.npy)."""
    if path.endswith('.npy'):
        a = np.load(path)
        if a.dtype == np.uint8:                           # a raw P2 Pro frame
            from sc_finals.vision.thermal import parse_p2pro
            return 'thermal', parse_p2pro(a)[1]
        if a.ndim != 2:
            raise SystemExit('%s: a (rows, cols) temperature array or a raw P2 Pro frame expected' % path)
        return 'thermal', a.astype(np.float32)
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit('cannot read %s' % path)
    return 'color', img


def ros_frame(topic, thermal=False, timeout=10.0):
    import rospy
    from sensor_msgs.msg import Image
    if not rospy.core.is_initialized():
        rospy.init_node('sc_calibrate', anonymous=True, disable_signals=True)
    msg = rospy.wait_for_message(topic, Image, timeout=timeout)
    if thermal:
        from sc_finals.backends.thermal_sources import decode_image
        temps = decode_image(msg.height, msg.width, msg.encoding, msg.step, msg.data)
        if temps is None:
            raise SystemExit('%s: not a thermal frame (%dx%d %s)' % (topic, msg.width, msg.height, msg.encoding))
        return 'thermal', temps
    from sc_finals.backends.ros1 import to_bgr
    return 'color', to_bgr(msg)


def open_source(spec):
    """A thermal source of backends/thermal_sources.py ('uvc:/dev/videoN' or 'serial:/dev/tty...')."""
    from sc_finals.backends import thermal_sources
    try:
        return thermal_sources.open_source(spec)
    except RuntimeError as e:
        raise SystemExit(str(e))


def device_frame(spec):
    cam = open_source(spec)
    for _ in range(30):                                   # the camera needs a few seconds after power-up
        try:
            temps = cam.read(fresh=True)
        except RuntimeError as e:                         # the serial module: no pyserial, no device
            raise SystemExit(str(e))
        if temps is not None:
            return 'thermal', temps
        time.sleep(0.3)
    raise SystemExit('no frame from %s' % spec)


def open_mono(a):
    from sc_finals.backends.mono import MonoCamera
    try:
        return MonoCamera(a.mono_device, a.mono_width, a.mono_height, controls=a.mono_controls, give_up=0)
    except ValueError as e:                               # a wrong --mono-controls
        raise SystemExit(str(e))


def mono_frame(a, cam=None):
    """One colour picture of the mono camera (cam: an open one to reuse, for the gauge's frames)."""
    cam = cam or open_mono(a)
    for _ in range(10):                                   # the first frames after opening can fail
        img = cam.read(fresh=True)
        if img is not None:
            return 'color', img
        if cam.cap is None and not cam.open():
            break
        time.sleep(0.3)
    raise SystemExit('no frame from the mono camera %s' % a.mono_device)


def get_frame(a, thermal):
    if a.image:
        return read_image(a.image)
    if thermal and a.thermal_device:
        return device_frame('uvc:' + a.thermal_device)
    if thermal and a.thermal_serial:
        return device_frame('serial:' + a.thermal_serial)
    if thermal and a.thermal_topic:
        return ros_frame(a.thermal_topic, thermal=True)
    if not thermal and a.mono_device:
        return mono_frame(a)
    if a.topic:
        return ros_frame(a.topic)
    raise SystemExit('no picture: give --image, --topic, --mono-device, --thermal-device, --thermal-serial or --thermal-topic')


def display(kind, img):
    """BGR picture to show and draw on (thermal: false colour, about 500 rows high)."""
    if kind == 'thermal':
        from sc_finals.vision.thermal import colorize
        k = max(1, int(round(500 / img.shape[0])))
        return cv2.resize(colorize(img), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST), float(k)
    return img.copy(), 1.0


def preview(kind, img, params):
    """The picture with every calibrated area of the point drawn on it."""
    view, k = display(kind, img)
    H, W = view.shape[:2]
    green, yellow, cyan = (40, 220, 40), (0, 220, 255), (255, 200, 0)

    def rect(box, colour, label):
        x1, y1, x2, y2 = int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)
        cv2.rectangle(view, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(view, label, (x1 + 3, max(14, y1 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
    if kind == 'thermal':
        if params.get('building_rows'):
            for r in params['building_rows']:
                cv2.line(view, (0, int(r * k)), (W, int(r * k)), cyan, 2)
            floors = int(params.get('floors', 4))
            top, bottom = params['building_rows']
            for f in range(1, floors):
                y = int((bottom - (bottom - top) * f / floors) * k)
                cv2.line(view, (0, y), (W, y), yellow, 1)
        return view
    if params.get('roi'):
        rect(params['roi'], green, 'roi')
    for k, box in enumerate(params.get('bins', []), 1):
        rect(box[1] if isinstance(box[0], str) else box, yellow, 'bin %d' % k)
    for fire, box in (params.get('names') or {}).items():
        rect(box, (255, 0, 255), 'name ' + fire)
    if params.get('plate_xy'):
        x, y = params['plate_xy']
        cv2.drawMarker(view, (int(x * W), int(y * H)), cyan, cv2.MARKER_CROSS, 30, 2)
    for key, colour in (('ahead_x', cyan), ('ahead_x_2', yellow)):
        for x in params.get(key) or ():
            cv2.line(view, (int(x * W), 0), (int(x * W), H), colour, 2)
    for key in ('min_height', 'bikes_min_height'):
        if params.get(key):
            h = int(params[key] * H)
            x = 20 if key == 'min_height' else 50
            cv2.line(view, (x, H - 20 - h), (x, H - 20), green, 4)
            cv2.putText(view, key, (x + 6, H - 24 - h), cv2.FONT_HERSHEY_SIMPLEX, 0.5, green, 1)
    return view


# ------------------------------------------------------------------ marking with the mouse
WINDOW = 'calibrate'


def _fit(view, max_w=1280, max_h=760):
    k = min(1.0, max_w / view.shape[1], max_h / view.shape[0])
    return (cv2.resize(view, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else view.copy()), k


def mark_rect(view, prompt):
    """One rectangle dragged in the window: (x1, y1, x2, y2) as fractions, or None."""
    shown, k = _fit(view)
    cv2.putText(shown, prompt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    x, y, w, h = cv2.selectROI(WINDOW, shown, showCrosshair=True, fromCenter=False)
    if w <= 0 or h <= 0:
        return None
    H, W = shown.shape[:2]
    return [x / W, y / H, (x + w) / W, (y + h) / H]


def mark_points(view, prompt, n):
    """n clicks: [(x, y) fractions], or None (Esc)."""
    shown, k = _fit(view)
    H, W = shown.shape[:2]
    clicks = []

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < n:
            clicks.append((x, y))
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        frame = shown.copy()
        cv2.putText(frame, '%s (%d/%d) Enter=ok Backspace=undo Esc=skip' % (prompt, len(clicks), n), (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        for c in clicks:
            cv2.drawMarker(frame, c, (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            return None
        if key == 8 and clicks:
            clicks.pop()
        if key in (13, 10, 32) and len(clicks) == n:
            return [(x / W, y / H) for x, y in clicks]


def mark(key, kind, img, params, fires=()):
    """Value of one key marked in the window (None: skipped). fires: the fire stations whose building boxes names
    asks for."""
    view = preview(kind, img, params)
    if key == 'names':                                  # one box per building; a skipped one keeps its old box
        out = dict(params.get('names') or {})
        for k, fire in enumerate(fires, 1):
            box = mark_rect(preview(kind, img, dict(params, names=out)),
                            'names: %d of %d, %s: drag its building (the name plate near the top)' % (k, len(fires), fire))
            if box is not None:
                out[fire] = box
        return out or None
    if key == 'roi':
        return mark_rect(view, 'roi: drag the area (people/bikes: where their feet stand)')
    if key == 'bins':                                   # the places, left to right: any bin may stand in any of them
        out, n = [], len(params.get('bins', [])) or 4
        for k in range(1, n + 1):
            box = mark_rect(preview(kind, img, dict(params, bins=out)), 'bin place %d of %d, left to right: drag its area' % (k, n))
            if box is None:
                return None
            out.append(box)
        return out
    if key in ('min_height', 'bikes_min_height'):
        pts = mark_points(view, '%s: click top and bottom of the smallest one' % key, 2)
        return None if pts is None else abs(pts[1][1] - pts[0][1])
    if key == 'plate_xy':
        pts = mark_points(view, 'plate_xy: click the plate centre', 1)
        return None if pts is None else list(pts[0])
    if key in ('ahead_x', 'ahead_x_2'):
        where = 'first place (looking ahead)' if key == 'ahead_x' else 'second place (car turned to yaw_2)'
        pts = mark_points(view, '%s: click left and right edge of the lane at the sign, %s' % (key, where), 2)
        return None if pts is None else sorted(p[0] for p in pts)
    if key == 'building_rows':
        pts = mark_points(view, 'building_rows: click top and bottom of the D tower', 2)
        return None if pts is None else sorted(p[1] * img.shape[0] for p in pts)
    raise ValueError(key)


# ------------------------------------------------------------------ commands
def point_line(text, name):
    return next((l for l in text.splitlines() if l.lstrip().startswith(name + ':')), '')


def save_preview(out_dir, name, kind, img, params):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'calib_%s_%s.jpg' % (name, datetime.datetime.now().strftime('%Y%m%d-%H%M%S')))
    ok, buf = cv2.imencode('.jpg', preview(kind, img, params))
    if ok:
        buf.tofile(path)
    return path


def calibrate_point(a, mission):
    import yaml
    with open(a.mission, encoding='utf-8') as f:
        text = f.read()
    stations = yaml.safe_load(text).get('points', {})
    point = stations.get(a.point)
    if point is None:
        raise SystemExit('no point %s in %s' % (a.point, a.mission))
    params = dict(point.get('params') or {})
    fire_points = [n for n, p in stations.items() if p.get('kind') == 'station' and 'fire' in (p.get('tasks') or [])]
    keys = [k for t in point.get('tasks', []) for k in KEYS.get(t, [])]
    keys = list(dict.fromkeys(keys))
    updates = {}
    for item in a.set:
        key, _, value = item.partition('=')
        updates[key.strip()] = parse_value(key.strip(), value)
    todo = [k for k in (a.mark.split(',') if a.mark else keys) if k and k not in updates]
    frames = {}
    for kind in ('thermal' if k in THERMAL_KEYS else 'color' for k in set(todo) | set(updates) or set(keys)):
        if kind not in frames and (a.image or a.topic or a.mono_device or a.thermal_device or a.thermal_topic or a.thermal_serial):
            got = get_frame(a, kind == 'thermal')
            frames[got[0]] = got[1]
    camera = updates.get('camera', params.get('camera', 'dabai'))
    source = 'mono' if a.mono_device else 'dabai' if a.topic else None
    if 'color' in frames and not a.image and source != camera:
        print('注意：%s 用的是 %s 相机（params camera），这张图来自 %s：区域要在那站自己的相机画面上标%s' % (
            a.point, camera, source, '（--set camera=%s 可改用 %s）' % (source, source)))
    for key in todo:
        kind = 'thermal' if key in THERMAL_KEYS else 'color'
        if kind not in frames:
            raise SystemExit('%s needs a %s picture' % (key, '红外' if kind == 'thermal' else '彩色'))
        value = mark(key, kind, frames[kind], dict(params, **updates), list(params.get('names') or fire_points))
        if value is not None:
            updates[key] = check(key, value)
    wrong = [n for n in updates.get('names', {}) if n not in fire_points]
    if wrong:
        raise SystemExit('names: %s not a fire station of %s (fire stations: %s)' % (
            ', '.join(wrong), a.mission, ', '.join(fire_points)))
    if todo:                                            # windows were opened only to mark something
        cv2.destroyAllWindows()
    if not updates:
        print('nothing changed')
        return 0
    params.update(updates)
    new = set_params(text, a.point, updates)
    print('old: ' + point_line(text, a.point).strip())
    print('new: ' + point_line(new, a.point).strip())
    if not a.dry_run and new != text:
        with open(a.mission, 'w', encoding='utf-8', newline='') as f:
            f.write(new)
        print('written to %s' % a.mission)
    for kind, img in frames.items():
        print('preview: %s' % save_preview(a.out, a.point, kind, img, params))
    if not frames:
        print('no picture given: no preview')
    return 0


def calibrate_gauge(a):
    import yaml
    from sc_finals.vision.gauge_calib import measure_many
    if a.image:
        images = [read_image(p)[1] for p in [a.image] + a.more]
    elif a.mono_device:
        cam = open_mono(a)
        images = [mono_frame(a, cam)[1] for _ in range(a.frames)]
        cam.close()
    elif a.topic:
        images = [ros_frame(a.topic)[1] for _ in range(a.frames)]
    else:
        raise SystemExit('gauge: give --image FILE [--more FILE ...], --mono-device DEVICE or --topic TOPIC')
    fit = measure_many(images)
    if fit is None:
        raise SystemExit('the dial could not be measured on enough of the %d pictures' % len(images))
    note = {'date': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), 'pictures': len(images),
            'temperature': list(fit.temperature), 'humidity': list(fit.humidity), 'roll': fit.roll,
            'majors': fit.majors, 'residual': fit.residual, 'ring': {k: list(v) if isinstance(v, tuple) else v
                                                                    for k, v in fit.ring.items()}}
    path = os.path.join(os.path.dirname(os.path.abspath(a.mission)), a.scale)
    if not a.dry_run:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(note, f, indent=1)
    print('long ticks found: %s, rms %s; tables -> %s' % (fit.majors, {k: round(v, 2) for k, v in fit.residual.items()}, path))
    with open(a.mission, encoding='utf-8') as f:
        text = f.read()
    points = yaml.safe_load(text).get('points', {})
    name = a.point or next((n for n, p in points.items() if 'gauge' in p.get('tasks', [])), None)
    if name:
        new = set_params(text, name, {'gauge_scale': a.scale})
        if not a.dry_run and new != text:
            with open(a.mission, 'w', encoding='utf-8', newline='') as f:
                f.write(new)
        print('%s: params gauge_scale = %s' % (name, a.scale))
    return 0


# ------------------------------------------------------------------ the D tower's rows from its floors heated in turn
class TopicThermal:
    """Thermal frames of a ROS topic one by one (--thermal-topic), as a thermal source."""

    def __init__(self, topic):
        self.topic = topic

    def read(self, fresh=False):
        return ros_frame(self.topic, thermal=True)[1]

    def close(self):
        pass


def open_thermal(a):
    if a.thermal_serial:
        return open_source('serial:' + a.thermal_serial)
    if a.thermal_device:
        return open_source('uvc:' + a.thermal_device)
    if a.thermal_topic:
        return TopicThermal(a.thermal_topic)
    raise SystemExit('--floors-by-heat: give --thermal-serial, --thermal-device or --thermal-topic (on the car), '
                     'or --image with --more (saved frames, floor 1 first)')


def read_temps(src, n, tries=30):
    """The pixel-by-pixel median of n frames of an open thermal source (frames may be missing just after power-up)."""
    frames = []
    for _ in range(n + tries):
        try:
            temps = src.read(fresh=True)
        except RuntimeError as e:                         # the serial module: no pyserial, no device
            raise SystemExit(str(e))
        if temps is None:
            time.sleep(0.3)
            continue
        frames.append(np.asarray(temps, np.float32))
        if len(frames) == n:
            return np.median(np.stack(frames), axis=0).astype(np.float32)
    raise SystemExit('红外读不到画面（试了 %d 次，读到 %d 帧）' % (n + tries, len(frames)))


def floor_name(k):
    return '%d 楼（遥控 %s）' % (k, REMOTE[k - 1]) if k <= len(REMOTE) else '%d 楼' % k


def floor_reading(temps, params, found):
    """(hottest spot, the picture's median, problem) of one floor's picture: problem None, ('none',) when there is no
    hot spot, ('same', j, row) when it lies on floor j's row (j counted from 1)."""
    from sc_finals.tasks import thermal_spots
    spots = thermal_spots(temps, params)
    median = float(np.nanmedian(temps))
    if not spots:
        return None, median, ('none',)
    row = spots[0].centroid[1]
    for j, (spot, _, _) in enumerate(found, 1):
        if abs(row - spot.centroid[1]) < SAME_ROW:
            return spots[0], median, ('same', j, row)
    return spots[0], median, None


def heat_preview(found, params):
    """The floors' pictures (the hottest of them pixel by pixel) with the rows, the floor lines and every floor's spot."""
    temps = np.max(np.stack([t for _, _, t in found]), axis=0)
    view = preview('thermal', temps, params)
    k = view.shape[0] / temps.shape[0]
    white = (255, 255, 255)
    for n, (spot, _, _) in enumerate(found, 1):
        x, y = int(spot.centroid[0] * k), int(spot.centroid[1] * k)
        cv2.circle(view, (x, y), max(8, int(2 * k)), white, 2)
        cv2.putText(view, str(n), (x + max(10, int(2 * k)) + 2, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, white, 2)
    return view


def floors_by_heat(a, ask=input):
    """building_rows of a thermal point from its floors heated one after the other (module docstring)."""
    import yaml
    from sc_finals.tasks import thermal_settings
    from sc_finals.vision.thermal import rows_from_floors
    with open(a.mission, encoding='utf-8') as f:
        text = f.read()
    point = yaml.safe_load(text).get('points', {}).get(a.point)
    if point is None:
        raise SystemExit('no point %s in %s' % (a.point, a.mission))
    if 'thermal' not in point.get('tasks', []):
        raise SystemExit('%s has no thermal task: --floors-by-heat is for the D tower' % a.point)
    params = dict(point.get('params') or {})
    n = int(params.get('floors', 4))
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    found, saved = [], []                                 # (spot, median, temps) of floors 1..n; the frames kept

    def report(k, spot, median):
        print('%s：热点在第 %.1f 行、第 %.1f 列，峰值 %.1f ℃，比画面中位 %.1f ℃ 高 %.1f ℃，%d 像素' % (
            floor_name(k), spot.centroid[1], spot.centroid[0], spot.peak_c, median, spot.peak_c - median, spot.area))

    def no_spot(k, temps):
        delta, area = thermal_settings(temps, params)
        return '%d 楼没找到热点（比画面中位高 %g ℃ 以上、至少 %d 像素：站点的 hot_delta、hot_min_area）' % (k, delta, area)

    if a.image:                                           # saved frames, floor 1 first
        paths = [a.image] + a.more
        if len(paths) != n:
            print('%s 有 %d 层：--image 加 --more 要 %d 张红外画面（1 楼的在前），给了 %d 张；没有写 building_rows' % (
                a.point, n, n, len(paths)))
            return 1
        for k, path in enumerate(paths, 1):
            kind, temps = read_image(path)
            if kind != 'thermal':
                raise SystemExit('%s: not a thermal frame (.npy)' % path)
            spot, median, problem = floor_reading(temps, params, found)
            if problem:
                print(no_spot(k, temps) if problem[0] == 'none' else
                      '%d 楼的热点和 %d 楼在同一行（第 %.1f 行）：换层后上一层还热，等它凉了再存这一层的画面' % (k, problem[1], problem[2]))
                print('没有写 building_rows')
                return 1
            found.append((spot, median, temps))
            report(k, spot, median)
    else:                                                 # on the car: the remote heats one floor after the other
        src = open_thermal(a)
        try:
            first = read_temps(src, 1)                    # the module answers before anyone presses the remote
            print('红外：%d × %d 的画面。车停在 %s 的观察位置别动，D 楼整栋要在红外画面里。' % (
                first.shape[1], first.shape[0], a.point))
            os.makedirs(a.out, exist_ok=True)
            for k in range(1, n + 1):
                print('按遥控 %s（%d 楼），等约 1 分钟热起来后按回车（输入 q 放弃）' % (
                    REMOTE[k - 1] if k <= len(REMOTE) else '?', k))
                while True:
                    if ask('> ').strip().lower() == 'q':
                        raise SystemExit('放弃了：没有写 building_rows')
                    temps = read_temps(src, a.frames)
                    spot, median, problem = floor_reading(temps, params, found)
                    if problem is None:
                        break
                    if problem[0] == 'none':
                        print(no_spot(k, temps) + '：可能还没热起来，再等一会儿按回车重读')
                    else:
                        print('最热的还在 %d 楼的位置（第 %.1f 行）：上一层还没凉，再等一会儿按回车重读' % (problem[1], problem[2]))
                found.append((spot, median, temps))
                saved.append(os.path.join(a.out, 'calib_%s_floor%d_%s.npy' % (a.point, k, stamp)))
                np.save(saved[-1], temps)
                report(k, spot, median)
        finally:
            src.close()
        print('这 %d 层的画面存好了，离线重算：python3 tools/calibrate.py %s --floors-by-heat --image %s %s' % (
            n, a.point, saved[0], ' '.join('--more ' + p for p in saved[1:])))
    delta = thermal_settings(found[0][2], params)[0]
    print('各层热点至少比画面中位高 %.1f ℃（站点的 hot_delta 现在是 %g：要比它小，比赛时发热的时间可能比这次短）' % (
        min(spot.peak_c - median for spot, median, _ in found), delta))
    rows = [spot.centroid[1] for spot, _, _ in found]
    try:
        building_rows, floors = rows_from_floors(rows)
    except ValueError:
        print('1 楼的热点要在最下面（行号最大）、%d 楼的在最上面：红外画面可能是倒的，或遥控按错了层' % n if rows[0] <= rows[-1]
              else '热点要一层比一层高（行号一层比一层小）：遥控可能按错了层')
        print('没有写 building_rows')
        print('preview: %s' % save_image(a.out, a.point + '_floors', heat_preview(found, params)))
        return 1
    top, bottom = building_rows
    s = (rows[0] - rows[-1]) / (n - 1)
    print('层高 %.1f 行：building_rows = [%d, %d]（%d 楼热点 %.1f 往上半层，1 楼热点 %.1f 往下半层）' % (
        s, top, bottom, n, rows[-1], rows[0]))
    shown = dict(params, building_rows=building_rows)
    wrong = [(k, r, f) for k, (r, f) in enumerate(zip(rows, floors), 1) if f != k]
    if wrong:
        for k, r, f in wrong:
            print('%d 楼的热点（第 %.1f 行）%s' % (k, r, '落在 %d 楼' % f if f else '落在楼外'))
        print('各层间距不均匀，按层高平分判不对；没有写 building_rows')
        print('preview: %s' % save_image(a.out, a.point + '_floors', heat_preview(found, shown)))
        return 1
    print('核对：%s，%d 层都落回本层' % ('、'.join('%d 楼 → %d' % (k, f) for k, f in enumerate(floors, 1)), n))
    height = found[0][2].shape[0]
    if top < 0 or bottom > height:
        print('注意：楼顶、楼底算到了画面外（第 %d、%d 行，画面 %d 行）：D 楼没全进红外画面，楼层照样能判，但车停偏一点就可能'
              '看不到最上或最下一层的热点，最好调一下 %s 的位姿或红外的朝向再标' % (top, bottom, height, a.point))
    updates = {'building_rows': check('building_rows', building_rows)}
    new = set_params(text, a.point, updates)
    print('old: ' + point_line(text, a.point).strip())
    print('new: ' + point_line(new, a.point).strip())
    if not a.dry_run and new != text:
        with open(a.mission, 'w', encoding='utf-8', newline='') as f:
            f.write(new)
        print('written to %s' % a.mission)
    print('preview: %s' % save_image(a.out, a.point + '_floors', heat_preview(found, shown)))
    return 0


# ------------------------------------------------------------------ THERMAL_MAP from the four floors heated at once
def map_preview(colour, temps, fac, bands, new_bands, run):
    """The colour picture beside the thermal one: the floors as the map in use puts them (white), as the corrected map
    does (green, when there is one), every floor's heater (circles, numbered)."""
    from sc_finals.vision.thermal import side_by_side
    view, kc, kt, x0 = side_by_side(colour, temps)
    x1, x2 = fac.box[0] * kc, fac.box[2] * kc
    for k in range(1, len(fac.rows) + 1):
        y1, y2 = fac.band(k)
        cv2.rectangle(view, (int(x1), int(y1 * kc)), (int(x2), int(y2 * kc)), (255, 255, 255), 1)
    for floors, colour_ in ((bands, (255, 255, 255)), (new_bands or [], (0, 255, 0))):
        for k, (t, b) in enumerate(floors, 1):
            cv2.rectangle(view, (x0, int(t * kt)), (view.shape[1] - 1, int(b * kt)), colour_, 1)
            cv2.putText(view, str(k), (view.shape[1] - 18, int((t + b) / 2 * kt) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        colour_, 1)
    for k, spot in enumerate(run or [], 1):
        x, y = int(x0 + (spot.centroid[0] + 0.5) * kt), int((spot.centroid[1] + 0.5) * kt)
        cv2.circle(view, (x, y), int(1.5 * kt), (0, 255, 255), 2)
        cv2.putText(view, str(k), (x + int(1.6 * kt), y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return view


def thermal_map(a):
    """THERMAL_MAP checked on a look at the D tower with every floor heated; a corrected one written into the point's
    params (thermal_map) when the heaters are off their floors (module docstring)."""
    import yaml
    from sc_finals import tasks as T
    from sc_finals.types import Frame, Point
    from sc_finals.vision import thermal as TH
    with open(a.mission, encoding='utf-8') as f:
        text = f.read()
    point = yaml.safe_load(text).get('points', {}).get(a.point)
    if point is None:
        raise SystemExit('no point %s in %s' % (a.point, a.mission))
    if 'thermal' not in point.get('tasks', []):
        raise SystemExit('%s has no thermal task: --thermal-map is for the D tower' % a.point)
    params = dict(point.get('params') or {})
    n = int(params.get('floors', 4))
    if a.image:                                           # saved pictures: the colour one, then the thermal frames
        kind, colour = read_image(a.image)
        if kind != 'color' or not a.more:
            raise SystemExit('--thermal-map --image: the colour picture, then --more with each thermal frame (.npy)')
        frames = []
        for path in a.more:
            kind, temps = read_image(path)
            if kind != 'thermal':
                raise SystemExit('%s: not a thermal frame (.npy)' % path)
            frames.append(temps)
    else:                                                 # on the car: the Dabai's topic and the module itself
        if not a.topic:
            raise SystemExit('--thermal-map on the car: --topic /camera/color/image_raw and --thermal-serial (the '
                             'module; finals_node must not run, it holds the port), or --image with --more (saved)')
        src = open_thermal(a)
        try:
            frames = [read_temps(src, 1) for _ in range(max(1, a.frames))]
        finally:
            src.close()
        colour = ros_frame(a.topic)[1]
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        os.makedirs(a.out, exist_ok=True)
        saved = [os.path.join(a.out, 'calib_%s_colour_%s.jpg' % (a.point, stamp))]
        cv2.imencode('.jpg', colour, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(saved[0])
        for k, temps in enumerate(frames):
            saved.append(os.path.join(a.out, 'calib_%s_thermal%d_%s.npy' % (a.point, k, stamp)))
            np.save(saved[-1], temps)
        print('这次的画面存好了，离线重算：python3 tools/calibrate.py %s --thermal-map --image %s %s --mission %s' % (
            a.point, saved[0], ' '.join('--more ' + p for p in saved[1:]), a.mission))
    temps = np.median(np.stack([np.asarray(t, np.float32) for t in frames]), axis=0).astype(np.float32)
    fac = TH.facade(colour, n)
    if fac is None:
        print('彩色图上没找到 %s 的 %d 排窗户：车要停在 %s 的观察位置，整栋楼都要在彩色画面里' % (a.point, n, a.point))
        return 1
    tmap = params.get('thermal_map') or TH.THERMAL_MAP
    geo = TH.tower_in_thermal(fac, colour.shape, temps.shape, tmap)
    if geo is None:
        print('红外画面 %d × %d，换算是给 %d × %d 的：没法标' % (temps.shape[1], temps.shape[0], tmap['shape'][1],
                                                     tmap['shape'][0]))
        return 1
    cols, bands = geo
    front, raised = TH.front_pixels(temps), not TH.car_front(temps)
    run, dv, spots = TH.heater_run(temps, cols, bands, delta_c=float(params.get('tower_delta', 4.5)),
                                   min_area=T.thermal_settings(temps, params)[1], reach=6, widen=6, line=2.0)
    print('红外：%d × %d，%d 帧的中值；%s（底部 %d 个热像素）' % (temps.shape[1], temps.shape[0], len(frames),
                                                    '看不见车头' if raised else '看得见车头', front))
    if run is None:
        print('没找到 %d 层一起热的加热片（楼的那几列上的热点：%s）：%d 层都要开着、热起来（约 1 分钟）再标；没有改换算' % (
            n, '、'.join('第 %.1f 行第 %.1f 列 %.1f ℃' % (s.centroid[1], s.centroid[0], s.peak_c)
                        for s in sorted(spots, key=lambda s: s.centroid[1])) or '没有', n))
        print('preview: %s' % save_image(a.out, a.point + '_thermal_map', map_preview(colour, temps, fac, bands, None, None)))
        return 1
    centres = [(t + b) / 2.0 for t, b in bands]           # floor 1 first
    pitch = (centres[0] - centres[-1]) / (n - 1)
    H, W = colour.shape[:2]
    u0, ux, us = tmap['u']
    v0, vy, vs = tmap['v']
    uc = u0 + ux * (fac.box[0] + fac.box[2]) / 2.0 / W + us * fac.spacing / H      # the tower's middle column
    du = float(np.mean([s.centroid[0] for s in run])) - uc
    rise = float(tmap.get('raised', 0.0))
    off = dv - (rise if raised else 0.0)
    for k, (spot, c) in enumerate(zip(run, centres), 1):
        print('%d 楼：加热片在第 %.1f 行、第 %.1f 列，换算的这一层中间是第 %.1f 行（差 %+.1f 行）' % (
            k, spot.centroid[1], spot.centroid[0], c, spot.centroid[1] - c))
    print('平均差 %+.1f 行（%+.2f 层，%s该差 %+.1f 行）、左右差 %+.1f 列（楼的中间一列）' % (
        dv, dv / pitch, '看不见车头：按往上仰的位置' if raised else '看得见车头：', rise if raised else 0.0, du))
    if abs(off) <= MAP_OK[0] * pitch and abs(du) <= MAP_OK[1]:
        print('换算对得上（差 %+.2f 层，%.1f 层以内；左右 %.0f 列以内）：不用改' % (off / pitch, MAP_OK[0], MAP_OK[1]))
        if raised:
            print('注意：模块在往上仰的位置（看不见车头）。代码认得这个位置，但最好扶回看得见车头的位置、拧紧')
        print('preview: %s' % save_image(a.out, a.point + '_thermal_map', map_preview(colour, temps, fac, bands, None, run)))
        return 0
    new = {'shape': [int(v) for v in tmap['shape']], 'u': [u0 + (du if abs(du) > MAP_OK[1] else 0.0), ux, us],
           'v': [v0 + off, vy, vs], 'raised': rise}
    probe = Point(a.point, 'station', (0.0, 0.0, 0.0), ['thermal'], dict(params, thermal_map=new))
    looks = [Frame(colour, 0.0, 'color')] + [Frame(t, 0.1 * (k + 1), 'thermal') for k, t in enumerate(frames[-3:])]
    got = T.run('thermal', looks, probe).facts.get('floor')
    new_bands = TH.tower_in_thermal(fac, colour.shape, temps.shape, new, raised)[1]
    view = map_preview(colour, temps, fac, bands, new_bands, run)
    if got != list(range(1, n + 1)):
        print('改了换算再识别，报的是 %s，不是 1–%d 楼：没有写，看 preview' % (got, n))
        print('preview: %s' % save_image(a.out, a.point + '_thermal_map', view))
        return 1
    print('核对：改了换算以后识别 %d 层都落回本层' % n)
    updates = {'thermal_map': new}
    new_text = set_params(text, a.point, updates)
    print('old: ' + point_line(text, a.point).strip())
    print('new: ' + point_line(new_text, a.point).strip())
    if not a.dry_run and new_text != text:
        with open(a.mission, 'w', encoding='utf-8', newline='') as f:
            f.write(new_text)
        print('written to %s' % a.mission)
    print('preview: %s' % save_image(a.out, a.point + '_thermal_map', view))
    return 0


def save_image(out_dir, name, view):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'calib_%s_%s.jpg' % (name, datetime.datetime.now().strftime('%Y%m%d-%H%M%S')))
    ok, buf = cv2.imencode('.jpg', view)
    if ok:
        buf.tofile(path)
    return path


def main(argv=None, ask=input):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split('\n\n', 1)[1])
    ap.add_argument('point', help="mission point to calibrate, or 'gauge'")
    ap.add_argument('--image')
    ap.add_argument('--more', action='append', default=[], help='gauge, --floors-by-heat: further pictures')
    ap.add_argument('--topic')
    ap.add_argument('--thermal-device')
    ap.add_argument('--thermal-topic')
    ap.add_argument('--thermal-serial')
    ap.add_argument('--mono-device', help='the mono camera JR DF500: /dev/v4l/by-path/...-video-index0 (or /dev/videoN)')
    ap.add_argument('--mono-width', type=int, default=1280)
    ap.add_argument('--mono-height', type=int, default=720)
    ap.add_argument('--mono-controls', default='', help="e.g. 'auto_wb=0,wb_temperature=4600' (backends/mono.py)")
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--mark', default='', help='keys to mark with the mouse (default: all of the point)')
    ap.add_argument('--mission', default=MISSION)
    ap.add_argument('--out', default=os.path.expanduser('~/sc_finals_out/calib'))
    ap.add_argument('--frames', type=int, default=5, help='gauge: pictures to measure; --floors-by-heat: frames per floor')
    ap.add_argument('--scale', default='gauge_scale.json')
    ap.add_argument('--floors-by-heat', action='store_true',
                    help='building_rows from the floors heated one after the other with the remote (A..D = floors 1..4)')
    ap.add_argument('--thermal-map', action='store_true',
                    help='check THERMAL_MAP with every floor heated at once; write a corrected thermal_map if it is off')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if a.point == 'gauge':
        a.point = None
        return calibrate_gauge(a)
    if a.floors_by_heat:
        return floors_by_heat(a, ask)
    if a.thermal_map:
        return thermal_map(a)
    return calibrate_point(a, a.mission)


if __name__ == '__main__':
    sys.exit(main())
