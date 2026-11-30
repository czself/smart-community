"""The mono camera (backends/mono.py) on a fake VideoCapture that behaves like a UVC camera under V4L2: the format
before the size, the controls after it, queued old frames dropped, failed reads giving None. From the car (2026-11-11):
the JR DF500 can drop into a fallback mode (USB 058f:3841, no frames until it is plugged in again) when it stops
streaming, so a failed read keeps it open; V4L2 waits OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT seconds for a frame (the
read-timeout property did nothing there: every failed read took 10 s), the first frame after opening takes 1.1-1.6 s."""
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from sc_finals.backends import mono as M

MJPG = cv2.VideoWriter_fourcc(*'MJPG')
YUYV = cv2.VideoWriter_fourcc(*'YUYV')
NAMES = {cv2.CAP_PROP_FOURCC: 'fourcc', cv2.CAP_PROP_FRAME_WIDTH: 'width', cv2.CAP_PROP_FRAME_HEIGHT: 'height',
         cv2.CAP_PROP_FPS: 'fps', cv2.CAP_PROP_BUFFERSIZE: 'buffers', cv2.CAP_PROP_AUTO_EXPOSURE: 'auto_exposure',
         cv2.CAP_PROP_EXPOSURE: 'exposure', cv2.CAP_PROP_AUTO_WB: 'auto_wb', cv2.CAP_PROP_WB_TEMPERATURE: 'wb_temperature',
         cv2.CAP_PROP_BRIGHTNESS: 'brightness'}


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeCapture:
    """A JR DF500 as V4L2 shows it: YUYV up to 640 x 480, MJPG up to 2592 x 1944; a size the current format does
    not have falls back to 640 x 480. `queued` frames come at once, then each new one takes a frame period."""

    def __init__(self, clock, queued=0, opened=True, fail_after=None, refuse=(), slow_start=0):
        self.clock, self.opened, self.refuse = clock, opened, set(refuse)
        self.props = {'fourcc': YUYV, 'width': 640, 'height': 480, 'fps': 30.0}
        self.calls, self.queued, self.n, self.fail_after, self.released = [], queued, 0, fail_after, False
        self.slow_start, self.tries = slow_start, 0          # slow_start: the first grabs time out (the first frame is slow)

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        name = NAMES.get(prop, prop)
        self.calls.append((name, value))
        if name in self.refuse:
            return False
        if name in ('width', 'height'):
            biggest = (2592, 1944) if self.props['fourcc'] == MJPG else (640, 480)
            want = dict(self.props, **{name: int(value)})
            if want['width'] > biggest[0] or want['height'] > biggest[1]:
                self.props['width'], self.props['height'] = 640, 480
                return True
        self.props[name] = value
        return True

    def get(self, prop):
        return float(self.props.get(NAMES.get(prop, prop), 0))

    def grab(self):
        self.tries += 1
        if self.released:
            raise AssertionError('grab on a released capture')
        if self.slow_start:
            self.slow_start -= 1
            self.clock.t += 1.0                                 # one V4L2 wait (1 s) without a frame
            return False
        if self.fail_after is not None and self.n >= self.fail_after:
            self.clock.t += 1.0
            return False
        if self.queued:
            self.queued -= 1                                    # an old frame: at once
        else:
            self.clock.t += 1 / 30                              # waits for the camera
        self.n += 1
        return True

    def retrieve(self):
        img = np.zeros((int(self.props['height']), int(self.props['width']), 3), np.uint8)
        img[0, 0, 0] = self.n                                   # which frame this is
        return True, img

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def release(self):
        self.released = True


def camera(clock=None, caps=None, **kw):
    """A MonoCamera on fake captures (caps: the ones to hand out in turn); returns (camera, captures, log)."""
    clock = clock or Clock()
    caps = list(caps or [FakeCapture(clock)])
    made, log = [], []

    def capture(device, api):
        made.append(caps.pop(0) if caps else FakeCapture(clock))
        return made[-1]
    kw.setdefault('sysfs', '/nonexistent-sysfs')                # no USB ids of this computer's cameras
    cam = M.MonoCamera('/dev/video4', capture=capture, clock=clock, log=log.append, **kw)
    return cam, made, log


def test_mjpg_is_set_before_the_size_and_the_controls_after_it():
    cam, made, log = camera(controls='brightness=10,auto_exposure=0,exposure=150,auto_wb=off,wb_temperature=4600')
    names = [n for n, _ in made[0].calls]
    assert names[:3] == ['fourcc', 'width', 'height'] and made[0].calls[0] == ('fourcc', MJPG)
    assert names.index('auto_exposure') < names.index('exposure') and names.index('auto_wb') < names.index('wb_temperature')
    assert names[-5:] == ['auto_exposure', 'auto_wb', 'brightness', 'exposure', 'wb_temperature']   # switches first
    assert dict(made[0].calls)['auto_exposure'] == 1 and dict(made[0].calls)['auto_wb'] == 0       # V4L2 manual
    assert 'fps' not in names                                                                       # 0: not set
    assert cam.mode == {'width': 1280, 'height': 720, 'fourcc': 'MJPG', 'fps': 30.0} and log == []
    assert cam.read().shape == (720, 1280, 3)


def test_size_first_would_have_fallen_back_and_is_reported():
    clock = Clock()
    cap = FakeCapture(clock)                                    # the other order on the same driver: 640 x 480
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FOURCC, MJPG)
    assert (cap.props['width'], cap.props['height']) == (640, 480)
    cam, made, log = camera(clock, width=4000, height=3000, fps=15)       # a size the camera has not got
    assert ('fps', 15.0) in made[0].calls
    assert cam.mode['width'] == 640 and any('实际 640x480 MJPG（要的是 4000x3000' in line for line in log)


def test_a_fresh_read_drops_the_queued_old_frames():
    clock = Clock()
    cam, made, log = camera(clock, caps=[FakeCapture(clock, queued=3)])
    img = cam.read(fresh=True)
    assert img[0, 0, 0] == 4 and made[0].n == 4                 # 3 old ones grabbed and dropped, the 4th waited for
    assert cam.read()[0, 0, 0] == 5                             # the next frame, no dropping
    many = FakeCapture(clock, queued=50)                        # never waits: at most `flush` frames dropped
    cam2, made2, _ = camera(clock, caps=[many], flush=8)
    assert cam2.read(fresh=True)[0, 0, 0] == 9 and many.n == 9


def test_a_failed_read_gives_none_and_keeps_the_camera_open():
    """Closing (stopping the stream) is when the JR DF500 can drop into its fallback mode: a failed read keeps it."""
    clock = Clock()
    cap = FakeCapture(clock, fail_after=2)
    cam, made, log = camera(clock, caps=[cap])
    assert cam.read() is not None and cam.read() is not None
    assert cam.read() is None and cam.cap is cap and not cap.released and cam.failures == 1
    cap.fail_after = None                                       # the camera delivers again
    assert cam.read(fresh=True) is not None and len(made) == 1 and not cap.released
    assert sum('读不到画面' in line for line in log) == 1


def test_a_failed_read_waits_one_v4l2_timeout_only():
    clock = Clock()
    cap = FakeCapture(clock)
    cam, made, log = camera(clock, caps=[cap])
    assert cam.read() is not None                               # the first frame came
    cap.fail_after, tries, t = cap.n, cap.tries, clock.t
    assert cam.read(fresh=True) is None and cap.tries - tries == 1 and clock.t - t == pytest.approx(1.0)


def test_the_first_frame_after_opening_may_take_a_few_waits():
    clock = Clock()
    cap = FakeCapture(clock, slow_start=2)                      # 1.1-1.6 s on the car: two 1 s waits without a frame
    cam, made, log = camera(clock, caps=[cap])
    assert cam.read(fresh=True) is not None and cap.tries == 3 and log == []
    assert cam.failures == 0


def test_gives_up_after_two_failed_reads():
    """A camera that sends nothing costs at most two short waits in the round, then the stations use the Dabai."""
    clock = Clock()
    cap = FakeCapture(clock, fail_after=0)
    cam, made, log = camera(clock, caps=[cap])
    assert cam.read(fresh=True) is None and cam.read(fresh=True) is None
    assert cam.disabled and sum('本轮不再用' in line for line in log) == 1
    tries = cap.tries
    assert cam.read(fresh=True) is None and cap.tries == tries and not cap.released   # no more waiting
    cam2, made2, _ = camera(clock, caps=[FakeCapture(clock, fail_after=0)], give_up=0)  # calibrate.py: never gives up
    for _ in range(4):
        assert cam2.read() is None
    assert not cam2.disabled


def test_start_reads_one_frame_and_says_how_it_went():
    clock = Clock()
    cam, made, log = camera(clock, caps=[FakeCapture(clock, slow_start=1)], width=1920, height=1080)
    ok, line = cam.start()
    assert ok and '1920x1080 MJPG' in line and '第一帧' in line
    bad, _, _ = camera(clock, caps=[FakeCapture(clock, fail_after=0)])
    ok, line = bad.start()
    assert not ok and '没有画面' in line and 'Dabai' in line


def test_the_v4l2_wait_is_one_second_unless_set():
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')
    code = 'import os, sc_finals.backends.mono; print(os.environ["OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT"])'
    for preset, want in ((None, '1'), ('3', '3')):
        env = {k: v for k, v in os.environ.items() if k != 'OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT'}
        env['PYTHONPATH'] = src
        if preset:
            env['OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT'] = preset
        out = subprocess.run([sys.executable, '-c', code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                             universal_newlines=True, timeout=120)
        assert out.returncode == 0 and out.stdout.strip().splitlines()[-1] == want, out.stdout


needs_links = pytest.mark.skipif(sys.platform == 'win32', reason='symlinks')


def usb_tree(tmp_path, product, name, node='video2'):
    """A /dev and /sys of the car: /dev/v4l/by-path/<port>-video-index0 -> /dev/<node>, and the USB device in sysfs."""
    dev, sysfs = tmp_path / 'dev', tmp_path / 'sys'
    (dev / 'v4l' / 'by-path').mkdir(parents=True)
    (dev / node).write_text('')
    link = dev / 'v4l' / 'by-path' / 'pci-0000:05:00.4-usb-0:1.3:1.0-video-index0'
    os.symlink(str(dev / node), str(link))
    usb = sysfs / 'devices' / 'pci0000:00' / 'usb3' / '3-1' / '3-1.3'
    (usb / '3-1.3:1.0').mkdir(parents=True)
    for k, v in (('idVendor', '058f'), ('idProduct', product), ('product', name)):
        (usb / k).write_text(v + '\n')
    (sysfs / 'class' / 'video4linux' / node).mkdir(parents=True)
    os.symlink(str(usb / '3-1.3:1.0'), str(sysfs / 'class' / 'video4linux' / node / 'device'))
    return str(link), str(dev), str(sysfs)


@needs_links
def test_the_usb_id_of_the_camera(tmp_path):
    link, dev, sysfs = usb_tree(tmp_path, '0806', 'USB HD Camera')
    assert M.usb_id(link, sysfs) == ('058f', '0806', 'USB HD Camera')
    assert M.usb_id(str(tmp_path / 'dev' / 'nothing'), sysfs) is None and M.usb_id(0, sysfs) is None


@needs_links
def test_the_fallback_mode_is_found_and_the_camera_not_used(tmp_path):
    link, dev, sysfs = usb_tree(tmp_path, '3841', 'USB 2.0 PC Camera')
    clock = Clock()
    caps = [FakeCapture(clock)]
    log = []
    cam = M.MonoCamera(link, capture=lambda d, api: caps[0], clock=clock, log=log.append, sysfs=sysfs)
    assert cam.disabled and any('保底模式' in line and '拔插' in line for line in log)
    assert cam.read(fresh=True) is None and caps[0].tries == 0
    ok, line = cam.start()
    assert not ok and '保底模式' in line
    link2, _, sysfs2 = usb_tree(tmp_path / 'b', '0806', 'USB HD Camera')
    cam2 = M.MonoCamera(link2, capture=lambda d, api: FakeCapture(clock), clock=clock, log=log.append, sysfs=sysfs2)
    assert not cam2.disabled and cam2.read() is not None


@needs_links
def test_describe_the_cameras(tmp_path):
    link, dev, sysfs = usb_tree(tmp_path, '3841', 'USB 2.0 PC Camera')
    rows = M.describe_cameras(dev, sysfs)
    assert len(rows) == 1 and rows[0]['by_path'] == link and rows[0]['node'].endswith('video2')
    assert rows[0]['usb'] == '058f:3841' and rows[0]['fallback']
    assert M.describe_cameras(str(tmp_path / 'none'), sysfs) == []


def test_an_opencv_error_while_reading_gives_none():
    clock = Clock()
    cap = FakeCapture(clock)

    def broken():
        raise cv2.error('select() timeout')
    cap.read = broken
    cam, made, log = camera(clock, caps=[cap])
    assert cam.read() is None and any('读图出错' in line for line in log)


def test_a_missing_camera_does_not_raise_and_is_looked_for_every_few_seconds():
    clock = Clock()
    cam, made, log = camera(clock, caps=[FakeCapture(clock, opened=False)] * 3)
    assert cam.cap is None and made[0].released and cam.mode == {}
    assert cam.read(fresh=True) is None and len(made) == 1                # not again at once (OpenCV warns every time)
    clock.t += 5.0
    assert cam.read(fresh=True) is None and len(made) == 2                # 5 s later: tried again, still not there
    assert sum('打不开' in line for line in log) == 1                      # said once


def test_a_refused_control_is_reported_once():
    clock = Clock()
    cam, made, log = camera(clock, caps=[FakeCapture(clock, refuse={'wb_temperature'})], controls='wb_temperature=4600')
    assert len(log) == 1 and 'wb_temperature=4600' in log[0]


def test_parse_controls():
    assert M.parse_controls('') == [] and M.parse_controls(None) == []
    assert M.parse_controls('gain=3, auto_wb=1,brightness=-5') == [('auto_wb', True), ('gain', 3.0), ('brightness', -5.0)]
    assert M.parse_controls({'autofocus': 'false', 'focus': 20}) == [('autofocus', False), ('focus', 20.0)]
    for bad in ('brigthness=3', 'gain=high', 'auto_wb=2', 'exposure'):
        with pytest.raises(ValueError):
            M.parse_controls(bad)
    assert M.fourcc_text(MJPG) == 'MJPG'


@needs_links
def test_check_lines_for_car_setup(tmp_path, capsys):
    link, dev, sysfs = usb_tree(tmp_path, '3841', 'USB 2.0 PC Camera')
    lines = M.check_lines(dev, sysfs)
    assert [k for k, _, _ in lines] == ['WARN'] and '保底模式' in lines[0][1] and '拔插' in lines[0][2]
    link2, dev2, sysfs2 = usb_tree(tmp_path / 'b', '0806', 'USB HD Camera')
    lines = M.check_lines(dev2, sysfs2)
    assert [k for k, _, _ in lines] == ['INFO', 'INFO'] and 'JR DF500' in lines[0][1] and 'by-path' in lines[1][1]
    assert M.check_lines(str(tmp_path / 'none'), sysfs) == [('INFO', '没有 /dev/v4l/by-path 下的摄像头', '')]
    assert M.main(['--check']) == 0 and all(line.count('\t') == 2 for line in capsys.readouterr().out.splitlines())
    assert M.main([]) == 2
