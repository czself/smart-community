"""The team's monocular colour camera, the JR DF500 (UVC; plan B: LSM8062 thermal + this camera), read directly with
OpenCV V4L2. Give it by its USB port, /dev/v4l/by-path/...-video-index0: the Dabai has /dev/video nodes too, and the
by-id name of this camera changes when it drops into its fallback mode (below).

The camera sends YUY2 only up to 640 x 480; the larger modes (2592 x 1944, 1920 x 1080, 1280 x 720 at 30 fps, ...)
are MJPG, so the FOURCC is set before the size (asked the other way round the driver falls back to 640 x 480).
The camera keeps none of its settings (the seller: what the Windows tool sets is not stored on it), so brightness,
white balance ... are set every time it is opened, after the format: `controls`, e.g.
'auto_wb=0,wb_temperature=4600,brightness=10' (see CONTROLS; values are the raw V4L2 ones, `v4l2-ctl -d DEV
--list-ctrls` shows their ranges). The JR DF500 has no exposure controls (its camera terminal declares autofocus only,
seen on the car 2026-11-11): auto_exposure / exposure are refused there, with one warning.

What the car showed (2026-11-11):
- Stopping the stream (closing) sometimes drops the camera off USB; it comes back as 058f:3841 "USB 2.0 PC Camera"
  (normally 058f:0806), its fallback mode, and sends no frames until it is plugged in again (2 of 22 closings, both
  in the first minutes after plugging it in). So the camera is opened once, when the node starts, and stays open:
  a failed read keeps it (the next read tries again), only shutdown closes it. A camera found in the fallback mode
  (sysfs USB id) is not used: the log says to plug it in again.
- V4L2 waits OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT seconds for a frame (default 10; the read-timeout property does
  nothing there): every failed read took 10 s, a station 20 s. It is set to 1 s here, before the first capture
  (OpenCV reads it once, the first time it waits). The first frame after opening takes 1.1-1.6 s, so the first
  read may wait FIRST_TRIES times; later reads wait once. After `give_up` failed reads in a row (default 2) the
  camera is not used for the rest of the round: a camera that breaks during the round costs it about 2 s, one that
  is already broken when the node starts about 1 s (start() reads the first frame then, before the round).
read(fresh=True) drops the frames V4L2 queued while nobody read (it keeps the oldest ones, from minutes ago):
queued frames come at once, so grabbing stops at the first grab that had to wait for the camera. A failed read
returns None instead of raising: a station without a mono picture falls back to the Dabai (mission.observe), the
round goes on. A camera that is not there is looked for again every `retry_s` seconds (OpenCV warns at every try).
"""
import glob
import os
import sys
import time

import cv2

os.environ.setdefault('OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT', '1')      # seconds; read at OpenCV's first V4L2 wait

# name in `controls` -> (OpenCV property, how the value is written); switches first: a manual exposure / white
# balance / focus only holds once the automatic one is off
SWITCHES = {
    'auto_exposure': (cv2.CAP_PROP_AUTO_EXPOSURE, lambda on: 3 if on else 1),   # V4L2: 3 aperture priority, 1 manual
    'auto_wb': (cv2.CAP_PROP_AUTO_WB, lambda on: 1 if on else 0),
    'autofocus': (cv2.CAP_PROP_AUTOFOCUS, lambda on: 1 if on else 0),
}
VALUES = {
    'exposure': cv2.CAP_PROP_EXPOSURE, 'wb_temperature': cv2.CAP_PROP_WB_TEMPERATURE, 'focus': cv2.CAP_PROP_FOCUS,
    'brightness': cv2.CAP_PROP_BRIGHTNESS, 'contrast': cv2.CAP_PROP_CONTRAST, 'saturation': cv2.CAP_PROP_SATURATION,
    'hue': cv2.CAP_PROP_HUE, 'gain': cv2.CAP_PROP_GAIN, 'gamma': cv2.CAP_PROP_GAMMA,
    'sharpness': cv2.CAP_PROP_SHARPNESS, 'backlight': cv2.CAP_PROP_BACKLIGHT,
}
CONTROLS = tuple(SWITCHES) + tuple(VALUES)
FIRST_TRIES = 3                  # V4L2 waits for the first frame after opening
# USB ids of the cameras on the car
CAMERAS = {('058f', '0806'): 'JR DF500', ('058f', '3841'): 'JR DF500（保底模式）'}
FALLBACK = {('058f', '3841')}    # the JR DF500 after dropping off USB: no frames until it is plugged in again
ORBBEC = '2bc5'                  # the Dabai


def parse_controls(spec):
    """'name=value,name=value' (or a dict) -> [(name, value), ...] in the order they are set; ValueError for an
    unknown name or a value that is not a number (switches: 0 / 1 / true / false / on / off)."""
    if not spec:
        return []
    items = spec.items() if isinstance(spec, dict) else (
        part.split('=', 1) if '=' in part else (part, '') for part in (p.strip() for p in spec.split(',')) if part)
    out = []
    for name, value in items:
        name, text = str(name).strip(), str(value).strip().lower()
        if name in SWITCHES:
            if text not in ('0', '1', 'true', 'false', 'on', 'off'):
                raise ValueError('mono control %s: 0 or 1 expected, got %r' % (name, value))
            out.append((name, text in ('1', 'true', 'on')))
        elif name in VALUES:
            try:
                out.append((name, float(text)))
            except ValueError:
                raise ValueError('mono control %s: a number expected, got %r' % (name, value)) from None
        else:
            raise ValueError('unknown mono control %r (known: %s)' % (name, ', '.join(CONTROLS)))
    return sorted(out, key=lambda nv: nv[0] not in SWITCHES)            # stable: switches first, else as given


def fourcc_text(value):
    v = int(value)
    return ''.join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip('\0')


def _read(path):
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            return f.read().strip()
    except OSError:
        return None


def usb_id(device, sysfs='/sys'):
    """(vendor, product, name) of the USB device behind a V4L2 node (/dev/videoN or a by-path / by-id link to it),
    from sysfs; None when it is not a USB camera there (or not found)."""
    if not isinstance(device, str):
        return None
    node = os.path.basename(os.path.realpath(device))
    d = os.path.join(sysfs, 'class', 'video4linux', node, 'device')
    if not os.path.exists(d):
        return None
    d = os.path.realpath(d)
    for _ in range(4):                                     # the interface directory, then the USB device above it
        vendor, product = _read(os.path.join(d, 'idVendor')), _read(os.path.join(d, 'idProduct'))
        if vendor and product:
            return vendor, product, _read(os.path.join(d, 'product')) or ''
        d = os.path.dirname(d)
    return None


def describe_cameras(dev='/dev', sysfs='/sys'):
    """The capture nodes by USB port: [{'by_path', 'node', 'by_id', 'usb', 'product', 'name', 'fallback'}]."""
    rows = []
    for link in sorted(glob.glob(os.path.join(dev, 'v4l', 'by-path', '*-video-index0'))):
        node = os.path.realpath(link)
        ident = usb_id(link, sysfs)
        key = ident[:2] if ident else None
        rows.append({'by_path': link, 'node': node,
                     'by_id': [p for p in sorted(glob.glob(os.path.join(dev, 'v4l', 'by-id', '*-video-index0')))
                               if os.path.realpath(p) == node],
                     'usb': '%s:%s' % key if key else '?', 'product': ident[2] if ident else '',
                     'name': CAMERAS.get(key) or ('Dabai' if key and key[0] == ORBBEC else ''),
                     'fallback': key in FALLBACK})
    return rows


def find_device(dev='/dev', sysfs='/sys'):
    """mono_device 'auto' (scripts/finals_node): the /dev/v4l/by-path name of the JR DF500 on whichever USB port, one
    in its normal mode first, one in its fallback mode else (MonoCamera then says so and does not use it); None when
    there is none."""
    rows = sorted((r for r in describe_cameras(dev, sysfs) if r['name'].startswith('JR DF500')),
                  key=lambda r: r['fallback'])
    return rows[0]['by_path'] if rows else None


def check_lines(dev='/dev', sysfs='/sys'):
    """Lines 'KIND<Tab>text<Tab>fix' for tools/car_setup.sh check: the cameras, the JR DF500 in its fallback mode."""
    rows, out = describe_cameras(dev, sysfs), []
    for r in rows:
        what = '%s → %s，USB %s %s%s' % (r['by_path'], os.path.basename(r['node']), r['usb'], r['product'],
                                        '（%s）' % r['name'] if r['name'] else '')
        if r['fallback']:
            out.append(('WARN', '单目 JR DF500 在保底模式，拿不到画面：' + what, '拔插一次单目（插回同一个口）再检查'))
        else:
            out.append(('INFO', '摄像头 ' + what, ''))
    if not rows:
        out.append(('INFO', '没有 /dev/v4l/by-path 下的摄像头', ''))
    elif any(r['name'] == 'JR DF500' for r in rows):
        out.append(('INFO', 'mono_device 用上面 JR DF500 那行 /dev/v4l/by-path/ 的名字（换了 USB 口名字会变）', ''))
    return out


class MonoCamera:
    """start() -> (ok, line) reads the first frame now; read(fresh=False) -> BGR image or None; info() -> the mode
    the camera really runs; close() at shutdown. disabled: why it is not used any more this round ('' while it is).
    capture: the VideoCapture factory (device, api), a fake in the tests; clock: for the timing; give_up: failed reads
    in a row before the camera is left for this round (0 = never, for calibrate.py); sysfs: where the USB ids are."""

    def __init__(self, device, width=1280, height=720, fps=0, fourcc='MJPG', controls=None, flush=8, give_up=2,
                 retry_s=5.0, sysfs='/sys', capture=None, clock=time.monotonic, log=print):
        self.device = int(device) if str(device).isdigit() else device              # an index works off Linux
        self.width, self.height, self.fps, self.fourcc = int(width), int(height), float(fps or 0), fourcc
        self.controls = parse_controls(controls)
        self.flush, self.give_up, self.retry_s, self.sysfs = int(flush), int(give_up), float(retry_s), sysfs
        self.capture, self.clock, self.log = capture or cv2.VideoCapture, clock, log
        self.cap, self.warned, self.failures, self.misses, self.mode = None, set(), 0, 0, {}
        self.disabled, self.first, self.next_open = '', True, 0.0
        self.open()
        self.check_mode()

    def warn(self, key, text):
        if key not in self.warned:
            self.warned.add(key)
            self.log(text)

    def disable(self, why):
        if not self.disabled:
            self.disabled = why
            self.log(why)

    def check_mode(self):
        """The JR DF500 in its fallback mode sends no frames: not used this round."""
        ident = usb_id(self.device, self.sysfs)
        if ident and ident[:2] in FALLBACK:
            self.disable('单目相机 %s 在保底模式（USB %s:%s %s），拿不到画面：拔插一次单目再重启；这一轮用单目的站改用 Dabai'
                         % ((self.device,) + ident))

    def open(self):
        """Open and set up the device; False (with one warning) when it is not there."""
        api = cv2.CAP_V4L2 if sys.platform.startswith('linux') else cv2.CAP_ANY
        cap = None
        try:
            cap = self.capture(self.device, api)
            ok = cap.isOpened()
        except cv2.error:
            ok = False
        if not ok:
            if cap is not None:
                cap.release()
            self.next_open = self.clock() + self.retry_s
            self.warn('open', '单目相机 %s 打不开（没接上或被占用）' % self.device)
            return False
        self.cap, self.first = cap, True
        self.warned.discard('open')
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))        # before the size, see above
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps:
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                       # fewer queued frames, if the driver takes it
        for name, value in self.controls:
            prop, write = SWITCHES[name] if name in SWITCHES else (VALUES[name], float)
            if not cap.set(prop, write(value)):
                self.warn('control ' + name, '单目相机不接受 %s=%s（v4l2-ctl --list-ctrls 看名字和范围）' % (name, value))
        self.mode = self.info()
        if (self.mode['width'], self.mode['height']) != (self.width, self.height):
            self.warn('mode', '单目相机实际 %dx%d %s（要的是 %dx%d %s）' % (
                self.mode['width'], self.mode['height'], self.mode['fourcc'], self.width, self.height, self.fourcc))
        return True

    def info(self):
        if self.cap is None:
            return {}
        g = self.cap.get
        return {'width': int(g(cv2.CAP_PROP_FRAME_WIDTH)), 'height': int(g(cv2.CAP_PROP_FRAME_HEIGHT)),
                'fourcc': fourcc_text(g(cv2.CAP_PROP_FOURCC)), 'fps': g(cv2.CAP_PROP_FPS)}

    def start(self):
        """The first frame now (the camera needs 1-2 s for it), before the round: (got a frame, line for the log)."""
        if self.disabled:
            return False, self.disabled
        t = self.clock()
        img = self.read(fresh=True)
        if img is None:
            if self.cap is None:
                return False, '单目相机 %s 打不开（没接上或被占用），用单目的站改用 Dabai' % self.device
            return False, ('单目相机 %s 没有画面（等了 %.1f s），用单目的站先试一次再改用 Dabai'
                           % (self.device, self.clock() - t))
        m = self.mode
        return True, '单目相机 %s：%dx%d %s %.0f fps，第一帧 %.1f s' % (
            self.device, img.shape[1], img.shape[0], m.get('fourcc', ''), m.get('fps') or 0, self.clock() - t)

    def read(self, fresh=False):
        """fresh: drop the queued frames first. None when there is no frame (the camera stays open)."""
        if self.disabled:
            return None
        if self.cap is None and (self.clock() < self.next_open or not self.open()):
            return None
        tries, self.first = (FIRST_TRIES if self.first else 1), False
        try:
            img = self._frame(fresh, tries)
        except cv2.error as e:
            self.warn('read error', '单目相机读图出错：%s' % e)
            img = None
        if img is None:
            self.failures += 1
            self.misses += 1
            self.warn('read', '单目相机 %s 读不到画面（相机一直开着，下次再试）' % self.device)
            if self.give_up and self.misses >= self.give_up:
                self.disable('单目相机 %s 连续 %d 次读不到画面，本轮不再用它，用单目的站改用 Dabai' % (self.device, self.misses))
            return None
        self.misses = 0
        self.warned.discard('read')
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img

    def _frame(self, fresh, tries):
        """One frame, waiting at most `tries` V4L2 timeouts; None when none came."""
        fps = self.mode.get('fps') or self.fps or 30.0
        for _ in range(self.flush if fresh else 0):
            t = self.clock()
            if not self.cap.grab():
                tries -= 1
                if tries <= 0:
                    return None
                continue                                          # the first frame after opening is slow
            if self.clock() - t > 0.5 / fps:                      # had to wait: this frame is a new one
                ok, img = self.cap.retrieve()
                return img if ok else None
        while True:
            ok, img = self.cap.read()
            if ok and img is not None:
                return img
            tries -= 1
            if tries <= 0:
                return None

    def close(self):
        """Only at shutdown: stopping the stream is when this camera can drop into its fallback mode."""
        if self.cap is not None:
            try:
                self.cap.release()
            finally:
                self.cap = None


def main(argv=None):
    """python -m sc_finals.backends.mono --check: the check lines of the cameras (tools/car_setup.sh)."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ['--check']:
        print('usage: python -m sc_finals.backends.mono --check')
        return 2
    for kind, text, fix in check_lines():
        print('%s\t%s\t%s' % (kind, text, fix))
    return 0


if __name__ == '__main__':
    sys.exit(main())
