"""Where thermal frames come from: every source has read(fresh=False) -> temperatures, a (rows, cols) float32
array in deg C, or None when there is no frame; close() frees the device.

  P2ProUVC        InfiRay P2 Pro as a UVC camera, read with OpenCV (256 x 384 YUYV, lower half the temperatures)
  SerialThermal   the team's LSM8062 (80 x 62, a Meridian SenXor MI48 inside, module type 21 = M7G lens,
                  97 x 73 deg) on its USB virtual serial port (/dev/ttyACM*, 921600 8N1), read with pyserial.
                  Protocol measured on the module on 2026-11-09 (runs/finals/vendor_20261108/NOTES.md), see
                  senxor_command() and parse_gfra().
  (ROS topic)     backends/ros1.py RosThermal, decoded by decode_image() below: 32FC1 temperature images, or raw
                  P2 Pro frames (8UC2, 256 x 384) as the fake car can publish them.
open_source('uvc:/dev/video2' | '/dev/video2' | 'serial:/dev/ttyACM0[:baud[:rows x cols]]') builds one.
"""
import time

import numpy as np


class P2ProUVC:
    def __init__(self, device, flush=4):
        import cv2
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError('cannot open thermal camera %s' % device)
        # the mode with temperatures: 256 x 384 YUYV (upper half image, lower half raw); untested on the real
        # camera - a set() the driver refuses just returns False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 256)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 384)
        self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.flush, self.warned = flush, False

    def read(self, fresh=False):
        """fresh: drop the frames queued while nobody read (V4L2 keeps the oldest ones, from minutes ago)."""
        from ..vision.thermal import parse_p2pro
        for _ in range(self.flush if fresh else 0):
            self.cap.grab()
        ok, raw = self.cap.read()
        if not ok:
            return None
        try:
            return parse_p2pro(raw)[1]
        except ValueError as e:                    # wrong mode / size: no thermal picture, not a crashed round
            if not self.warned:
                self.warned = True
                print('红外画面格式不对（%s，shape %s）' % (e, getattr(raw, 'shape', None)))
            return None

    def close(self):
        self.cap.release()


def senxor_command(cmd, data=''):
    """An ASCII command for the module: '   #' + 4 hex digits of length (name + data + checksum) + 4-letter name
    + hex data + 4-character checksum, which the module does not check from the host ('XXXX', as its tools send).
    senxor_command('WREG', 'B101') asks for one frame (FRAME_MODE 0xB1 = GET_SINGLE_FRAME)."""
    body = cmd + data
    return ('   #%04X' % (len(body) + 4) + body + 'XXXX').encode('ascii')


def _crc16_table():
    table = []
    for i in range(256):
        c = i << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) if c & 0x8000 else c << 1
        table.append(c & 0xFFFF)
    return table


_CRC16 = _crc16_table()


def crc16_ccitt_false(data):
    c = 0xFFFF
    for b in bytearray(data):
        c = ((c << 8) & 0xFFFF) ^ _CRC16[(c >> 8) ^ b]
    return c


def parse_gfra(buf):
    """The first whole GFRA frame in buf: (payload bytes, index just after it), or (None, index to keep from).
    A message is '   #' + 4 hex digits n + n bytes, the last 4 of them the checksum: the sum of every byte
    from the length field to the end of the data, low 16 bits, as 4 hex digits. Replies to other commands
    (the WREG echo) and messages with a wrong checksum are skipped."""
    i = 0
    while True:
        i = buf.find(b'   #', i)
        if i < 0:
            return None, max(0, len(buf) - 3)
        if len(buf) < i + 8:
            return None, i
        try:
            n = int(bytes(buf[i + 4:i + 8]), 16)
        except ValueError:
            i += 1
            continue
        end = i + 8 + n
        if len(buf) < end:
            return None, i
        body, check = bytes(buf[i + 8:end - 4]), bytes(buf[end - 4:end])
        if body[:4] == b'GFRA' and n >= 8 and check.upper() == b'%04X' % (sum(bytearray(buf[i + 4:end - 4])) & 0xFFFF):
            return body[4:], end
        i = end if n >= 4 else i + 1


def decode_gfra(payload, rows=62, cols=80):
    """GFRA payload -> (temperatures (rows, cols) float32 deg C, header dict). Little-endian 16-bit words:
    a row of zeros, a header row (frame counter, VDD 0.1 mV, chip temperature 0.01 K, timestamp ms (2 words),
    frame max, frame min (0.1 K), CRC-16/CCITT-FALSE of the pixel bytes), then rows x cols pixels in 0.1 K."""
    words = np.frombuffer(payload, '<u2')
    if words.size != (rows + 2) * cols:
        raise ValueError('GFRA payload of %d bytes, %d x %d frame expected' % (len(payload), rows, cols))
    h = [int(v) for v in words[cols:cols + 8]]
    pixels = words[2 * cols:]
    if crc16_ccitt_false(pixels.tobytes()) != h[7]:
        raise ValueError('GFRA frame %d: pixel CRC does not match' % h[0])
    temps = (pixels.astype(np.float32) / 10.0 - 273.15).reshape(rows, cols)
    header = {'frame': h[0], 'vdd_v': h[1] / 1e4, 'chip_c': h[2] / 100.0 - 273.15, 'time_ms': h[3] | (h[4] << 16),
              'max_c': h[5] / 10.0 - 273.15, 'min_c': h[6] / 10.0 - 273.15}
    return temps, header


class SerialThermal:
    """The LSM8062 on a USB virtual serial port. Each read() asks for one frame (single-frame mode, about 0.2 s
    on the module), so there is never an old frame queued up; no frame within `timeout` s -> None. The port is
    opened on the first read and reopened after an error (module unplugged and plugged back).
    The module's frames are mirrored left to right (2026-11-15 on the car: a hand coming into the Dabai picture from
    the right came into the infrared one from the left, thumb up in both); read() turns them round, so they look the
    way the camera's do. mirror=False keeps the module's order."""

    def __init__(self, device, baud=921600, rows=62, cols=80, timeout=2.0, mirror=True):
        self.device, self.baud, self.rows, self.cols = device, int(baud), int(rows), int(cols)
        self.timeout, self.port, self.header, self.mirror = float(timeout), None, None, bool(mirror)

    def open(self):
        try:
            import serial
            port = serial.Serial(self.device, self.baud, timeout=0.05)
        except Exception as e:                                       # no pyserial, no device, no permission
            raise RuntimeError('打不开串口红外 %s：%s' % (self.device, e))
        port.write(senxor_command('WREG', 'B100'))                  # stop a stream another program left running
        time.sleep(0.2)
        port.reset_input_buffer()
        return port

    def read_frame(self):
        """The payload of one fresh GFRA frame, or None."""
        self.port.reset_input_buffer()
        self.port.write(senxor_command('WREG', 'B101'))
        buf, end = bytearray(), time.monotonic() + self.timeout
        while time.monotonic() < end:
            buf += self.port.read(16384)
            payload, keep = parse_gfra(buf)
            if payload is not None:
                return payload
            del buf[:keep]
        return None

    def decode(self, data):
        temps, self.header = decode_gfra(data, self.rows, self.cols)
        return temps

    def read(self, fresh=False):
        """fresh is accepted for the common interface: every frame is asked for when read() is called."""
        try:
            if self.port is None:
                self.port = self.open()
            data = self.read_frame()
        except Exception:
            self.close()
            raise
        if data is None:
            return None
        temps = np.asarray(self.decode(data), np.float32)
        if temps.shape != (self.rows, self.cols):
            raise ValueError('expected %d x %d temperatures, got %s' % (self.rows, self.cols, temps.shape))
        return np.ascontiguousarray(temps[:, ::-1]) if self.mirror else temps

    def close(self):
        if self.port is not None and hasattr(self.port, 'close'):
            try:
                self.port.close()
            except Exception:
                pass
        self.port = None


def open_source(spec):
    """A source from 'uvc:DEVICE' (or a bare /dev/video path) or 'serial:DEVICE[:BAUD[:ROWSxCOLS]]'."""
    kind, _, rest = spec.partition(':') if ':' in spec else ('uvc', '', spec)
    if kind == 'uvc':
        return P2ProUVC(rest)
    if kind == 'serial':
        parts = rest.split(':')
        baud = int(parts[1]) if len(parts) > 1 and parts[1] else 921600
        rows, cols = (int(v) for v in parts[2].lower().split('x')) if len(parts) > 2 else (62, 80)
        return SerialThermal(parts[0], baud, rows, cols)
    raise ValueError("thermal source %r: 'uvc:/dev/videoN' or 'serial:/dev/ttyXXX' expected" % spec)


def decode_image(height, width, encoding, step, data):
    """Temperatures from a sensor_msgs/Image: 32FC1 (deg C) or a raw P2 Pro frame (2 bytes a pixel, 256 x 384).
    None for anything else."""
    buf = np.frombuffer(bytes(data), np.uint8)
    if encoding == '32FC1':
        if step < width * 4 or buf.size < step * height:
            return None
        rows = buf[:step * height].reshape(height, step)[:, :width * 4]
        return np.ascontiguousarray(rows).view('<f4').reshape(height, width).astype(np.float32)
    if (width, height) == (256, 384) and buf.size == 384 * 256 * 2:
        from ..vision.thermal import parse_p2pro
        return parse_p2pro(buf.reshape(384, 256, 2))[1]
    return None
