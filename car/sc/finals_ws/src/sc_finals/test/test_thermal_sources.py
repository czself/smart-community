"""Thermal sources (backends/thermal_sources.py): ROS image decoding, the LSM8062 serial driver, the factory."""
import os

import numpy as np
import pytest

from sc_finals.backends import fake_thermal as F
from sc_finals.backends.thermal_sources import (SerialThermal, crc16_ccitt_false, decode_gfra, decode_image,
                                                open_source, parse_gfra, senxor_command)

# 2026-11-09, the team's LSM8062 on a laptop, continuous stream: the WREG echo, then two GFRA frames
REAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'thermal', 'lsm8062_stream_20261109.bin')


def test_32fc1_temperature_images():
    temps = F.tower_temps(np.random.default_rng(1))
    data = temps.astype('<f4').tobytes()
    assert np.array_equal(decode_image(62, 80, '32FC1', 320, data), temps)
    padded = b''.join(row.astype('<f4').tobytes() + b'\0' * 16 for row in temps)      # rows padded to 336 bytes
    assert np.array_equal(decode_image(62, 80, '32FC1', 336, padded), temps)
    assert decode_image(62, 80, '32FC1', 320, data[:-4]) is None                        # truncated


def test_raw_p2pro_frames_and_unknown_images():
    temps = F.tower_temps(np.random.default_rng(2), shape=F.P2PRO)
    got = decode_image(384, 256, '8UC2', 512, F.encode(temps).tobytes())
    assert got.shape == (192, 256) and np.abs(got - temps).max() < 1 / 64 + 1e-4
    assert decode_image(62, 80, 'mono8', 80, bytes(62 * 80)) is None
    assert decode_image(480, 640, 'rgb8', 1920, bytes(480 * 1920)) is None




def real_capture():
    with open(REAL, 'rb') as f:
        return f.read()


def test_commands_are_the_bytes_the_module_answered():
    assert senxor_command('RREG', 'B1') == b'   #000ARREGB1XXXX'
    assert senxor_command('WREG', 'B101') == b'   #000CWREGB101XXXX'
    assert crc16_ccitt_false(b'123456789') == 0x29B1                    # the CRC-16/CCITT-FALSE check value


def test_real_frames_from_the_module():
    data = real_capture()
    payload, end = parse_gfra(data)                                     # the WREG echo before it is skipped
    temps, h = decode_gfra(payload)
    assert temps.shape == (62, 80) and temps.dtype == np.float32
    assert h['frame'] == 0 and h['time_ms'] == 32 and abs(h['vdd_v'] - 3.3519) < 1e-6
    assert abs(h['chip_c'] - 27.13) < 0.01
    assert abs(float(temps.max()) - h['max_c']) < 1e-3 and abs(float(temps.min()) - h['min_c']) < 1e-3
    assert abs(h['max_c'] - 26.55) < 1e-3 and abs(h['min_c'] - 8.55) < 1e-3
    payload2, end2 = parse_gfra(data[end:])
    temps2, h2 = decode_gfra(payload2)
    assert h2['frame'] == 1 and h2['time_ms'] == 148 and end + end2 == len(data)
    assert np.median(np.abs(temps2 - temps)) < 0.5                      # the same scene a frame later
    assert parse_gfra(data[end + end2:]) == (None, 0)


def test_partial_and_damaged_frames():
    data = real_capture()
    payload, end = parse_gfra(data)
    for cut in (3, 17, 30, end - 1):                                    # not all there yet: keep from the frame start
        got, keep = parse_gfra(data[:cut])
        assert got is None and keep <= 16
    bad = bytearray(data)
    bad[16 + 12 + 500] ^= 0x01                                          # one bit of the first frame flipped
    got, end_bad = parse_gfra(bad)                                      # its checksum fails: the second frame comes back
    assert decode_gfra(got)[1]['frame'] == 1 and end_bad == len(data)
    with pytest.raises(ValueError):
        decode_gfra(payload[:-160])                                     # wrong size
    fixed_sum = bytearray(payload)
    fixed_sum[400], fixed_sum[401] = fixed_sum[401], fixed_sum[400]     # same byte sum, pixels swapped: the CRC catches it
    if fixed_sum != payload:
        with pytest.raises(ValueError):
            decode_gfra(bytes(fixed_sum))


class FakePort:
    """Answers each single-frame request with the next real frame, in small pieces, as a serial port does."""

    def __init__(self, data, answer=True):
        payload, end = parse_gfra(data)
        self.frames = [data[16:end], data[end:]]
        self.written, self.pending, self.answer, self.closed = [], b'', answer, False

    def write(self, b):
        self.written.append(b)
        if b == senxor_command('WREG', 'B101') and self.answer and self.frames:
            self.pending += b'   #0008WREG01FD' + self.frames.pop(0)

    def read(self, n):
        out, self.pending = self.pending[:min(n, 700)], self.pending[700:]
        return out

    def reset_input_buffer(self):
        pass

    def close(self):
        self.closed = True


def test_the_driver_asks_for_each_frame():
    port = FakePort(real_capture())
    src = open_source('serial:/dev/ttyACM0')
    assert isinstance(src, SerialThermal) and (src.device, src.baud, src.rows, src.cols) == ('/dev/ttyACM0', 921600, 62, 80)
    src.open = lambda: port
    t1, t2 = src.read(fresh=True), src.read()
    assert t1.shape == t2.shape == (62, 80) and src.header['frame'] == 1
    assert port.written == [senxor_command('WREG', 'B101')] * 2
    src.timeout = 0.2
    assert src.read() is None                                           # no third frame: None, not an exception
    src.close()
    assert port.closed and src.port is None


def test_the_driver_without_a_module():
    src = open_source('serial:/dev/ttyUSB1:115200:62x80')
    assert (src.device, src.baud, src.rows, src.cols) == ('/dev/ttyUSB1', 115200, 62, 80)
    src = SerialThermal('/nonexistent/ttyACM9', timeout=0.2)
    with pytest.raises(RuntimeError, match='串口红外'):                 # no pyserial or no device: a clear error
        src.read()
    assert src.port is None
    with pytest.raises(ValueError):
        open_source('ftp:/dev/x')
