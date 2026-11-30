"""A fake thermal camera for the desktop tests: temperature frames (rows, cols) float32 deg C showing the D tower
with a hot spot on one floor. Default size SHAPE = 62 x 80, the LSM8062 the team is buying (backends/
thermal_sources.py); the P2 Pro's is 192 x 256, and encode() turns such a frame into the raw frame OpenCV gives
for the P2 Pro in its 256 x 384 YUYV mode with CONVERT_RGB=0 (vision/thermal.py parse_p2pro).
The tower stands in rows tower_rows(shape) (0.1 and 0.9 of the height: mission.yaml's placeholder
'building_rows' [6, 56] for 62 rows) and columns 0.27-0.74 of the width.
"""
import numpy as np

SHAPE = (62, 80)                 # rows, cols
P2PRO = (192, 256)


def tower_rows(shape=SHAPE):
    return int(round(0.1 * shape[0])), int(round(0.9 * shape[0]))


def tower_cols(shape=SHAPE):
    return int(round(0.27 * shape[1])), int(round(0.74 * shape[1]))


def _blur(t, sigma):
    if sigma <= 0:
        return t
    import cv2
    return cv2.GaussianBlur(t, (0, 0), sigma)


def tower_temps(rng, floor=2, floors=4, shape=SHAPE, rows=None, cols=None, ambient=22.0, hot=65.0, blur=0.0):
    """Temperatures: room, the tower 1.5 deg warmer, a hot block in the middle of `floor` (counted from the
    ground, 1..floors; None: no hot spot). blur: Gaussian sigma in pixels (a small sensor smears a small heater)."""
    rows = tuple(rows) if rows is not None else tower_rows(shape)
    cols = tuple(cols) if cols is not None else tower_cols(shape)
    t = ambient + rng.normal(0, 0.25, shape)
    top, bottom = rows
    t[top:bottom, cols[0]:cols[1]] += 1.5
    if floor:
        if not 1 <= floor <= floors:
            raise ValueError('floor must be 1..%d' % floors)
        h = (bottom - top) / floors
        cy, cx = bottom - (floor - 0.5) * h, (cols[0] + cols[1]) // 2
        hy, hx = max(1, int(0.12 * h)), max(1, int(round(0.065 * (cols[1] - cols[0]))))
        y0, y1 = int(round(cy - hy)), int(round(cy + hy))
        t[y0:y1, cx - hx:cx + hx] = hot + rng.normal(0, 0.5, (y1 - y0, 2 * hx))
    return _blur(t.astype(np.float32), blur)


def room_temps(rng, shape=SHAPE, ambient=22.0):
    return (ambient + rng.normal(0, 0.25, shape)).astype(np.float32)


def encode(temps):
    """Raw P2 Pro frame (384, 256, 2) uint8 from P2 Pro temperatures (192, 256)."""
    temps = np.asarray(temps, np.float64)
    if temps.shape != P2PRO:
        raise ValueError('P2 Pro temperatures are 192 x 256')
    raw = np.zeros((384, 256, 2), np.uint8)
    lo, hi = float(temps.min()), float(temps.max())
    raw[:192, :, 0] = np.round(255 * (temps - lo) / max(hi - lo, 1e-6)).astype(np.uint8)
    raw[:192, :, 1] = 128
    v = np.clip(np.round((temps + 273.15) * 64), 0, 65535).astype(np.uint16)
    raw[192:, :, 0], raw[192:, :, 1] = (v & 0xFF).astype(np.uint8), (v >> 8).astype(np.uint8)
    return raw
