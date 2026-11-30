"""InfiRay P2 Pro frames -> temperatures, hot spots, floor of a hot spot, false colour."""
import numpy as np
import pytest

from sc_finals.vision.thermal import Spot, colorize, floor_of, hotspots, parse_p2pro


def make_raw(temps_c, gray=None):
    """Build a 256x384 YUYV frame as OpenCV returns it with CONVERT_RGB=0: (384, 256, 2) uint8."""
    raw = np.zeros((384, 256, 2), np.uint8)
    if gray is not None:
        raw[:192, :, 0] = gray
    v = np.round((temps_c + 273.15) * 64).astype(np.uint16)
    raw[192:, :, 0] = (v & 0xFF).astype(np.uint8)
    raw[192:, :, 1] = (v >> 8).astype(np.uint8)
    return raw


def scene(base=24.0):
    t = np.full((192, 256), base, np.float32)
    t[50:60, 100:120] = 70.0          # 10 x 20 hot block, peak 75 in one pixel
    t[55, 110] = 75.0
    t[150:154, 30:34] = 45.0          # 4 x 4 warm block
    return t


def test_parse_shapes_and_values():
    t = scene()
    gray = np.tile(np.arange(256, dtype=np.uint8), (192, 1))
    g, temps = parse_p2pro(make_raw(t, gray))
    assert g.shape == (192, 256) and g.dtype == np.uint8 and (g == gray).all()
    assert temps.shape == (192, 256) and temps.dtype == np.float32
    assert np.abs(temps - t).max() < 0.01
    flat = make_raw(t).reshape(1, -1)
    assert np.abs(parse_p2pro(flat)[1] - t).max() < 0.01
    assert np.abs(parse_p2pro(make_raw(t).reshape(-1))[1] - t).max() < 0.01


def test_parse_little_endian():
    raw = np.zeros((384, 256, 2), np.uint8)
    raw[192, 0] = (0x34, 0x12)                  # value 0x1234 = 4660 -> 4660/64 - 273.15
    temps = parse_p2pro(raw)[1]
    assert temps[0, 0] == pytest.approx(4660 / 64 - 273.15, abs=1e-3)


def test_parse_rejects_bad_frames():
    for bad in [np.zeros((384, 256, 2), np.uint16), np.zeros((192, 256, 2), np.uint8), np.zeros((10,), np.uint8),
                np.zeros((384, 256, 3), np.uint8), [1, 2, 3]]:
        with pytest.raises(ValueError):
            parse_p2pro(bad)


def test_hotspots_finds_and_sorts():
    spots = hotspots(scene())
    assert len(spots) == 2 and all(isinstance(s, Spot) for s in spots)
    hot, warm = spots
    assert hot.box == (100, 50, 120, 60) and hot.area == 200
    assert hot.peak_c == pytest.approx(75.0) and hot.mean_c == pytest.approx((199 * 70 + 75) / 200)
    assert hot.centroid == pytest.approx((109.5, 54.5), abs=0.1)
    assert warm.box == (30, 150, 34, 154) and warm.area == 16


def test_hotspots_thresholds():
    t = scene()
    assert len(hotspots(t, delta_c=30.0)) == 1                 # 24 + 30 = 54: only the 70 deg block
    assert len(hotspots(t, min_c=50.0)) == 1                   # max(24 + 8, 50)
    assert len(hotspots(t, min_area=17)) == 1                  # the 16 px block is dropped
    assert hotspots(np.full((192, 256), 30.0, np.float32)) == []
    many = np.full((100, 100), 20.0, np.float32)
    for i in range(8):
        many[5 + 10 * i:8 + 10 * i, 5:8] = 50.0 + i
    got = hotspots(many, max_spots=5)
    assert len(got) == 5 and [round(s.peak_c) for s in got] == [57, 56, 55, 54, 53]


def test_hotspots_8_connectivity_and_nan():
    t = np.full((50, 50), 20.0, np.float32)
    for k in range(6):                                          # a diagonal line is one 8-connected spot
        t[10 + k, 10 + k] = 60.0
    t[0, 0] = np.nan
    spots = hotspots(t, min_area=4)
    assert len(spots) == 1 and spots[0].area == 6 and spots[0].box == (10, 10, 16, 16)
    with pytest.raises(ValueError):
        hotspots(np.zeros((4, 4, 3), np.float32))


def test_floor_of():
    assert floor_of(300, 0, 300, 3) == 1                       # ground line
    assert floor_of(250, 0, 300, 3) == 1
    assert floor_of(200, 0, 300, 3) == 2                       # boundary goes to the upper floor
    assert floor_of(150, 0, 300, 3) == 2
    assert floor_of(50, 0, 300, 3) == 3
    assert floor_of(0, 0, 300, 3) == 3                         # roof line
    assert floor_of(-1, 0, 300, 3) is None and floor_of(301, 0, 300, 3) is None
    assert floor_of(120.5, 100.0, 200.0, 4) == 4
    for bad in [(10, 100, 100, 3), (10, 200, 100, 3), (10, 0, 100, 0)]:
        with pytest.raises(ValueError):
            floor_of(*bad)


def test_rows_from_the_hot_spots_of_each_floor():
    """building_rows from the hot spot rows of floors 1..n (floor 1 at the bottom): evenly spaced floors, the
    building half a floor beyond the outer spots; floor_of puts each spot back on its floor."""
    from sc_finals.vision.thermal import rows_from_floors
    assert rows_from_floors([47, 41, 35, 29]) == ([26, 50], [1, 2, 3, 4])
    assert rows_from_floors([49.5, 36.5, 24.5, 11.5]) == ([5, 56], [1, 2, 3, 4])
    assert rows_from_floors([30, 20]) == ([15, 35], [1, 2])
    # uneven: the 2nd floor's spot lies in the 1st floor's band
    assert rows_from_floors([47, 45, 35, 29]) == ([26, 50], [1, 1, 3, 4])
    # the building reaches out of the picture (rows -1 or 65 of a 62-row picture): kept as they are, floor_of needs no
    # picture; cutting them at the edge would shift every floor's band
    assert rows_from_floors([20, 14, 8, 2]) == ([-1, 23], [1, 2, 3, 4])
    assert rows_from_floors([60, 50, 40, 30]) == ([25, 65], [1, 2, 3, 4])
    for bad in ([29, 35, 41, 47], [40, 40, 30, 20], [40]):     # upside down, two floors on one row, one floor
        with pytest.raises(ValueError):
            rows_from_floors(bad)


def test_colorize():
    t = scene()
    img = colorize(t)
    assert img.shape == (192, 256, 3) and img.dtype == np.uint8
    assert not (img[55, 110] == img[0, 0]).all()
    same = colorize(np.full((5, 6), 30.0, np.float32))
    assert same.shape == (5, 6, 3)
    fixed = colorize(t, lo=0.0, hi=100.0)
    assert fixed.shape == (192, 256, 3)
