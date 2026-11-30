"""bright_pixels(): the colour of the bright pixels must come from per-band counts, not from a
linear hue median (red sits at both ends of OpenCV's 0-179 hue circle)."""
import cv2
import numpy as np

from sc_vision.traffic_engine import TrafficEngine, bright_pixels, hue_name


def hsv_patch(hues, s=200, v=230, width=10):
    """One row per hue value, `width` px each, all bright and saturated."""
    rows = [np.full((1, width, 3), (h, s, v), np.uint8) for h in hues]
    return np.concatenate(rows, axis=0)


def colour(hsv, box=None):
    n, hue = bright_pixels(hsv, box)
    return n, (hue_name(hue) if n else None)


def test_red_split_across_both_ends_is_red():
    n, c = colour(hsv_patch([2] * 10 + [177] * 10))      # old median ~89.5 -> 'green'
    assert n == 200 and c == 'red'


def test_red_mostly_high_end_or_low_end():
    assert colour(hsv_patch([170] * 3 + [5] * 2))[1] == 'red'
    assert colour(hsv_patch([179] * 5))[1] == 'red'
    assert colour(hsv_patch([0] * 5))[1] == 'red'


def test_single_colours():
    assert colour(hsv_patch([60] * 6))[1] == 'green'
    assert colour(hsv_patch([25] * 6))[1] == 'yellow'
    assert colour(hsv_patch([130] * 6))[1] == 'none'


def test_dominant_band_wins():
    assert colour(hsv_patch([60] * 7 + [2] * 3))[1] == 'green'
    assert colour(hsv_patch([2] * 4 + [178] * 3 + [60] * 3))[1] == 'red'     # red 70 %
    assert colour(hsv_patch([25] * 8 + [60] * 2))[1] == 'yellow'


def test_no_dominant_band_is_none():
    assert colour(hsv_patch([2] * 5 + [60] * 5))[1] == 'none'                # 50 / 50
    assert colour(hsv_patch([2] * 4 + [25] * 3 + [60] * 3))[1] == 'none'    # 40 / 30 / 30


def test_returned_hue_lies_in_the_dominant_band():
    _, hue = bright_pixels(hsv_patch([2] * 10 + [177] * 10))
    assert hue is not None and (hue < 12 or hue > 165)
    _, hue = bright_pixels(hsv_patch([60] * 10))
    assert 35 <= hue < 95


def test_mask_rule_and_empty_cases_unchanged():
    dim = hsv_patch([60] * 4, v=150)                   # V <= 190 -> not bright
    pale = hsv_patch([60] * 4, s=80)                   # S <= 110 -> not saturated
    assert bright_pixels(dim) == (0, None)
    assert bright_pixels(pale) == (0, None)
    assert bright_pixels(np.zeros((0, 5, 3), np.uint8)) == (0, None)
    mixed = np.concatenate([hsv_patch([60] * 2), dim], axis=0)
    assert bright_pixels(mixed)[0] == 20


def test_box_crop():
    hsv = np.zeros((40, 40, 3), np.uint8)
    hsv[10:20, 10:20] = (177, 200, 230)
    hsv[25:35, 25:35] = (60, 200, 230)
    n, c = colour(hsv, (10, 10, 20, 20))
    assert n == 100 and c == 'red'
    n, c = colour(hsv, (24.6, 24.6, 35.2, 35.2))       # rounded like before
    assert n == 100 and c == 'green'
    assert bright_pixels(hsv, (-5, -5, 0, 0)) == (0, None)


def test_hue_name_unchanged():
    assert [hue_name(h) for h in (0, 11, 12, 34, 35, 94, 95, 165, 166, 179)] == \
        ['red', 'red', 'yellow', 'yellow', 'green', 'green', 'none', 'none', 'red', 'red']


def test_engine_fallback_uses_the_fix(tmp_path):
    params = tmp_path / 'p.json'
    params.write_text('{"reference_v70": {"red": 100, "yellow": 100, "green": 100}, '
                      '"off_agreement_max": 2.0, "on_ratio_min": 1.5, "raw_on_min": 120}')
    img_hsv = np.zeros((300, 400, 3), np.uint8)
    img_hsv[20:40, 50:60] = (1, 255, 255)              # bright red lamp whose hue straddles 0 / 179
    img_hsv[20:40, 60:70] = (178, 255, 255)
    img = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR)
    out = TrafficEngine(str(params)).infer(img)
    assert out['fallback']['pixels'] >= 300
    assert out['fallback']['state'] == 'red'
