"""Plate pattern: the first character is any Chinese character, not only a province.

The finals sandbox (MO-DIGIX-BIT-SP, arrived 2026-11-07) ships plates that start with 学; the old
province-only pattern threw all three away as 'format' although OCR read them at confidence >= 0.9.
data/plates_sandbox_20261107.jpg is the user's photo of the three plate stickers (cropped, 1/5 size).
"""
import os

import cv2
import numpy as np
import pytest

from sc_vision.plate_engine import PLATE, normalize, pretty

SANDBOX = ['学A·BCDEF', '学C·88K55', '学R·00136']
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, '..', 'models', 'ocr')
PHOTO = os.path.join(HERE, 'data', 'plates_sandbox_20261107.jpg')


@pytest.mark.parametrize('raw', SANDBOX + ['学A BCDEF', '学c·88k55'])
def test_sandbox_plates_pass(raw):
    assert PLATE.fullmatch(normalize(raw))


def test_serial_o_and_i_read_as_digits():
    assert pretty(normalize('学R·OOI36')) == '学R·00136'


@pytest.mark.parametrize('raw', ['苏A·B8Q62', '豫A·3C77D', '京A·D12345'])
def test_province_plates_still_pass(raw):
    assert PLATE.fullmatch(normalize(raw))


@pytest.mark.parametrize('raw', [
    '锦绣大厦', '晨光大厦发现', 'ABCDEFG',      # building names, plain letters
    '学1BCDEF',                              # second character must be a letter
    '学ABCD', '学ABCDEFGH',                   # serial too short / too long
    'AA·BCDEF', '1A·BCDEF',                  # first character not Chinese
    '学学BCDEF',                              # two Chinese characters
])
def test_non_plates_rejected(raw):
    assert not PLATE.fullmatch(normalize(raw))


def _engine():
    pytest.importorskip('rapidocr')
    from sc_vision.plate_engine import MODELS as FILES, PlateEngine
    if not all(os.path.isfile(os.path.join(MODELS, f)) for f in FILES.values()):
        pytest.skip('OCR models not present')
    return PlateEngine(MODELS, threads=4)


@pytest.mark.parametrize('plate_px', [300, 100])
def test_real_sandbox_photo(plate_px):
    """Each plate is about 300 px wide in the stored photo; 100 px is a plate seen from ~1 m at 1280 x 720."""
    image = cv2.imdecode(np.fromfile(PHOTO, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    if plate_px != 300:
        image = cv2.resize(image, None, fx=plate_px / 300., fy=plate_px / 300., interpolation=cv2.INTER_AREA)
    result = _engine().infer(image)
    assert sorted(d['name'] for d in result['detections']) == sorted(SANDBOX)
