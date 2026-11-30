"""Exposure and gain of the Dabai colour camera, set once before a round through the vendor driver's services
(OrbbecSDK_ROS 1.4.2: /camera/set_color_auto_exposure std_srvs/SetBool, /camera/set_color_exposure and
/camera/set_color_gain orbbec_camera/SetInt32); the launch arguments color_exposure / color_gain (finals.launch).

Measured on the car 2026-11-17 (runs/finals/exposure_1117/NOTES.md): exposure 1-5000 in 0.1 ms (the UVC control
exposure_time_absolute; above 1000 the frame takes as long as the exposure, 10 fps no more), gain 0-100 (strong: 25 at
exposure 100 took the picture from 148 to 203). The driver's own launch argument enable_color_auto_exposure:=false
gives a black picture until a value is written, so the camera is always started with auto exposure and switched here:
- a value written while auto exposure is on changes nothing (the service still says success);
- written right after auto exposure is switched off it is lost: 3 of 3 at 0 s; at 0.5 s 2 of 2 and at 1 s 3 of 3
  taken; a lost one written again 1.5 s later was taken 3 of 3. So: auto on, SETTLE_S, auto off, GAP_S, the value,
  AGAIN_S, the value again;
- out-of-range values are ignored with success, and get_color_exposure gives the last value written, not the one in
  use: only the picture tells (one more write when it is black);
- the gain stays across restarts of the driver (the exposure does not), so it is always written, 0 included.
White balance cannot be held: the driver has no such property for this camera, and once the driver has run the
camera's /dev/video nodes are gone (v4l2-ctl cannot reach it).
Pure Python: apply() takes the camera as an object with set_auto / set_exposure / set_gain (raising on failure) and
brightness() (mean grey 0-255 of a fresh frame, or None); backends/ros1.py gives it the driver's services.
"""
import time

EXPOSURE_MAX = 5000         # exposure_time_absolute 1-5000, in 0.1 ms
GAIN_MAX = 100
SETTLE_S = 3.0              # auto exposure running before it is switched off (on the car 3 s: all taken)
GAP_S = 1.0                 # auto off -> the value (0 s: 3 of 3 lost; 0.5 s 2 of 2, 1 s 3 of 3 taken)
AGAIN_S = 1.5               # the value once more after this (a lost one taken 3 of 3)
SLOW_FRAMES = 1000          # above this (100 ms) a frame takes as long as the exposure: fewer than 10 a second
DARK, BRIGHT = 5.0, 250.0   # mean grey of a picture that is black / white


def parse(exposure, gain):
    """Launch values -> (exposure, gain, problems): exposure None = not given (nothing is set), 0 = auto exposure,
    1-5000 = fixed (0.1 ms); gain 0-100, not given = 0. A value out of range or not a whole number is a problem (a line
    to warn with) and falls back to auto exposure / gain 0."""
    problems = []
    e = '' if exposure is None else str(exposure).strip()
    if e == '':
        e = None
    elif e.lower() == 'auto':
        e = 0
    else:
        try:
            e = int(e)
            if not 0 <= e <= EXPOSURE_MAX:
                raise ValueError
        except ValueError:
            problems.append('color_exposure:=%s 不对（要 auto 或 1-%d 的整数，单位 0.1 ms），改用自动曝光' % (exposure, EXPOSURE_MAX))
            e = 0
    g = '' if gain is None else str(gain).strip()
    try:
        g = int(g) if g else 0
        if not 0 <= g <= GAIN_MAX:
            raise ValueError
    except ValueError:
        problems.append('color_gain:=%s 不对（要 0-%d 的整数），改用 0' % (gain, GAIN_MAX))
        g = 0
    return e, g, problems


def apply(cam, exposure, gain=0, sleep=time.sleep, log=print, warn=print):
    """Gain, then auto exposure on; for a fixed exposure (1-5000) then the sequence measured on the car (module doc)
    and a look at the picture. True when it is set (a white picture or a slow frame rate only warns); False when a
    service failed (auto exposure is switched back on if it can be) or the picture stays black. Never raises."""
    try:
        cam.set_gain(gain)
        cam.set_auto(True)
        if not exposure:
            log('彩色相机：自动曝光，增益 %d' % gain)
            return True
        sleep(SETTLE_S)
        cam.set_auto(False)
        sleep(GAP_S)
        cam.set_exposure(exposure)
        sleep(AGAIN_S)
        cam.set_exposure(exposure)
        b = cam.brightness()
        if b is not None and b < DARK:          # the car after a start in manual: black until written again
            cam.set_exposure(exposure)
            sleep(AGAIN_S)
            b = cam.brightness()
    except Exception as e:
        try:
            cam.set_auto(True)
        except Exception:
            pass
        warn('设彩色曝光没成功（%s: %s），用自动曝光' % (type(e).__name__, e))
        return False
    ms = exposure / 10.0
    if exposure > SLOW_FRAMES:
        warn('彩色曝光 %.1f ms 超过 100 ms：每帧至少这么长，10 帧/s 会降帧' % ms)
    if b is not None and b < DARK:
        warn('彩色相机设了固定曝光 %d（%.1f ms），可画面几乎全黑（亮度 %.0f）：曝光太小，或者相机没接受' % (exposure, ms, b))
        return False
    if b is not None and b > BRIGHT:
        warn('彩色相机固定曝光 %d（%.1f ms）、增益 %d，画面几乎全白（亮度 %.0f）：曝光或增益太大' % (exposure, ms, gain, b))
    log('彩色相机：固定曝光 %d（%.1f ms），增益 %d，画面亮度%s' % (
        exposure, ms, gain, '未知（没取到图）' if b is None else ' %.0f' % b))
    return True
