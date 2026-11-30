"""Has one look at a station recognised everything the station needs, and steadily (pure functions, no ROS)?

mission.Runner.observe() puts a station's result out (terminal line, picture, referee) only once check() says ok,
or when the station's time for looking is used up (user 11-16: "先识别得到所有该任务点需识别的物料后才允许拍照").
check(result, point) -> Check:
  complete  everything the task needs was found: a plate read; 4 bins, each told by its own colour (not guessed), lid
            and sticker read; both gauge needles; the meter digits; the building's name read here with confidence
            >= NAME_MIN_CONF (or read at another point: name_elsewhere) and its roof not cut; the thermal floor. Counts (people, bikes, flames) may be 0;
            the no-entry sign's absence is an answer too.
  steady    the frames of the look agree: Result.agree (share of the frames that gave the chosen answer, set by the
            recognisers) >= AGREE, i.e. 2 of 3 frames. None (not known) counts as steady. A look that is not steady
            is confirmed by a second look with the same answer (same_answer), in mission.py.
  framing   the target is all in the picture (framing.py, from the boxes the recogniser marked): turn_deg / reachable
            say how to bring it in with one move_base goal at the station (only turning is used, the lane is narrow).
The fake robot's frames carry the answers and no picture (meta 'truth'): only the answers are checked there, not the
picture or the building name (the fake has no roof plates).
'Correct' cannot be known on the car; complete + steady (+ in the picture) is what is checked, not the truth.
"""
from dataclasses import dataclass, field

from . import framing as FR

AGREE = 0.6                     # share of the frames: 2 of 3
NAME_MIN_CONF = 0.9             # a roof name read here: as mission.Runner.name_min_conf for names read elsewhere
MONO_HFOV_DEG = 57.6            # the JR DF500 at 1280 x 720 (measured 11-16 by turning the car, +-3 deg)
KINDS = {'fire': 'building', 'plate': 'plate', 'garbage': 'bins', 'gauge': 'gauge', 'meter': 'meter'}
BINS = 4
# the tasks a station waits for (looks again, turns) before the car drives on (user 11-16: "两种结合"): another look
# may change their answer. people and bikes (streets, parking area) stand with the first look; mission.py
# also waits for the roof names a station reads (params names). The no-entry sign waits in find_sign().
WAIT_TASKS = ('plate', 'garbage', 'fire', 'gauge', 'meter', 'thermal')


@dataclass
class Check:
    ok: bool
    complete: bool = True                         # answered and all in the picture
    answered: bool = True                         # every answer the task needs was found
    steady: bool = True
    why: list = field(default_factory=list)       # what is missing, in Chinese
    turn_deg: float = 0.0                         # + = turn left (ROS yaw), to bring a cut target in
    reachable: bool = True
    room_deg: float = 0.0                         # how far it may turn that way before the other side is cut


def same_answer(a, b):
    """The same facts (what is said and sent), whatever the boxes."""
    return a is not None and b is not None and not a.error and not b.error and a.facts == b.facts


def _offline(res):
    return res.frame is not None and res.task in (res.frame.meta.get('truth') or {})


def _name_conf(res):
    """The OCR confidence of the roof name read here (tasks._fire's mark '楼名 NAME CONF'), None when not read."""
    for m in res.marks:
        if m.label.startswith('楼名'):
            try:
                return float(m.label.rsplit(' ', 1)[1])
            except (IndexError, ValueError):
                return 0.0
    return None


def _missing(res, point, name_elsewhere, offline):
    f, why = res.facts, []
    if res.task == 'plate' and not f.get('plate'):
        why.append('车牌没读到')
    elif res.task == 'gauge':
        why += ['%s没读到' % n for k, n in (('temperature', '温度'), ('humidity', '湿度')) if f.get(k) is None]
    elif res.task == 'meter' and f.get('reading') is None:
        why.append('电表没读到')
    elif res.task == 'thermal' and f.get('floor') is None:
        why.append('没找到着火楼层')
    elif res.task == 'people' and f.get('total') is None:
        why.append('人数没数出来')
    elif res.task == 'fire':                    # a cut roof is the picture's (framing): no look from here helps
        if f.get('roof_cut') and (offline or not any(m.label.startswith('火焰') for m in res.marks)):
            why.append('楼顶被切，火焰可能少数')
        if not offline and not name_elsewhere and point.params.get('read_name', True):
            conf = _name_conf(res)
            if conf is None:
                why.append('楼名没读到')
            elif conf < NAME_MIN_CONF:          # 11-16 mono: 艺术大厦 half read as 术大厦
                why.append('楼名“%s”只有 %.2f，不可靠' % (f.get('building'), conf))
    elif res.task == 'garbage':
        bins = f.get('bins') or []
        want = len(point.params.get('bins') or ()) or BINS
        if len(bins) < want:
            why.append('只认出 %d 个桶（应有 %d 个）' % (len(bins), want))
        if any(b.get('by') == 'guess' for b in bins):
            why.append('桶的颜色是猜的')
        if any(b.get('open') is None for b in bins):
            why.append('有桶开闭没认出')
        if any(b.get('item') is None for b in bins):
            why.append('有桶里的垃圾没认出')
    return why


def _framing(res, point, hfov_deg):
    kind = KINDS.get(res.task)
    if res.task == 'bikes' and point.params.get('area') == 'parking':
        kind = 'parking'
    if kind is None or res.frame is None or res.frame.image is None:
        return None
    if kind == 'building' and not any(m.label.startswith('火焰') for m in res.marks):
        return None                               # no flames: nothing tells where the building is (0 is an answer)
    if kind in ('plate', 'gauge', 'meter') and not res.marks:
        return None                               # not found at all: said by _missing
    return FR.from_result(kind, res, res.frame.image, hfov_deg=hfov_deg)


def check(res, point, hfov_deg=FR.HFOV_DEG, name_elsewhere=False):
    """Check of one task's Result at `point`; hfov_deg of the camera the frames came from (the mono:
    MONO_HFOV_DEG); name_elsewhere: another point reads this building's name."""
    if res.error:
        return Check(False, False, False, False, ['出错：%s' % res.error])
    offline = _offline(res)
    why = _missing(res, point, name_elsewhere, offline)
    answered = complete = not why
    steady = res.agree is None or res.agree >= AGREE or not answered      # nothing found: nothing to agree on
    if not steady:
        why.append('几帧结果不一致（只有 %.0f%% 的帧给出这个答案）' % (100 * res.agree))
    turn, reachable, room = 0.0, True, 0.0
    fr = None if offline else _framing(res, point, hfov_deg)
    if fr is not None and not fr.ok:
        complete = False
        why += [w for w in fr.issues if w not in why]
        turn, reachable = fr.turn_deg, fr.reachable
        if turn:
            room = room_deg(res, turn, hfov_deg)
    return Check(complete and steady, complete, answered, steady, why, turn, reachable, room)


def room_deg(res, turn, hfov_deg):
    """How far (degrees) the car may turn the way of `turn` before the other side of what the recogniser marked
    reaches the margin of the picture (turning left moves the picture's content right)."""
    W = res.frame.image.shape[1]
    boxes = [m.box for m in res.marks if m.box[2] - m.box[0] < 0.95 * W        # not the roof-cut line
             and not (res.task == 'garbage' and '贴纸' in m.label)]            # the bins, not what was read on them
    if not boxes:
        return 0.0
    m = FR.MARGIN * W
    if turn > 0:
        return max(0.0, FR.turn_to_bring_in(W, max(b[2] for b in boxes), W - m, hfov_deg))
    return max(0.0, -FR.turn_to_bring_in(W, min(b[0] for b in boxes), m, hfov_deg))
