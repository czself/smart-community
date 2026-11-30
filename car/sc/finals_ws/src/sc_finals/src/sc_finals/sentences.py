"""Official terminal sentences and one-shot cross-station summaries."""

import math
import re


BINS = {
    'recyclable': '可回收',
    'other': '其他',
    'kitchen': '厨余',
    'hazardous': '有害',
}

GARBAGE = {}
for _bin, _items in (
    ('kitchen', ('果核', '鱼骨', '菜叶', '面包', '茶渣', '剩饭')),
    ('recyclable', ('塑料瓶', '报纸', '玻璃瓶', '易拉罐', '旧衣物', '纸箱')),
    ('other', ('烟头', '用过纸巾', '破陶瓷', '贝壳', '一次性筷子', '废弃眼镜')),
    ('hazardous', ('纽扣电池', '荧光灯', '废胶卷', '油漆', '药片', '水银温度计')),
):
    for _item in _items:
        GARBAGE[_item] = _bin
del _bin, _items, _item

_LIGHTS = {
    'red': '红灯',
    'yellow': '黄灯',
    'green': '绿灯',
    'unknown': '未知灯态',
}


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Expected a nonempty string')


def _integer(value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError('Invalid integer')


def _boolean(value):
    if type(value) is not bool:
        raise ValueError('Expected a boolean')


def _fields(value, *keys):
    if not isinstance(value, dict) or any(key not in value for key in keys):
        raise ValueError('Missing required fields')


def _street_dict(value):
    if not isinstance(value, dict):
        raise ValueError('Expected a street dictionary')
    for street in value:
        _text(street)


def light_line(index: int, state: str, action: str) -> str:
    _integer(index, 1)
    if not isinstance(state, str) or state not in _LIGHTS:
        raise ValueError('Invalid light state')
    if not isinstance(action, str) or action not in ('wait', 'go'):
        raise ValueError('Invalid action')
    return '第{}处红绿灯为{}，{}'.format(
        index, _LIGHTS[state], '停车等待' if action == 'wait' else '通行')


def people_line(streets: dict) -> str:
    _street_dict(streets)
    if not streets:
        raise ValueError('No people data')
    for facts in streets.values():
        _fields(facts, 'total', 'non_community')
        _integer(facts['total'])
        _integer(facts['non_community'])
        if facts['non_community'] > facts['total']:
            raise ValueError('Non-community count exceeds total')
    names = sorted(streets)
    total = sum(streets[name]['total'] for name in names)
    counts = '，'.join(
        '{}街人数{}人'.format(name, streets[name]['total']) for name in names)
    outsiders = [
        '{}名非社区人员在{}街'.format(streets[name]['non_community'], name)
        for name in names if streets[name]['non_community']
    ]
    ending = '发现' + '，'.join(outsiders) if outsiders else '未发现非社区人员'
    return '社区内共有{}人，其中{}，{}'.format(total, counts, ending)


def garbage_line(bin: str, is_open, item) -> str:
    if not isinstance(bin, str) or bin not in BINS:
        raise ValueError('Invalid bin')
    if is_open is not None:
        _boolean(is_open)
    if item is not None and (not isinstance(item, str) or item not in GARBAGE):
        raise ValueError('Invalid garbage item')
    state = '未识别' if is_open is None else ('为打开' if is_open else '为关闭')
    line = BINS[bin] + '垃圾桶状态' + state
    if item is None:
        return line + '，垃圾桶里的垃圾未识别'
    return line + '，垃圾桶里的垃圾为' + item + '，投放' + (
        '正确' if GARBAGE[item] == bin else '错误')


COLOUR_NAMES = {'grey': '灰色', 'blue': '蓝色', 'green': '绿色', 'red': '红色'}
HOW_NAMES = {'colour': '', 'elimination': '（排除法）', 'guess': '（猜测）'}


def bins_note(bins) -> str:
    """How the bins were told apart, for the terminal and the picture (not an official sentence, not uploaded):
    '（按桶身颜色认桶：1号位蓝色，2号位灰色（排除法），…）'."""
    parts = []
    for k, b in enumerate(bins, 1):
        if b.get('colour') not in COLOUR_NAMES or b.get('by', 'colour') not in HOW_NAMES:
            raise ValueError('Invalid bin colour')
        parts.append('{}号位{}{}'.format(b.get('place', k), COLOUR_NAMES[b['colour']], HOW_NAMES[b.get('by', 'colour')]))
    return '（按桶身颜色认桶：' + '，'.join(parts) + '）'


def fire_line(building, count):
    _text(building)
    _integer(count)
    if count == 0:
        return building + '未发现火灾隐患'
    return '{}发现火灾隐患{}个'.format(building, count)


def plate_line(slot, plate):
    _integer(slot, 1)
    if plate is None:
        return '{}号停车场未识别出车牌'.format(slot)
    _text(plate)
    return '{}号停车场车牌号为{}'.format(slot, plate)


def thermal_line(building, floor):
    """building 'D' -> "D座大厦在2楼处发现高温情况" (training 2026-11-09: the D tower has no name plate); floor a list
    when several floors are hot (11-20: all four heated): [2, 4] -> "D座大厦在2楼、4楼处发现高温情况"."""
    _text(building)
    floors = list(floor) if isinstance(floor, (list, tuple)) else [] if floor is None else [floor]
    if not floors:
        return building + '座大厦未发现高温情况'
    for f in floors:
        _integer(f, 1)
    return '{}座大厦在{}处发现高温情况'.format(building, '、'.join('{}楼'.format(f) for f in floors))


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('Expected a finite number')
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Expected a finite number')


def gauge_line(temperature, humidity):
    if temperature is not None:
        _number(temperature)
    if humidity is not None:
        _number(humidity)
        if not 0 <= humidity <= 100:
            raise ValueError('Humidity must be between 0 and 100')
    temp = ('温度表读数未识别。' if temperature is None
            else '温度表读数为{}度。'.format(temperature))
    humid = ('湿度表读数未识别。' if humidity is None
             else '湿度表读数为{}%。'.format(humidity))
    return temp + humid


def meter_line(reading):
    if reading is None:
        return '电表读数未识别。'
    if not isinstance(reading, str) or re.fullmatch(r'\d+(\.\d+)?', reading) is None:
        raise ValueError('Invalid meter reading')
    return '电表读数为{}kWh。'.format(reading)


def station_line(temperature, humidity, reading):
    """The station room in one sentence for the referee system, as the organisers' 接入说明, PPT p22 and example
    code write it: '电表读数为1.25kWh+温度26度、湿度26%' (the meter as read on the screen, then '+', no full stop).
    A part not read is '未识别' in its place (asked in the organisers' list); nothing read at all: ValueError."""
    if temperature is None and humidity is None and reading is None:
        raise ValueError('Nothing read at the station room')
    gauge_line(temperature, humidity)                   # the same checks as the terminal sentences
    meter = '电表读数未识别' if reading is None else meter_line(reading)[:-1]
    temp = '温度未识别' if temperature is None else '温度{}度'.format(temperature)
    humid = '湿度未识别' if humidity is None else '湿度{}%'.format(humidity)
    return meter + '+' + temp + '、' + humid


def bikes_line(streets: dict, parking):
    """E-bikes, bicycles and the other styles added at the finals are all "非机动车" (training 2026-11-09)."""
    _street_dict(streets)
    if not streets and parking is None:
        raise ValueError('No bike data')
    for count in streets.values():
        _integer(count)
    if parking is not None:
        _fields(parking, 'normal', 'fallen')
        _integer(parking['normal'])
        _integer(parking['fallen'])
    parts = [
        '{}街区有{}辆非机动车违停'.format(name, streets[name])
        if streets[name] else '{}街区未发现非机动车违停'.format(name)
        for name in sorted(streets)
    ]
    if parking is not None:
        parts.append('停车区内非机动车正常{}辆'.format(parking['normal']))
        parts.append('倒伏{}辆'.format(parking['fallen'])
                     if parking['fallen'] else '未发现倒伏')   # organisers 11-13: 0 -> 未发现
    return '，'.join(parts)


def noentry_line(present):
    _boolean(present)
    return '前方是禁止直行指示牌' if present else '前方未发现禁止通行指示牌'


def parking_line(done):
    _boolean(done)
    return '泊车完成' if done else '泊车未完成'


def _street_names(names):
    if isinstance(names, (str, bytes, dict)):
        raise ValueError('Expected a sequence of street names')
    try:
        names = tuple(names)
    except TypeError:
        raise ValueError('Expected a sequence of street names') from None
    for name in names:
        _text(name)
    if len(set(names)) != len(names):
        raise ValueError('Duplicate street names')
    return names


CATEGORIES = ('community', 'non_community')
_HOW_MANY = {2: '两', 3: '三', 4: '四'}


def merge_people(looks):
    """One street seen from several points: {point: facts} -> {'total', 'non_community', 'figures'}.
    Every point's roi spans the whole street, so each look tries to count everyone there; a look misses people
    (seen edge-on, hidden) but never sees one that is not there. Adding the looks would count the same people
    twice, so the count is the largest look, or the number of different reference figures recognised over all
    looks when that is larger (the 18 references are 18 different people: one recognised only on the other side
    was missed here). This is the least number of people that agrees with every look. Non-community people the
    same way, by their figures: one recognised from both sides counts once."""
    figures = {}
    for f in looks.values():
        figures.update(f.get('figures') or {})
    total = max([f['total'] for f in looks.values()] + [len(figures)])
    outsiders = max([f['non_community'] for f in looks.values()] +
                    [sum(c == 'non_community' for c in figures.values())])
    return {'total': total, 'non_community': outsiders, 'figures': figures}


def _figures(value):
    if not isinstance(value, dict) or any(not isinstance(k, str) or c not in CATEGORIES for k, c in value.items()):
        raise ValueError('figures must map figure ids to community / non_community')
    return dict(value)


class Summary:
    """The cross-street totals, each said once. views: {'people': {street: [points]}, 'bikes': {...}}, the points
    that look at each street: a street is complete when every one of them was seen (add) or will not be
    (drop: skipped, not reached, not on the route taken); several looks at a street are merged (merge_people, bikes:
    the largest count, they carry no identity). Without views one look completes a street (the latest wins)."""

    def __init__(self, streets=('A', 'B'), bike_streets=('A', 'B'), views=None):
        self.streets = _street_names(streets)
        self.bike_streets = _street_names(bike_streets)
        views = views or {}
        self._views = {task: {street: list(dict.fromkeys(points)) for street, points in views.get(task, {}).items()}
                       for task in ('people', 'bikes')}
        self._wait = {task: {street: set(points) for street, points in v.items()} for task, v in self._views.items()}
        self._looks = {'people': {}, 'bikes': {}}       # task -> street -> {point: facts}
        self._dropped = {}                              # point -> why it was not seen
        self._parking = None
        self._sent = {'people': False, 'bikes': False}

    def add(self, task, facts, point=None) -> list:
        if task == 'people':
            _fields(facts, 'street', 'total', 'non_community')
            street = facts['street']
            _text(street)
            if street not in self.streets:
                raise ValueError('Unexpected street')
            data = {'total': facts['total'], 'non_community': facts['non_community']}
            people_line({street: data})
            if facts.get('figures'):
                data['figures'] = _figures(facts['figures'])
            self._look('people', street, point, data)
            return self._ready('people')
        if task == 'bikes':
            _fields(facts)
            if 'area' in facts:
                if facts['area'] != 'parking':
                    raise ValueError('Unexpected area')
                _fields(facts, 'normal', 'fallen')
                data = {'normal': facts['normal'], 'fallen': facts['fallen']}
                bikes_line({}, data)
                self._parking = data
            else:
                _fields(facts, 'street', 'illegal')
                street = facts['street']
                _text(street)
                if street not in self.bike_streets:
                    raise ValueError('Unexpected street')
                bikes_line({street: facts['illegal']}, None)
                self._look('bikes', street, point, facts['illegal'])
            return self._ready('bikes')
        return []

    def mark_sent(self, task):
        """The total of task ('people' / 'bikes') was said before a rescue: never again."""
        self._sent[task] = True

    def drop(self, point, why='') -> list:
        """A look that will not come; returns the totals that are complete now, as (task, line)."""
        out = []
        for task, streets in self._wait.items():
            if any(point in wait for wait in streets.values()):
                for wait in streets.values():
                    wait.discard(point)
                if why:                                 # why '' (e.g. on the other route): nothing to say
                    self._dropped.setdefault(point, why)
                out += [(task, line) for line in self._ready(task)]
        return out

    def _look(self, task, street, point, data):
        self._looks[task].setdefault(street, {})[point or ''] = data
        self._wait[task].get(street, set()).discard(point)

    def _complete(self, task, street):
        return street in self._looks[task] and not self._wait[task].get(street)

    def street(self, task, street):
        """The merged facts of a street seen so far (None: not seen)."""
        looks = self._looks[task].get(street)
        if not looks:
            return None
        return merge_people(looks) if task == 'people' else max(looks.values())

    def _people(self):
        return {s: self.street('people', s) for s in self.streets if s in self._looks['people']}

    def _bikes(self):
        return {s: self.street('bikes', s) for s in self.bike_streets if s in self._looks['bikes']}

    def _ready(self, task):
        if self._sent[task]:
            return []
        if task == 'people' and all(self._complete('people', s) for s in self.streets):
            self._sent['people'] = True
            return [people_line(self._people())]
        if (task == 'bikes' and self._parking is not None
                and all(self._complete('bikes', s) for s in self.bike_streets)):
            self._sent['bikes'] = True
            return [bikes_line(self._bikes(), self._parking)]
        return []

    def notes(self, task) -> list:
        """How each street's looks were merged, for the terminal (not an official sentence, not uploaded): only for a
        street seen from several points or one whose other looks did not come."""
        out = []
        for street in (self.streets if task == 'people' else self.bike_streets):
            looks = {p: f for p, f in self._looks[task].get(street, {}).items() if p}
            missed = ['%s 没看：%s' % (p, self._dropped[p]) for p in self._views[task].get(street, ())
                      if p in self._dropped and p not in looks]
            name = street + ('街' if task == 'people' else '街区')
            if len(looks) >= 2:
                merged = self.street(task, street)
                if task == 'people':
                    parts = ['%s %d人（认出%d人%s）' % (p, f['total'], len(f.get('figures', {})),
                                                   '，非社区%d名' % f['non_community'] if f['non_community'] else '')
                             for p, f in looks.items()]
                    how = '；共认出%d个不同的人 → %s人数%d人，非社区人员%d名（人数取各点人数和认出人数中最大的，非社区人员按身份去重）' % (
                        len(merged['figures']), name, merged['total'], merged['non_community'])
                else:
                    parts = ['%s %d辆' % (p, n) for p, n in looks.items()]
                    how = ' → 取多的 %d辆' % merged
                line = '%s%s个观察点合并：%s%s' % (name, _HOW_MANY.get(len(looks), str(len(looks))), '，'.join(parts), how)
                out.append(line + ('（%s）' % '，'.join(missed) if missed else ''))
            elif looks and missed:
                out.append('%s只看了 %s（%s）' % (name, next(iter(looks)), '，'.join(missed)))
        return out

    def flush(self) -> list:
        return [line for _, line in self.flush_tagged()]

    def flush_tagged(self) -> list:
        """As flush(), as (task, line) pairs: 'people' or 'bikes'."""
        lines = []
        if not self._sent['people'] and self._looks['people']:
            line = people_line(self._people())
            for street in self.streets:
                if street not in self._looks['people']:
                    line += '（{}街未统计）'.format(street)
            lines.append(('people', line))
            self._sent['people'] = True
        if not self._sent['bikes'] and (self._looks['bikes'] or self._parking is not None):
            line = bikes_line(self._bikes(), self._parking)
            for street in self.bike_streets:
                if street not in self._looks['bikes']:
                    line += '（{}街区未统计）'.format(street)
            if self._parking is None:
                line += '（停车区未统计）'
            lines.append(('bikes', line))
            self._sent['bikes'] = True
        return lines
