"""Official terminal sentences (rules 2026-10-30 p25-p27) and the cross-station summary."""
import pytest

from sc_finals import sentences as S


def test_light_line():
    assert S.light_line(1, 'red', 'wait') == '第1处红绿灯为红灯，停车等待'
    assert S.light_line(2, 'green', 'go') == '第2处红绿灯为绿灯，通行'
    assert S.light_line(1, 'yellow', 'wait') == '第1处红绿灯为黄灯，停车等待'
    assert S.light_line(2, 'unknown', 'wait') == '第2处红绿灯为未知灯态，停车等待'
    for bad in [(0, 'red', 'wait'), (1, 'blue', 'wait'), (1, 'red', 'run')]:
        with pytest.raises(ValueError):
            S.light_line(*bad)


def test_people_line():
    assert S.people_line({'A': {'total': 8, 'non_community': 1}, 'B': {'total': 10, 'non_community': 1}}) == \
        '社区内共有18人，其中A街人数8人，B街人数10人，发现1名非社区人员在A街，1名非社区人员在B街'
    assert S.people_line({'B': {'total': 8, 'non_community': 0}, 'A': {'total': 8, 'non_community': 2}}) == \
        '社区内共有16人，其中A街人数8人，B街人数8人，发现2名非社区人员在A街'
    assert S.people_line({'A': {'total': 8, 'non_community': 0}, 'B': {'total': 8, 'non_community': 0}}) == \
        '社区内共有16人，其中A街人数8人，B街人数8人，未发现非社区人员'
    assert S.people_line({'A': {'total': 0, 'non_community': 0}}) == '社区内共有0人，其中A街人数0人，未发现非社区人员'
    for bad in [{}, {'A': {'total': 1, 'non_community': 2}}, {'A': {'total': -1, 'non_community': 0}},
                {'A': {'total': 3}}]:
        with pytest.raises(ValueError):
            S.people_line(bad)


def test_garbage_table_and_line():
    assert len(S.GARBAGE) == 24
    assert sorted(set(S.GARBAGE.values())) == ['hazardous', 'kitchen', 'other', 'recyclable']
    assert all(list(S.GARBAGE.values()).count(b) == 6 for b in S.BINS)
    assert S.GARBAGE['塑料瓶'] == 'recyclable' and S.GARBAGE['鱼骨'] == 'kitchen'
    assert S.GARBAGE['纽扣电池'] == 'hazardous' and S.GARBAGE['烟头'] == 'other'
    assert S.BINS == {'recyclable': '可回收', 'other': '其他', 'kitchen': '厨余', 'hazardous': '有害'}
    assert S.garbage_line('recyclable', True, '塑料瓶') == '可回收垃圾桶状态为打开，垃圾桶里的垃圾为塑料瓶，投放正确'
    assert S.garbage_line('kitchen', False, '药片') == '厨余垃圾桶状态为关闭，垃圾桶里的垃圾为药片，投放错误'
    assert S.garbage_line('other', True, None) == '其他垃圾桶状态为打开，垃圾桶里的垃圾未识别'
    assert S.garbage_line('hazardous', None, '油漆') == '有害垃圾桶状态未识别，垃圾桶里的垃圾为油漆，投放正确'
    for bad in [('glass', True, '塑料瓶'), ('other', True, '石头')]:
        with pytest.raises(ValueError):
            S.garbage_line(*bad)


def test_single_lines():
    assert S.fire_line('晨光大厦', 5) == '晨光大厦发现火灾隐患5个'
    assert S.fire_line('锦绣大厦', 0) == '锦绣大厦未发现火灾隐患'
    assert S.plate_line(1, '苏AN325J') == '1号停车场车牌号为苏AN325J'
    assert S.plate_line(3, None) == '3号停车场未识别出车牌'
    assert S.thermal_line('D', 2) == 'D座大厦在2楼处发现高温情况'      # training 2026-11-09 p19
    assert S.thermal_line('D', None) == 'D座大厦未发现高温情况'
    assert S.gauge_line(26, 54) == '温度表读数为26度。湿度表读数为54%。'
    assert S.gauge_line(None, 54) == '温度表读数未识别。湿度表读数为54%。'
    assert S.gauge_line(-3, None) == '温度表读数为-3度。湿度表读数未识别。'
    assert S.meter_line('235.1') == '电表读数为235.1kWh。'
    assert S.meter_line('1200') == '电表读数为1200kWh。'
    assert S.meter_line(None) == '电表读数未识别。'
    assert S.noentry_line(True) == '前方是禁止直行指示牌'
    assert S.noentry_line(False) == '前方未发现禁止通行指示牌'
    assert S.parking_line(True) == '泊车完成' and S.parking_line(False) == '泊车未完成'
    for call in [lambda: S.fire_line('', 1), lambda: S.fire_line('晨光大厦', -1), lambda: S.plate_line(0, 'x'),
                 lambda: S.thermal_line('D', 0), lambda: S.meter_line('23a.1'), lambda: S.meter_line('1.2.3'),
                 lambda: S.meter_line(''), lambda: S.gauge_line(26, 101), lambda: S.gauge_line(26, -1)]:
        with pytest.raises(ValueError):
            call()


def test_bikes_line():
    assert S.bikes_line({'A': 2, 'B': 0}, {'normal': 5, 'fallen': 2}) == \
        'A街区有2辆非机动车违停，B街区未发现非机动车违停，停车区内非机动车正常5辆，倒伏2辆'
    assert S.bikes_line({'B': 1, 'A': 0}, {'normal': 6, 'fallen': 0}) == \
        'A街区未发现非机动车违停，B街区有1辆非机动车违停，停车区内非机动车正常6辆，未发现倒伏'
    assert S.bikes_line({'A': 1}, None) == 'A街区有1辆非机动车违停'
    assert S.bikes_line({}, {'normal': 0, 'fallen': 3}) == '停车区内非机动车正常0辆，倒伏3辆'
    for bad in [({}, None), ({'A': -1}, None), ({}, {'normal': 1}), ({}, {'normal': 1, 'fallen': -2})]:
        with pytest.raises(ValueError):
            S.bikes_line(*bad)


def test_summary_people_emitted_once_when_complete():
    s = S.Summary()
    assert s.add('people', {'street': 'A', 'total': 7, 'non_community': 1}) == []
    assert s.add('people', {'street': 'A', 'total': 8, 'non_community': 1}) == []        # latest wins
    out = s.add('people', {'street': 'B', 'total': 10, 'non_community': 1})
    assert out == ['社区内共有18人，其中A街人数8人，B街人数10人，发现1名非社区人员在A街，1名非社区人员在B街']
    assert s.add('people', {'street': 'B', 'total': 11, 'non_community': 1}) == []       # never twice
    assert s.flush() == []
    assert s.add('fire', {'building': '晨光大厦', 'count': 2}) == []


def test_summary_bikes_and_flush():
    s = S.Summary()
    assert s.add('bikes', {'street': 'A', 'illegal': 2}) == []
    assert s.add('bikes', {'area': 'parking', 'normal': 5, 'fallen': 2}) == []
    out = s.add('bikes', {'street': 'B', 'illegal': 0})
    assert out == ['A街区有2辆非机动车违停，B街区未发现非机动车违停，停车区内非机动车正常5辆，倒伏2辆']
    s2 = S.Summary()
    s2.add('people', {'street': 'A', 'total': 8, 'non_community': 1})
    s2.add('bikes', {'street': 'B', 'illegal': 1})
    assert s2.flush() == ['社区内共有8人，其中A街人数8人，发现1名非社区人员在A街（B街未统计）',
                          'B街区有1辆非机动车违停（A街区未统计）（停车区未统计）']
    assert s2.flush() == []
    assert s2.add('people', {'street': 'B', 'total': 3, 'non_community': 0}) == []      # already flushed
    assert S.Summary().flush() == []


def test_summary_custom_streets_and_bad_facts():
    s = S.Summary(streets=('A',), bike_streets=('A',))
    assert s.add('people', {'street': 'A', 'total': 5, 'non_community': 0}) == \
        ['社区内共有5人，其中A街人数5人，未发现非社区人员']
    assert s.add('bikes', {'street': 'A', 'illegal': 0}) == []
    assert s.add('bikes', {'area': 'parking', 'normal': 1, 'fallen': 1}) == ['A街区未发现非机动车违停，停车区内非机动车正常1辆，倒伏1辆']
    for task, facts in [('people', {'street': 'C', 'total': 1, 'non_community': 0}), ('people', {'total': 1}),
                        ('bikes', {'street': 'A'}), ('bikes', {'area': 'garage', 'normal': 1, 'fallen': 0})]:
        with pytest.raises(ValueError):
            S.Summary().add(task, facts)


def test_station_line_in_the_organisers_format():
    """接入说明 / PPT p22 / the example code: one upload for the station room, the meter first, no full stop; a part
    not read is written '未识别' in its place (asked in question 3 of the organisers' list)."""
    from sc_finals.sentences import station_line
    assert station_line(26, 54, '235.1') == '电表读数为235.1kWh+温度26度、湿度54%'
    assert station_line(26, 54, '1.25') == '电表读数为1.25kWh+温度26度、湿度54%'          # as read: no rounding
    assert station_line(26, 54, None) == '电表读数未识别+温度26度、湿度54%'
    assert station_line(None, 54, '235.1') == '电表读数为235.1kWh+温度未识别、湿度54%'
    assert station_line(-3, None, '20.5') == '电表读数为20.5kWh+温度-3度、湿度未识别'
    with pytest.raises(ValueError):
        station_line(None, None, None)                              # nothing read: nothing to send
    for bad in ((26, 140, '1.2'), (26, 54, '1,2'), ('26', 54, '1.2')):
        with pytest.raises(ValueError):
            station_line(*bad)


def test_zero_counts_say_not_found():
    # organisers 2026-11-13 (answer 6): a count of 0 is written as "未发现…"
    from sc_finals import report
    from sc_finals.types import Result
    assert S.bikes_line({'A': 0}, None) == 'A街区未发现非机动车违停'
    assert S.bikes_line({}, {'normal': 3, 'fallen': 0}) == '停车区内非机动车正常3辆，未发现倒伏'
    park = Result('bikes', 'bike_park', {'area': 'parking', 'normal': 3, 'fallen': 0}, [], None)
    assert report.lines_for(park) == ['停车区内非机动车正常3辆，未发现倒伏']
    street = Result('people', 'A_street', {'street': 'A', 'total': 5, 'non_community': 0}, [], None)
    assert report.lines_for(street) == ['A街人数5人，未发现非社区人员']
