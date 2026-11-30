"""cmd_guard: the vendor's base_controller writes a velocity to the board only when /cmd_vel arrives, and the base keeps
it (field test 2026-11-11, on the stand: 0.2 m/s held for 4 s after the commands stopped; nothing sent when the node
exits). cmd_guard passes /cmd_vel on to /cmd_vel_safe, where the vendor's node listens in our launch files, and sends
zeros when the commands stop after a moving one: a crashed finals_node or move_base no longer leaves the car driving."""
import os
import xml.etree.ElementTree as ET

import pytest

from sc_finals import screen
from sc_finals.cmd_guard import CmdGuard

LAUNCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'launch')
STOP = (0.0, 0.0, 0.0)
GO = (0.2, 0.0, 0.0)
BRINGUP = '$(find mobot_nav)/launch/bringup_robot.launch'


def run(guard, events, until, step=0.05):
    """events: {time: velocity} arriving; the guard ticks every `step` s (as the node's timer). [(time, sent)]."""
    out = []
    for k in range(int(round(until / step)) + 1):
        t = round(k * step, 6)
        for at, v in events.items():
            if abs(at - t) < 1e-6:
                out += [(t, w) for w in guard.command(t, v)]
        if guard.tick(t)[0]:
            out.append((t, STOP))
    return out


def test_commands_are_passed_on_as_they_are():
    g = CmdGuard(timeout_s=0.5)
    assert g.command(0.0, (0.08, -0.02, 0.3)) == [(0.08, -0.02, 0.3)]
    assert g.command(0.1, STOP) == [STOP]
    assert g.tick(5.0) == (False, None)                     # stopped by the sender itself: nothing more to do


def test_silence_after_a_moving_command_sends_zeros():
    sent = run(CmdGuard(timeout_s=0.5, zeros=3, gap_s=0.1), {0.0: GO, 0.1: GO}, until=2.0)
    assert [v for _, v in sent] == [GO, GO, STOP, STOP, STOP]
    zeros = [t for t, v in sent if v == STOP]
    assert 0.6 - 1e-6 <= zeros[0] <= 0.66 and all(0.1 - 1e-6 <= b - a <= 0.16 for a, b in zip(zeros, zeros[1:]))


def test_the_terminal_hears_once_per_stop():
    g = CmdGuard(timeout_s=0.5, zeros=3, gap_s=0.1)
    g.command(0.0, (0.08, 0.0, 0.3))
    assert g.tick(0.4) == (False, None)
    assert g.tick(0.55) == (True, '[底盘] 0.5 s 没收到速度指令（最后一条 vx 0.08 m/s、vy 0.00 m/s、wz 0.30 rad/s），已发停车')
    assert [g.tick(t) for t in (0.67, 0.78, 0.9, 1.5)] == [(True, None), (True, None), (False, None), (False, None)]


def test_navigation_at_5_hz_is_never_cut_off():
    """move_base sends at controller_frequency 5 Hz (the vendor's move_base_params.yaml): 0.2 s apart."""
    v = (0.15, 0.0, 0.1)
    sent = run(CmdGuard(timeout_s=0.5), {round(0.2 * k, 6): v for k in range(15)}, until=3.0)
    assert [w for _, w in sent] == [v] * 15
    sent = run(CmdGuard(timeout_s=0.5), {0.0: v, 0.4: v, 0.8: STOP}, until=3.0)
    assert [w for _, w in sent] == [v, v, STOP]              # its own zero at the goal: nothing added


def test_a_new_command_after_a_stop_is_guarded_again():
    turn = (0.0, 0.0, 0.3)
    sent = run(CmdGuard(timeout_s=0.5, zeros=2, gap_s=0.1), {0.0: GO, 2.0: turn}, until=4.0)
    assert [v for _, v in sent] == [GO, STOP, STOP, turn, STOP, STOP]
    zeros = [t for t, v in sent if v == STOP]
    assert 0.5 - 1e-6 <= zeros[0] <= 0.56 and 2.5 - 1e-6 <= zeros[2] <= 2.56
    # a command while the zeros go out: they stop there, and a zero from the sender ends it
    sent = run(CmdGuard(timeout_s=0.5, zeros=3, gap_s=0.1), {0.0: GO, 0.6: GO, 0.65: STOP}, until=2.0)
    assert [v for _, v in sent] == [GO, STOP, GO, STOP]


def parse(name):
    return ET.parse(os.path.join(LAUNCH, name)).getroot()


def test_the_vendor_base_listens_to_the_guard():
    base = parse('finals_base.launch')
    (g,) = [e for e in base.findall('group') if e.get('if') == '$(arg guard)']
    assert [(r.get('from'), r.get('to')) for r in g.findall('remap')] == [('cmd_vel', 'cmd_vel_safe')]
    assert [i.get('file') for i in g.findall('include')] == [BRINGUP]
    assert [i.get('file') for i in base.findall('include') if i.get('unless') == '$(arg guard)'] == [BRINGUP]  # guard:=false
    (node,) = [n for n in base.findall('node') if n.get('type') == 'cmd_guard.py']
    assert node.get('if') == '$(arg guard)' and node.get('respawn') == 'true'
    assert {p.get('name'): p.get('value') for p in node.findall('param')} == {'timeout_s': '$(arg cmd_timeout)'}
    assert {a.get('name'): a.get('default') for a in base.findall('arg')} == {'guard': 'true', 'cmd_timeout': '0.5'}


def test_the_chassis_is_always_started_with_the_guard():
    for name in ('finals_chassis.launch', 'finals.launch'):
        text = open(os.path.join(LAUNCH, name), encoding='utf-8').read()
        assert BRINGUP not in text, name                         # only through finals_base.launch
        (inc,) = [i for i in parse(name).iter('include') if i.get('file') == '$(find sc_finals)/launch/finals_base.launch']
        assert {a.get('name'): a.get('value') for a in inc.findall('arg')} == {
            'guard': '$(arg guard)', 'cmd_timeout': '$(arg cmd_timeout)'}, name
    fake = parse('finals_fake.launch')                           # the desktop fake car behind the same guard
    (node,) = [n for n in fake.findall('node') if n.get('type') == 'cmd_guard.py']
    assert node.get('if') == '$(arg guard)'
    (nav,) = [n for n in fake.findall('node') if n.get('type') == 'fake_nav.py']
    assert [(p.get('if'), p.get('value')) for p in nav.findall('param') if p.get('name') == 'cmd_topic'] == [
        ('$(arg guard)', '/cmd_vel_safe')]


def test_the_new_launch_arguments_go_to_their_terminals():
    got = screen.split_args(['guard:=false', 'cmd_timeout:=0.8'])
    assert got == {'chassis': ['guard:=false', 'cmd_timeout:=0.8'], 'nav': [], 'vision': []}


def test_the_fine_approach_arguments_are_gone():
    # organisers 2026-11-13: no /cmd_vel of our own after move_base has arrived, so nothing to set for it
    for a in ('fine_min_speed:=0.1', 'fine_min_turn:=0.35', 'fine_tol_m:=0.04', 'fine_tol_rad:=0.08', 'fine_timeout_s:=4'):
        with pytest.raises(ValueError):
            screen.split_args([a])
