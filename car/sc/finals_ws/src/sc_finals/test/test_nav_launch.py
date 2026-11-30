"""The navigation terminal (launch/finals_nav.launch): the vendor's map_server, AMCL and move_base (mobot_nav nav.launch,
its files unchanged) and a few of its DWA parameters, set at the launch only when given (field test 2026-11-11 on the
tiles: the base turns from 0.5 rad/s on, while the vendor's DWA turns in place at 0.1-0.5 rad/s, and from rest it may
only ask for acc_lim_x x 0.2 s = 0.1 m/s, the edge of the dead band). Not given = the vendor's value. The vendor's
acc_lim_th is not a DWA parameter on Noetic (acc_lim_theta is: dwa_local_planner's DWAPlannerConfig)."""
import os
import xml.etree.ElementTree as ET

from sc_finals import screen

LAUNCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'launch')
NAV = '$(find mobot_nav)/launch/nav.launch'
DWA = ('min_vel_theta', 'max_vel_theta', 'acc_lim_x', 'acc_lim_y', 'acc_lim_theta', 'xy_goal_tolerance',
       'yaw_goal_tolerance')


def parse(name):
    return ET.parse(os.path.join(LAUNCH, name)).getroot()


def test_dwa_parameters_are_set_only_when_given():
    nav = parse('finals_nav.launch')
    args = {a.get('name'): a.get('default') for a in nav.findall('arg')}
    assert {k: args['dwa_' + k] for k in DWA} == {k: '' for k in DWA}
    params = {p.get('name'): p for p in nav.findall('param')}
    assert sorted(params) == sorted('move_base/DWAPlannerROS/' + k for k in DWA)
    for k in DWA:
        p = params['move_base/DWAPlannerROS/' + k]
        assert p.get('if') == "$(eval arg('dwa_%s') != '')" % k, k
        assert (p.get('type'), p.get('value')) == ('double', '$(arg dwa_%s)' % k), k
    (inc,) = nav.findall('include')
    assert inc.get('file') == NAV
    children = list(nav)                         # after the vendor's: in roslaunch the later value of a parameter wins
    assert children.index(inc) < min(children.index(p) for p in params.values())


def test_the_navigation_is_always_started_through_finals_nav():
    text = open(os.path.join(LAUNCH, 'finals.launch'), encoding='utf-8').read()
    assert NAV not in text                       # vendor:=true (all in one launch) too
    (inc,) = [i for i in parse('finals.launch').iter('include')
              if i.get('file') == '$(find sc_finals)/launch/finals_nav.launch']
    passed = {a.get('name'): a.get('value') for a in inc.findall('arg')}
    assert passed == dict({'map': '$(arg map)', 'rviz': '$(arg rviz)'}, **{'dwa_' + k: '$(arg dwa_%s)' % k for k in DWA})


def test_dwa_arguments_go_to_the_navigation_terminal():
    got = screen.split_args(['map:=sandbox', 'dwa_min_vel_theta:=0.5', 'dwa_acc_lim_x:=1.0', 'dwa_xy_goal_tolerance:=0.05'])
    assert got == {'chassis': [], 'nav': ['map:=sandbox', 'dwa_min_vel_theta:=0.5', 'dwa_acc_lim_x:=1.0',
                                          'dwa_xy_goal_tolerance:=0.05'], 'vision': []}


def test_no_launch_file_passes_fine_approach_parameters():
    # organisers 2026-11-13: no /cmd_vel of our own after move_base has arrived (the goal tolerance is move_base's)
    for name in ('finals.launch', 'finals_fake.launch'):
        root = parse(name)
        names = [a.get('name') for a in root.iter('arg')] + [p.get('name') for p in root.iter('param')]
        assert not [n for n in names if n.startswith('fine')], name
