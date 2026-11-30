#!/usr/bin/env python3
"""ROS-level offline test: replay the phase-1 renders as a patrol to a running patrol_vision.

  replay_patrol.py --out <node out_dir> --node-log <node stdout file>

Run on an isolated ROS_DOMAIN_ID (scripts/p4_offline.sh uses 77), no simulation.
Publishes, like the robot would: /camera/image_raw (5 Hz, current render, stamp now),
TF map -> base_footprint (capture pose of the render) + the static URDF camera mount
base_footprint -> camera_link -> camera_optical_frame, and /patrol/event in route
order: patrol_start, upper light (light_check on a red frame*, light_stop, the real
green frame, light_go), A_north, A_north again (de-duplication), A_west, A_south,
B_north, B_east, lower light (yellow render), car_1, car_3, patrol_done.
(*) the red frame is synthetic: the upper-third strip of the red row of
runs/p1/light_cycle.png (same pose, downscaled by light_check.py) scaled back into
pose_upper_stop.png. There is no render of car 2.
Then checks observe_done (format, latency), terminal <-> image one-to-one, the
summary numbers against sc_sim.layout, de-duplication and /vision/light_state.
--no-tf publishes no TF at all (AMCL not up): the node must use the image rule.
"""
import argparse
import json
import math
import os
import re
import sys
import threading
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import offline_test as OT  # noqa: E402
from sc_vision import regions  # noqa: E402


def quat(roll, pitch, yaw):
    cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def tf_msg(parent, child, xyz, q, stamp):
    t = TransformStamped()
    t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, parent, child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = xyz
    t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
    return t


class Replay(Node):
    def __init__(self, tf_on=True):
        super().__init__('replay_patrol')
        self.tf_on = tf_on
        self.bridge = CvBridge()
        self.img_pub = self.create_publisher(Image, '/camera/image_raw', 2)
        self.ev_pub = self.create_publisher(String, '/patrol/event', 20)
        self.tfb, self.stb = TransformBroadcaster(self), StaticTransformBroadcaster(self)
        self.done, self.light_states, self.current, self.label = [], [], None, ''
        self.create_subscription(String, '/vision/observe_done', lambda m: self.done.append((time.monotonic(), m.data)), 20)
        self.create_subscription(String, '/vision/light_state',
                                 lambda m: self.light_states.append((self.label, m.data)), 50)
        now = self.get_clock().now().to_msg()
        # URDF camera mount (sc_description/urdf/sc_robot.urdf.xacro, camera_joint / camera_optical_joint)
        if tf_on:
            self.stb.sendTransform([
                tf_msg('base_footprint', 'camera_link', (0.16, 0.0, 0.12), quat(0, math.radians(-15.0), 0), now),
                tf_msg('camera_link', 'camera_optical_frame', (0.0, 0.0, 0.0), quat(-math.pi / 2, 0, -math.pi / 2), now)])
        self.create_timer(0.2, self.tick)

    def show(self, label, image, pose):
        msg = self.bridge.cv2_to_imgmsg(image, 'bgr8')
        msg.header.frame_id = 'camera_optical_frame'
        self.current, self.label = (msg, pose), label

    def tick(self):
        # stamp first, then the scene: a tick delayed between the two (GIL / DDS stall around a
        # scene switch) must not send the previous scene with a stamp after the next event
        now = self.get_clock().now().to_msg()
        if not self.current:
            return
        msg, (x, y, yaw) = self.current
        if self.tf_on:
            self.tfb.sendTransform(tf_msg('map', 'base_footprint', (x, y, 0.0), quat(0, 0, yaw), now))
        msg.header.stamp = now
        self.img_pub.publish(msg)

    def event(self, **ev):
        self.ev_pub.publish(String(data=json.dumps(ev, ensure_ascii=False, separators=(',', ':'))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=os.path.join(OT.REPO, 'runs', 'p1'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--node-log', default=os.path.join(OT.REPO, 'runs', 'p4', 'ros_node.txt'))
    ap.add_argument('--no-tf', action='store_true', help='publish no TF at all: the node must fall back to the image rule')
    a = ap.parse_args()
    truth_poses, cycle = OT.p1_log_truth(os.path.join(OT.REPO, 'runs', 'p1_all.log'))
    rclpy.init()
    node = Replay(tf_on=not a.no_tf)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()

    def img(name):
        return cv2.imread(os.path.join(a.images, 'pose_%s.png' % name))

    t0 = time.monotonic()
    while (node.ev_pub.get_subscription_count() < 1 or node.img_pub.get_subscription_count() < 1) and time.monotonic() - t0 < 90:
        time.sleep(0.2)
    print('node subscribed after %.1f s' % (time.monotonic() - t0))
    sent, latency = [], {}

    def observe(name, station, seq, **extra):
        node.show(name, img(name), OT.POSES[name])
        time.sleep(0.6)
        n0, t1 = len(node.done), time.monotonic()
        ev = dict(event='observe', seq=seq, station=station, **extra)
        node.event(**ev)
        sent.append(station)
        while time.monotonic() - t1 < 90:
            if any(json.loads(d)['station'] == station for _, d in node.done[n0:]):
                break
            time.sleep(0.05)
        latency.setdefault(station, []).append(time.monotonic() - t1)

    node.event(event='patrol_start')
    time.sleep(0.5)
    # upper light: red (synthetic) -> stop -> green (render) -> go
    base = img('upper_stop')
    red_row = next(i for i, s in enumerate(cycle) if s == 'red')
    strip = cv2.imread(os.path.join(a.images, 'light_cycle.png'))[red_row * 107:(red_row + 1) * 107]
    red = base.copy()
    red[:base.shape[0] // 3] = cv2.resize(strip, (base.shape[1], base.shape[0] // 3), interpolation=cv2.INTER_CUBIC)
    node.show('upper:red', red, OT.POSES['upper_stop'])
    time.sleep(0.6)
    node.event(event='light_check', light='upper')
    time.sleep(12.0)         # first event: the node may still be loading its engines
    node.event(event='light_stop', light='upper')
    time.sleep(1.5)
    node.show('upper:green', base, OT.POSES['upper_stop'])
    time.sleep(2.0)
    node.event(event='light_go', light='upper')
    time.sleep(0.5)
    seq = 0
    for name, station in (('a_north_row', 'A_north'), ('a_north_row', 'A_north'), ('a_west_col', 'A_west'),
                          ('a_south_row', 'A_south'), ('b_north_row', 'B_north'), ('b_east_col', 'B_east')):
        seq += 1
        observe(name, station, seq, block=regions.block_of(station), target='people')
    node.show('lower:yellow', img('central_stop'), OT.POSES['central_stop'])
    time.sleep(0.6)
    node.event(event='light_check', light='lower')
    time.sleep(1.5)
    node.event(event='light_stop', light='lower')
    time.sleep(1.0)
    node.event(event='light_go', light='lower')
    time.sleep(0.5)
    for name, slot in (('car_1', 1), ('car_3', 3)):
        seq += 1
        observe(name, name, seq, block=None, target='plate', slot=slot)
    node.event(event='patrol_done')
    summary = os.path.join(a.out, 'summary.json')
    t1 = time.monotonic()
    while not os.path.exists(summary) and time.monotonic() - t1 < 30:
        time.sleep(0.2)
    time.sleep(1.0)

    # ---------------------------------------------------------------- checks
    check = OT.check
    dones = [d for _, d in node.done]
    want = ['{"station":"%s"}' % s for s in sent]
    check('observe_done: one per observe, exact format', dones == want, '%d sent, %d done, e.g. %s' % (len(sent), len(dones), dones[:1]))
    lat = ['%s %.1f' % (k, max(v)) for k, v in latency.items()]
    check('observe_done latency < 10 s', all(max(v) < 10 for v in latency.values()), 'event -> done s: ' + ', '.join(lat))
    log = open(os.path.join(a.out, 'terminal.log'), encoding='utf-8').read().splitlines()
    node_out = [re.sub(r'^\[[\w.-]+-\d+\] ', '', s)    # ros2 launch prefixes "[patrol_vision-1] "
                for s in open(a.node_log, encoding='utf-8', errors='replace').read().splitlines()]
    rec_lines = [s for s in log if re.match(r'^\[\d\d\]', s)]
    images = sorted(os.listdir(os.path.join(a.out, 'images')))
    pairs = [(re.match(r'^\[(\d\d)\]', s).group(1), re.search(r'(\d\d_[A-Za-z0-9_]+\.jpg)', s)) for s in rec_lines]
    ok = (len(pairs) == len(images) and all(m and m.group(1) in images and m.group(1).startswith(r + '_') for r, m in pairs)
          and [r for r, _ in pairs] == ['%02d' % i for i in range(1, len(pairs) + 1)])
    check('terminal <-> images one to one', ok, '%d numbered records, %d images' % (len(pairs), len(images)))
    check('node stdout == terminal.log', [s for s in node_out if s in log] == log, '%d lines' % len(log))
    data = json.load(open(summary, encoding='utf-8'))
    exp = {}
    for name, station in OT.STATION_OF.items():
        cam = OT.Camera.from_pose(*OT.POSES[name])
        exp[station] = OT.expected_people(cam, station)[0]
    tex_block = {f[1]: f[2] for f in OT.L.PEOPLE}
    seen = [t for v in exp.values() for t in v]
    res = {b: sum(1 for t in seen if tex_block[t] == b and OT.L.is_community(t)) for b in 'AB'}
    outs = {b: sum(1 for t in seen if tex_block[t] == b and not OT.L.is_community(t)) for b in 'AB'}
    sentence = '社区内共有%d人，其中A街人数%d人，B街人数%d人，发现%d名非社区人员（%s），图片已保存' % (
        res['A'] + res['B'], res['A'], res['B'], outs['A'] + outs['B'], '，'.join('%s街%d名' % (b, outs[b]) for b in 'AB' if outs[b]))
    check('summary sentence (renders cover %d of 18 figures)' % len(seen), sentence in node_out, sentence)
    outsiders = sorted(p['figure'] for p in data['registry'] if p['category'] == 'non_community')
    check('outsiders framed and located', outsiders == ['F1', 'F2'] and data['non_community'] == {'A': 1, 'B': 1},
          '%s %s' % (outsiders, data['non_community']))
    check('plates', data['plates'] == {'1': '苏A·B8Q62', '2': None, '3': '云U·1L027'}, str(data['plates']))
    lights = {s['light']: s['states'] for s in data['lights']}
    check('light records', lights == {'upper': ['red', 'green'], 'lower': ['yellow']}, str(lights))
    recs = [json.loads(s) for s in open(os.path.join(a.out, 'records.jsonl'), encoding='utf-8')]
    people_recs = [r for r in recs if r['kind'] == 'people']
    rep = people_recs[1]
    check('dedup: A_north observed twice counts once', rep['station'] == 'A_north' and rep['people']
          and all(p['duplicate_of'] for p in rep['people']) and len(data['registry']) == len(seen),
          'second A_north record %s: %s; registry %d people' % (rep['record'], [p['duplicate_of'] for p in rep['people']], len(data['registry'])))
    want_src = 'roi' if a.no_tf else 'tf'
    check('pose source %s for every people record' % want_src, all(r['pose_source'] == want_src for r in people_recs),
          '; '.join('%s %s %s' % (r['record'], r['pose_source'], r['cameras'][0] if r['cameras'] else None) for r in people_recs))
    print('frames fused per observe: ' + ', '.join('%s %s' % (r['record'], r['frames']) for r in recs if r['kind'] != 'light'))
    by = {}
    for label, text in node.light_states:
        by.setdefault(label, []).append(text.split()[0])
    check('/vision/light_state (light_watch format)', 'red' in by.get('upper:red', []) and 'green' in by.get('upper:green', [])
          and 'yellow' in by.get('lower:yellow', []),
          ', '.join('%s:%s' % (k, max(set(v), key=v.count)) for k, v in by.items()))
    n_ok = sum(r[1] for r in OT.results)
    print('RESULT %d/%d checks passed' % (n_ok, len(OT.results)))
    OT.contact_sheet(os.path.join(a.out, 'images'), os.path.join(a.out, 'sheet.jpg'))
    sys.stdout.flush()
    os._exit(0 if n_ok == len(OT.results) else 1)   # skip rclpy teardown with the spin thread alive


if __name__ == '__main__':
    sys.exit(main())
