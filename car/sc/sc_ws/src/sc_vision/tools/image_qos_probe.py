#!/usr/bin/env python3
"""How many camera frames does a Python subscriber really get? (no simulation of its own)

  image_qos_probe.py [--topic /camera/image_raw] [--seconds 10]

Subscribes twice (best effort and reliable, depth 1) and prints the receive rates plus
the publishers' QoS. On this machine, 1280x960 bgr8 at 10 Hz from a reliable publisher:
best effort 0.9-3.8 Hz (one lost fragment drops the whole 3.7 MB frame), reliable 9.1 Hz.
"""
import argparse
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topic', default='/camera/image_raw')
    ap.add_argument('--seconds', type=float, default=10.0)
    a = ap.parse_args()
    rclpy.init()
    node = Node('image_qos_probe')
    count = {'best_effort': 0, 'reliable': 0}
    for kind, rel in (('best_effort', ReliabilityPolicy.BEST_EFFORT), ('reliable', ReliabilityPolicy.RELIABLE)):
        node.create_subscription(Image, a.topic, lambda m, k=kind: count.__setitem__(k, count[k] + 1),
                                 QoSProfile(depth=1, reliability=rel))
    t0 = time.time()
    while time.time() - t0 < a.seconds:
        rclpy.spin_once(node, timeout_sec=0.05)
    pubs = node.get_publishers_info_by_topic(a.topic)
    print('publishers: %s' % [(i.node_name, i.qos_profile.reliability.name) for i in pubs])
    for k, v in count.items():
        print('%-11s %5.1f Hz' % (k, v / a.seconds))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
