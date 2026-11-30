#!/usr/bin/env python3
"""速度指令看门狗（launch/finals_base.launch、finals_fake.launch 启动）：把 /cmd_vel 原样转到 /cmd_vel_safe（我们的 launch 里
厂家的 base_controller 改听它），/cmd_vel 停了 ~timeout_s 秒（上一条不是 0）就补发几次 0；自己退出时也发 0。
为什么要它、怎么判，见 src/sc_finals/cmd_guard.py。只用系统 python3 和 rospy（不进识别环境），启动快、依赖少。

  rosrun sc_finals cmd_guard.py [_timeout_s:=0.5]
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), 'src'))

import rospy  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402

from sc_finals.cmd_guard import CmdGuard  # noqa: E402


def main():
    rospy.init_node('cmd_guard')
    guard = CmdGuard(float(rospy.get_param('~timeout_s', 0.5)))
    lock = threading.Lock()
    out = rospy.Publisher('cmd_vel_safe', Twist, queue_size=1)

    def on_cmd(msg):
        with lock:
            guard.command(time.monotonic(), (msg.linear.x, msg.linear.y, msg.angular.z))
            out.publish(msg)                                   # as it is

    def on_tick(_):
        with lock:
            zero, line = guard.tick(time.monotonic())
            if zero:
                out.publish(Twist())
        if line:
            rospy.logwarn(line)

    def on_exit():                                             # rospy runs this while the topics still work
        try:
            for _ in range(3):
                out.publish(Twist())
                time.sleep(0.05)
        except Exception:
            pass

    rospy.Subscriber('cmd_vel', Twist, on_cmd, queue_size=1)
    rospy.Timer(rospy.Duration(0.05), on_tick)
    rospy.on_shutdown(on_exit)
    # respawned in the middle of a round (respawn="true"): the base may still drive at what it got before, and a dead
    # sender would never be noticed by a fresh guard. Zeros once at the start (at the first start the car stands anyway)
    time.sleep(0.5)                                            # the base's subscription comes up
    with lock:
        if guard.last is None:
            for _ in range(3):
                out.publish(Twist())
    rospy.loginfo('[底盘] 速度指令看门狗：/cmd_vel 转到 /cmd_vel_safe，停了 %.1f s 就补发 0', guard.timeout_s)
    rospy.spin()


if __name__ == '__main__':
    main()
