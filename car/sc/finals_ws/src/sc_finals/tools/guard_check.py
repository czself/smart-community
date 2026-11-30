"""Check the velocity watchdog (scripts/cmd_guard.py): send ONE /cmd_vel and nothing more, watch how far the base goes.

  python3 guard_check.py [--speed 0.1] [--watch 3] [--frame odom]        (ROS sourced; system python3 has rospy)

With the watchdog (finals_chassis.launch / finals_base.launch, the default) the base stops cmd_timeout (0.5 s) after the
command; without it (guard:=false) the vendor's base keeps driving at that speed (field test 2026-11-11, on the stand).
Prints the distance from the start (TF <frame> -> base_footprint) every 0.5 s, sends zeros at the end; exit 0 when
the base stood still during the last second, 1 when it was still moving, 2 when it could not test.
ON THE CAR ONLY WITH THE WHEELS IN THE AIR (on the stand) or with room ahead: it drives at --speed for 0.5 s at least.
The desktop fake car keeps the last velocity like the real base with hold:=true (scripts/finals_ros1_test.sh).
"""
import argparse
import math
import sys
import time

import rospy
import tf2_ros
from geometry_msgs.msg import Twist


def main():
    ap = argparse.ArgumentParser(description='发一条 /cmd_vel 之后不再发，看底盘多久停（实车要架空）')
    ap.add_argument('--speed', type=float, default=0.1, help='前进速度 m/s（默认 0.1，要在死区以上）')
    ap.add_argument('--watch', type=float, default=3.0, help='看几秒（默认 3）')
    ap.add_argument('--frame', default='odom', help='量位移用的坐标系（默认 odom：只开底盘时就有）')
    a = ap.parse_args(rospy.myargv()[1:])
    rospy.init_node('guard_check', anonymous=True)
    buf = tf2_ros.Buffer()
    listener = tf2_ros.TransformListener(buf)                  # noqa: F841  (unreferenced, it unsubscribes /tf)
    pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)

    def where():
        try:
            t = buf.lookup_transform(a.frame, 'base_footprint', rospy.Time(0), rospy.Duration(1.0))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return None
        return t.transform.translation.x, t.transform.translation.y

    end = time.monotonic() + 10
    while pub.get_num_connections() == 0 and time.monotonic() < end and not rospy.is_shutdown():
        time.sleep(0.1)
    start = where()
    if pub.get_num_connections() == 0 or start is None:
        print('测不了：%s' % ('没有节点听 /cmd_vel（底盘没开？）' if pub.get_num_connections() == 0
                             else '读不到 TF %s -> base_footprint' % a.frame))
        return 2
    go = Twist()
    go.linear.x = a.speed
    pub.publish(go)
    t0, rows = time.monotonic(), []
    print('[看门狗检查] 发了一条 vx %.2f m/s，之后不再发' % a.speed)
    try:
        while time.monotonic() - t0 < a.watch and not rospy.is_shutdown():
            time.sleep(0.5)
            p = where()
            d = math.hypot(p[0] - start[0], p[1] - start[1]) if p else float('nan')
            rows.append((time.monotonic() - t0, d))
            print('  %.1f s：离起点 %.3f m' % rows[-1])
    finally:
        for _ in range(3):                                      # whatever happened: the base stops
            pub.publish(Twist())
            time.sleep(0.05)
    last = [d for t, d in rows if t >= a.watch - 1.0 - 1e-6]
    if not last or any(math.isnan(d) for d in last):
        print('测不了：最后一秒读不到位姿')
        return 2
    stopped = max(last) - min(last) < 0.01
    print('结论：%s（%.1f s 里一共走了 %.3f m）' % (
        '停了' if stopped else '还在走：底盘一直按最后的速度走，看门狗没起作用（guard:=false？）', rows[-1][0], rows[-1][1]))
    return 0 if stopped else 1


if __name__ == '__main__':
    sys.exit(main())
