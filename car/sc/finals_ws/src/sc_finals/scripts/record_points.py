#!/usr/bin/env python3
"""打点工具：遥控车开到位置，输入点名回车，就把当前位姿（TF map -> base_footprint）记进 yaml。

  rosrun sc_finals record_points.py [输出文件，默认 ~/points.yaml]
输入 q 回车退出。输出可以直接粘进 mission.yaml 的 points 里（kind、tasks 等再手工补）。
"""
import math
import os
import sys

import rospy
import tf2_ros


def main():
    rospy.init_node('record_points', anonymous=True)
    argv = rospy.myargv(sys.argv)                       # without roslaunch's __name:= etc.
    out = os.path.expanduser(argv[1] if len(argv) > 1 else '~/points.yaml')
    buf = tf2_ros.Buffer()
    listener = tf2_ros.TransformListener(buf)  # noqa: F841  keep it: unreferenced, it unsubscribes /tf
    rospy.sleep(1.0)
    print('输出到 %s；输入点名回车记录当前位姿，q 退出' % out)
    while not rospy.is_shutdown():
        name = input('点名> ').strip()
        if name in ('q', 'quit', 'exit'):
            break
        if not name:
            continue
        try:
            t = buf.lookup_transform('map', 'base_footprint', rospy.Time(0), rospy.Duration(1.0))
        except Exception as e:
            print('读不到位姿：%s' % e)
            continue
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        x, y = t.transform.translation.x, t.transform.translation.y
        line = '  %s: {kind: station, pose: [%.3f, %.3f, %.3f]}\n' % (name, x, y, yaw)
        with open(out, 'a', encoding='utf-8') as f:
            f.write(line)
        print('已记录 ' + line.strip())


if __name__ == '__main__':
    main()
