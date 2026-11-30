#!/usr/bin/env python3
"""桌面测试用的假车（没有车和厂家驱动时代替底盘 + 导航 + 相机），给 finals_node 跑一整轮：

  roslaunch sc_finals finals_fake.launch [sign:=ahead|side|none] [fail:=car_2]     再 rosrun sc_finals go.sh

- move_base 动作服务器：沿直线开向目标（麦轮：x、y、朝向同时调），速度 ~speed；停下时故意留几厘米、几度的误差
  （像 move_base 在到点容差内就停）；ros1.py 不再自己微调（组委会 11-13），就在这里观察；~fail 里列的点 3 s 后 ABORTED。
- TF map -> odom -> base_footprint（30 Hz），速度指令积分（~cmd_topic，默认 /cmd_vel；finals_fake.launch 里和实车一样
  经过看门狗 cmd_guard.py，听 /cmd_vel_safe），/initialpose 直接把车放过去（像 AMCL）。
  电机死区：低于 ~deadband_mps（默认 0.012 m/s）/ ~deadband_rad_s（0.05 rad/s）的速度分量不动（真车低速时也这样）。
  ~hold:=true 时像实车底盘一样一直按最后收到的速度走（默认 false：0.3 s 没有新指令就停）。
- 彩色相机 /camera/color/image_raw（rgb8，~size，~fps）：离 mission.yaml 某个点 0.15 m 以内时，画面是那个点该看到的：
  红绿灯点是三灯组，按红 10 s → 绿 15 s → 黄 3 s 循环（~light_speed 倍速，每个灯相位不同）；站点是 tools/fake_scenes.py
  的合成场景（街区人偶 + 电动车、电动车停车区、车牌、温湿度表 + 电表、火焰 + 楼名牌、带盖垃圾桶 + 贴纸（顺序每轮打乱）、
  禁止直行牌）；其他地方是空房间。禁止通行牌 ~sign：ahead（或 true）在第1个位置，车在路口朝前看得到；side（或 false）
  在第2个位置，车在路口转到 yaw_2 才看得到；none 两个位置都没有（测默认路线）。带 params views 的站（停车区原地转着拍两张）
  转到第 k 个朝向时画面是 '<点>@<k+1>'（同 backends/fake.py 的 view_key）。
- 假红外 ~thermal_topic（默认 /fake/thermal，5 Hz）：温度帧（sensor_msgs/Image，32FC1，摄氏度），大小 ~thermal_size
  （默认 80x62，队里在买的 LSM8062）；~thermal_format:=p2pro 时改发 P2 Pro 的 256x384 YUYV 原始帧（8UC2，大小固定 256x192）。
  在有 thermal 任务的点是 D 楼，第 ~thermal_floor 层（默认 2）有发热点，其他地方是室温。finals_node 用 _thermal_topic 读它。
"""
import os
import sys

from sc_finals.venv import reexec

reexec()

import math  # noqa: E402
import random  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import actionlib  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rospy  # noqa: E402
import tf2_ros  # noqa: E402
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, Twist  # noqa: E402
from move_base_msgs.msg import MoveBaseAction, MoveBaseFeedback, MoveBaseResult  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402

from sc_finals.backends import fake_thermal  # noqa: E402
from sc_finals.backends.fake import light_at  # noqa: E402
from sc_finals.backends.ros1 import quat, wrap, yaw_of  # noqa: E402
from sc_finals.plan import load  # noqa: E402

PKG = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path[:0] = [os.path.join(PKG, 'tools'), os.path.join(PKG, 'test')]
import bench  # noqa: E402
import fake_scenes  # noqa: E402


class FakeCar:
    def __init__(self):
        self.mission = load(os.path.expanduser(rospy.get_param('~mission', os.path.join(PKG, 'config', 'mission.yaml'))))
        self.speed = float(rospy.get_param('~speed', 0.5))
        self.turn = float(rospy.get_param('~turn_rad_s', 1.2))
        self.fail = {s.strip() for s in str(rospy.get_param('~fail', '')).split(',') if s.strip()}
        sign = rospy.get_param('~sign', 'ahead')
        self.sign = {True: 'ahead', False: 'side', 'true': 'ahead', 'false': 'side'}.get(sign, sign)
        self.light_speed = float(rospy.get_param('~light_speed', 1.0))
        self.dead_v = float(rospy.get_param('~deadband_mps', 0.012))
        self.dead_w = float(rospy.get_param('~deadband_rad_s', 0.05))
        self.hold = str(rospy.get_param('~hold', False)).lower() in ('true', '1')     # the real base keeps the last one
        self.W, self.H = (int(v) for v in str(rospy.get_param('~size', '1280x720')).lower().split('x'))
        self.lock = threading.Lock()
        self.pose = tuple(self.mission.start)
        self.cmd, self.cmd_t, self.driving = Twist(), 0.0, False
        self.t0 = time.monotonic()
        self.rng = np.random.default_rng(int(rospy.get_param('~seed', 7)))
        self.thermal_format = str(rospy.get_param('~thermal_format', 'temps'))
        tw, th = (256, 192) if self.thermal_format == 'p2pro' else (
            int(v) for v in str(rospy.get_param('~thermal_size', '80x62')).lower().split('x'))
        self.scenes = fake_scenes.Scenes(self.mission, self.W, self.H, int(rospy.get_param('~seed', 7)), self.sign,
                                         int(rospy.get_param('~thermal_floor', 2)), (th, tw))
        self.tf = tf2_ros.TransformBroadcaster()
        self.image_pub = rospy.Publisher(rospy.get_param('~color_topic', '/camera/color/image_raw'), Image, queue_size=1)
        thermal_topic = rospy.get_param('~thermal_topic', '/fake/thermal')
        self.thermal_pub = rospy.Publisher(thermal_topic, Image, queue_size=1) if thermal_topic else None
        rospy.Subscriber(rospy.get_param('~cmd_topic', '/cmd_vel'), Twist, self.on_cmd, queue_size=1)
        rospy.Subscriber('/initialpose', PoseWithCovarianceStamped, self.on_initialpose, queue_size=1)
        self.server = actionlib.SimpleActionServer('move_base', MoveBaseAction, self.execute, auto_start=False)
        self.server.start()
        rospy.Timer(rospy.Duration(1.0 / 30), self.on_tf)
        rospy.Timer(rospy.Duration(0.02), self.on_integrate)
        rospy.Timer(rospy.Duration(1.0 / float(rospy.get_param('~fps', 5))), self.on_camera)
        if self.thermal_pub is not None:
            rospy.Timer(rospy.Duration(0.2), self.on_thermal)
        rospy.loginfo('fake_nav：move_base、TF、相机 %dx%d 就绪（失败点 %s，禁止通行牌%s）', self.W, self.H,
                      ','.join(sorted(self.fail)) or '无',
                      {'ahead': '在第1个位置', 'side': '在第2个位置', 'none': '两个位置都没有'}.get(self.sign, self.sign))

    # ------------------------------------------------------------------ pose sources
    def on_cmd(self, msg):
        with self.lock:
            self.cmd, self.cmd_t = msg, time.monotonic()

    def on_initialpose(self, msg):
        p = msg.pose.pose
        with self.lock:
            self.pose = (p.position.x, p.position.y, yaw_of(p.orientation))
        rospy.loginfo('fake_nav：initialpose (%.2f, %.2f, %.2f)', *self.pose)

    def on_integrate(self, _):
        dt = 0.02
        with self.lock:
            if self.driving or (not self.hold and time.monotonic() - self.cmd_t > 0.3):
                return
            x, y, th = self.pose
            vx, vy, w = (v if abs(v) >= dead else 0.0 for v, dead in
                         ((self.cmd.linear.x, self.dead_v), (self.cmd.linear.y, self.dead_v), (self.cmd.angular.z, self.dead_w)))
            self.pose = (x + (vx * math.cos(th) - vy * math.sin(th)) * dt,
                         y + (vx * math.sin(th) + vy * math.cos(th)) * dt,
                         wrap(th + w * dt))

    def on_tf(self, _):
        now = rospy.Time.now()
        with self.lock:
            x, y, th = self.pose
        out = []
        for parent, child, (tx, ty, tth) in (('map', 'odom', (0.0, 0.0, 0.0)), ('odom', 'base_footprint', (x, y, th))):
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = now, parent, child
            t.transform.translation.x, t.transform.translation.y = tx, ty
            t.transform.rotation = quat(tth)
            out.append(t)
        try:
            self.tf.sendTransform(out)
        except rospy.ROSException:            # node shutting down (Ctrl-C): the publisher is already closed
            pass

    # ------------------------------------------------------------------ move_base
    def point_at(self, pose, tol=0.15):
        for name, p in self.mission.points.items():
            if math.hypot(p.pose[0] - pose[0], p.pose[1] - pose[1]) < tol:
                return name
        return None

    def execute(self, goal):
        g = goal.target_pose.pose
        target = (g.position.x, g.position.y, yaw_of(g.orientation))
        name = self.point_at(target, 0.05)
        if name in self.fail:
            end = time.monotonic() + 3.0
            while time.monotonic() < end and not self.server.is_preempt_requested():
                time.sleep(0.05)
            rospy.logwarn('fake_nav：%s 设为到不了，ABORTED', name)
            self.server.set_aborted(MoveBaseResult())
            return
        # stop off the goal by a few cm / degrees, as move_base does within its tolerance
        aim = (target[0] + random.uniform(-0.06, 0.06), target[1] + random.uniform(-0.06, 0.06),
               wrap(target[2] + random.uniform(-0.08, 0.08)))
        rate, dt = rospy.Rate(20), 0.05
        with self.lock:
            self.driving = True
        try:
            while not rospy.is_shutdown():
                if self.server.is_preempt_requested():
                    self.server.set_preempted()
                    return
                with self.lock:
                    x, y, th = self.pose
                    dx, dy, dth = aim[0] - x, aim[1] - y, wrap(aim[2] - th)
                    d = math.hypot(dx, dy)
                    step = min(d, self.speed * dt)
                    if d > 1e-9:
                        x, y = x + dx / d * step, y + dy / d * step
                    th = wrap(th + max(-self.turn * dt, min(self.turn * dt, dth)))
                    self.pose = (x, y, th)
                    done = d - step < 1e-4 and abs(wrap(aim[2] - th)) < 1e-3
                fb = MoveBaseFeedback()
                fb.base_position.header.frame_id = 'map'
                fb.base_position.pose.position.x, fb.base_position.pose.position.y = x, y
                fb.base_position.pose.orientation = quat(th)
                self.server.publish_feedback(fb)
                if done:
                    break
                rate.sleep()
        finally:
            with self.lock:
                self.driving = False
                self.cmd = Twist()                  # move_base ends its goal with a zero, as the vendor's DWA does
        self.server.set_succeeded(MoveBaseResult())

    # ------------------------------------------------------------------ camera
    def frame(self, pose):
        name = self.point_at(pose)
        p = self.mission.points.get(name) if name else None
        b = self.mission.branch
        if p is not None and p.params.get('views'):         # turned to a further view of the row (params views)
            yaws = [p.pose[2]] + [float(y) for y in p.params['views']]
            k = min(range(len(yaws)), key=lambda i: abs(wrap(pose[2] - yaws[i])))
            if k:
                return self.scenes.colour('%s@%d' % (name, k + 1))
        if p is not None and b is not None and name == b.point and 'yaw_2' in p.params:     # turned to the second place
            if abs(wrap(pose[2] - p.params['yaw_2'])) < abs(wrap(pose[2] - p.pose[2])):
                return self.scenes.colour(name + '@2')
        state = None
        if p is not None and p.kind == 'light':
            phase = 7.0 * sorted(n for n, q in self.mission.points.items() if q.kind == 'light').index(name)
            state = light_at((time.monotonic() - self.t0) * self.light_speed, phase)
        return self.scenes.colour(name, state)

    def on_thermal(self, _):
        with self.lock:
            pose = self.pose
        try:
            temps = self.scenes.thermal(self.point_at(pose))
        except Exception as e:            # keep the timer alive
            rospy.logerr_throttle(5, 'fake_nav：红外画面生成出错 %s: %s' % (type(e).__name__, e))
            return
        msg = Image()
        msg.header.stamp, msg.header.frame_id = rospy.Time.now(), 'thermal_optical_frame'
        if self.thermal_format == 'p2pro':
            msg.height, msg.width, msg.encoding, msg.is_bigendian, msg.step = 384, 256, '8UC2', 0, 512
            msg.data = fake_thermal.encode(temps).tobytes()
        else:
            msg.height, msg.width = temps.shape
            msg.encoding, msg.is_bigendian, msg.step = '32FC1', 0, temps.shape[1] * 4
            msg.data = temps.astype('<f4').tobytes()
        try:
            self.thermal_pub.publish(msg)
        except rospy.ROSException:            # shutting down
            pass

    def on_camera(self, _):
        with self.lock:
            pose = self.pose
        try:
            img = self.frame(pose)
        except Exception as e:            # an exception would end this timer thread: no camera for the rest of the round
            rospy.logerr_throttle(5, 'fake_nav：画面生成出错 %s: %s' % (type(e).__name__, e))
            img = bench._room(self.W, self.H, self.rng)
        msg = Image()
        msg.header.stamp, msg.header.frame_id = rospy.Time.now(), 'camera_color_optical_frame'
        msg.height, msg.width, msg.encoding, msg.is_bigendian, msg.step = img.shape[0], img.shape[1], 'rgb8', 0, img.shape[1] * 3
        msg.data = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).tobytes()
        try:
            self.image_pub.publish(msg)
        except rospy.ROSException:            # shutting down
            pass


def main():
    rospy.init_node('fake_nav')
    FakeCar()
    rospy.spin()


if __name__ == '__main__':
    main()
