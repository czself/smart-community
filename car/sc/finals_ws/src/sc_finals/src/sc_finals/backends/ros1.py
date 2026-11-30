"""ROS1 Noetic backend for the 墨问 B-it car (vendor mobot_nav: AMCL + move_base, frames
map / odom / base_footprint, colour camera /camera/color/image_raw).

goto(): a move_base goal, and the point is reached when move_base says so. No velocity of our own follows: the
organisers' answer of 2026-11-13 (deliverables/finals/组委会答复-20261113.txt, question 10) is that adjusting the
pose on /cmd_vel after arriving is not allowed ("不能直接发布底盘速度"). How close the car stops is move_base's goal
tolerance (the vendor DWA's 0.2 m / 0.2 rad unless dwa_xy_goal_tolerance / dwa_yaw_goal_tolerance are given at the
launch; set them from the test on the sandbox mat: the base has a dead band, 0.10 m/s and 0.5 rad/s on the tiles,
2026-11-11, so a tolerance it cannot reach makes move_base oscillate until the goal times out). The base keeps the
last velocity it was sent, so a cancelled or failed goal ends with a zero, and so does shutdown (rospy.on_shutdown:
also on Ctrl-C), which cancels every move_base goal first (move_base would go on driving to the point, and cmd_guard
does not stop the base while move_base still sends commands); cmd_guard (launch/finals_base.launch) stops the base
when the commands stop anyway.
A goal move_base gives up on (ABORTED) is sent once more after move_base's own clear_costmaps service: on the sandbox
(11-13/14) it gave up in narrow lanes and at the start corner on stale cells of the local costmap ("Rotation cmd in
collision", "Failed to get a plan": walls seen earlier, outside the lidar's ~140 deg front view now and shifted by
wheel slip, which its own recoveries keep because they are near the car), and every time the same goal after clearing
got there. The second try has the time left of timeout_s, at least RETRY_MIN_S (the tries on the sandbox took 7 s), so
a point costs at most timeout_s + RETRY_MIN_S. A timeout is not tried again: the point has had its time, and the round
is planned at about 250 s of the 285.
A SUCCEEDED with the car farther from the point than move_base's own goal tolerance plus FAR_M / FAR_RAD is sent again
as the same goal, RESENDS times at most (then move_base is believed, as before): on 11-16 fire_C (11:31) and car_3
(20:53) came back SUCCEEDED 0.2 s after their goals, the car still at the via point before. Both came straight after a
via; move_base's planner thread replans every second (planner_frequency 1.0), and when the car reaches a point while
that thread is planning to it, the new goal's wake-up is lost and the plan to the old point is handed to DWA as the new
goal's: the car stands at its end, so "Goal reached". Sent again, the sleeping planner is woken and plans to the new
point. Only a move_base goal, so allowed (organisers 2026-11-13); the pose is looked up for this check only.
A via point may be passed through (goto(early=(xy_m, yaw_rad)), mission nav pass_xy_m / pass_yaw_rad, 11-18): done as
soon as TF has the car that near it, its goal left running, so the next goal the round sends preempts it and the base
does not stop there. On the school mat the base stands 0.7-1.4 s after every start from rest (15:39 round: about 90 s
of 321; runs/finals/nav_tune_1116/speed_1118/latency_1539.txt). Still only move_base goals, no velocity of our own.
The pose comes from TF map ->
base_footprint, which follows odometry between AMCL updates. Start signal: any message
on /finals/start (scripts/go.sh). Thermal frames (backends/thermal_sources.py): an InfiRay P2 Pro read
directly with OpenCV (UVC, raw 256x384 YUYV) when `thermal_device` is given; a USB-serial module
(`thermal_serial`: the 80 x 62 LSM8062, read with pyserial); or a ROS topic
(`thermal_topic`: 32FC1 temperatures, e.g. the fake car's /fake/thermal, or raw P2 Pro frames).
Colour frames come from the Dabai topic, or, for stations with params `camera: mono`, from the team's
JR DF500 read with OpenCV (backends/mono.py) when `mono_device` is given: frames('mono') returns them
as colour frames (meta camera 'mono'), or nothing when there is no mono picture (mission.observe then
takes the Dabai's).
setup_color() sets the Dabai's exposure and gain once before the round (launch arguments color_exposure /
color_gain): DabaiColor puts the vendor driver's services under backends/color_exposure.py, which has the order
measured on the car 2026-11-17.
Tested on the desktop against scripts/fake_nav.py (move_base action, TF, camera) in ROS Noetic.
"""
import math
import threading
import time

import cv2
import numpy as np
import actionlib
import rospy
import tf2_ros
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped, Quaternion, Twist
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from sensor_msgs.msg import Image
from std_msgs.msg import Empty
from std_srvs.srv import Empty as EmptySrv, SetBool

from ..types import Frame
from . import color_exposure
from .mono import MonoCamera
from .thermal_sources import P2ProUVC, decode_image, open_source

RETRY_MIN_S = 15.0          # the least time a goal sent again after clearing the costmaps gets (s)
FAR_M, FAR_RAD = 0.08, 0.2  # a SUCCEEDED this much beyond move_base's goal tolerance is a false arrival (m, rad)
RESENDS = 2                 # the same goal again after a false arrival, at most this many times
PASS_POLL_S = 0.05          # a via passed through: how often goto(early=) looks at the pose (s; TF at 20 Hz)


def passed(at, pose, early):
    """True when at (x, y, yaw) is within early (xy_m, yaw_rad) of pose."""
    return (math.hypot(at[0] - pose[0], at[1] - pose[1]) <= early[0]
            and abs(wrap(at[2] - pose[2])) <= early[1])
VENDOR_TOLERANCE = (0.2, 0.2)   # the vendor DWA's xy / yaw goal tolerance, when the parameter server has none


def quat(yaw):
    return Quaternion(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def to_bgr(msg):
    buf = np.frombuffer(msg.data, np.uint8)
    if msg.encoding in ('bgr8', 'rgb8'):
        img = buf.reshape(msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        return img[:, :, ::-1].copy() if msg.encoding == 'rgb8' else img.copy()
    if msg.encoding in ('mono8', '8UC1'):
        return cv2.cvtColor(buf.reshape(msg.height, msg.step)[:, :msg.width], cv2.COLOR_GRAY2BGR)
    raise ValueError('unsupported image encoding %s' % msg.encoding)


ThermalCamera = P2ProUVC          # the P2 Pro read with OpenCV (backends/thermal_sources.py); old name kept


class RosThermal:
    """Thermal frames from a ROS topic (sensor_msgs/Image): 32FC1 temperatures (deg C, any size, e.g. a driver
    node of the 80 x 62 module or the fake car) or raw P2 Pro frames (8UC2, 256 x 384). read() returns the
    temperatures of a frame newer than the last one returned."""

    def __init__(self, topic, timeout_s=2.0):
        self.lock, self.temps, self.seq, self.used, self.timeout_s = threading.Lock(), None, 0, 0, timeout_s
        rospy.Subscriber(topic, Image, self.on_image, queue_size=1, buff_size=2 ** 20)

    def on_image(self, msg):
        temps = decode_image(msg.height, msg.width, msg.encoding, msg.step, msg.data)
        if temps is None:
            rospy.logwarn_throttle(10, '红外话题的画面认不出（%dx%d，%s）' % (msg.width, msg.height, msg.encoding))
            return
        with self.lock:
            self.temps, self.seq = temps, self.seq + 1

    def read(self, fresh=False):
        end = time.monotonic() + self.timeout_s
        while time.monotonic() < end:
            with self.lock:
                if self.seq > self.used:
                    self.used = self.seq
                    return self.temps
            time.sleep(0.01)
        return None

    def close(self):
        pass


class DabaiColor:
    """The vendor driver's colour-camera services (OrbbecSDK_ROS: std_srvs/SetBool, orbbec_camera/SetInt32) and the
    mean grey of a fresh colour frame, as backends/color_exposure.apply wants them. Raises when a service is not there
    within wait_s; a call answered with success false raises too."""

    SERVICES = (('set_color_auto_exposure', 'SetBool'), ('set_color_exposure', 'SetInt32'), ('set_color_gain', 'SetInt32'))

    def __init__(self, robot, ns='/camera', wait_s=3.0):
        from orbbec_camera.srv import SetInt32      # the vendor's package: only on the car (and its build in WSL)
        kinds = {'SetBool': SetBool, 'SetInt32': SetInt32}
        self.robot, self.proxies = robot, {}
        for name, srv in self.SERVICES:
            rospy.wait_for_service('%s/%s' % (ns, name), wait_s)
            self.proxies[name] = rospy.ServiceProxy('%s/%s' % (ns, name), kinds[srv])

    def call(self, name, value):
        r = self.proxies[name](value)
        if not getattr(r, 'success', True):
            raise RuntimeError('%s 回 success=false：%s' % (name, getattr(r, 'message', '')))

    def set_auto(self, on):
        self.call('set_color_auto_exposure', bool(on))

    def set_exposure(self, value):
        self.call('set_color_exposure', int(value))

    def set_gain(self, value):
        self.call('set_color_gain', int(value))

    def brightness(self):
        frames = self.robot.frames('color', 1)
        return float(cv2.cvtColor(frames[0].image, cv2.COLOR_BGR2GRAY).mean()) if frames else None


class RosRobot:
    def __init__(self, color_topic='/camera/color/image_raw', thermal_device=None, move_base='move_base',
                 thermal_topic=None, thermal_serial=None, mono_device=None, mono_width=1280, mono_height=720, mono_fps=0,
                 mono_controls=None):
        self.lock, self.image, self.image_seq, self.started = threading.Lock(), None, 0, threading.Event()
        self.start_pose = self.last_pose = (0.0, 0.0, 0.0)
        self.tf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf)      # keep it: unreferenced, it unsubscribes /tf
        self.cmd = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        rospy.on_shutdown(self.halt)                                # Ctrl-C or a crash of the round: zeros first
        self.init_pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped, queue_size=1, latch=True)
        rospy.Subscriber(color_topic, Image, self.on_image, queue_size=1, buff_size=2 ** 24)
        rospy.Subscriber('/finals/start', Empty, lambda _: self.started.set(), queue_size=1)
        self.client = actionlib.SimpleActionClient(move_base, MoveBaseAction)
        self.clear_service = move_base + '/clear_costmaps'
        if not self.client.wait_for_server(rospy.Duration(30)):
            raise RuntimeError('move_base action server not available')
        dwa = '/%s/DWAPlannerROS/' % move_base.strip('/')
        self.dwa_ns, self.dwa_client = dwa.rstrip('/'), None          # set_dwa: its dynamic_reconfigure client
        self.far_m = float(rospy.get_param(dwa + 'xy_goal_tolerance', VENDOR_TOLERANCE[0])) + FAR_M
        self.far_rad = float(rospy.get_param(dwa + 'yaw_goal_tolerance', VENDOR_TOLERANCE[1])) + FAR_RAD
        if thermal_device:                                           # P2 Pro (UVC)
            self.thermal = open_source(thermal_device if ':' in thermal_device else 'uvc:' + thermal_device)
        elif thermal_serial:                                         # USB-serial module (the LSM8062, see thermal_sources)
            self.thermal = open_source(thermal_serial if thermal_serial.startswith('serial:') else 'serial:' + thermal_serial)
        else:
            self.thermal = RosThermal(thermal_topic) if thermal_topic else None
        self.mono = MonoCamera(mono_device, mono_width, mono_height, mono_fps, controls=mono_controls,
                               log=rospy.logwarn) if mono_device else None
        if self.mono is not None:            # opened once, now, and kept open (closing can break this camera)
            ok, line = self.mono.start()     # its first frame takes 1-2 s: before the round, not at a station
            (rospy.loginfo if ok else rospy.logwarn)(line)

    # ------------------------------------------------------------------ clock / start
    def now(self):
        return time.monotonic()

    def sleep(self, s):
        time.sleep(max(0.0, s))

    def setup_color(self, exposure, gain=0, first_frame_s=30.0, sleep=time.sleep):
        """The Dabai colour camera's exposure (0 = auto, 1-5000 in 0.1 ms) and gain before the round, through the vendor
        driver's services in the order measured on the car (backends/color_exposure.py; 0-7 s). Waits first_frame_s at
        most for a colour picture first (the one-key start opens the camera in the chassis terminal at the same time).
        True when set; False when there is no picture, no service or a failure (a warning says why; the camera keeps
        the driver's auto exposure)."""
        end = time.monotonic() + first_frame_s
        while not self.image_seq and time.monotonic() < end and not rospy.is_shutdown():
            time.sleep(0.05)
        if not self.image_seq:
            rospy.logwarn('%.0f s 内没收到彩色图，没设彩色曝光' % first_frame_s)
            return False
        try:
            cam = DabaiColor(self)
        except Exception as e:                      # no orbbec_camera package, or the driver's services are not up
            rospy.logwarn('找不到 Dabai 驱动的曝光服务（%s: %s），没设彩色曝光' % (type(e).__name__, e))
            return False
        return color_exposure.apply(cam, exposure, gain, sleep=sleep, log=rospy.loginfo, warn=rospy.logwarn)

    def set_dwa(self, values):
        """DWAPlannerROS parameters through move_base's dynamic_reconfigure server (mission params nav, user 11-19:
        the reverse into the start box with no turn): the previous values of these keys back, to put back after the
        goal. Raises when the server does not answer within 3 s or rejects them."""
        from dynamic_reconfigure.client import Client
        if self.dwa_client is None:
            self.dwa_client = Client(self.dwa_ns, timeout=3.0)
        current = self.dwa_client.get_configuration(timeout=3.0)
        if current is None:
            raise RuntimeError('%s 没回当前参数' % self.dwa_ns)
        old = {k: current[k] for k in values}
        self.dwa_client.update_configuration(dict(values))
        rospy.loginfo('导航参数：%s（原来 %s）' % (values, old))
        return old

    def set_color_exposure(self, value, gain=0):
        """One switch of the Dabai's colour exposure (0 auto, 1-5000 fixed, 0.1 ms): setup_color. mission.Exposure
        calls it from its worker thread while the car drives (user 11-19: "按站切曝光"); True when set."""
        return self.setup_color(value, gain)

    def wait_start(self):
        rospy.loginfo('准备就绪：等待出发信号 /finals/start（运行 scripts/go.sh）')
        while not self.started.wait(0.1):
            if rospy.is_shutdown():
                raise SystemExit(1)

    def shutdown(self):
        self.halt()
        if self.mono is not None:
            self.mono.close()

    # ------------------------------------------------------------------ pose
    def set_start(self, pose):
        self.start_pose = self.last_pose = tuple(pose)
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = rospy.Time.now()
        msg.pose.pose.position.x, msg.pose.pose.position.y = pose[0], pose[1]
        msg.pose.pose.orientation = quat(pose[2])
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.02 ** 2
        cov[35] = 0.03 ** 2
        msg.pose.covariance = cov
        self.init_pub.publish(msg)
        time.sleep(0.5)

    def tf_pose(self):
        """map -> base_footprint now, or None when TF has none."""
        try:
            t = self.tf.lookup_transform('map', 'base_footprint', rospy.Time(0), rospy.Duration(0.2))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return None
        self.last_pose = (t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation))
        return self.last_pose

    def pose(self):
        """For the time estimates: the TF pose, else the last one known."""
        return self.tf_pose() or self.last_pose

    def odom_pose(self):
        """The car's pose in the odometry frame (TF odom -> base_footprint: x, y, yaw), None when TF has none: a turn
        on the spot as the wheels measured it, without AMCL's corrections (mission.Runner.look_around)."""
        try:
            t = self.tf.lookup_transform('odom', 'base_footprint', rospy.Time(0), rospy.Duration(0.2))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return None
        return (t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation))

    # ------------------------------------------------------------------ motion
    def goto(self, pose, timeout_s=60.0, name=None, early=None):
        """move_base to pose; True when it arrived (within its goal tolerance). No /cmd_vel of our own after
        that (organisers 2026-11-13); a goal cancelled at timeout_s or failed ends with a zero velocity. ABORTED:
        the costmaps cleared and the same goal once more; SUCCEEDED with the car far from pose: the same goal again,
        RESENDS times at most (see the module doc). A goal sent again gets the time left of timeout_s, at least
        RETRY_MIN_S. early (xy_m, yaw_rad): a via passed through, True as soon as TF has the car within that of
        pose, the goal left running for the next one to preempt (no zero velocity: the car goes on)."""
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = 'map'
        goal.target_pose.pose.position.x, goal.target_pose.pose.position.y = pose[0], pose[1]
        goal.target_pose.pose.orientation = quat(pose[2])
        label, t0 = name or '目标点', self.now()
        cleared, resent = False, 0
        while True:
            goal.target_pose.header.stamp = rospy.Time.now()
            self.client.send_goal(goal)
            wait_s = max(t0 + timeout_s - self.now(), RETRY_MIN_S) if cleared or resent else timeout_s
            done = self.wait_or_pass(pose, early, wait_s) if early else self.client.wait_for_result(
                rospy.Duration(wait_s))
            if done == 'passed':
                rospy.logdebug('途经 %s 不停车（%.1f s）' % (label, self.now() - t0))
                return True
            if not done:
                self.client.cancel_goal()
                self.stop()
                if cleared:
                    rospy.logwarn('清代价地图后重试 %.0f s 仍没到 %s，取消目标、停车' % (wait_s, label))
                return False
            state = self.client.get_state()
            if state == GoalStatus.SUCCEEDED:
                off = self.off_goal(pose)
                if off and resent < RESENDS:
                    resent += 1
                    rospy.logwarn('move_base 说到了 %s（%.1f s），可车离它 %.0f cm、朝向差 %.0f°：假到达，再发一次同一目标' % (
                        label, self.now() - t0, 100 * off[0], math.degrees(off[1])))
                    continue
                if off:
                    rospy.logwarn('又发了 %d 次，move_base 仍说到了 %s，车离它 %.0f cm、朝向差 %.0f°：按到了算' % (
                        resent, label, 100 * off[0], math.degrees(off[1])))
                elif resent:
                    rospy.loginfo('再发一次后到达 %s（共 %.1f s）' % (label, self.now() - t0))
                if cleared:
                    rospy.loginfo('清代价地图后重试到达 %s（共 %.1f s）' % (label, self.now() - t0))
                return True
            if state != GoalStatus.ABORTED or cleared:
                break
            ok, why = self.clear_costmaps()
            if not ok:
                rospy.logwarn('导航到 %s 失败（%.1f s，move_base 放弃）；清代价地图没成功（%s），不重试' % (
                    label, self.now() - t0, why))
                break
            cleared = True
            rospy.logwarn('导航到 %s 失败（%.1f s，move_base 放弃），已清代价地图，再发一次同一目标' % (
                label, self.now() - t0))
        if cleared:
            rospy.logwarn('清代价地图后重试仍没到 %s（共 %.1f s），停车' % (label, self.now() - t0))
        self.stop()
        return False

    def wait_or_pass(self, pose, early, wait_s):
        """While the goal runs, every PASS_POLL_S: True when move_base has a result, 'passed' when TF has the car
        within early of pose first, False after wait_s (timed out)."""
        end = self.now() + wait_s
        while True:
            if self.client.wait_for_result(rospy.Duration(PASS_POLL_S)):
                return True
            at = self.tf_pose()
            if at is not None and passed(at, pose, early):
                return 'passed'
            if self.now() >= end:
                return False

    def off_goal(self, pose):
        """After move_base said SUCCEEDED: (metres, radians) the car is from pose when that is beyond far_m / far_rad
        (move_base's goal tolerance plus FAR_M / FAR_RAD), else None; None too when TF has no pose (move_base is
        believed then)."""
        at = self.tf_pose()
        if at is None:
            return None
        d, a = math.hypot(at[0] - pose[0], at[1] - pose[1]), abs(wrap(at[2] - pose[2]))
        return (d, a) if d > self.far_m or a > self.far_rad else None

    def clear_costmaps(self, wait_s=1.0):
        """move_base's own clear_costmaps service (std_srvs/Empty; only a service call, no velocity): (True, '') or
        (False, why) when there is none within wait_s (the fake car has none) or it fails; never raises."""
        try:
            rospy.wait_for_service(self.clear_service, wait_s)
            rospy.ServiceProxy(self.clear_service, EmptySrv)()
        except Exception as e:                      # ROSException (no service), ServiceException, anything: go on
            return False, '%s: %s' % (type(e).__name__, e)
        return True, ''

    def stop(self):
        """One zero velocity. While rospy shuts down the topic may be closed already: then the shutdown hook (halt)
        has sent the zeros."""
        try:
            self.cmd.publish(Twist())
        except rospy.ROSException:
            if not rospy.is_shutdown():
                raise

    def halt(self, zeros=3, gap_s=0.1):
        """At the end of a run (Ctrl-C, a crash of the round, its normal end): every move_base goal cancelled first
        (otherwise move_base goes on driving to the point, and its commands keep cmd_guard from stopping the base;
        cancelled, it stops the base itself), then zero velocity a few times, gap_s apart (the base keeps the last
        velocity it got); never raises. The shutdown hook is set before the action client exists."""
        client = getattr(self, 'client', None)
        if client is not None:
            try:
                client.cancel_all_goals()
            except Exception:
                pass
        for k in range(zeros):
            try:
                self.cmd.publish(Twist())
            except Exception:
                return
            if k + 1 < zeros:
                time.sleep(gap_s)

    # ------------------------------------------------------------------ cameras
    def on_image(self, msg):
        try:
            img = to_bgr(msg)
        except ValueError as e:
            rospy.logwarn_throttle(5, str(e))
            return
        with self.lock:
            self.image, self.image_seq = img, self.image_seq + 1

    def frames(self, source='color', n=1):
        out = []
        for k in range(n):
            if source == 'thermal':
                temps = self.thermal.read(fresh=k == 0) if self.thermal else None
                if temps is not None:
                    out.append(Frame(temps, self.now(), 'thermal'))
                continue
            if source == 'mono':
                img = self.mono.read(fresh=k == 0) if self.mono else None
                if img is None:                               # no camera / a failed read: not two more waits
                    break
                out.append(Frame(img, self.now(), 'color', {'camera': 'mono'}))
                continue
            with self.lock:
                seq = self.image_seq
            end = time.monotonic() + 2.0
            while time.monotonic() < end:                     # a frame taken after this call
                with self.lock:
                    if self.image_seq > seq:
                        out.append(Frame(self.image, self.now(), 'color'))
                        break
                time.sleep(0.01)
        return out
