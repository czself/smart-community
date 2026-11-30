"""Patrol vision node: people / plate / traffic-light recognition driven by /patrol/event.

Topics
  sub /camera/image_raw   sensor_msgs/Image  only the latest frame is kept (depth 1,
                                             reliable when offered, see image_qos)
  sub /patrol/event       std_msgs/String    JSON, see below
  pub /vision/observe_done std_msgs/String   {"station":"A_north"} after every observe
  pub /vision/status      std_msgs/String    latched: "loading", then "ready" once the
                                             engines are loaded (or "failed: <error>");
                                             the patrol waits for it before leaving
  pub /vision/light_state std_msgs/String    "<red|yellow|green|none> <pixels>" (sc_nav
                                             light_watch format), only with
                                             publish_light_state:=true
Events (JSON in std_msgs/String)
  {"event":"patrol_start"} / {"event":"patrol_done"}  new run directory / summary
  {"event":"observe","seq":n,"station":"A_north","block":"A","target":"people"}
      stations A_north, A_west, A_south, B_north, B_east
  {"event":"observe","seq":n,"station":"car_1","block":null,"target":"plate","slot":1}
  {"event":"light_check"|"light_stop"|"light_go","light":"upper"|"lower"}
An observe takes `frames` frames stamped after the event (+settle), `frame_gap`
apart, within `observe_window` s, runs the engine, fuses the frames, prints the
numbered record and saves the annotated image, then publishes observe_done.
Between light_check / light_stop and light_go the light is classified every
`light_period` s; every (debounced) state change is one record. An observe in
between (B_east stands just before the lower stop line) pauses the light session,
it does not end it. Light times (record image stamps, stop -> go wait) are on the
node clock, i.e. sim time in the patrol.

The camera pose for the ground projection comes from TF map -> camera_optical_frame
at the image stamp (AMCL + robot_state_publisher); fallbacks: map -> base_footprint
plus the URDF camera mount, then an image-only ROI rule.

Run with the vision venv python (torch / ultralytics / onnxruntime), ROS sourced:
  python -m sc_vision.patrol_vision --ros-args -p use_sim_time:=true
or launch/vision.launch.py.
"""
import json
import math
import os
import queue
import signal
import threading
import time

import rclpy
import tf2_ros
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .camera import Camera, quat_to_matrix
from .core import VisionCore


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class PatrolVision(Node):
    def __init__(self):
        super().__init__('patrol_vision')
        p = lambda name, value: self.declare_parameter(name, value).value  # noqa: E731
        self.image_topic = p('image_topic', '/camera/image_raw')
        # 'auto': reliable when the publisher offers it. Measured on this machine (1280x960 bgr8,
        # 10 Hz): a best-effort subscriber gets 1-4 Hz (lost fragments drop whole frames),
        # a reliable one 9.1 Hz.
        self.image_qos = p('image_qos', 'auto')
        event_topic = p('event_topic', '/patrol/event')
        done_topic = p('done_topic', '/vision/observe_done')
        light_topic = p('light_topic', '/vision/light_state')
        status_topic = p('status_topic', '/vision/status')
        self.frames = int(p('frames', 3))
        self.frame_gap = float(p('frame_gap', 0.25))
        self.window = float(p('observe_window', 1.5))
        self.settle = float(p('settle', 0.1))
        self.frame_timeout = float(p('frame_timeout', 4.0))
        self.light_period = float(p('light_period', 0.25))
        self.light_timeout = float(p('light_timeout', 120.0))
        self.publish_light = bool(p('publish_light_state', False))
        light_state_period = float(p('light_state_period', 0.2))
        self.light_state_roi = float(p('light_state_roi', 0.5))   # = sc_nav light_watch 'roi'
        self.use_tf = bool(p('use_tf', True))
        self.tf_timeout = float(p('tf_timeout', 0.5))
        self.tf_tolerance = float(p('tf_tolerance', 0.3))
        self.map_frame = p('map_frame', 'map')
        self.camera_frame = p('camera_frame', 'camera_optical_frame')
        self.base_frame = p('base_frame', 'base_footprint')
        self.hfov = float(p('hfov_deg', 100.0))
        self.out_dir = p('out_dir', '')
        if self.out_dir in ('none', 'None'):
            self.out_dir = ''
        self.core_args = dict(out_root=p('out_root', '~/sc_vision_out'), device=(p('device', '') or None),
                              count_mode=p('count_mode', 'community'), save_raw=bool(p('save_raw', True)),
                              ocr_threads=int(p('ocr_threads', 2)), torch_threads=int(p('torch_threads', 2)),
                              people=bool(p('people', True)), plates=bool(p('plates', True)))
        if self.core_args['device'] not in (None, 'cpu'):
            self.core_args['device'] = int(self.core_args['device']) if str(self.core_args['device']).isdigit() else self.core_args['device']

        self.bridge = CvBridge()
        self.latest = None
        self.light_stamp = None
        self.state_stamp = None
        self.events = queue.Queue()
        self.core = None
        self.runs = 0
        self.summarised = True
        self.stopping = False
        self.failed = None
        self.light_deadline = float('inf')
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=30.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.done_pub = self.create_publisher(String, done_topic, 10)
        self.light_pub = self.create_publisher(String, light_topic, 10) if self.publish_light else None
        # latched: a patrol started later still gets the current state
        self.status_pub = self.create_publisher(String, status_topic, QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        self.status_pub.publish(String(data='loading'))
        self.image_sub = None
        if self.image_qos in ('reliable', 'best_effort'):
            self.subscribe_images(self.image_qos)
        else:
            self.qos_timer = self.create_timer(0.5, self.match_image_qos)
        self.create_subscription(String, event_topic, self.on_event, 20)
        if self.light_pub:
            self.create_timer(light_state_period, self.on_light_timer)
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------ callbacks (executor thread)
    def subscribe_images(self, kind):
        rel = ReliabilityPolicy.RELIABLE if kind == 'reliable' else ReliabilityPolicy.BEST_EFFORT
        self.image_sub = self.create_subscription(Image, self.image_topic, self.on_image, QoSProfile(depth=1, reliability=rel))
        self.get_logger().info('subscribed to %s (%s, depth 1)' % (self.image_topic, kind))

    def match_image_qos(self):
        infos = self.get_publishers_info_by_topic(self.image_topic)
        if not infos:
            return
        reliable = any(i.qos_profile.reliability == ReliabilityPolicy.RELIABLE for i in infos)
        self.subscribe_images('reliable' if reliable else 'best_effort')
        self.qos_timer.cancel()

    def on_image(self, msg):
        self.latest = (msg, time.monotonic())

    def on_event(self, msg):
        try:
            ev = json.loads(msg.data)
            if not isinstance(ev, dict) or 'event' not in ev:
                raise ValueError('no "event" field')
        except ValueError as e:
            self.get_logger().warning('ignored /patrol/event %r: %s' % (msg.data[:120], e))
            return
        self.events.put((ev, self.get_clock().now().nanoseconds * 1e-9, time.monotonic()))

    def on_light_timer(self):
        msg = self.latest[0] if self.latest else None
        if self.core is None or msg is None or stamp_s(msg) == self.state_stamp:
            return
        self.state_stamp = stamp_s(msg)
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        self.light_pub.publish(String(data=self.core.light_state_message(img, self.light_state_roi)))

    # ------------------------------------------------------------------ worker thread
    def say(self, line):
        print(line, flush=True)

    def run(self):
        t0 = time.monotonic()
        try:
            self.core = VisionCore(emit=self.say, **self.core_args)
        except Exception as e:  # noqa: BLE001 - report, keep answering observe events so the patrol goes on
            self.failed = repr(e)
            self.get_logger().error('engine load failed: %r' % e)
            self.status_pub.publish(String(data='failed: %s' % self.failed[:200]))
            while not self.stopping:
                try:
                    ev = self.events.get(timeout=0.5)[0]
                except queue.Empty:
                    continue
                if ev.get('event') == 'observe':
                    self.say('[!!] 视觉引擎未能加载（%s），%s 未识别' % (self.failed, ev.get('station')))
                    self.publish_done(ev)
            return
        pe = self.core.people_engine
        self.say('视觉节点就绪（引擎加载 %.1f s；人物检测 %s，参考图匹配 %s；等待 /patrol/event）' % (
            time.monotonic() - t0, 'CUDA' if pe and pe.device != 'cpu' else 'CPU', pe.matcher_kind if pe else '-'))
        self.status_pub.publish(String(data='ready'))
        if self.latest is None:
            self.get_logger().info('ready, no camera frame received yet (%s)' % self.image_topic)
        while not self.stopping:
            session = self.core.session
            try:
                ev, t_ev, m_ev = self.events.get(timeout=self.light_period if session else 0.5)
            except queue.Empty:
                ev = None
            try:
                if ev is not None:
                    self.handle_event(ev, t_ev, m_ev)
                if self.core.session:
                    self.light_tick()
            except Exception as e:  # noqa: BLE001
                self.get_logger().error('event %s failed: %r' % (ev, e))
                if ev and ev.get('event') == 'observe':
                    self.publish_done(ev)

    def handle_event(self, ev, t_ev, m_ev):
        kind = ev.get('event')
        if kind == 'patrol_start':
            self.start_run()
        elif kind == 'observe':
            # an open light session (light_check before B_east, which stands just before the
            # lower stop line) is only paused while the camera looks at the station
            if self.core.out_dir is None:
                self.start_run()
            target = ev.get('target') or ('plate' if str(ev.get('station', '')).startswith('car') else 'people')
            frames = self.collect(t_ev, m_ev)
            if target == 'plate' and self.core.plate_engine:
                self.core.observe_plate(ev, frames)
            elif target == 'people' and self.core.people_engine:
                self.core.observe_people(ev, frames)
            else:
                self.get_logger().warning('observe target %r not handled' % target)
            self.summarised = False
            self.publish_done(ev)
        elif kind in ('light_check', 'light_stop'):
            if self.core.out_dir is None:
                self.start_run()
            self.core.light_begin(ev.get('light', '?'), kind, t=t_ev)
            self.light_deadline = time.monotonic() + self.light_timeout
            self.summarised = False
        elif kind == 'light_go':
            if self.core.session:
                if self.latest is not None:
                    msg = self.latest[0]
                    self.core.light_frame(self.bridge.imgmsg_to_cv2(msg, 'bgr8'), force=True, t=stamp_s(msg))
                self.core.light_event('light_go', t=t_ev)
        elif kind == 'patrol_done':
            if self.core.out_dir is None:
                self.start_run()
            self.core.summary()
            self.summarised = True
        else:
            self.get_logger().warning('unknown event %r' % kind)

    def start_run(self):
        out = None
        if self.out_dir:
            out = os.path.expanduser(self.out_dir) + ('' if self.runs == 0 else '_%d' % (self.runs + 1))
            if os.path.isdir(out) and os.listdir(out):
                # a fixed directory used before: keep that run aside instead of mixing the records
                # and images of two runs (terminal lines and images must match one to one)
                old = '%s_prev-%s' % (out.rstrip('/'), time.strftime('%Y%m%d-%H%M%S'))
                try:
                    os.rename(out, old)
                    self.get_logger().info('%s was not empty, previous run moved to %s' % (out, old))
                except OSError as e:     # e.g. files still open in it (drvfs / Windows mounts)
                    k = 2
                    while os.path.exists('%s_%d' % (out, k)):
                        k += 1
                    self.get_logger().warning('%s is not empty and cannot be moved aside (%s): this run goes to %s_%d'
                                              % (out, e, out, k))
                    out = '%s_%d' % (out, k)
        self.runs += 1
        self.core.start(out)
        self.summarised = True

    def publish_done(self, ev):
        self.done_pub.publish(String(data=json.dumps({'station': ev.get('station')}, ensure_ascii=False,
                                                     separators=(',', ':'))))

    def light_tick(self):
        if time.monotonic() > getattr(self, 'light_deadline', float('inf')):
            self.get_logger().warning('light session without light_go for %.0f s, closed' % self.light_timeout)
            self.core.light_end()
            return
        msg = self.latest[0] if self.latest else None
        if msg is None or stamp_s(msg) == self.light_stamp:
            return
        self.light_stamp = stamp_s(msg)
        self.core.light_frame(self.bridge.imgmsg_to_cv2(msg, 'bgr8'), t=self.light_stamp)

    def collect(self, t_ev, m_ev):
        """Up to `frames` frames taken after the event (+settle), `frame_gap` apart, within the window.

        Frames are ordered by their header stamp when it runs on the node clock (sim time
        with use_sim_time:=true); if the clocks differ (use_sim_time forgotten) the receive
        time is used instead, so a wrong setting costs nothing but a warning. A frame must
        also have been received after the event (monotonic clock): on the system clock
        (use_sim_time:=false, e.g. the offline replay) the WSL clock sometimes jumps back a
        second or two, and a frame of the previous scene could otherwise pass as "after
        the event" (seen in phase 4b: the A_north picture counted for A_west).
        """
        msgs, last, t0, first, warned = [], None, time.monotonic(), None, False
        while len(msgs) < self.frames and not self.stopping:
            item = self.latest
            if item is not None:
                msg, rx = item
                st = stamp_s(msg)
                same_clock = abs(st - t_ev) < 30.0
                if not same_clock and not warned:
                    warned = True
                    self.get_logger().warning('image stamps (%.1f) are not on the node clock (%.1f): check use_sim_time; '
                                              'using receive times' % (st, t_ev), throttle_duration_sec=60.0)
                key, start = (st, t_ev) if same_clock else (rx, m_ev)
                if key < (last or key) - 1.0:   # the stamp clock jumped back: restart the spacing
                    last = None
                if rx >= m_ev and key >= start + self.settle and (last is None or key - last >= self.frame_gap - 1e-3):
                    msgs.append(msg)
                    last = key
                    first = first or time.monotonic()
            if first and time.monotonic() - first > self.window:
                break
            if time.monotonic() - t0 > self.frame_timeout:
                break
            time.sleep(0.02)
        if not msgs and self.latest is not None:
            self.get_logger().warning('no camera frame newer than the event within %.1f s, using the latest one'
                                      % self.frame_timeout)
            msgs = [self.latest[0]]
        out, wait = [], True
        for m in msgs:      # TF missing for the first frame: do not wait again for the others
            cam = self.camera_for(m, wait)
            wait = wait and cam is not None
            out.append((self.bridge.imgmsg_to_cv2(m, 'bgr8'), cam))
        return out

    def camera_for(self, msg, wait=True):
        """Camera pose for one image from TF, or None (image-only rule).

        Looked up at the image stamp (waits up to tf_timeout). The newest transform is
        accepted instead only when it is within tf_tolerance of the image stamp (the robot
        stands still while observing); an older one would put the people of this station
        on the previous station's ground, so then the image rule is used.
        """
        if not self.use_tf:
            return None
        kw = dict(width=msg.width, height=msg.height, hfov_deg=self.hfov)
        stamp = Time.from_msg(msg.header.stamp)
        errors = (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException)
        for target, timeout in ((self.camera_frame, self.tf_timeout if wait else 0.0), (self.base_frame, 0.1 if wait else 0.0)):
            tf = None
            try:
                tf = self.tf_buffer.lookup_transform(self.map_frame, target, stamp, timeout=Duration(seconds=timeout))
            except errors:
                try:
                    latest = self.tf_buffer.lookup_transform(self.map_frame, target, Time())
                    if abs(stamp_s(latest) - stamp_s(msg)) <= self.tf_tolerance:
                        tf = latest
                except errors:
                    pass
            if tf is None:
                continue
            t, q = tf.transform.translation, tf.transform.rotation
            if target == self.camera_frame:
                return Camera.from_transform((t.x, t.y, t.z), (q.x, q.y, q.z, q.w), **kw)
            R = quat_to_matrix(q.x, q.y, q.z, q.w)
            return Camera.from_pose(t.x, t.y, math.atan2(R[1, 0], R[0, 0]), base_z=t.z, **kw)
        self.get_logger().warning('no TF %s -> %s at the image stamp %.2f, using the image-only rule'
                                  % (self.map_frame, self.camera_frame, stamp_s(msg)), throttle_duration_sec=5.0)
        return None

    def shutdown(self):
        self.stopping = True
        self.worker.join(timeout=15.0)
        if self.core is not None and self.core.out_dir and not self.summarised:
            self.say('（节点退出前未收到 patrol_done，自动写出汇总）')
            self.core.summary()


def main(args=None):
    rclpy.init(args=args)
    node = PatrolVision()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:  # noqa: BLE001 - a SIGINT can invalidate the context mid-spin (RCLError)
        if rclpy.ok():
            raise
    finally:
        # Ctrl-C reaches the node twice (terminal + ros2 launch): the second one must not cut
        # the automatic summary short
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
