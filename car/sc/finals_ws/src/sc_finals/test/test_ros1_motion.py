"""backends/ros1.py motion without ROS (stand-ins for rospy, tf2_ros, actionlib and the message types).

The organisers' answer of 2026-11-13 (deliverables/finals/组委会答复-20261113.txt, question 10): adjusting the pose
on /cmd_vel after move_base has arrived is not allowed -- that is what "不能直接发布底盘速度" means. So a point is
reached when move_base says so, and goto() sends no velocity of its own afterwards (the goal tolerance is move_base's:
the dwa_*_goal_tolerance launch arguments). Stopping stays: the base keeps the last velocity it was sent (field test
2026-11-11: 0.2 m/s held for 4 s after the commands stopped), so a cancelled or failed goal and a shutdown end with
zeros.

A goal move_base gives up on (ABORTED) is sent once more after move_base's own clear_costmaps service (std_srvs/Empty):
on the sandbox 11-13/14 move_base gave up in narrow lanes and at the start corner on stale obstacle cells ("Rotation cmd
in collision", "Failed to get a plan") and every time reached the point after that. A goal that times out is not."""
import importlib
import inspect
import math
import sys
import types

import pytest

STOP = (0.0, 0.0, 0.0)


class Anything:
    """Any other ROS object: every attribute and every call gives another one."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return Anything()

    def __getattr__(self, name):
        return Anything()


class Vector:
    def __init__(self):
        self.x = self.y = self.z = 0.0


class Twist:
    def __init__(self):
        self.linear, self.angular = Vector(), Vector()


class ROSException(Exception):
    pass


class ServiceException(Exception):
    pass


class Publisher:
    def __init__(self, topic, *args, **kwargs):
        self.topic, self.sent, self.closed = topic, [], False

    def publish(self, msg):
        if self.closed:                                 # rospy after shutdown: "publish() to a closed topic"
            raise ROSException('publish() to a closed topic')
        self.sent.append((msg.linear.x, msg.linear.y, msg.angular.z))


def module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    m.__getattr__ = lambda attr: Anything()             # whatever else ros1.py takes from it
    return m


def services(rospy, available=True, fails=False):
    """move_base's clear_costmaps service on the rospy stand-in; returns the list of the calls made to it."""
    calls = []

    def wait_for_service(name, timeout=None):
        if not available:
            raise ROSException('timeout exceeded while waiting for service %s' % name)

    def proxy(name, srv_type):
        def call(*args):
            if fails:
                raise ServiceException('service [%s] responded with an error' % name)
            calls.append(name)
        return call
    rospy.wait_for_service, rospy.ServiceProxy = wait_for_service, proxy
    return calls


@pytest.fixture
def ros(monkeypatch):
    """(the ros1 module imported on the stand-ins, the rospy stand-in: its `lines` are what was logged, its `clears`
    the calls to clear_costmaps)."""
    hooks = []
    rospy = module('rospy', Publisher=Publisher, ROSException=ROSException, ServiceException=ServiceException,
                   on_shutdown=hooks.append, is_shutdown=lambda: False, Duration=lambda s: s,
                   Rate=lambda hz: types.SimpleNamespace(sleep=lambda: None))
    rospy.hooks, rospy.lines = hooks, []
    for name in ('logwarn', 'loginfo', 'logwarn_throttle', 'logerr'):
        setattr(rospy, name, lambda line, *a, **k: rospy.lines.append(line % a if a else line))
    rospy.clears = services(rospy)
    tf2 = module('tf2_ros', LookupException=type('LookupException', (Exception,), {}),
                 ConnectivityException=type('ConnectivityException', (Exception,), {}),
                 ExtrapolationException=type('ExtrapolationException', (Exception,), {}))
    stand_ins = {'rospy': rospy, 'tf2_ros': tf2, 'actionlib': module('actionlib'),
                 'geometry_msgs': module('geometry_msgs'), 'geometry_msgs.msg': module('geometry_msgs.msg', Twist=Twist)}
    for pkg in ('actionlib_msgs', 'move_base_msgs', 'sensor_msgs', 'std_msgs'):
        stand_ins[pkg], stand_ins[pkg + '.msg'] = module(pkg), module(pkg + '.msg')
    stand_ins['std_srvs'], stand_ins['std_srvs.srv'] = module('std_srvs'), module('std_srvs.srv')
    for name, m in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, m)
    sys.modules.pop('sc_finals.backends.ros1', None)
    yield importlib.import_module('sc_finals.backends.ros1'), rospy
    sys.modules.pop('sc_finals.backends.ros1', None)        # later imports get the real one (or none)
    import sc_finals.backends
    sc_finals.backends.__dict__.pop('ros1', None)


def moving(sent):
    return [v for v in sent if v != STOP]


class Client:
    """move_base's action client: wait_for_result gives `arrives`, get_state gives `state`. Lists give one per goal
    sent (the last one repeats); `took` seconds pass on the robot's clock for each goal (all of the timeout when it
    does not arrive)."""

    def __init__(self, arrives=True, state='SUCCEEDED', took=5.0):
        self.arrives, self.state, self.took, self.goals, self.cancelled = arrives, state, took, [], 0
        self.clock, self.timeouts = [0.0], []

    def nth(self, value):
        return value[min(len(self.goals), len(value)) - 1] if isinstance(value, list) else value

    def send_goal(self, goal):
        self.goals.append(goal)

    def wait_for_result(self, timeout):
        self.timeouts.append(timeout)
        arrives = self.nth(self.arrives)
        self.clock[0] += self.nth(self.took) if arrives else timeout
        return arrives

    def get_state(self):
        return self.nth(self.state)

    def cancel_goal(self):
        self.cancelled += 1


def robot_with(ros1, client):
    ros1.GoalStatus = types.SimpleNamespace(SUCCEEDED='SUCCEEDED', ABORTED='ABORTED')
    robot = ros1.RosRobot()
    robot.client = client
    robot.now = lambda: client.clock[0]
    robot.cmd.sent.clear()

    def no_pose():
        raise AssertionError('goto must not look up the pose to correct it')
    robot.tf_pose = no_pose
    return robot


def test_no_fine_approach_parameters_or_method(ros):
    ros1, _ = ros
    params = inspect.signature(ros1.RosRobot).parameters
    assert not [k for k in params if k.startswith('fine')]
    assert not hasattr(ros1.RosRobot, 'fine_align')


def test_a_reached_point_sends_no_velocity_of_its_own(ros):
    ros1, _ = ros
    client = Client()
    robot = robot_with(ros1, client)
    assert robot.goto((1.0, 0.5, 1.57), name='bins') is True
    assert len(client.goals) == 1 and client.cancelled == 0
    assert robot.cmd.sent == []                     # not even a zero: move_base has stopped the car itself


def test_a_goal_not_reached_in_time_is_cancelled_and_the_car_stopped(ros):
    """No second try after a timeout: the point has had all its time (the round is about 250 s of 285 planned), and
    move_base's failures on stale cells end in ABORTED (after 24-42 s on the sandbox), not in a timeout."""
    ros1, rospy = ros
    client = Client(arrives=False)
    robot = robot_with(ros1, client)
    assert robot.goto((1.0, 0.5, 1.57), timeout_s=1.0) is False
    assert client.cancelled == 1 and robot.cmd.sent == [STOP]
    assert len(client.goals) == 1 and rospy.clears == []


def test_a_failed_goal_stops_the_car(ros):
    ros1, _ = ros
    robot = robot_with(ros1, Client(state='ABORTED'))
    assert robot.goto((1.0, 0.5, 1.57)) is False
    assert robot.cmd.sent == [STOP] and not moving(robot.cmd.sent)


def test_an_aborted_goal_is_sent_again_after_clearing_the_costmaps(ros):
    """11-13 at the start corner: ABORTED after 23.8 s ("Rotation cmd in collision"), clear_costmaps, the same goal
    again: there in 6.8 s."""
    ros1, rospy = ros
    client = Client(state=['ABORTED', 'SUCCEEDED'], took=[23.8, 6.8])
    robot = robot_with(ros1, client)
    assert robot.goto((0.0, 0.0, 0.0), timeout_s=60.0, name='park') is True
    assert rospy.clears == ['move_base/clear_costmaps']
    assert len(client.goals) == 2 and client.goals[1] is client.goals[0] and client.cancelled == 0
    assert robot.cmd.sent == []                     # nothing of our own: move_base drives (and stops) the car
    assert [line for line in rospy.lines if 'park' in line and '清' in line and '再' in line]


def test_the_second_try_gets_the_time_left_of_the_goal_but_not_less_than_retry_min_s(ros):
    ros1, _ = ros
    client = Client(state='ABORTED', took=[20.0, 1.0])
    robot = robot_with(ros1, client)
    robot.goto((1.0, 0.5, 1.57), timeout_s=60.0)
    assert client.timeouts == [60.0, 40.0]
    client = Client(state='ABORTED', took=[55.0, 1.0])
    robot = robot_with(ros1, client)
    robot.goto((1.0, 0.5, 1.57), timeout_s=60.0)
    assert client.timeouts == [60.0, ros1.RETRY_MIN_S] and ros1.RETRY_MIN_S == 15.0


def test_failing_again_after_clearing_stops_the_car(ros):
    ros1, rospy = ros
    client = Client(state='ABORTED')
    robot = robot_with(ros1, client)
    assert robot.goto((1.0, 0.5, 1.57), name='fire_A') is False
    assert len(client.goals) == 2 and len(rospy.clears) == 1
    assert robot.cmd.sent == [STOP]
    assert [line for line in rospy.lines if 'fire_A' in line and '仍' in line]


def test_a_second_try_that_times_out_is_cancelled_and_the_car_stopped(ros):
    ros1, rospy = ros
    client = Client(arrives=[True, False], state='ABORTED', took=10.0)
    robot = robot_with(ros1, client)
    assert robot.goto((1.0, 0.5, 1.57), timeout_s=60.0) is False
    assert len(client.goals) == 2 and client.cancelled == 1 and robot.cmd.sent == [STOP]


def test_only_an_aborted_goal_is_tried_again(ros):
    """REJECTED (a goal move_base will not take, e.g. off the map) or PREEMPTED: the same goal again would not help."""
    ros1, rospy = ros
    for state in ('REJECTED', 'PREEMPTED'):
        client = Client(state=state)
        robot = robot_with(ros1, client)
        assert robot.goto((1.0, 0.5, 1.57)) is False
        assert len(client.goals) == 1 and robot.cmd.sent == [STOP]
    assert rospy.clears == []


@pytest.mark.parametrize('available, fails', [(False, False), (True, True)])
def test_no_second_try_when_the_costmaps_cannot_be_cleared(ros, available, fails):
    """No service (the fake car, a move_base that is gone) or an error from it: stop as before, the round goes on."""
    ros1, rospy = ros
    rospy.clears = services(rospy, available, fails)
    client = Client(state='ABORTED')
    robot = robot_with(ros1, client)
    assert robot.goto((1.0, 0.5, 1.57), name='bins') is False
    assert len(client.goals) == 1 and rospy.clears == [] and robot.cmd.sent == [STOP]
    assert [line for line in rospy.lines if 'bins' in line and '不重试' in line]


def test_shutting_down_sends_zeros(ros):
    """Ctrl-C: rospy runs the on_shutdown hooks while the topics still work, then closes them."""
    ros1, rospy = ros
    robot = ros1.RosRobot()
    assert robot.halt in rospy.hooks
    robot.cmd.sent.clear()
    robot.halt()
    assert robot.cmd.sent == [STOP] * 3
    robot.cmd.sent.clear()
    robot.shutdown()
    assert robot.cmd.sent == [STOP] * 3
    robot.cmd.closed = True                         # already closed: stopping never raises
    robot.halt()
    robot.shutdown()


class Recorder:
    """move_base's action client for the shutdown tests: what was called, in order, together with the /cmd_vel
    stand-in's messages (`log`, shared)."""

    def __init__(self, log, fails=False):
        self.log, self.fails = log, fails

    def cancel_all_goals(self):
        if self.fails:
            raise RuntimeError('publish() to a closed topic')
        self.log.append('cancel')


def test_shutting_down_cancels_the_navigation_goal_first(ros):
    """Ctrl-C or a crash of the round while move_base drives to a point (field sheet, 11-15): move_base goes on
    sending velocities to finish the goal, and its own commands keep cmd_guard happy, so zeros alone do not stop the
    car. halt() cancels every goal first (move_base then stops the base itself), then sends the zeros."""
    ros1, rospy = ros
    robot = ros1.RosRobot()
    log = []
    robot.client = Recorder(log)
    robot.cmd.publish = lambda msg: log.append('zero')
    robot.halt()
    assert log == ['cancel', 'zero', 'zero', 'zero']
    del log[:]
    robot.shutdown()                                # the node's own end of the round: the same
    assert log == ['cancel', 'zero', 'zero', 'zero']


def test_shutting_down_still_sends_zeros_when_cancelling_fails(ros):
    ros1, rospy = ros
    robot = ros1.RosRobot()
    log = []
    robot.client = Recorder(log, fails=True)
    robot.cmd.publish = lambda msg: log.append('zero')
    robot.halt()                                    # never raises
    assert log == ['zero', 'zero', 'zero']
