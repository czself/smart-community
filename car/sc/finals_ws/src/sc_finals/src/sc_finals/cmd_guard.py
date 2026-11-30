"""Velocity watchdog between /cmd_vel and the car's base (scripts/cmd_guard.py runs it; pure Python, no ROS here).

The vendor's base_controller (mobot_nav) writes a velocity to the board's serial port only when a /cmd_vel message
arrives, and the base keeps driving at the last one: field test 2026-11-11 on the stand, 0.2 m/s sent and then nothing,
the wheels held 0.19-0.20 m/s for the 4 s watched; the node sends nothing when it exits either. So a finals_node or
move_base that dies between two commands would leave the car driving. In our launch
files the vendor's node listens to /cmd_vel_safe instead (launch/finals_base.launch; its files stay as they are);
cmd_guard passes every /cmd_vel message on, and when no message came for timeout_s after a moving one, it sends
`zeros` zero velocities gap_s apart. A zero from the sender itself ends the watch. move_base sends at 5 Hz
(controller_frequency of the vendor's move_base_params.yaml), so 0.5 s only passes when the sender is gone.
(finals_node itself sends only zeros: a cancelled or failed goal, and its shutdown.)
"""


class CmdGuard:
    def __init__(self, timeout_s=0.5, zeros=3, gap_s=0.1):
        self.timeout_s, self.zeros, self.gap_s = float(timeout_s), int(zeros), float(gap_s)
        self.last, self.last_t = None, None         # the last moving command and when it came (None: nothing to watch)
        self.left, self.due = 0, None               # zeros still to send, and when the next one is due

    def command(self, now, v):
        """A command (vx, vy, wz) arrived at `now` (seconds): the commands to send to the base now (it, as it is)."""
        v = tuple(float(x) for x in v)
        self.left, self.due = 0, None
        self.last, self.last_t = (v, now) if any(v) else (None, None)
        return [v]

    def tick(self, now):
        """Called often (the node: every 0.05 s): (send a zero velocity now, a line for the terminal or None)."""
        line = None
        if self.last is not None and now - self.last_t >= self.timeout_s:
            line = '[底盘] %.1f s 没收到速度指令（最后一条 vx %.2f m/s、vy %.2f m/s、wz %.2f rad/s），已发停车' % (
                (self.timeout_s,) + self.last)
            self.last, self.last_t, self.left, self.due = None, None, self.zeros, now
        if self.left and now >= self.due:
            self.left -= 1
            self.due = now + self.gap_s
            return True, line
        return False, line
