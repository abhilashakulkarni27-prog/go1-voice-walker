"""Tools that move the robot: set_speed, set_origin, wait, move, turn and arc.

A movement tool returns when the movement is finished and the robot stands still again.
Until then it looks at the pose every 0.02 s and corrects the command. The pose is the
robot's own dead-reckoned estimate (robot.state), never the exact one from the simulator.

Every tool returns a dictionary:
    ok      True if it did what was asked
    reason  only if ok is False: "fell", "timeout" or "bad input: ..."
    note    only if something was changed, for example a speed over the limit
    state   the RobotState after the tool
and the results of that tool, such as moved_m.

Units: metres, m/s, degrees, deg/s. x is forward, y is left, + angles turn left.
"""

import math
from dataclasses import asdict

from robot_dog_1.env import CONTROL_DT

# Speeds outside these limits were not trained
MAX_FORWARD, MAX_BACK, MAX_SIDE, MAX_TURN = 2.0, 1.5, 1.0, 85.0
MIN_SPEED, MIN_TURN = 0.3, 17.0  # the policy ignores slower commands

SPEEDS = {
    "slow": {"forward": 0.4, "back": 0.3, "side": 0.3, "turn": 29.0},
    "medium": {"forward": 1.0, "back": 0.7, "side": 0.5, "turn": 57.0},
    "fast": {"forward": 1.6, "back": 1.2, "side": 0.8, "turn": 74.0},
}
LIMITS = {"forward": MAX_FORWARD, "back": MAX_BACK, "side": MAX_SIDE}

# Correction gains, tuned with scripts/test_tools.py --tune
K_HEADING = 5.0  # move: deg/s of turning per degree of heading error
K_RADIUS = 160.0  # arc: deg/s per metre too far from the centre
K_TANGENT = 3.0  # arc: deg/s per degree away from the circle's direction

# The robot still moves a little after the stop command: about speed x this time (s).
# So the command stops that much before the target. Measured in the simulator.
FORWARD_LAG = 0.13
OTHER_LAG = 0.20  # backward and sideways
TURN_LAG = 0.01  # on the spot
ARC_LAG = 0.08  # turning while walking

START_STOP_TIME = 1.0  # s, added to the expected time, so that short moves get a fair timeout
SETTLE_TIMEOUT = 8.0  # s. Usually 1 s is enough, but about 1 in 1000 stops takes over 3 s
STILL_STEPS = 10  # the robot must be still for this many steps in a row (0.2 s)


class StopTool(Exception):
    """Ends a tool early. The text is the `reason` in the result."""


def clamp(value, low, high):
    return max(low, min(high, value))


def rotate(x, y, degrees):
    """Turn the vector (x, y) to the left by `degrees`."""
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return x * cos - y * sin, x * sin + y * cos


def wrap(degrees):
    """The same angle between -180 and 180."""
    return (degrees + 180) % 360 - 180


def check_numbers(**values):
    for name, value in values.items():
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not is_number or not math.isfinite(value):
            raise StopTool(f"bad input: {name} must be a number")


class RobotTools:
    def __init__(self, robot):
        self.robot = robot

    # ------------------------------------------------------------------- tools

    def set_speed(self, level):
        """Choose "slow", "medium" or "fast" for all following movements."""
        return self._run(self._set_speed, level)

    def set_origin(self, x=None, y=None, rotate_deg=0):
        """Make the point (x, y) the new 0,0. Without x and y: the robot's position now.

        `rotate_deg` turns the axes to the left, so the heading gets smaller by that much.
        """
        return self._run(self._set_origin, x, y, rotate_deg)

    def wait(self, seconds=0):
        """Stop, then stand still for `seconds`. waited_s includes the time to stop."""
        return self._run(self._wait, seconds)

    def move(self, x, y, speed=None):
        """Walk to the point x metres ahead and y metres to the left, without turning."""
        return self._run(self._move, x, y, speed)

    def turn(self, angle_deg, yaw_speed=None):
        """Turn on the spot. + is left. 720 means two full turns."""
        return self._run(self._turn, angle_deg, yaw_speed)

    def arc(self, cx, cy, radius, angle=360, speed=None):
        """Walk forward along a circle. Its centre is cx metres ahead and cy to the left.

        First the robot walks to the nearest point of the circle and turns to face along
        it. + angles go round to the left (counterclockwise), - to the right.
        radius_error_m is the average distance from the circle.
        """
        return self._run(self._arc, cx, cy, radius, angle, speed)

    # ------------------------------------------------------------ how they work

    def _run(self, tool, *args):
        """Run a tool and put its results in the common format."""
        self.notes, self.extras = [], {}
        result = {"ok": True}
        settings = (self._set_speed, self._set_origin)
        try:
            if self.robot.state.status == "fallen" and tool not in settings:
                raise StopTool("fell")  # it cannot stand up by itself
            tool(*args)
        except StopTool as stop:
            result = {"ok": False, "reason": str(stop)}
            if self.robot.state.status == "moving":
                # Never leave the robot walking. The first reason stays the reported one.
                try:
                    self._settle()
                except StopTool:
                    if self.robot.state.status == "fallen":
                        result["reason"] = "fell"
        if self.notes:
            result["note"] = "; ".join(dict.fromkeys(self.notes))  # without repeats
        result["state"] = {k: _rounded(v) for k, v in asdict(self.robot.state).items()}
        return result | {k: _rounded(v) for k, v in self.extras.items()}

    def _set_speed(self, level):
        if level not in SPEEDS:
            raise StopTool(f"bad input: level must be one of {', '.join(SPEEDS)}")
        self.robot.state.speed_level = level

    def _set_origin(self, x, y, rotate_deg):
        if (x is None) != (y is None):
            raise StopTool("bad input: give both x and y, or neither")
        if x is None:
            x, y = self.robot.state.x, self.robot.state.y
        check_numbers(x=x, y=y, rotate_deg=rotate_deg)
        self.robot.move_origin(x, y, rotate_deg)

    def _wait(self, seconds):
        check_numbers(seconds=seconds)
        if seconds < 0:
            raise StopTool("bad input: seconds must be 0 or more")
        start = self.robot.state.time
        try:
            self._settle()
            for _ in range(round(seconds / CONTROL_DT)):
                self._step(0.0, 0.0, 0.0)
        finally:
            self.extras["waited_s"] = self.robot.state.time - start

    def _move(self, x, y, speed):
        check_numbers(x=x, y=y)
        s = self.robot.state
        dx, dy = rotate(x, y, s.heading)
        start, heading = (s.x, s.y), s.heading
        target = (s.x + dx, s.y + dy)
        try:
            self._walk_to(target, speed)
        finally:
            self.extras["moved_m"] = math.dist(start, (s.x, s.y))
            self.extras["error_m"] = math.dist(target, (s.x, s.y))
            self.extras["heading_drift_deg"] = s.heading - heading

    def _turn(self, angle_deg, yaw_speed):
        check_numbers(angle_deg=angle_deg)
        s = self.robot.state
        start = s.heading
        try:
            self._turn_to(start + angle_deg, yaw_speed)
        finally:
            self.extras["turned_deg"] = s.heading - start
            self.extras["error_deg"] = s.heading - start - angle_deg

    def _arc(self, cx, cy, radius, angle, speed):
        check_numbers(cx=cx, cy=cy, radius=radius, angle=angle)
        # The tightest circle: the slowest walk with the fastest turn
        smallest = MIN_SPEED / math.radians(MAX_TURN)
        if radius < smallest:
            raise StopTool(f"bad input: radius must be at least {smallest:.2f} m")
        v = self._forward_speed(speed)
        if math.degrees(v / radius) > MAX_TURN:
            v = math.radians(MAX_TURN) * radius
            self.notes.append(f"speed reduced to {v:.2f} m/s, the circle is too tight for more")

        # 1. Walk to the nearest point of the circle
        s = self.robot.state
        dx, dy = rotate(cx, cy, s.heading)
        centre = (s.x + dx, s.y + dy)
        distance = math.hypot(dx, dy)
        if distance > 0.05:
            out = (-dx / distance, -dy / distance)  # from the centre to the robot
        else:
            out = rotate(1.0, 0.0, s.heading)  # at the centre: go the way it faces
        entry = (centre[0] + radius * out[0], centre[1] + radius * out[1])
        self.extras["entry_point"] = entry
        self._walk_to(entry, None)

        # 2. Face along the circle, then go round
        side = 1 if angle >= 0 else -1  # +1 = round to the left
        _, to_tangent = self._circle_errors(centre, side)
        self._turn_to(s.heading + to_tangent, None)
        self._circle(centre, radius, angle, v)

    # -------------------------------------------------------- shared movements

    def _walk_to(self, target, speed, heading=None):
        """Walk in a straight line to `target` (from the origin), keeping the heading."""
        s = self.robot.state
        heading = s.heading if heading is None else heading
        distance = math.dist(target, (s.x, s.y))
        if distance < 0.02:
            return
        if speed is not None:
            check_numbers(speed=speed)

        def to_target():
            """Distance to go, and the direction as seen from the robot."""
            dx, dy = rotate(target[0] - s.x, target[1] - s.y, -s.heading)
            left = math.hypot(dx, dy)
            return left, dx / max(left, 1e-6), dy / max(left, 1e-6)

        _, ux, uy = to_target()
        # The notes are about the straight line asked for, so they are made only once
        deadline = self._deadline(distance / self._line_speed(ux, uy, speed, self.notes))
        closest = distance
        while True:
            left, ux, uy = to_target()
            closest = min(closest, left)
            lag = FORWARD_LAG if s.vel[0] > 0 else OTHER_LAG
            if left <= math.hypot(lag * s.vel[0], OTHER_LAG * s.vel[1]):
                break  # it coasts the rest
            if left > closest + 0.02 and closest < 0.1:
                break  # just walked past it
            v = self._line_speed(ux, uy, speed)
            self._step(v * ux, v * uy, K_HEADING * (heading - s.heading), deadline)
        self._settle()

    def _circle_errors(self, centre, side):
        """Distance from the centre, and the turn needed to face along the circle."""
        s = self.robot.state
        rx, ry = s.x - centre[0], s.y - centre[1]
        tangent = math.degrees(math.atan2(ry, rx)) + 90 * side
        return math.hypot(rx, ry), wrap(tangent - s.heading)

    def _circle(self, centre, radius, angle, v):
        """Walk along the circle until the heading has changed by `angle`."""
        s = self.robot.state
        side = 1 if angle >= 0 else -1
        start, errors = s.heading, []
        turn = math.degrees(v / radius)
        deadline = self._deadline(abs(angle) / turn)
        try:
            while side * (start + angle - s.heading) > ARC_LAG * abs(s.vel[2]):
                d, to_tangent = self._circle_errors(centre, side)
                errors.append(abs(d - radius))
                # It also slides sideways a little (about 8 deg at slow speed). What has to
                # follow the circle is the direction it moves in, not the one it faces.
                if s.vel[0] > 0.5 * v:  # the direction is unclear while it starts
                    to_tangent -= math.degrees(math.atan2(s.vel[1], s.vel[0]))
                # Too far out means: turn more towards the centre
                correction = side * K_RADIUS * (d - radius) + K_TANGENT * to_tangent
                self._step(v, 0.0, side * turn + correction, deadline)
            self._settle()
        finally:
            self.extras["swept_deg"] = s.heading - start
            self.extras["radius_error_m"] = sum(errors) / max(len(errors), 1)

    def _turn_to(self, heading, yaw_speed):
        """Turn on the spot until the (not wrapped) heading is reached."""
        s = self.robot.state
        angle = heading - s.heading
        if yaw_speed is None:
            rate = SPEEDS[s.speed_level]["turn"]
        else:
            check_numbers(yaw_speed=yaw_speed)
            rate = self._limit(abs(yaw_speed), MIN_TURN, MAX_TURN, "turn speed", "deg/s")
        if abs(angle) < 0.5:
            return
        side = 1 if angle > 0 else -1
        deadline = self._deadline(abs(angle) / rate)
        while side * (heading - s.heading) > TURN_LAG * abs(s.vel[2]):
            self._step(0.0, 0.0, side * rate, deadline)
        self._settle()

    def _settle(self):
        """Command zero until the robot has really stopped."""
        deadline = self.robot.state.time + SETTLE_TIMEOUT
        still = 0
        while still < STILL_STEPS:
            self._step(0.0, 0.0, 0.0, deadline)
            still = still + 1 if self.robot.is_still() else 0

    def _step(self, vx, vy, turn, deadline=math.inf):
        """One control step. The only place where commands go to the robot."""
        if self.robot.state.status == "fallen":
            raise StopTool("fell")
        if self.robot.state.time > deadline:
            raise StopTool("timeout")
        vx = clamp(vx, -MAX_BACK, MAX_FORWARD)
        vy = clamp(vy, -MAX_SIDE, MAX_SIDE)
        if not self.robot.step(vx, vy, clamp(turn, -MAX_TURN, MAX_TURN)):
            raise StopTool("fell")

    # ------------------------------------------------------------------ speeds

    def _deadline(self, seconds):
        """Twice the expected time from now."""
        return self.robot.state.time + 2 * (seconds + START_STOP_TIME)

    def _limit(self, value, low, high, name, unit, notes=None):
        """Keep `value` between low and high, and write a note if it had to change."""
        limited = clamp(value, low, high)
        if abs(limited - value) > 1e-6:
            word = "maximum" if value > high else "minimum"
            notes = self.notes if notes is None else notes
            notes.append(f"{name} {value:g} changed to the {word}, {limited:.3g} {unit}")
        return limited

    def _forward_speed(self, speed):
        if speed is None:
            return SPEEDS[self.robot.state.speed_level]["forward"]
        check_numbers(speed=speed)
        return self._limit(abs(speed), MIN_SPEED, MAX_FORWARD, "speed", "m/s")

    def _line_speed(self, ux, uy, speed, notes=None):
        """Speed along the direction (ux, uy) that respects the limit of each axis.

        For example 45 degrees to the left at medium: forward allows 1.0 / 0.71 = 1.41
        and sideways 0.5 / 0.71 = 0.71, so the speed is 0.71 m/s.
        """
        limits = LIMITS if speed is not None else SPEEDS[self.robot.state.speed_level]
        along = limits["forward" if ux >= 0 else "back"]
        fastest = min(along / max(abs(ux), 1e-6), limits["side"] / max(abs(uy), 1e-6))
        if speed is None:
            return fastest
        unused = [] if notes is None else notes
        return self._limit(abs(speed), MIN_SPEED, fastest, "speed", "m/s", unused)


def _rounded(value):
    if isinstance(value, (list, tuple)):
        return [_rounded(v) for v in value]
    return round(value, 3) + 0.0 if isinstance(value, float) else value  # + 0.0 removes "-0.0"
