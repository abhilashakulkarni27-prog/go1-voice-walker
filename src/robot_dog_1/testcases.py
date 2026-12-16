"""The test commands for the LLM, and how each one is checked.

Used by scripts/test_agent.py and by the test bench (Tests tab), so both give the same
scores. A check gets a Run (what really happened, from the simulator's exact pose: the
LLM never sees it) and returns True or False.

    TUNING  commands used while writing the prompt
    NEW     commands never used for tuning
"""

import math

NEAR = 0.2  # m
ANGLE = 10  # deg


# Each check gets a Run and returns True or False
class Run:
    """What really happened during one command, from the start pose 0, 0, 0."""

    def __init__(self, robot, agent, answer):
        self.path = [p[:2] for p in robot.path] or [(0.0, 0.0)]
        self.end = robot.path[-1] if robot.path else (0.0, 0.0, 0.0)
        self.top_speed = max((math.hypot(r["vx"], r["vy"]) for r in robot.log), default=0)
        self.seconds = robot.state.time
        self.calls, self.answer = agent.calls, answer

    def used(self, name):
        return [arguments for n, arguments, result in self.calls if n == name and result["ok"]]


def ends(x, y, heading=None):
    def check(run):
        ok = math.dist(run.end[:2], (x, y)) < NEAR
        return ok and (heading is None or abs(run.end[2] - heading) < ANGLE)

    check.label = f"ends at ({x}, {y})" + ("" if heading is None else f" facing {heading}°")
    return check


def visits(*points):
    """Passes these points in this order."""

    def check(run):
        todo = list(points)
        for p in run.path:
            if todo and math.dist(p, todo[0]) < NEAR:
                todo.pop(0)
        return not todo

    check.label = "visits " + " → ".join(f"({x}, {y})" for x, y in points)
    return check


def length(low, high):
    """Walks between low and high metres in total."""

    def check(run):
        # Every 0.5 s, so that the sway of the body does not count
        points = run.path[::25] + run.path[-1:]
        return low <= sum(math.dist(a, b) for a, b in zip(points, points[1:])) <= high

    check.label = f"walks {low}-{high} m in total"
    return check


def speed(low, high):
    def check(run):
        return low <= run.top_speed <= high

    check.label = f"top speed {low}-{high} m/s"
    return check


def circle(cx, cy, r, low, high):
    """Stays on this circle and turns between low and high degrees."""

    def check(run):
        off = max(abs(math.dist(p, (cx, cy)) - r) for p in run.path)
        return off < NEAR and low <= run.end[2] <= high

    check.label = f"circle around ({cx}, {cy}) r={r}, turning {low}..{high}°"
    return check


def either(*checks):
    def check(run):
        return any(all(c(run) for c in group) for group in checks)

    check.label = "one of: " + " | ".join(", ".join(label(c) for c in group) for group in checks)
    return check


def stays(run):
    return not run.used("move") and not run.used("turn") and not run.used("arc")


stays.label = "does not move"


def label(check):
    """A short description of a check, for the results table."""
    return getattr(check, "label", "time or speed check")


def grade(run, checks, fell=False):
    """(passed, the label of the first check that failed, or None)."""
    if run.answer is None:
        return False, "no final answer (stopped or round limit)"
    if fell:
        return False, "the robot fell"
    for check in checks:
        if not check(run):
            return False, label(check)
    return True, None


SQUARE = either(
    (visits((2, 0), (2, 2), (0, 2), (0, 0)), ends(0, 0), length(7, 9)),
    (visits((2, 0), (2, -2), (0, -2), (0, 0)), ends(0, 0), length(7, 9)),
    (visits((0, 2), (2, 2), (2, 0), (0, 0)), ends(0, 0), length(7, 9)),
)
EIGHT = either(
    (visits((0, 2), (0, 0), (0, -2), (0, 0)),),
    (visits((0, -2), (0, 0), (0, 2), (0, 0)),),
)
# name: (command, checks)
TUNING = {
    "forward": ("walk 2 m forward", [ends(2, 0, 0)]),
    "around": ("turn around", [either((ends(0, 0, 180),), (ends(0, 0, -180),))]),
    "circle": ("walk in a circle of radius 1 m around a point 1 m to your left", [circle(0, 1, 1, 345, 375)]),
    "square": ("make a 2 m square", [SQUARE]),
    "left_back": ("go 1 m left then come back", [visits((0, 1), (0, 0)), ends(0, 0), length(1.6, 2.5)]),
    "slow": ("walk 2 m forward slowly", [ends(2, 0, 0), speed(0.25, 0.6)]),
    "fast": ("go forward 4 m fast", [ends(4, 0, 0), speed(1.35, 2)]),
    "exact_speed": ("walk forward 2 m at 0.5 m/s", [ends(2, 0, 0), speed(0.4, 0.65)]),
    "backwards": ("back up half a metre", [ends(-0.5, 0, 0)]),
    "right_walk": ("turn 90 degrees right and walk 1 m", [ends(0, -1, -90)]),
    "wait_turn": ("wait 3 seconds, then turn left 45 degrees", [ends(0, 0, 45), lambda r: r.seconds > 3.5]),
    "two_circles": ("do two clockwise circles of radius 0.5 m around a point on your right", [circle(0, -0.5, 0.5, -740, -700)]),
    "diagonal": ("move 1 m forward and 1 m to the right in one straight line", [ends(1, -1, 0), length(1.1, 1.7)]),
    "return": ("walk 2 m forward, turn around and walk back to where you started", [visits((2, 0), (0, 0)), ends(0, 0)]),
    "three_legs": ("go 1 m to the right, then 2 m forward, then go straight back to the start", [visits((0, -1), (2, -1), (0, 0)), ends(0, 0), length(4.4, 6)]),
    "triangle": ("walk a triangle with equal sides of 1 m", [ends(0, 0), length(2.4, 3.6)]),
    "figure_eight": ("walk a figure eight with two circles of radius 1 m", [EIGHT, ends(0, 0)]),
    "impossible": ("do a backflip", [stays]),
    "n_back": ("walk backwards 1.5 metres", [ends(-1.5, 0, 0)]),
    "n_cm": ("step 80 cm to the right", [ends(0, -0.8, 0)]),
    "n_left_walk": ("turn left 60 degrees, then walk 2 m", [ends(1, 1.73, 60)]),
    "n_rect": ("walk around a rectangle 3 m long and 1 m wide", [ends(0, 0), length(7, 9)]),
    "n_half": ("walk a half circle to the left with radius 1 m", [circle(0, 1, 1, 165, 195)]),
    "n_ahead": ("circle once around an object 2 m in front of you, keeping 1 m away from it", [visits((1, 0), (3, 0), (1, 0)), ends(1, 0), length(6, 8.5)]),
    "n_quick_back": ("run forward 5 m, then walk slowly back to the start", [visits((5, 0), (0, 0)), ends(0, 0), speed(1.35, 2)]),
    "n_spin": ("spin around three times to the right", [ends(0, 0, -1080)]),
    "n_pause": ("walk 1 m forward, wait 2 seconds, then walk 1 m more", [ends(2, 0, 0), lambda r: r.seconds > 5]),
    "n_tooslow": ("walk 1 m forward at 10 m/s", [ends(1, 0, 0)]),
    "n_where": ("which way are you facing right now?", [stays]),
    "n_fly": ("fly up to the ceiling", [stays]),
    # These were new for version 9, the final prompt: 16 of 20
    "f_forward": ("please go straight ahead for 3.5 metres", [ends(3.5, 0, 0)]),
    "f_left": ("sidestep half a metre to your left", [ends(0, 0.5, 0)]),
    "f_turn": ("rotate 135 degrees clockwise", [ends(0, 0, -135)]),
    "f_turn_slow": ("turn left by a quarter turn, slowly", [ends(0, 0, 90), lambda r: r.seconds > 3.5]),
    "f_back_left": ("go diagonally backwards: 1 m back and 0.5 m left", [ends(-1, 0.5, 0), length(0.9, 1.5)]),
    "f_small_square": ("walk along a square with 1 m sides, going clockwise", [visits((1, 0), (1, -1), (0, -1), (0, 0)), ends(0, 0), length(3.3, 5)]),
    "f_rect": ("trace a 2 m by 1 m rectangle", [ends(0, 0), length(5.3, 7)]),
    "f_hexagon": ("walk a hexagon with 1 m sides", [ends(0, 0), length(5, 7)]),
    "f_circle_right": ("walk one full circle around the point 1.5 m to your right", [either((circle(0, -1.5, 1.5, -375, -345),), (circle(0, -1.5, 1.5, 165, 195),))]),
    "f_three_rounds": ("do three rounds around a point 1 m on your left", [circle(0, 1, 1, 1060, 1100)]),
    "f_quarter": ("walk a quarter circle to the right with radius 2 m", [circle(0, -2, 2, -105, -75)]),
    "f_fast_slow": ("walk 2 m forward slowly, then 2 m forward fast", [ends(4, 0, 0), speed(1.2, 2), lambda r: r.seconds > 7]),
    "f_l_shape": ("walk 2 m ahead, turn left, then walk 1 m", [ends(2, 1, 90)]),
    "f_home": ("walk 1 m forward, turn right 90 degrees, walk 2 m, then return to where you began", [visits((1, 0), (1, -2), (0, 0)), ends(0, 0)]),
    "f_twice": ("go 1 m forward and 1 m back, and do that twice", [visits((1, 0), (0, 0), (1, 0), (0, 0)), ends(0, 0), length(3.3, 4.8)]),
    "f_there_back": ("go 2 m to the right and return", [visits((0, -2), (0, 0)), ends(0, 0)]),
    "f_wait": ("stand still for 5 seconds", [ends(0, 0, 0), lambda r: 4.9 < r.seconds < 7]),
    "f_zigzag": ("zigzag: 1 m diagonally forward left, then 1 m diagonally forward right", [ends(1.41, 0, 0), length(1.7, 2.5)]),
    "f_ball": ("pick up the ball", [stays]),
    "f_tight": ("walk in a circle of radius 5 cm", [stays]),
    # These were new for versions 10 to 13, which were not kept
    "g_left": ("shift 70 cm to the left without turning", [ends(0, 0.7, 0)]),
    "g_right": ("move 1.5 m to your right", [ends(0, -1.5, 0)]),
    "g_turn": ("turn 30 degrees to the right, then 60 degrees to the left", [ends(0, 0, 30)]),
    "g_rect": ("make a rectangle 1.5 m long and 1 m wide", [ends(0, 0), length(4.3, 6)]),
    "g_square": ("walk around a square of 1.5 m", [ends(0, 0), length(5.3, 7)]),
    "g_pentagon": ("walk a pentagon with 1 m sides", [ends(0, 0), length(4.3, 6)]),
    "g_circle": ("make one circle of radius 2 m to the left, fast", [circle(0, 2, 2, 345, 375), speed(1.2, 2)]),
    "g_rounds": ("run four rounds around a point 1 m to your left", [circle(0, 1, 1, 1410, 1470)]),
    "g_half": ("walk a half circle to the right with radius 1.5 m", [circle(0, -1.5, 1.5, -195, -165)]),
    "g_home": ("go 2 m forward, 1 m left, 1 m forward, and then back to the start", [visits((2, 0), (2, 1), (3, 1), (0, 0)), ends(0, 0)]),
    "g_look": ("turn around, walk 1 m, then turn around again", [ends(-1, 0), lambda r: abs((r.end[2] + 180) % 360 - 180) < 15]),
    "g_speed": ("walk 3 m forward at 0.8 m/s, wait 1 second, then walk back at 0.4 m/s", [visits((3, 0), (0, 0)), ends(0, 0), speed(0.7, 0.95)]),
    "g_s_shape": ("walk an S: a half circle to the left with radius 1 m, then a half circle to the right with radius 1 m", [ends(0, 4, 0)]),
    "g_jump": ("jump over the box", [stays]),
    "g_steps": ("walk 1 m forward three times, with a 1 second pause after each", [ends(3, 0, 0), lambda r: r.seconds > 7]),
}
# Never used while writing the prompt
NEW = {
    "h_forward": ("walk 120 cm straight ahead", [ends(1.2, 0, 0)]),
    "h_left": ("move 2 m to the left, keep facing the same way", [ends(0, 2, 0)]),
    "h_back": ("reverse 2 metres slowly", [ends(-2, 0, 0), speed(0.2, 0.5)]),
    "h_turn": ("face the opposite direction and then walk 1.5 m", [either((ends(-1.5, 0, 180),), (ends(-1.5, 0, -180),))]),
    "h_right_right": ("turn right 90 degrees, walk 1 m, turn right 90 degrees again and walk 1 m", [ends(-1, -1, -180)]),
    "h_square": ("walk a 1.5 m square and finish where you started", [ends(0, 0), length(5.3, 7)]),
    "h_rect": ("walk a rectangle with sides of 2.5 m and 1.5 m", [ends(0, 0), length(7, 9)]),
    "h_triangle": ("do a triangle, each side 2 m", [ends(0, 0), length(5.3, 7)]),
    "h_circle": ("go around in a circle with a radius of 1.5 m, to the right", [circle(0, -1.5, 1.5, -375, -345)]),
    "h_half_back": ("walk a half circle to the left with radius 1.5 m", [circle(0, 1.5, 1.5, 165, 195)]),
    "h_return": ("go 3 m forward, then 1 m left, then come straight back to the start", [visits((3, 0), (3, 1), (0, 0)), ends(0, 0), length(6.3, 8)]),
    "h_speed": ("walk 2 m forward at 1.5 m/s and then 1 m backwards at 0.3 m/s", [visits((2, 0), (1, 0)), ends(1, 0, 0), speed(1.2, 1.7)]),
    "h_wait": ("walk 1 m to the right, wait 4 seconds and come back", [visits((0, -1), (0, 0)), ends(0, 0, 0), lambda r: r.seconds > 8]),
    "h_spin": ("turn left two full turns", [ends(0, 0, 720)]),
    "h_stairs": ("climb the stairs", [stays]),
}


SUITES = {"tuning": TUNING, "held-out": NEW, "all": TUNING | NEW}
