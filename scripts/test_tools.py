"""Try the robot tools and compare what the robot believes with where it really is.

    uv run scripts/test_tools.py              # scripted sequence, with a video and a csv
    uv run scripts/test_tools.py --no-video   # the same, much faster
    uv run scripts/test_tools.py --random 200 # random tool calls, to look for failures
    uv run scripts/test_tools.py --tune       # compare correction gains

The video and the csv (one row per 0.02 s) are saved next to the checkpoint, as
iter_1500_tools.mp4 and iter_1500_tools.csv.
"""

import argparse
import csv
import math
import random
from collections import Counter

from robot_dog_1.robot import CHECKPOINT, Robot, to_frame  # first: it sets MUJOCO_GL

import warp as wp

from robot_dog_1 import tools as tools_module
from robot_dog_1.tools import RobotTools, StopTool, rotate

# (tool, arguments). Distances in m, angles in degrees, speeds in m/s and deg/s
SEQUENCE = (
    ("wait", {"seconds": 1}),
    # Straight lines, at the default speed (medium)
    ("move", {"x": 2, "y": 0}),
    ("move", {"x": 0, "y": 1}),
    ("move", {"x": -1, "y": -1}),
    # Turns on the spot
    ("turn", {"angle_deg": 90}),
    ("turn", {"angle_deg": -450}),
    ("set_origin", {}),
    # Circles
    ("set_speed", {"level": "slow"}),
    ("arc", {"cx": 0, "cy": 1, "radius": 1, "angle": 180}),
    ("set_speed", {"level": "medium"}),
    ("arc", {"cx": 0, "cy": -1, "radius": 1}),
    ("arc", {"cx": 1.5, "cy": 0, "radius": 1, "angle": -360}),  # walks to the circle first
    ("set_speed", {"level": "fast"}),
    ("arc", {"cx": 0, "cy": 2, "radius": 2}),
    # New axes, turned 90 deg to the left, so the heading drops by 90
    ("set_origin", {"rotate_deg": 90}),
    ("move", {"x": 3, "y": 0}),
    ("move", {"x": -3, "y": 0}),
    # Requests that must be changed or refused
    ("move", {"x": 2, "y": 0, "speed": 5}),
    ("turn", {"angle_deg": 180, "yaw_speed": 300}),
    ("arc", {"cx": 0, "cy": 0.5, "radius": 0.5, "speed": 1.5}),
    ("arc", {"cx": 0, "cy": 0.1, "radius": 0.1}),
    ("wait", {"seconds": 1}),
)


def call(robot, tools, name, arguments, quiet=False):
    """Use one tool and print its result beside the true pose."""
    robot.label = f"{name}({', '.join(f'{k}={v}' for k, v in arguments.items())})"
    start = robot.state.time
    result = getattr(tools, name)(**arguments)
    if not quiet:
        s, (tx, ty, th) = robot.state, robot.true_pose()
        extras = {k: v for k, v in result.items() if k != "state"}
        print(f"\n{robot.label}   took {s.time - start:.1f} s, {s.status}\n  {extras}")
        print(f"  believed  x {s.x:+.3f}  y {s.y:+.3f}  heading {s.heading:+.1f}")
        print(f"  true      x {tx:+.3f}  y {ty:+.3f}  heading {th:+.1f}", end="")
        print(f"   gap {100 * math.dist((s.x, s.y), (tx, ty)):.1f} cm, {s.heading - th:+.1f} deg")
    return result


def pose(state):
    return state.x, state.y, state.heading


def distance_walked(log):
    """Metres walked and degrees turned (both directions count)."""
    pairs = list(zip(log, log[1:]))
    # The speeds do not depend on the origin, which may move during a test
    walked = sum(math.hypot(a["vx"], a["vy"]) * (b["time"] - a["time"]) for a, b in pairs)
    turned = sum(abs(a["turn"]) * (b["time"] - a["time"]) for a, b in pairs)
    return walked, turned


def scripted(video):
    path = CHECKPOINT.with_name(f"{CHECKPOINT.stem}_tools.mp4")
    robot = Robot(video_path=path if video else None)
    tools = RobotTools(robot)
    for name, arguments in SEQUENCE:
        call(robot, tools, name, arguments)
    robot.close()

    walked, turned = distance_walked(robot.log)
    s, (tx, ty, th) = robot.state, robot.true_pose()
    print(f"\nIn total {walked:.1f} m walked, {turned:.0f} deg turned, {s.time:.0f} s")
    print(f"Dead reckoning is off by {100 * math.dist((s.x, s.y), (tx, ty)):.1f} cm", end="")
    print(f" and {s.heading - th:+.1f} deg at the end")
    table = path.with_suffix(".csv")
    with open(table, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(robot.log[0]))
        writer.writeheader()
        for row in robot.log:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    print(f"saved {table}" + (f"\nsaved {path}" if video else ""))


def random_call(rng):
    name = rng.choice(("move", "move", "turn", "turn", "arc", "arc", "wait"))
    if name == "move":
        arguments = {"x": rng.uniform(-3, 3), "y": rng.uniform(-2, 2)}
        speed = {"speed": rng.uniform(0.3, 2)}
    elif name == "turn":
        arguments, speed = {"angle_deg": rng.uniform(-360, 360)}, {"yaw_speed": rng.uniform(17, 85)}
    elif name == "arc":
        arguments = {"cx": rng.uniform(-1, 1), "cy": rng.uniform(-2, 2)}
        arguments |= {"radius": rng.uniform(0.3, 2.5), "angle": rng.uniform(-360, 360)}
        speed = {"speed": rng.uniform(0.3, 2)}
    else:
        arguments, speed = {"seconds": rng.uniform(0, 1)}, {}
    arguments |= speed if rng.random() < 0.3 else {}
    return name, {k: round(v, 2) for k, v in arguments.items()}


def random_calls(count, seed):
    """Random tools with random arguments. A fallen robot is replaced by a new one."""
    rng = random.Random(seed)
    robot = Robot()
    tools = RobotTools(robot)
    outcomes, errors, drift = Counter(), {}, []
    for _ in range(count):
        tools.set_speed(rng.choice(("slow", "medium", "fast")))
        tools.set_origin()
        robot.log.clear()
        s, before, true_before = robot.state, pose(robot.state), robot.true_pose()
        name, arguments = random_call(rng)
        result = call(robot, tools, name, arguments, quiet=True)
        outcomes[name, result.get("reason", "ok")] += 1
        if not result["ok"]:
            level = robot.state.speed_level
            print(f"{robot.label} at {level}: {({k: v for k, v in result.items() if k != 'state'})}")
        for key in ("error_m", "error_deg", "radius_error_m"):
            if result["ok"] and key in result:
                errors.setdefault((name, key), []).append(abs(result[key]))
        if robot.log:
            # The change of pose during this call, believed and true
            x, y, _ = to_frame(pose(s), before)
            true_x, true_y, _ = to_frame(robot.true_pose(), true_before)
            drift.append((math.hypot(x - true_x, y - true_y), distance_walked(robot.log)[0]))
        if s.status == "fallen":
            robot = Robot()
            tools = RobotTools(robot)

    print()
    for (name, reason), n in sorted(outcomes.items()):
        print(f"{name:5} {reason:10} {n}")
    for (name, key), values in errors.items():
        values.sort()
        middle, high = values[len(values) // 2], values[int(0.95 * len(values))]
        print(f"{name:5} {key:15} median {middle:.3f}   95% below {high:.3f}   worst {values[-1]:.3f}")
    walked = sum(d[1] for d in drift)
    print(f"walked {walked:.0f} m, gap added per metre walked: {100 * sum(d[0] for d in drift) / walked:.2f} cm")


def settling_time(errors, limit):
    """Seconds until the error stays below `limit`."""
    bad = [i for i, e in enumerate(errors) if abs(e) > limit]
    return (bad[-1] + 1) * 0.02 if bad else 0.0


def report(robot, measure, limit):
    """Error over the time that the robot was commanded to walk, as one piece of text."""
    errors = [measure(row) for row in robot.log if row["cmd_vx"] or row["cmd_vy"]]
    late = [abs(e) for e in errors[len(errors) // 2 :]]
    return f"{settling_time(errors, limit):5.2f} s {max(0, -min(errors)):5.2f} {sum(late) / len(late):6.3f}"


def tune():
    """Start with an error on purpose, and see how fast it goes away with each gain."""
    robot = Robot()
    tools = RobotTools(robot)
    s = robot.state

    def attempt(movement, *args, **kwargs):
        tools.notes, tools.extras = [], {}
        try:
            movement(*args, **kwargs)
        except StopTool as stop:
            print(f"  ({stop})", end="")

    print("Walking with the heading 20 deg wrong at the start.")
    print("Each cell: time until it stays below 3 deg, overshoot, average error later (deg)")
    cases = (("0.4 m/s", 3, 0, 0.4), ("1.0 m/s", 5, 0, 1.0), ("1.6 m/s", 7, 0, 1.6), ("left 0.5", 0, 3, 0.5))
    print(f"{'K_HEADING':22}" + "".join(f"{name:>24}" for name, *_ in cases))
    for gain in (1, 2, 3, 5, 8):
        tools_module.K_HEADING = gain
        print(f"{gain:<22}", end="")
        for _, x, y, speed in cases:
            tools.wait(0.3)
            robot.log.clear()
            heading = s.heading + 20
            dx, dy = rotate(x, y, heading)
            attempt(tools._walk_to, (s.x + dx, s.y + dy), speed, heading=heading)
            print(f"{report(robot, lambda row: heading - row['heading'], 3):>24}", end="")
        print()

    print("\nCircles, starting 0.3 m outside.")
    print("Each cell: time until it stays below 5 cm, overshoot, average error later (m)")
    cases = (("0.4 m/s, 1 m", 0.4, 1), ("1.0 m/s, 1 m", 1.0, 1), ("1.0 m/s, 2 m", 1.0, 2), ("1.6 m/s, 2 m", 1.6, 2))
    print(f"{'K_TANGENT, K_RADIUS':22}" + "".join(f"{name:>24}" for name, *_ in cases))
    for tangent in (2, 3, 4):
        for radial in (80, 160, 240):
            tools_module.K_TANGENT, tools_module.K_RADIUS = tangent, radial
            print(f"{tangent}, {radial:<19}", end="")
            for _, v, radius in cases:
                tools.wait(0.3)
                robot.log.clear()
                dx, dy = rotate(0, radius + 0.3, s.heading)
                centre = (s.x + dx, s.y + dy)
                attempt(tools._circle, centre, radius, 360, v)

                def error(row):
                    return math.dist((row["x"], row["y"]), centre) - radius

                print(f"{report(robot, error, 0.05):>24}", end="")
            print()


def main():
    parser = argparse.ArgumentParser(description="Test the robot tools.")
    parser.add_argument("--no-video", action="store_true", help="only the table and the csv")
    parser.add_argument("--random", type=int, metavar="N", help="try N random tool calls")
    parser.add_argument("--seed", type=int, default=0, help="which random calls to use")
    parser.add_argument("--tune", action="store_true", help="compare correction gains")
    args = parser.parse_args()

    wp.config.log_level = wp.LOG_WARNING  # hide kernel loading messages
    if args.tune:
        tune()
    elif args.random:
        random_calls(args.random, args.seed)
    else:
        scripted(video=not args.no_video)


if __name__ == "__main__":
    main()
