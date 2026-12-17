"""Give a trained policy speeds beyond its training range, without clipping.

    uv run scripts/test_limits.py                     # newest checkpoint, table only
    uv run scripts/test_limits.py <iter_x.pt> --video # only a video of the interesting cases
    uv run scripts/test_limits.py <iter_x.pt> --boxes # only compare candidate clipping limits

Each command runs on 1024 robots for 10 s from standing, without exploration noise.
It is tried twice: "sudden" gives the full command at once, "ramp" raises it from zero
over 3 s. A robot that falls counts as fallen and is ignored from then on.
The table is saved next to the checkpoint as <name>_limits.csv.

--boxes answers "are these limits still safe when all three are used together?". Robots
get new commands every 4 s for 20 s, either random or only the extreme corners, and the
command changes suddenly or by at most 4 or 2 units per second.
"""

import argparse
import csv
import os
import sys
from dataclasses import replace
from pathlib import Path

if sys.platform == "linux":  # Windows and macOS choose their own way to draw
    os.environ.setdefault("MUJOCO_GL", "egl")  # draw without a window (set before mujoco)

import torch
import warp as wp

from robot_dog_1.config import EnvConfig, PPOConfig, VideoConfig
from robot_dog_1.env import CONTROL_DT, Go1Env
from robot_dog_1.networks import ActorCritic
from robot_dog_1.video import VideoRecorder

DEVICE = "cuda:0"
CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"
ROBOTS = 1024  # per command
PARALLEL = 4  # commands simulated at the same time
STEPS = 500  # 10 s
RAMP_STEPS = 150  # 3 s
MEASURE_FROM = 250  # average the speed over the last 5 s

# Speed limits of the real motors in rad/s (Unitree's Go1 URDF): hip, thigh, calf.
# The simulator limits torque but NOT speed, so going over these is a warning sign.
MOTOR_SPEED = (30.1, 30.1, 20.06)

# The trained limits are listed first in each group, as the reference.
COMMANDS = (
    [(vx, 0.0, 0.0) for vx in (2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0, 8.0)]
    + [(vx, 0.0, 0.0) for vx in (-1.5, -1.75, -2.0, -2.5, -3.0, -5.0)]
    + [(0.0, s * vy, 0.0) for vy in (1.0, 1.25, 1.5, 2.0, 3.0) for s in (1, -1)]
    + [(0.0, 0.0, s * yaw) for yaw in (1.5, 1.75, 2.0, 2.5, 3.0, 5.0) for s in (1, -1)]
    + [
        # Combined: corners of the trained box, then beyond it
        (2.0, 1.0, 1.5),
        (2.0, -1.0, 1.5),
        (-1.5, 1.0, 1.5),
        (-1.5, -1.0, 1.5),
        (2.0, 0.0, 1.5),
        (2.5, 0.0, 1.5),
        (2.5, 1.0, 1.5),
        (2.5, 1.25, 2.0),
        (3.0, 0.0, 2.0),
        (-2.0, -1.25, 2.0),
        (3.0, 2.0, 3.0),
        (5.0, 2.0, 3.0),
    ]
)

VIDEO_COMMANDS = (
    (2, 0.0, 0.0, 0.0),
    (5, 2.0, 0.0, 0.0),
    (5, 2.5, 0.0, 0.0),
    (5, 3.0, 0.0, 0.0),
    (2, 0.0, 0.0, 0.0),
    (5, 5.0, 0.0, 0.0),
    (2, 0.0, 0.0, 0.0),
    (5, -3.0, 0.0, 0.0),
    (2, 0.0, 0.0, 0.0),
    (5, 0.0, 2.0, 0.0),
    (2, 0.0, 0.0, 0.0),
    (5, 0.0, 0.0, 3.0),
    (2, 0.0, 0.0, 0.0),
    (5, 3.0, 2.0, 3.0),
)

# Candidate clipping limits: vx (min, max), then the largest |vy| and |yaw|
BOXES = (
    ((-1.5, 2.0), 1.0, 1.5),  # the training ranges
    ((-1.5, 2.5), 1.0, 1.5),
    ((-2.0, 2.5), 1.0, 1.5),
    ((-1.5, 2.0), 1.0, 2.0),
    ((-1.5, 2.0), 1.25, 1.5),
    ((-1.5, 2.0), 0.8, 1.5),
    ((-1.0, 2.0), 0.8, 1.5),
    ((-1.5, 2.5), 0.5, 1.5),
    ((-2.0, 3.0), 1.5, 2.5),
)


@torch.no_grad()
def run_box(env, model, box, corners, max_change=None):
    """Share of robots that fall within 20 s of new commands inside `box`, in %.

    `max_change` limits how fast the command may change, per second, on every axis
    (m/s and rad/s). None means sudden changes.
    """
    (vx_min, vx_max), vy_max, yaw_max = box
    low = torch.tensor([vx_min, -vy_max, -yaw_max], device=DEVICE)
    high = torch.tensor([vx_max, vy_max, yaw_max], device=DEVICE)
    env.reset(torch.arange(env.num_envs, device=DEVICE))
    fallen = torch.zeros(env.num_envs, dtype=torch.bool, device=DEVICE)
    for step in range(1000):
        if step % 200 == 0:
            share = torch.rand(env.num_envs, 3, device=DEVICE)
            target = low + (high - low) * (share.round() if corners else share)
            if step == 0:
                command = torch.zeros_like(target)  # every robot starts standing
        limit = float("inf") if max_change is None else max_change * CONTROL_DT
        command = command + (target - command).clamp(-limit, limit)
        env.command[:] = command
        _, _, fell, _ = env.step(model.act_deterministic(env.get_obs()))
        fallen |= fell
    return 100 * float(fallen.float().mean())


@torch.no_grad()
def run(env, model, contacts, commands, ramp):
    """Simulate PARALLEL commands. Returns one dictionary of results per command."""
    n = env.num_envs
    target = torch.tensor(commands, device=DEVICE).repeat_interleave(ROBOTS, dim=0)
    motor_speed = torch.tensor(MOTOR_SPEED * 4, device=DEVICE)
    torque_limit = torch.tensor(env.sim.mj_model.actuator_forcerange[:, 1], device=DEVICE).float()

    env.reset(torch.arange(n, device=DEVICE))
    alive = torch.ones(n, dtype=torch.bool, device=DEVICE)
    fall_step = torch.full((n,), float("nan"), device=DEVICE)
    smooth = torch.zeros(n, 3, device=DEVICE)  # velocity averaged over about 0.4 s
    best = torch.zeros(n, device=DEVICE)  # highest speed along the command while upright
    sums = {}  # name -> sum over the measured steps, per robot
    was_down = torch.ones(n, 4, dtype=torch.bool, device=DEVICE)

    def add(name, value):
        sums[name] = sums.get(name, 0) + value

    for step in range(STEPS):
        share = min(1.0, (step + 1) / RAMP_STEPS) if ramp else 1.0
        env.command[:] = share * target
        _, _, fell, _ = env.step(model.act_deterministic(env.get_obs()))
        fall_step[fell & alive] = step + 1
        alive &= ~fell

        lin_vel, ang_vel, gravity = env.body_state()
        velocity = torch.cat([lin_vel[:, :2], ang_vel[:, 2:]], dim=1)
        smooth += 0.05 * (velocity - smooth)
        # 1.0 = the whole command is reached, measured along the command
        reached = (smooth * target).sum(dim=1) / (target**2).sum(dim=1)
        best = torch.where(alive, torch.maximum(best, reached), best)

        down = contacts() > 0  # FR, FL, RL, RR
        if step >= MEASURE_FROM:
            add("velocity", velocity)
            add("height", env.sim.qpos[:, 2])
            add("tilt", torch.rad2deg(torch.acos((-gravity[:, 2]).clamp(-1, 1))))
            add("airborne", (~down.any(dim=1)).float())
            add("diagonal", ((down[:, 0] == down[:, 2]) & (down[:, 1] == down[:, 3])).float())
            add("footfalls", (down & ~was_down).float().mean(dim=1))
            add("overspeed", (env.sim.qvel[:, 6:].abs() > motor_speed).any(dim=1).float())
            add("max_torque", (env.torque.abs() > 0.99 * torque_limit).any(dim=1).float())
        was_down = down

    results = []
    for i, command in enumerate(commands):
        rows = torch.arange(i * ROBOTS, (i + 1) * ROBOTS, device=DEVICE)
        ok = rows[alive[rows]]
        result = {
            "start": "ramp" if ramp else "sudden",
            "vx": command[0], "vy": command[1], "yaw": command[2],
            "fell_%": 100 * (1 - len(ok) / ROBOTS),
            "fall_time_s": float(fall_step[rows].nanmedian()) * CONTROL_DT,
            "best_share_%": 100 * float(best[rows].median()),
        }  # fmt: skip
        # Averages over the robots that never fell, "nan" if there are none
        mean = {k: v[ok].mean(dim=0) / (STEPS - MEASURE_FROM) for k, v in sums.items()}
        result |= {f"actual_{k}": float(mean["velocity"][j]) for j, k in enumerate(("vx", "vy", "yaw"))}
        result |= {
            "height_m": float(mean["height"]),
            "tilt_deg": float(mean["tilt"]),
            "airborne_%": 100 * float(mean["airborne"]),
            "diagonal_%": 100 * float(mean["diagonal"]),
            "steps_per_s": float(mean["footfalls"]) / CONTROL_DT,
            "overspeed_%": 100 * float(mean["overspeed"]),
            "max_torque_%": 100 * float(mean["max_torque"]),
        }
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description="Test speeds beyond the training range.")
    parser.add_argument("checkpoint", type=Path, nargs="?", help="default: the newest one")
    parser.add_argument("--video", action="store_true", help="only record a video")
    parser.add_argument("--boxes", action="store_true", help="compare clipping limits")
    args = parser.parse_args()
    path = args.checkpoint
    if path is None:
        path = max(CHECKPOINTS.glob("*/iter_*.pt"), key=lambda p: p.stat().st_mtime)

    wp.config.log_level = wp.LOG_WARNING  # hide kernel loading messages
    torch.manual_seed(0)
    cfg = PPOConfig()
    model = ActorCritic(cfg.obs_dim, cfg.act_dim).to(DEVICE)
    model.load_weights(torch.load(path, map_location=DEVICE))
    print(f"testing {path}, {ROBOTS} robots per command")

    # No timeouts, so a reset always means a fall
    env_cfg = replace(EnvConfig(), episode_steps=10**9)
    if args.video:
        video = path.with_name(f"{path.stem}_limits.mp4")
        recorder = VideoRecorder(env_cfg, VideoConfig(), DEVICE, VIDEO_COMMANDS)
        recorder.record(model, video, title=path.stem)
        for command, actual, falls in recorder.results:
            print(command, [round(float(x), 2) for x in actual], "falls", falls)
        print(f"saved {video}")
        return

    env = Go1Env(env_cfg, num_envs=ROBOTS * PARALLEL, device=DEVICE)
    if args.boxes:
        # Percent of robots that fell, for sudden and for gradual command changes
        tests = [(c, m) for c in (False, True) for m in (None, 4.0, 2.0)]
        names = [f"{'corners' if c else 'random'}/{m or 'sudden'}" for c, m in tests]
        print(f"{'vx':>12}{'|vy|':>7}{'|yaw|':>7}" + "".join(f"{name:>16}" for name in names))
        for box in BOXES:
            falls = [run_box(env, model, box, *test) for test in tests]
            print(
                f"{box[0][0]:>6}..{box[0][1]:<4}{box[1]:>7}{box[2]:>7}"
                + "".join(f"{x:>16.2f}" for x in falls)
            )
        return

    first = env.sim.mj_model.sensor("FR_floor_found").adr[0]
    sensors = wp.to_torch(env.sim.data.sensordata)

    results = []
    for ramp in (False, True):
        for i in range(0, len(COMMANDS), PARALLEL):
            chunk = list(COMMANDS[i : i + PARALLEL])
            padded = chunk + [chunk[-1]] * (PARALLEL - len(chunk))
            rows = run(env, model, lambda: sensors[:, first : first + 4], padded, ramp)
            results += rows[: len(chunk)]

    print("".join(f"{name:>13}" for name in results[0]))
    for row in results:
        print("".join(f"{v:>13.2f}" if isinstance(v, float) else f"{v:>13}" for v in row.values()))
    table = path.with_name(f"{path.stem}_limits.csv")
    with open(table, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(
            {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()} for row in results
        )
    print(f"saved {table}")


if __name__ == "__main__":
    main()
