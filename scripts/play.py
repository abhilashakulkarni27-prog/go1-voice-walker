"""Test a trained policy on many commands, one after the other, and save a video.

    uv run scripts/play.py                                       # newest checkpoint
    uv run scripts/play.py checkpoints/<run>/iter_1500.pt        # a chosen one
    uv run scripts/play.py --wide                                # fast commands
    uv run scripts/play.py --random                              # 100 s of random speeds
    uv run scripts/play.py --random --seed 7 --duration 60       # another random list

The video is saved next to the checkpoint, for example as iter_1500_test50s.mp4,
iter_1500_test50s_wide.mp4 or iter_1500_random100s.mp4, and the table of commanded
and actual speeds as a .csv with the same name. This is inference only: no training
and no exploration noise.
"""

import argparse
import csv
import os
import random
import sys
from pathlib import Path

if sys.platform == "linux":  # Windows and macOS choose their own way to draw
    os.environ.setdefault("MUJOCO_GL", "egl")  # draw without a window (set before mujoco)

import torch
import warp as wp

from robot_dog_1 import weights
from robot_dog_1.config import EnvConfig, PPOConfig, VideoConfig
from robot_dog_1.networks import ActorCritic
from robot_dog_1.video import VideoRecorder, describe

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"

# (seconds, vx, vy, yaw). 50 s in total.
# Slow: inside vx -0.5..0.5, vy -0.25..0.25, yaw -0.5..0.5
SLOW_COMMANDS = (
    (2, 0.0, 0.0, 0.0),  # stand
    # One command at a time, with sudden changes
    (3, 0.5, 0.0, 0.0),  # forward
    (4, -0.5, 0.0, 0.0),  # straight into backward
    (2, 0.0, 0.0, 0.0),  # sudden stop
    (3, 0.0, 0.25, 0.0),  # left
    (3, 0.0, -0.25, 0.0),  # right
    (4, 0.0, 0.0, 0.5),  # turn left on the spot
    (4, 0.0, 0.0, -0.5),  # turn right on the spot
    # Mixed commands
    (4, 0.5, 0.0, 0.5),  # curve to the left
    (4, 0.5, 0.0, -0.5),  # curve to the right
    (3, 0.4, 0.25, 0.0),  # diagonal, forward left
    (3, -0.4, -0.25, 0.0),  # diagonal, backward right
    (4, 0.0, 0.25, -0.5),  # sideways while turning
    (3, 0.3, -0.2, 0.3),  # all three at once
    (2, 0.2, 0.0, 0.0),  # slow walk
    (2, 0.0, 0.0, 0.0),  # stand
)

# Wide: up to the full ranges, vx -1.5..2.0, vy -1.0..1.0, yaw -1.5..1.5
WIDE_COMMANDS = (
    (2, 0.0, 0.0, 0.0),  # stand
    # One command at a time, with sudden changes
    (3, 1.5, 0.0, 0.0),  # forward
    (4, 2.0, 0.0, 0.0),  # top speed
    (2, 0.0, 0.0, 0.0),  # sudden stop
    (4, -1.5, 0.0, 0.0),  # backward
    (3, 0.0, 1.0, 0.0),  # left
    (3, 0.0, -1.0, 0.0),  # right
    (4, 0.0, 0.0, 1.5),  # turn left on the spot
    (4, 0.0, 0.0, -1.5),  # turn right on the spot
    # Mixed commands
    (4, 1.5, 0.0, 1.5),  # curve to the left
    (4, 1.5, 0.0, -1.5),  # curve to the right
    (3, 1.2, 1.0, 0.0),  # diagonal, forward left
    (3, -1.2, -1.0, 0.0),  # diagonal, backward right
    (3, 0.0, 1.0, -1.5),  # sideways while turning
    (2, 1.2, -0.8, 1.0),  # all three at once
    (2, 0.0, 0.0, 0.0),  # stand
)


def random_commands(env_cfg, duration, seed):
    """Random commands inside the training ranges, `duration` seconds in total.

    Out of every 10 commands, 6 have random speeds, 3 use only maximum speeds and 1 is
    a stop. The same seed always gives the same list, so checkpoints can be compared.
    """
    rng = random.Random(seed)
    ranges = (env_cfg.vx_range, env_cfg.vy_range, env_cfg.yaw_range)
    commands, kinds = [(2, 0.0, 0.0, 0.0)], []
    time_left = duration - 2
    while time_left > 0:
        if not kinds:
            kinds = ["random"] * 6 + ["max"] * 3 + ["stop"]
            rng.shuffle(kinds)
        kind = kinds.pop()

        seconds = rng.randint(3, 6)
        if time_left - seconds < 3:  # too little left for another command
            seconds = time_left
        time_left -= seconds

        speeds = [0.0, 0.0, 0.0]
        while kind != "stop" and not any(speeds):
            for i, (low, high) in enumerate(ranges):
                speed = rng.uniform(low, high) if kind == "random" else rng.choice((low, high))
                # Leave out some directions, to get single commands as well as mixed ones.
                # Tiny speeds become 0, as in training.
                use = rng.random() < 0.7 and abs(speed) >= env_cfg.min_command
                speeds[i] = round(speed, 2) if use else 0.0
        commands.append((seconds, *speeds))
    return commands


def main():
    parser = argparse.ArgumentParser(description="Test a trained policy on many commands.")
    parser.add_argument("checkpoint", type=Path, nargs="?", help="default: the newest one")
    parser.add_argument("--wide", action="store_true", help="use the fast commands")
    parser.add_argument("--random", action="store_true", help="use random commands")
    parser.add_argument("--seed", type=int, default=0, help="which random list to use")
    parser.add_argument("--duration", type=int, default=100, help="seconds, for --random")
    args = parser.parse_args()
    if args.random and args.duration < 5:
        parser.error("--duration must be at least 5 seconds")
    path = args.checkpoint
    if path is None:
        saved = sorted(CHECKPOINTS.glob("*/iter_*.pt"), key=lambda p: p.stat().st_mtime)
        if not saved:
            raise SystemExit("No checkpoints found. Train first with scripts/train.py.")
        path = saved[-1]

    wp.config.log_level = wp.LOG_WARNING  # hide kernel loading messages
    cfg = PPOConfig()
    model = ActorCritic(cfg.obs_dim, cfg.act_dim).to(DEVICE)
    model.load_weights(weights.load(path, DEVICE))

    env_cfg = EnvConfig()
    if args.random:
        commands = random_commands(env_cfg, args.duration, args.seed)
        name = f"random{args.duration}s" + (f"_seed{args.seed}" if args.seed else "")
    elif args.wide:
        commands, name = WIDE_COMMANDS, "test50s_wide"
    else:
        commands, name = SLOW_COMMANDS, "test50s"
    video_path = path.with_name(f"{path.stem}_{name}.mp4")
    print(f"testing {path}...")
    recorder = VideoRecorder(env_cfg, VideoConfig(), DEVICE, commands)
    falls = recorder.record(model, video_path, title=path.stem)

    print("\nAverage speed in each part, without its first second (m/s, m/s, rad/s):")
    print(f"{'':32}{'command':>21}{'actual':>24}   falls")
    for command, actual, part_falls in recorder.results:
        numbers = "".join(f"{x:+7.2f}" for x in command) + "   " + "".join(f"{x:+7.2f}" for x in actual)
        print(f"{describe(*command):32}{numbers}{part_falls:8d}")

    table_path = video_path.with_suffix(".csv")
    with open(table_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["seconds", "command", "vx", "vy", "yaw", "actual_vx", "actual_vy", "actual_yaw", "falls"]
        )
        for (seconds, *_), (command, actual, part_falls) in zip(commands, recorder.results):
            speeds = [round(float(x), 3) for x in (*command, *actual)]
            writer.writerow([seconds, describe(*command), *speeds, part_falls])
    print(f"\nfalls: {falls}\nsaved {video_path}\nsaved {table_path}")


if __name__ == "__main__":
    main()
