"""Train the Go1 to walk.

    uv run scripts/train.py                                        # full run
    uv run scripts/train.py --iterations 20 --checkpoint-every 10  # quick check
    uv run scripts/train.py --resume checkpoints/<run>/iter_1500.pt

Everything goes to checkpoints/<run name>/: log.csv, and for each checkpoint the
weights (iter_0100.pt) and a 20 s video of that policy (iter_0100.mp4).
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

if sys.platform == "linux":  # Windows and macOS choose their own way to draw
    os.environ.setdefault("MUJOCO_GL", "egl")  # draw videos without a window (set before mujoco)

import torch
import warp as wp

from robot_dog_1.config import EnvConfig, PPOConfig, TrainConfig, VideoConfig
from robot_dog_1.env import Go1Env
from robot_dog_1.networks import ActorCritic
from robot_dog_1.ppo import PPO
from robot_dog_1.video import VideoRecorder

DEVICE = "cuda:0"
CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"


def save_checkpoint(model, recorder, run_dir, iteration):
    """Save the weights, then a video of them with the same name."""
    path = run_dir / f"iter_{iteration:04d}.pt"
    torch.save(model.get_weights(), path)
    print(f"saved {path}, recording its video...")
    try:
        falls = recorder.record(model, path.with_suffix(".mp4"), title=f"iteration {iteration}")
        print(f"saved {path.with_suffix('.mp4')} (falls: {falls})")
    except Exception as error:  # a video problem must not stop a long training run
        print(f"WARNING: no video for this checkpoint: {error!r}")


def main():
    train_cfg = TrainConfig()
    parser = argparse.ArgumentParser(description="Train the Go1 to walk.")
    parser.add_argument("--iterations", type=int, default=train_cfg.iterations)
    parser.add_argument("--checkpoint-every", type=int, default=train_cfg.checkpoint_every)
    parser.add_argument("--name", default=datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    parser.add_argument("--resume", type=Path, help="start from the weights in this checkpoint")
    args = parser.parse_args()

    wp.config.log_level = wp.LOG_WARNING  # hide kernel loading messages
    torch.manual_seed(train_cfg.seed)
    run_dir = CHECKPOINTS / args.name
    run_dir.mkdir(parents=True)  # stops here if the name exists, so nothing is overwritten

    ppo_cfg, env_cfg = PPOConfig(), EnvConfig()
    env = Go1Env(env_cfg, ppo_cfg.num_envs, DEVICE)
    model = ActorCritic(ppo_cfg.obs_dim, ppo_cfg.act_dim, ppo_cfg.init_std).to(DEVICE)
    if args.resume:
        ppo_cfg.learning_rate = train_cfg.resume_learning_rate
        model.load_weights(torch.load(args.resume, map_location=DEVICE))
    ppo = PPO(model, ppo_cfg)
    recorder = VideoRecorder(env_cfg, VideoConfig(), DEVICE)

    with open(run_dir / "log.csv", "w", newline="") as file:
        writer = None
        for i in range(1, args.iterations + 1):
            start = time.perf_counter()
            ppo.collect(env)
            logs = ppo.update()
            logs.update(env.pop_logs())
            seconds = time.perf_counter() - start
            logs["steps_per_second"] = ppo_cfg.num_envs * ppo_cfg.rollout_steps / seconds

            if writer is None:
                writer = csv.DictWriter(file, ["iteration", *logs])
                writer.writeheader()
            writer.writerow({"iteration": i, **logs})
            file.flush()  # so you can open log.csv while training runs

            print(
                f"{i:4d}/{args.iterations}  reward {logs['mean_reward']:6.2f}"
                f"  lin {logs['reward/track_lin_vel']:.2f}  yaw {logs['reward/track_yaw']:.2f}"
                f"  falls {logs['fall_fraction']:4.0%}  episode {logs['episode_seconds']:4.1f}s"
                f"  kl {logs['approx_kl']:.4f}  std {logs['mean_std']:.2f}  lr {logs['lr']:.1e}"
                f"  {logs['steps_per_second'] / 1000:.0f}k steps/s"
            )
            if i % args.checkpoint_every == 0 or i == args.iterations:
                save_checkpoint(model, recorder, run_dir, i)


if __name__ == "__main__":
    main()
