"""Every number you may want to tune, in one place."""

from dataclasses import dataclass, field


@dataclass
class PPOConfig:
    """Settings for ppo.py. Change one like this: PPOConfig(entropy_coef=0.005)."""

    # Sizes
    num_envs: int = 4096  # N, robots simulated in parallel
    obs_dim: int = 48
    act_dim: int = 12
    init_std: float = 1.0  # starting exploration noise of every joint

    # Rollout
    rollout_steps: int = 24  # T, steps each robot plays before an update
    gamma: float = 0.99  # discount
    gae_lambda: float = 0.95  # GAE bias/variance mix

    # Update
    num_epochs: int = 5  # passes over the rollout
    num_minibatches: int = 4  # gradient steps per pass
    clip_eps: float = 0.2  # ratio is clipped to [1 - eps, 1 + eps]
    value_coef: float = 1.0  # weight of the value loss
    entropy_coef: float = 0.01  # weight of the entropy bonus
    max_grad_norm: float = 1.0  # larger gradients are scaled down to this length

    # Learning rate. If adaptive_lr is False it stays at `learning_rate`.
    learning_rate: float = 1e-3
    adaptive_lr: bool = True
    target_kl: float = 0.01  # wanted policy change, measured by approx_kl
    lr_factor: float = 1.5  # how much the learning rate changes at a time
    min_lr: float = 1e-5
    max_lr: float = 1e-2

    # Observation normalization
    normalize_obs: bool = True


@dataclass
class EnvConfig:
    """Settings for env.py: the task the Go1 has to learn."""

    episode_steps: int = 1000  # 20 s at 50 Hz, then a timeout
    action_scale: float = 0.25  # joint target = home + action_scale * action (rad)

    # Commands: each robot draws uniformly from these (min, max) ranges.
    # Widened step by step, each run resuming from the one before:
    #   run 2026-12-14_16-51-17: vx (-0.5, 0.5), vy (-0.25, 0.25), yaw (-0.5, 0.5)
    #   run 2026-12-14_17-13-11: vx (-1.0, 1.5), vy (-0.5, 0.5), yaw (-1.0, 1.0)
    #   next run: everything 0.5 wider
    vx_range: tuple = (-1.5, 2.0)  # m/s, + is forward
    vy_range: tuple = (-1.0, 1.0)  # m/s, + is left
    yaw_range: tuple = (-1.5, 1.5)  # rad/s, + is turning left
    command_steps: int = 500  # new command every 10 s
    min_command: float = 0.1  # smaller values become 0
    stand_fraction: float = 0.1  # share of commands that are all zero

    # Fall: the body is tilted more than 60 degrees, or is too low
    max_gravity_z: float = -0.5  # -1 is upright, 0 is lying on its side
    min_height: float = 0.20  # m, it stands at about 0.26

    # Reset
    joint_noise: float = 0.1  # rad, random offset of each joint from home

    # Reward per step = sum of weight * term. The terms are computed in env.py.
    tracking_sigma: float = 0.25  # smaller = the robot must follow commands more precisely
    reward_weights: dict = field(
        default_factory=lambda: {
            "track_lin_vel": 1.0,
            "track_yaw": 0.75,
            "bounce": -2.0,
            "wobble": -0.05,
            "tilt": -1.0,
            "torque": -2e-4,
            "action_rate": -0.01,
            "joint_acc": -2.5e-7,
            "stand_still": -0.5,
            "fall": -10.0,
        }
    )


@dataclass
class TrainConfig:
    """Settings for scripts/train.py."""

    iterations: int = 1500  # 1 iteration = 1 rollout + 1 PPO update
    checkpoint_every: int = 100
    seed: int = 42
    # Starting learning rate with --resume. A trained policy has a small std, so the usual
    # 1e-3 would change it far too much in the first update. It still adapts from here.
    resume_learning_rate: float = 3e-5


@dataclass
class VideoConfig:
    """Settings for the video saved with each checkpoint."""

    width: int = 1280
    height: int = 720
    camera: str = "track"  # follows the robot; "side", "back" and "top" also exist
    # (seconds, vx, vy, yaw), played in this order. 20 s in total.
    # The speeds are shares of the training ranges in EnvConfig: 1 is the maximum,
    # -1 the minimum. So if you widen the ranges, the videos get faster too.
    commands: tuple = (
        (2, 0.0, 0.0, 0.0),  # stand
        (5, 1.0, 0.0, 0.0),  # forward
        (3, 0.0, 1.0, 0.0),  # left
        (3, 0.0, -1.0, 0.0),  # right
        (4, 0.0, 0.0, 1.0),  # turn left
        (3, 0.0, 0.0, 0.0),  # stand
    )
