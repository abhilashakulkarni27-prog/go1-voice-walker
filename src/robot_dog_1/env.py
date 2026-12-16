"""The task: turns raw Go1 physics into observations, rewards and episode ends.

Everything is a batch: row i of every tensor belongs to robot i, N robots in total.
"Body frame" means measured from the robot: x forward, y left, z up.
"""

import torch
import warp as wp

from robot_dog_1.sim import Go1Sim

CONTROL_DT = 0.02  # seconds per step: 5 physics steps of 0.004 s


def world_to_body(quat, v):
    """Express world vectors v [N, 3] in the frame of bodies with rotation quat [N, 4]."""
    w, xyz = quat[:, :1], quat[:, 1:]  # MuJoCo stores quaternions as (w, x, y, z)
    return (
        (2 * w**2 - 1) * v
        - 2 * w * torch.linalg.cross(xyz, v)
        + 2 * xyz * (xyz * v).sum(dim=1, keepdim=True)
    )


def uniform(low, high, shape, device):
    """Random numbers between low and high."""
    return low + (high - low) * torch.rand(shape, device=device)


class Go1Env:
    """N Go1 robots that must walk as commanded: (vx, vy, yaw rate)."""

    def __init__(self, config, num_envs=4096, device="cuda:0"):
        self.cfg = config
        self.num_envs = num_envs
        self.device = device
        self.sim = Go1Sim(nworld=num_envs, device=device)

        # More views of the simulator's memory, like sim.qpos
        self.torque = wp.to_torch(self.sim.data.actuator_force)  # [N, 12], N m
        self.warmstart = wp.to_torch(self.sim.data.qacc_warmstart)  # solver's last answer

        self.home_qpos = self.sim.qpos[0].clone()  # sim.py starts in the home pose
        self.home_joints = self.home_qpos[7:]
        self.world_gravity = torch.tensor([[0.0, 0.0, -1.0]], device=device).expand(num_envs, 3)

        self.command = torch.zeros(num_envs, 3, device=device)  # vx, vy, yaw rate
        self.last_action = torch.zeros(num_envs, 12, device=device)
        self.last_joint_vel = torch.zeros(num_envs, 12, device=device)
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.start_step = torch.zeros_like(self.steps)  # where the episode timer started
        self.clear_logs()

        self.reset(torch.arange(num_envs, device=device))
        # Start the timers at random times. Otherwise all robots would time out together.
        self.steps = torch.randint(0, config.episode_steps, (num_envs,), device=device)
        self.start_step = self.steps.clone()

    # ---------------------------------------------------------------- main loop

    def step(self, action):
        """Apply actions [N, 12] for 0.02 s. Returns obs, reward, fell, timeout."""
        cfg = self.cfg
        self.sim.ctrl[:] = self.sim.home_ctrl + cfg.action_scale * action
        self.sim.step()
        self.steps += 1

        fell = self.check_fall()
        timeout = self.steps >= cfg.episode_steps
        reward = self.compute_reward(action, fell)

        # clone() so that changes made here never change the caller's tensor
        self.last_action = action.clone()
        self.last_joint_vel = self.sim.qvel[:, 6:].clone()

        self.sample_commands((self.steps % cfg.command_steps == 0).nonzero().flatten())
        done_ids = (fell | timeout).nonzero().flatten()
        self.log_episodes(done_ids, fell)
        self.reset(done_ids)
        return self.get_obs(), reward, fell, timeout

    def body_state(self):
        """Linear velocity, angular velocity and gravity direction in the body frame."""
        quat = self.sim.qpos[:, 3:7]
        lin_vel = world_to_body(quat, self.sim.qvel[:, :3])
        ang_vel = self.sim.qvel[:, 3:6]  # MuJoCo already gives this in the body frame
        gravity = world_to_body(quat, self.world_gravity)  # (0, 0, -1) when level
        return lin_vel, ang_vel, gravity

    def get_obs(self):
        """What the policy sees [N, 48]."""
        lin_vel, ang_vel, gravity = self.body_state()
        return torch.cat(
            [
                lin_vel,  # 3
                ang_vel,  # 3
                gravity,  # 3
                self.command,  # 3
                self.sim.qpos[:, 7:] - self.home_joints,  # 12 joint angles from home
                self.sim.qvel[:, 6:],  # 12 joint velocities
                self.last_action,  # 12
            ],
            dim=1,
        )

    # ------------------------------------------------------------------- reward

    def compute_reward(self, action, fell):
        """Reward [N] for the step that was just simulated."""
        sigma = self.cfg.tracking_sigma
        lin_vel, ang_vel, gravity = self.body_state()
        joint_pos, joint_vel = self.sim.qpos[:, 7:], self.sim.qvel[:, 6:]

        lin_error = ((self.command[:, :2] - lin_vel[:, :2]) ** 2).sum(dim=1)
        yaw_error = (self.command[:, 2] - ang_vel[:, 2]) ** 2
        joint_acc = (joint_vel - self.last_joint_vel) / CONTROL_DT
        standing = self.command.norm(dim=1) < 0.1

        terms = {
            # Follow the command: 1 when perfect, towards 0 as the error grows
            "track_lin_vel": torch.exp(-lin_error / sigma),
            "track_yaw": torch.exp(-yaw_error / sigma),
            # Stability
            "bounce": lin_vel[:, 2] ** 2,
            "wobble": (ang_vel[:, :2] ** 2).sum(dim=1),
            "tilt": (gravity[:, :2] ** 2).sum(dim=1),
            # Smoothness and effort
            "torque": (self.torque**2).sum(dim=1),
            "action_rate": ((action - self.last_action) ** 2).sum(dim=1),
            "joint_acc": (joint_acc**2).sum(dim=1),
            # Stay in the home pose, only when told to stand
            "stand_still": standing * (joint_pos - self.home_joints).abs().sum(dim=1),
            "fall": fell.float(),
        }

        reward = torch.zeros(self.num_envs, device=self.device)
        for name, weight in self.cfg.reward_weights.items():
            weighted = weight * terms[name]
            reward += weighted
            self.reward_sums[name] += weighted.mean()
        self.logged_steps += 1
        return reward

    # --------------------------------------------------- falls, commands, resets

    def check_fall(self):
        """True [N] for robots that are tilted too far or too low."""
        _, _, gravity = self.body_state()
        upright = gravity[:, 2] <= self.cfg.max_gravity_z
        high_enough = self.sim.qpos[:, 2] >= self.cfg.min_height
        return ~(upright & high_enough)

    def sample_commands(self, ids):
        """Give the robots in `ids` a new random command."""
        cfg, n = self.cfg, len(ids)
        command = torch.stack(
            [uniform(*r, (n,), self.device) for r in (cfg.vx_range, cfg.vy_range, cfg.yaw_range)],
            dim=1,
        )
        command[command.abs() < cfg.min_command] = 0.0
        command[torch.rand(n, device=self.device) < cfg.stand_fraction] = 0.0
        self.command[ids] = command

    def reset(self, ids):
        """Put only the robots in `ids` back at the start, with a new command."""
        n = len(ids)
        qpos = self.home_qpos.repeat(n, 1)
        qpos[:, 7:] += uniform(-self.cfg.joint_noise, self.cfg.joint_noise, (n, 12), self.device)
        # Random facing direction: a rotation by `yaw` about the vertical axis
        yaw = uniform(0.0, 2 * torch.pi, (n,), self.device)
        qpos[:, 3] = torch.cos(yaw / 2)
        qpos[:, 6] = torch.sin(yaw / 2)

        self.sim.qpos[ids] = qpos
        self.sim.qvel[ids] = 0.0
        self.warmstart[ids] = 0.0
        self.last_action[ids] = 0.0
        self.last_joint_vel[ids] = 0.0
        self.steps[ids] = 0
        self.start_step[ids] = 0
        self.sample_commands(ids)

    # --------------------------------------------------------------------- logs

    def clear_logs(self):
        self.reward_sums = {name: 0.0 for name in self.cfg.reward_weights}
        self.logged_steps = 0
        self.episodes = self.falls = self.episode_steps_sum = 0

    def log_episodes(self, done_ids, fell):
        self.episodes += len(done_ids)
        self.falls += fell.sum()
        self.episode_steps_sum += (self.steps - self.start_step)[done_ids].sum()

    def pop_logs(self):
        """Averages since the last call: each weighted reward term per step, and episodes."""
        logs = {f"reward/{k}": float(v) / self.logged_steps for k, v in self.reward_sums.items()}
        episodes = max(self.episodes, 1)
        logs["episodes_ended"] = self.episodes
        logs["fall_fraction"] = float(self.falls) / episodes  # share that ended in a fall
        logs["episode_seconds"] = float(self.episode_steps_sum) / episodes * CONTROL_DT
        self.clear_logs()
        return logs
