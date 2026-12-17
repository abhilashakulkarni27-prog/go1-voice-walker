"""One simulated Go1 driven by a trained policy, with its own estimate of where it is.

The estimate (RobotState) comes only from dead reckoning: the speeds the robot measures
are added up, step by step. The exact pose from the simulator is recorded next to it for
testing (`true_pose()`, `log` and the video). The tools in tools.py never read it.

Units: metres, seconds and degrees. x is forward and y is left when the heading is 0.
"""

import math
import os
import sys
from dataclasses import dataclass, replace

if sys.platform == "linux":  # Windows and macOS choose their own way to draw
    os.environ.setdefault("MUJOCO_GL", "egl")  # draw without a window (set before mujoco)

import imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from robot_dog_1 import weights
from robot_dog_1.config import EnvConfig, PPOConfig, VideoConfig
from robot_dog_1.env import CONTROL_DT, Go1Env
from robot_dog_1.networks import ActorCritic

CHECKPOINT = weights.default_checkpoint()
SMOOTHING = 0.1  # share of each new speed in the smoothed speed (an average over ~0.2 s)
STILL_SPEED = 0.05  # m/s, slower than this counts as standing
STILL_TURN = 3.0  # deg/s


@dataclass
class RobotState:
    """What the robot believes about itself. The pose is dead reckoned from the origin."""

    x: float = 0.0  # m
    y: float = 0.0  # m
    heading: float = 0.0  # deg, + is left. Keeps counting: two full turns are 720
    cmd: tuple = (0.0, 0.0, 0.0)  # last command: vx, vy in m/s, turn in deg/s
    vel: tuple = (0.0, 0.0, 0.0)  # measured and smoothed, same units
    speed_level: str = "medium"
    status: str = "standing"  # standing, moving or fallen
    time: float = 0.0  # s


class Robot:
    """One robot: simulator + policy + dead reckoning."""

    def __init__(self, checkpoint=CHECKPOINT, video_path=None, device=None):
        # Without an NVIDIA GPU the CPU is enough for one robot (training is not)
        device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.device = device
        # The environment builds the observation, so it is the same as in training
        self.env = Go1Env(replace(EnvConfig(), episode_steps=10**9), num_envs=1, device=device)
        self.env.sim.qpos[:] = self.env.home_qpos  # start at x = y = heading = 0
        cfg = PPOConfig()
        self.model = ActorCritic(cfg.obs_dim, cfg.act_dim).to(device)
        # This also loads the mean and std that normalize the observations
        self.model.load_weights(weights.load(checkpoint, device))

        self.state = RobotState()
        # Only for testing: the exact pose, and where the current origin is in the world
        self._true = [0.0, 0.0, 0.0]
        self._origin = (0.0, 0.0, 0.0)
        self.label = ""  # written in the video and the log
        self.log = []  # one dictionary per step
        self._video = _Video(self, video_path) if video_path else None
        # Optional function, called as on_step(robot) after every step. The test bench
        # uses it to run in real time, show the robot live and stop a tool early.
        self.on_step = None

    def step(self, vx, vy, turn):
        """Follow the command (m/s, m/s, deg/s) for 0.02 s. Returns False if it has fallen."""
        s = self.state
        if s.status == "fallen":
            return False

        # 1. Policy. Not env.step(), because that puts a fallen robot back at the start.
        env = self.env
        command = (vx, vy, math.radians(turn))
        env.command[:] = torch.tensor(command, device=self.device)
        action = self.model.act_deterministic(env.get_obs())
        env.sim.ctrl[:] = env.sim.home_ctrl + env.cfg.action_scale * action
        env.sim.step()
        env.last_action = action

        # 2. Dead reckoning with the speeds in the new observation
        obs = env.get_obs()[0]
        # One trip from the GPU for everything: speeds, fall, and the true pose for the log
        wanted = [obs[:6], env.check_fall().float(), env.sim.qpos[0, :7]]
        values = torch.cat(wanted).tolist()
        self._dead_reckon(values[0], values[1], math.degrees(values[5]))
        s.cmd = (vx, vy, turn)
        s.time += CONTROL_DT
        if values[6]:
            s.status = "fallen"
        elif any(s.cmd) or not self.is_still():
            s.status = "moving"
        else:
            s.status = "standing"

        # 3. Records for testing
        self._record(values[7:])
        if self.on_step:
            self.on_step(self)
        return s.status != "fallen"

    def reset(self):
        """Back to the home pose at x = y = heading = 0, standing still. Clears the log."""
        env = self.env
        env.sim.qpos[:] = env.home_qpos
        env.sim.qvel[:] = 0.0
        env.sim.ctrl[:] = env.sim.home_ctrl
        env.warmstart[:] = 0.0  # the solver must not start from the old answer
        env.command[:] = 0.0
        env.last_action[:] = 0.0
        env.last_joint_vel[:] = 0.0
        self.state = RobotState()  # speed level back to medium too
        self._true = [0.0, 0.0, 0.0]
        self._origin = (0.0, 0.0, 0.0)
        self.label = ""
        self.log = []
        if self._video:
            self._video.believed, self._video.true = [(0.0, 0.0)], [(0.0, 0.0)]

    def _dead_reckon(self, vx, vy, turn):
        """Add one step of measured speed to the pose."""
        s = self.state
        s.heading += turn * CONTROL_DT
        cos, sin = math.cos(math.radians(s.heading)), math.sin(math.radians(s.heading))
        s.x += (vx * cos - vy * sin) * CONTROL_DT
        s.y += (vx * sin + vy * cos) * CONTROL_DT
        s.vel = tuple(old + SMOOTHING * (new - old) for old, new in zip(s.vel, (vx, vy, turn)))

    def is_still(self):
        vx, vy, turn = self.state.vel
        return math.hypot(vx, vy) < STILL_SPEED and abs(turn) < STILL_TURN

    def move_origin(self, x, y, rotate):
        """Make the point (x, y) the new 0,0 and turn the axes left by `rotate` degrees."""
        s = self.state
        s.x, s.y, s.heading = to_frame((s.x, s.y, s.heading), (x, y, rotate))
        self._origin = from_frame((x, y, rotate), self._origin)  # only for true_pose()

    # ------------------------------------------------- for testing, not for the tools

    def true_pose(self):
        """The exact x, y, heading, measured from the same origin as the state."""
        return to_frame(self._true, self._origin)

    def _record(self, qpos):
        x, y, _, w, qx, qy, qz = qpos
        yaw = math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy**2 + qz**2)))
        # atan2 jumps from 180 to -180, so add only the change since the last step
        change = (yaw - self._true[2] + 180) % 360 - 180
        self._true = [x, y, self._true[2] + change]

        s = self.state
        tx, ty, th = self.true_pose()
        self.log.append(
            {
                "time": s.time, "label": self.label, "status": s.status,
                "cmd_vx": s.cmd[0], "cmd_vy": s.cmd[1], "cmd_turn": s.cmd[2],
                "vx": s.vel[0], "vy": s.vel[1], "turn": s.vel[2],
                "x": s.x, "y": s.y, "heading": s.heading,
                "true_x": tx, "true_y": ty, "true_heading": th,
            }
        )  # fmt: skip
        if self._video:
            self._video.add_frame()

    def close(self):
        """Finish the video file."""
        if self._video:
            self._video.writer.close()
            self._video = None


def to_frame(pose, origin):
    """Write `pose` as seen from `origin`. Both are (x, y, heading) in the same axes."""
    dx, dy = pose[0] - origin[0], pose[1] - origin[1]
    cos, sin = math.cos(math.radians(origin[2])), math.sin(math.radians(origin[2]))
    return dx * cos + dy * sin, -dx * sin + dy * cos, pose[2] - origin[2]


def from_frame(pose, origin):
    """The opposite of to_frame()."""
    cos, sin = math.cos(math.radians(origin[2])), math.sin(math.radians(origin[2]))
    x, y, heading = pose
    return origin[0] + x * cos - y * sin, origin[1] + x * sin + y * cos, heading + origin[2]


class _Video:
    """Films the robot and draws a map of its path in the corner."""

    MAP = 300  # pixels

    def __init__(self, robot, path, every=2):
        self.robot, self.every, self.count = robot, every, 0
        cfg = VideoConfig()
        self.camera = cfg.camera
        self.mj_model = robot.env.sim.mj_model
        self.mj_data = mujoco.MjData(self.mj_model)
        self.mj_model.vis.global_.offwidth = cfg.width
        self.mj_model.vis.global_.offheight = cfg.height
        self.renderer = mujoco.Renderer(self.mj_model, cfg.height, cfg.width)
        self.font = ImageFont.load_default(size=26)
        self.small = ImageFont.load_default(size=16)
        fps = round(1 / CONTROL_DT / every)  # real time
        self.writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8)
        self.believed, self.true = [(0.0, 0.0)], [(0.0, 0.0)]  # paths in world axes

    def add_frame(self):
        self.count += 1
        if self.count % self.every:
            return
        robot, s = self.robot, self.robot.state
        self.believed.append(from_frame((s.x, s.y, s.heading), robot._origin)[:2])
        self.true.append(tuple(robot._true[:2]))

        self.mj_data.qpos[:] = robot.env.sim.qpos[0].cpu().numpy()
        mujoco.mj_forward(self.mj_model, self.mj_data)
        self.renderer.update_scene(self.mj_data, camera=self.camera)
        image = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(image)
        tx, ty, th = robot.true_pose()
        text = (
            f"{robot.label}\n"
            f"command   fwd {s.cmd[0]:+.2f}  left {s.cmd[1]:+.2f} m/s  turn {s.cmd[2]:+.0f} deg/s\n"
            f"measured  fwd {s.vel[0]:+.2f}  left {s.vel[1]:+.2f} m/s  turn {s.vel[2]:+.0f} deg/s\n"
            f"believed  x {s.x:+.2f}  y {s.y:+.2f} m  heading {s.heading:+.0f}\n"
            f"true      x {tx:+.2f}  y {ty:+.2f} m  heading {th:+.0f}\n"
            f"{s.time:.1f} s  {s.status}"
        )
        draw.multiline_text(
            (24, 20), text, font=self.font, fill="white", stroke_width=3, stroke_fill="black"
        )
        self._draw_map(draw, image.width - self.MAP - 20, 20)
        self.writer.append_data(np.asarray(image))

    def _draw_map(self, draw, left, top):
        """Path seen from above: start direction points up. Blue believed, orange true."""
        size = self.MAP
        draw.rectangle((left, top, left + size, top + size), fill="white", outline="black")
        xs, ys = zip(*self.believed, *self.true)
        mid_x, mid_y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        span = max(max(xs) - min(xs), max(ys) - min(ys), 2.0) * 1.25
        scale = size / span

        def pixel(p):
            return (
                left + size / 2 - (p[1] - mid_y) * scale,  # y is left
                top + size / 2 - (p[0] - mid_x) * scale,  # x is up
            )

        draw.line([pixel(p) for p in self.true], fill=(230, 120, 0), width=5)
        draw.line([pixel(p) for p in self.believed], fill=(30, 80, 220), width=2)
        x, y = pixel(self.true[-1])
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(200, 0, 0))
        draw.line((left + 10, top + size - 10, left + 10 + scale, top + size - 10), fill="black", width=3)
        draw.text((left + 10, top + size - 32), "1 m", font=self.small, fill="black")
        draw.text((left + 60, top + size - 32), "believed", font=self.small, fill=(30, 80, 220))
        draw.text((left + 135, top + size - 32), "true", font=self.small, fill=(230, 120, 0))
