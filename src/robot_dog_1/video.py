"""Record a policy on one Go1 that follows a fixed list of commands.

This is inference only: the mean action, no exploration noise and no training.
"""

from dataclasses import replace

import imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from robot_dog_1.env import CONTROL_DT, Go1Env


def describe(vx, vy, yaw):
    """The command in words, such as "forward + turn left"."""
    parts = []
    if vx:
        parts.append("forward" if vx > 0 else "backward")
    if vy:
        parts.append("left" if vy > 0 else "right")
    if yaw:
        parts.append("turn left" if yaw > 0 else "turn right")
    return " + ".join(parts) or "stand"


def scale_commands(commands, env_config):
    """Turn shares of the training ranges (-1 to 1) into real speeds."""
    ranges = (env_config.vx_range, env_config.vy_range, env_config.yaw_range)
    return [
        (seconds, *(x * high if x > 0 else -x * low for x, (low, high) in zip(shares, ranges)))
        for seconds, *shares in commands
    ]


class VideoRecorder:
    """Has its own one-robot environment, so the training robots are never touched.

    `commands` is a list of (seconds, vx, vy, yaw) in real speeds. Without it, the
    commands in VideoConfig are used, scaled to the training ranges.
    """

    def __init__(self, env_config, video_config, device="cuda:0", commands=None):
        self.cfg = video_config
        self.commands = commands or scale_commands(video_config.commands, env_config)
        self.device = device
        with torch.random.fork_rng(devices=[device]):  # see record()
            # The episode never times out, so only a fall can reset the robot.
            self.env = Go1Env(replace(env_config, episode_steps=10**9), num_envs=1, device=device)

        self.mj_model = self.env.sim.mj_model
        self.mj_data = mujoco.MjData(self.mj_model)
        # MuJoCo's drawing area is 640x480 unless we ask for more
        self.mj_model.vis.global_.offwidth = video_config.width
        self.mj_model.vis.global_.offheight = video_config.height
        self.renderer = mujoco.Renderer(self.mj_model, video_config.height, video_config.width)
        self.font = ImageFont.load_default(size=28)

    def record(self, model, path, title=""):
        """Save a video of `model` to `path`. Returns the number of falls.

        Afterwards self.results has one (command, average velocity, falls) per command.
        """
        # fork_rng puts the random state back afterwards, so recording a video does not
        # change the random numbers of the training run. The fixed seed gives every
        # video the same start pose.
        with torch.random.fork_rng(devices=[self.device]):
            torch.manual_seed(0)
            return self._record(model, path, title)

    def _record(self, model, path, title):
        env = self.env
        env.reset(torch.zeros(1, dtype=torch.long, device=self.device))
        falls = 0
        self.results = []
        velocity = np.zeros(3)  # smoothed vx, vy, yaw rate, for the text

        # One frame per control step gives real-time video at 50 fps
        fps = round(1 / CONTROL_DT)
        with imageio.get_writer(path, fps=fps, codec="libx264", quality=8) as video:
            for seconds, *command in self.commands:
                history, falls_before = [], falls
                for _ in range(round(seconds * fps)):
                    env.command[:] = torch.tensor(command, device=self.device)
                    _, _, fell, _ = env.step(model.act_deterministic(env.get_obs()))
                    falls += int(fell)

                    lin_vel, ang_vel, _ = env.body_state()
                    measured = torch.cat([lin_vel[0, :2], ang_vel[0, 2:]]).cpu().numpy()
                    velocity += 0.05 * (measured - velocity)
                    history.append(measured)

                    text = (
                        f"{title}   falls: {falls}   {describe(*command)}\n"
                        f"command   vx {command[0]:+.2f}  vy {command[1]:+.2f}  yaw {command[2]:+.2f}\n"
                        f"actual    vx {velocity[0]:+.2f}  vy {velocity[1]:+.2f}  yaw {velocity[2]:+.2f}"
                    )
                    video.append_data(self._draw(text))
                # Leave out the first second, when the robot is still changing speed
                average = np.mean(history[fps:], axis=0)
                self.results.append((command, average, falls - falls_before))
        return falls

    def _draw(self, text):
        """Render the robot as it is now, with text in the corner."""
        self.mj_data.qpos[:] = self.env.sim.qpos[0].cpu().numpy()
        mujoco.mj_forward(self.mj_model, self.mj_data)
        self.renderer.update_scene(self.mj_data, camera=self.cfg.camera)
        image = Image.fromarray(self.renderer.render())
        ImageDraw.Draw(image).multiline_text(
            (24, 20), text, font=self.font, fill="white", stroke_width=3, stroke_fill="black"
        )
        return np.asarray(image)
