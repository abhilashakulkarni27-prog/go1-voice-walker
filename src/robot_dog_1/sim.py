"""Run many copies of the Unitree Go1 on the GPU with MuJoCo Warp."""

from pathlib import Path

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

GO1_SCENE = Path(__file__).resolve().parents[2] / "assets" / "go1" / "scene_flat.xml"


class Go1Sim:
    """`nworld` independent Go1 robots on flat ground.

    `qpos`, `qvel` and `ctrl` are PyTorch views of the simulator's own GPU
    memory. Change them in place, for example `sim.ctrl[:] = targets`.

    Args:
        nworld: number of robots simulated in parallel.
        nconmax: contacts to allocate per robot (4 = one per foot).
        njmax: maximum constraints per robot.
        decimation: physics steps per `step()` call (5 x 0.004 s = 50 Hz control).
    """

    def __init__(self, nworld=4096, nconmax=4, njmax=40, decimation=5, device="cuda:0"):
        self.nworld = nworld
        self.decimation = decimation

        self.mj_model = mujoco.MjModel.from_xml_path(str(GO1_SCENE))
        mj_data = mujoco.MjData(self.mj_model)
        mujoco.mj_resetDataKeyframe(self.mj_model, mj_data, self.mj_model.key("home").id)
        mujoco.mj_forward(self.mj_model, mj_data)

        self._wp_device = wp.get_device(device)
        with wp.ScopedDevice(self._wp_device):
            self.model = mjw.put_model(self.mj_model)
            # The Go1 model uses very few solver iterations for speed, so reaching
            # that limit is normal. Contact and constraint warnings stay on.
            self.model.opt.warn_overflow &= ~(
                mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS
            )
            self.data = mjw.put_data(
                self.mj_model, mj_data, nworld=nworld, nconmax=nconmax, njmax=njmax
            )
            # Record the physics steps once so each step() is a single GPU launch.
            with wp.ScopedCapture() as capture:
                for _ in range(decimation):
                    mjw.step(self.model, self.data)
            self._graph = capture.graph

        self.qpos: torch.Tensor = wp.to_torch(self.data.qpos)
        self.qvel: torch.Tensor = wp.to_torch(self.data.qvel)
        self.ctrl: torch.Tensor = wp.to_torch(self.data.ctrl)
        self.home_ctrl = self.ctrl[0].clone()

    def step(self):
        """Advance every robot by `decimation` physics steps."""
        wp.capture_launch(self._graph)
