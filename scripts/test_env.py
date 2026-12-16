"""Check env.py against MuJoCo and hand calculations. Run: uv run scripts/test_env.py"""

import math

import mujoco
import torch
import warp as wp

from robot_dog_1.config import EnvConfig
from robot_dog_1.env import Go1Env

N = 4096
DEVICE = "cuda:0"
wp.config.log_level = wp.LOG_WARNING
torch.manual_seed(0)
cfg = EnvConfig()
env = Go1Env(cfg, N, DEVICE)
sim = env.sim


def close(a, b, tol=1e-4):
    b = torch.as_tensor(b, dtype=a.dtype, device=a.device).expand_as(a)
    torch.testing.assert_close(a, b, rtol=0, atol=tol)


# 1. Reset: home pose, small joint noise, every facing direction, zero velocity
offset = sim.qpos[:, 7:] - env.home_joints
assert offset.abs().max() <= 0.1 + 1e-6 and offset.abs().max() > 0.09
assert (sim.qvel == 0).all()
yaw = 2 * torch.atan2(sim.qpos[:, 6], sim.qpos[:, 3]) % (2 * math.pi)
assert (torch.histc(yaw, 4, 0, 2 * math.pi) > 900).all()
assert env.steps.min() < 10 and env.steps.max() > 990  # timers are spread out
print("PASS reset")

# 2. Commands
env.sample_commands(torch.arange(N, device=DEVICE))
for column, (low, high) in zip(env.command.T, (cfg.vx_range, cfg.vy_range, cfg.yaw_range)):
    assert low <= column.min() < 0.9 * low and 0.9 * high < column.max() <= high
size = env.command.abs()
assert ((size == 0) | (size >= 0.1)).all()
stand = (env.command == 0).all(dim=1).float().mean().item()
assert 0.09 < stand < 0.15  # 10%, plus a few where all three values were below 0.1
print(f"PASS commands ({stand:.1%} stand still)")

# 3. Body velocities and gravity: compare with MuJoCo's own sensors in random poses
model, data = sim.mj_model, mujoco.MjData(sim.mj_model)
sim.qpos[:, 3:7] = torch.nn.functional.normalize(torch.randn(N, 4, device=DEVICE), dim=1)
sim.qvel[:] = torch.randn_like(sim.qvel)
obs = env.get_obs()
assert obs.shape == (N, 48)
imu = torch.tensor(model.site("imu").pos, dtype=torch.float32, device=DEVICE)
for i in range(20):
    data.qpos[:] = sim.qpos[i].cpu().numpy()
    data.qvel[:] = sim.qvel[i].cpu().numpy()
    mujoco.mj_forward(model, data)
    # The velocity sensor sits at the IMU, not at the body origin: v_imu = v + w x r
    close(obs[i, 0:3] + torch.linalg.cross(obs[i, 3:6], imu), data.sensor("local_linvel").data)
    close(obs[i, 3:6], data.sensor("gyro").data)
    close(obs[i, 6:9], -data.body("trunk").xmat.reshape(3, 3)[2])
close(obs[:, 9:12], env.command)
close(obs[:, 12:24], sim.qpos[:, 7:] - env.home_joints)
close(obs[:, 24:36], sim.qvel[:, 6:])
print("PASS observation matches MuJoCo's sensors")

# 4. Reward terms by hand. The robot faces world +y and moves at 0.3 m/s along +y,
#    so in its own frame it moves forward at 0.3 m/s.
sim.qpos[:] = env.home_qpos
sim.qpos[:, 3] = sim.qpos[:, 6] = math.sqrt(0.5)  # yaw = 90 degrees
sim.qpos[:, 7:] += 0.1
sim.qvel[:] = 0
sim.qvel[:, 1] = 0.3  # world y
sim.qvel[:, 2] = 0.2  # up
sim.qvel[:, 3] = 1.0  # roll rate
sim.qvel[:, 5] = 0.2  # yaw rate
sim.qvel[:, 6:] = 2.0
env.last_joint_vel[:] = 0
env.torque[:] = 10.0
env.last_action[:] = 0
env.command[:] = torch.tensor([0.5, 0.0, 0.5], device=DEVICE)
env.command[N // 2 :] = 0  # the second half is told to stand
fell = torch.zeros(N, dtype=torch.bool, device=DEVICE)
fell[0] = True
env.clear_logs()
reward = env.compute_reward(torch.full((N, 12), 0.5, device=DEVICE), fell)

common = (
    -2.0 * 0.2**2  # bounce
    - 0.05 * 1.0**2  # wobble
    - 2e-4 * 12 * 10**2  # torque
    - 0.01 * 12 * 0.5**2  # action rate
    - 2.5e-7 * 12 * (2.0 / 0.02) ** 2  # joint acceleration
)
walk = math.exp(-(0.2**2) / 0.25) + 0.75 * math.exp(-(0.3**2) / 0.25) + common
still = math.exp(-(0.3**2) / 0.25) + 0.75 * math.exp(-(0.2**2) / 0.25) + common - 0.5 * 12 * 0.1
close(reward[1 : N // 2], walk)
close(reward[N // 2 :], still)
close(reward[0], walk - 10)
# Tilt: pitched by 30 degrees, gravity_x^2 = sin(30)^2 = 0.25
sim.qpos[:, 3:7] = torch.tensor([math.cos(math.pi / 12), 0, math.sin(math.pi / 12), 0], device=DEVICE)
env.clear_logs()
env.compute_reward(torch.zeros(N, 12, device=DEVICE), fell)
assert abs(env.pop_logs()["reward/tilt"] + 0.25) < 1e-4
print("PASS reward terms match the hand calculation")

# 5. Falls and timeouts reset only the robots they happen to
env.reset(torch.arange(N, device=DEVICE))
env.steps[:] = 10
zero = torch.zeros(N, 12, device=DEVICE)
for _ in range(50):
    env.step(zero)
sim.qpos[0, 2] = 0.15  # too low
sim.qpos[1, 3:7] = torch.tensor([math.sqrt(0.5), math.sqrt(0.5), 0, 0], device=DEVICE)  # on its side
env.steps[2] = 999  # out of time
before = sim.qpos.clone()
action = torch.ones(N, 12, device=DEVICE)
_, reward, fell, timeout = env.step(action)
assert fell.nonzero().flatten().tolist() == [0, 1]
assert timeout.nonzero().flatten().tolist() == [2]
assert reward[0] < -8 and reward[1] < -8 and reward[2:].min() > -6  # only falls cost 10
assert (env.steps[:3] == 0).all() and (env.steps[3:] == 61).all()
assert (sim.qvel[:3] == 0).all() and (env.last_action[:3] == 0).all()
assert (sim.qpos[3:] - before[3:]).abs().max() < 0.2  # the others just carried on
assert (action == 1).all()  # the caller's tensor is untouched
print("PASS falls, timeouts and resets")

# 6. With zero action (hold the home pose) the robot should simply stand
env.reset(torch.arange(N, device=DEVICE))
falls = 0
for _ in range(500):
    falls += env.step(zero)[2].sum().item()
assert falls == 0
print(f"PASS standing for 10 s without falling (height {sim.qpos[:, 2].mean():.3f} m)")
print("All tests passed.")
