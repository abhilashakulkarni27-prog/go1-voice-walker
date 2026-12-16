"""Check that PPO really learns, on an easy task: swing up a pendulum and balance it.

Run with: uv run scripts/test_ppo_pendulum.py

Same physics and reward as Gymnasium's Pendulum-v1, for 4096 pendulums on the GPU.
The best possible score is about -150 per episode. Doing nothing useful is below -1000.
"""

import sys
import tempfile
import time
from pathlib import Path

import torch

from robot_dog_1.config import PPOConfig
from robot_dog_1.networks import ActorCritic
from robot_dog_1.ppo import PPO

DEVICE = "cuda:0"
EPISODE_STEPS = 200
PASS_SCORE = -200


class PendulumEnv:
    """angle = 0 is upright. The motor is too weak to lift it without swinging."""

    def __init__(self, num_envs):
        self.angle = torch.zeros(num_envs, device=DEVICE)
        self.speed = torch.zeros(num_envs, device=DEVICE)
        self.steps = torch.zeros(num_envs, device=DEVICE, dtype=torch.long)
        self.reset(torch.ones(num_envs, device=DEVICE, dtype=torch.bool))

    def reset(self, mask):
        """Restart the pendulums where `mask` is True, at a random angle and speed."""
        random = 2 * torch.rand(2, len(mask), device=DEVICE) - 1  # in [-1, 1]
        self.angle = torch.where(mask, random[0] * torch.pi, self.angle)
        self.speed = torch.where(mask, random[1], self.speed)
        self.steps = torch.where(mask, 0, self.steps)

    def get_obs(self):
        return torch.stack([self.angle.cos(), self.angle.sin(), self.speed], dim=1)

    def step(self, action):
        torque = 2 * action[:, 0].clamp(-1, 1)
        angle = (self.angle + torch.pi) % (2 * torch.pi) - torch.pi  # wrap to [-pi, pi]
        reward = -(angle**2 + 0.1 * self.speed**2 + 0.001 * torque**2)

        self.speed = (self.speed + (15 * self.angle.sin() + 3 * torque) * 0.05).clamp(-8, 8)
        self.angle = self.angle + self.speed * 0.05
        self.steps += 1

        timeout = self.steps >= EPISODE_STEPS
        fell = torch.zeros_like(timeout)  # a pendulum cannot fall
        self.reset(timeout)
        return self.get_obs(), reward, fell, timeout


def score(model):
    """Average reward of one full episode without exploration noise."""
    env = PendulumEnv(4096)
    total = torch.zeros(4096, device=DEVICE)
    for _ in range(EPISODE_STEPS):
        _, reward, _, _ = env.step(model.act_deterministic(env.get_obs()))
        total += reward
    return total.mean().item()


seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
torch.manual_seed(seed)
cfg = PPOConfig(obs_dim=3, act_dim=1)
env = PendulumEnv(cfg.num_envs)
env.steps = torch.randint(0, EPISODE_STEPS, (cfg.num_envs,), device=DEVICE)  # spread out the resets
model = ActorCritic(cfg.obs_dim, cfg.act_dim, cfg.init_std).to(DEVICE)
ppo = PPO(model, cfg)

start_score = score(model)
print(f"score before training: {start_score:.0f}")
print("iter   score  reward      kl    clip  entropy  expl_var     std        lr  value_loss")
start = time.time()
for i in range(1, 151):
    ppo.collect(env)
    if i in (1, 100):
        # Before any update, evaluate() must give back the log_probs from the rollout.
        # If not, the ratio would be wrong from the start.
        b = ppo.buffer
        log_prob, _, value = model.evaluate(b.obs.flatten(0, 1), b.actions.flatten(0, 1))
        torch.testing.assert_close(log_prob.detach(), b.log_probs.flatten(), rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(value.detach(), b.values.flatten(), rtol=1e-3, atol=1e-2)
    logs = ppo.update()
    if i == 1 or i % 15 == 0:
        print(
            f"{i:4d} {score(model):7.0f} {logs['mean_reward']:7.2f} {logs['approx_kl']:7.4f} "
            f"{logs['clip_fraction']:7.3f} {logs['entropy']:8.2f} {logs['explained_variance']:9.3f} "
            f"{logs['mean_std']:7.3f} {logs['lr']:9.1e} {logs['value_loss']:11.2f}"
        )
seconds = time.time() - start
end_score = score(model)
print(f"score after training: {end_score:.0f}  ({seconds:.0f} s)")
assert end_score > PASS_SCORE, f"PPO did not solve the task (needs more than {PASS_SCORE})"
print("PASS PPO learned the task")

# A checkpoint must bring back the same policy, including the observation mean and std
mean_before = model.normalizer.mean.clone()
other = ActorCritic(cfg.obs_dim, cfg.act_dim).to(DEVICE)
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "model.pt"
    torch.save(model.get_weights(), path)
    other.load_weights(torch.load(path, map_location=DEVICE))
obs = env.get_obs()
assert torch.equal(other.act_deterministic(obs), model.act_deterministic(obs))
assert model.normalizer.count > 0
score(model)
assert torch.equal(model.normalizer.mean, mean_before)  # testing does not change it
print("PASS checkpoint restores the policy, and testing leaves mean/std frozen")
