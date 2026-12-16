"""Check the maths in ppo.py with small examples. Run with: uv run scripts/test_ppo.py"""

import torch

from robot_dog_1.config import PPOConfig
from robot_dog_1.networks import ActorCritic, ObsNormalizer
from robot_dog_1.ppo import PPO, RolloutBuffer

DEVICE = "cuda:0"
torch.manual_seed(0)


# 1. GAE by hand, with gamma = lambda = 0.5 to keep the numbers simple.
# All four robots get reward 1 each step, V = 1, 2, 3, and V = 4 after the rollout.
#   robot 0: no episode end
#       d2 = 1 + 0.5*4 - 3 = 0      A2 = 0
#       d1 = 1 + 0.5*3 - 2 = 0.5    A1 = 0.5 + 0.25*0   = 0.5
#       d0 = 1 + 0.5*2 - 1 = 1      A0 = 1   + 0.25*0.5 = 1.125
#   robot 1: falls at step 1, so nothing after it counts
#       d1 = 1 - 2 = -1             A1 = -1,  A0 = 1 + 0.25*(-1) = 0.75
#   robot 2: times out at step 1, so its reward becomes 1 + 0.5*V = 1 + 0.5*2 = 2
#       d1 = 2 - 2 = 0              A1 = 0,   A0 = 1 + 0.25*0 = 1
#   robot 3: falls and times out at step 1, which counts as a fall (same as robot 1)
buffer = RolloutBuffer(T=3, N=4, obs_dim=1, act_dim=1, device=DEVICE)
for t in range(3):
    fell = torch.tensor([False, t == 1, False, t == 1], device=DEVICE)
    timeout = torch.tensor([False, False, t == 1, t == 1], device=DEVICE)
    zeros = torch.zeros(4, 1, device=DEVICE)
    ones = torch.ones(4, device=DEVICE)
    buffer.add(zeros, zeros, 0 * ones, (t + 1) * ones, ones, fell, timeout)
buffer.compute_gae(last_value=4 * ones, gamma=0.5, lam=0.5)

expected = torch.tensor(
    [[1.125, 0.75, 1.0, 0.75], [0.5, -1.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0]], device=DEVICE
)
values = torch.tensor([[1.0], [2.0], [3.0]], device=DEVICE)
torch.testing.assert_close(buffer.advantages, expected)
torch.testing.assert_close(buffer.returns, expected + values)
assert (buffer.rewards == 1).all()  # the stored rewards are untouched
print("PASS GAE, falls and timeouts match the hand calculation")


# 2. Minibatches contain every sample exactly once, and the columns stay together
buffer = RolloutBuffer(T=24, N=4096, obs_dim=1, act_dim=1, device=DEVICE)
ids = torch.arange(24 * 4096, device=DEVICE, dtype=torch.float32).view(24, 4096)
buffer.obs[..., 0] = buffer.actions[..., 0] = ids
buffer.log_probs = buffer.advantages = buffer.returns = ids
batches = list(buffer.minibatches(4))
assert [len(b[0]) for b in batches] == [24576] * 4
for obs, actions, log_probs, advantages, returns in batches:
    for x in (actions[:, 0], log_probs, advantages, returns):
        assert torch.equal(obs[:, 0], x)
seen = torch.cat([b[0][:, 0] for b in batches])
assert torch.equal(seen.sort().values, ids.flatten())
print("PASS minibatches")


# 3. Batch-by-batch statistics equal the statistics of all the data at once
data = torch.randn(10, 1000, 5, device=DEVICE) * 8 + torch.arange(10, device=DEVICE).view(10, 1, 1)
norm = ObsNormalizer(5).to(DEVICE)
for batch in data:
    norm.update(batch)
var, mean = torch.var_mean(data.flatten(0, 1), dim=0, correction=0)
torch.testing.assert_close(norm.mean, mean, rtol=1e-4, atol=1e-4)
torch.testing.assert_close(norm.var, var, rtol=1e-4, atol=1e-4)
print("PASS observation mean and std")


# 4. Adaptive learning rate, starting from 1e-3 with target KL 0.01
ppo = PPO(ActorCritic().to(DEVICE), PPOConfig(num_envs=2))
for kl, expected_lr in [(0.03, 1e-3 / 1.5), (0.025, 1e-3 / 1.5**2), (0.012, 1e-3 / 1.5**2), (0.003, 1e-3 / 1.5)]:
    ppo.adapt_lr(kl)
    assert abs(ppo.lr - expected_lr) < 1e-12
    assert ppo.optimizer.param_groups[0]["lr"] == ppo.lr
for kl, limit in [(1.0, 1e-5), (0.0, 1e-2)]:
    for _ in range(50):
        ppo.adapt_lr(kl)
    assert ppo.lr == limit
print("PASS adaptive learning rate")

print("All tests passed.")
