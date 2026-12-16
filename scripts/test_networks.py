"""Check networks.py on the GPU. Run with: uv run scripts/test_networks.py"""

import math
import tempfile
from pathlib import Path

import torch

from robot_dog_1.networks import ActorCritic

N = 4096
DEVICE = "cuda:0"

torch.manual_seed(0)
model = ActorCritic().to(DEVICE)
obs = torch.randn(N, 48, device=DEVICE)

# Give each joint a different std, so a mix-up between joints would be caught.
with torch.no_grad():
    model.actor.log_std.copy_(torch.linspace(-1.0, 0.5, 12))

# 1. Shapes
action, log_prob, value = model.act(obs)
new_log_prob, entropy, new_value = model.evaluate(obs, action)
mean = model.act_deterministic(obs)
assert action.shape == mean.shape == (N, 12)
for x in (log_prob, value, new_log_prob, entropy, new_value):
    assert x.shape == (N,)
assert action.device == torch.device(DEVICE)
print("PASS shapes")

# 2. log N(a; mu, std) = -(a - mu)^2 / (2 std^2) - log(std) - log(2 pi) / 2, summed over joints
std = model.actor.std().detach()
manual = -((action - mean) ** 2) / (2 * std**2) - std.log() - 0.5 * math.log(2 * math.pi)
manual = manual.sum(-1)
torch.testing.assert_close(log_prob, manual, rtol=1e-5, atol=1e-4)
torch.testing.assert_close(new_log_prob, manual, rtol=1e-5, atol=1e-4)
print("PASS log_prob matches the Gaussian formula")

# 3. Entropy per joint = log(2 pi e) / 2 + log(std), summed over joints
manual_entropy = (0.5 * math.log(2 * math.pi * math.e) + std.log()).sum()
torch.testing.assert_close(entropy, manual_entropy.expand(N), rtol=1e-5, atol=1e-4)
print("PASS entropy matches the formula")

# 4. act() builds no gradients. evaluate() must reach every parameter.
assert not (action.requires_grad or log_prob.requires_grad or value.requires_grad)
(new_log_prob.mean() + entropy.mean() + new_value.mean()).backward()
for name, p in model.named_parameters():
    assert p.grad is not None and p.grad.abs().sum() > 0, f"no gradient for {name}"
print("PASS gradients")

# 5. Save to disk, then load into a new model that starts with different weights
other = ActorCritic().to(DEVICE)
assert not torch.equal(other.act_deterministic(obs), mean)
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "model.pt"
    torch.save(model.get_weights(), path)
    other.load_weights(torch.load(path, map_location=DEVICE))
for name, saved in model.get_weights().items():
    assert torch.equal(other.get_weights()[name], saved), f"{name} changed"
assert torch.equal(other.act_deterministic(obs), mean)
print("PASS save and load")

# 6. Initial values of a new model
fresh = ActorCritic().to(DEVICE)
assert torch.equal(fresh.actor.std(), torch.ones(12, device=DEVICE))
assert all((p == 0).all() for name, p in fresh.named_parameters() if name.endswith("bias"))
biggest = fresh.act_deterministic(obs).abs().max().item()
assert biggest < 0.2
print(f"PASS initial values (largest first mean action: {biggest:.3f})")

print(f"All tests passed. Parameters: {sum(p.numel() for p in model.parameters()):,}")
