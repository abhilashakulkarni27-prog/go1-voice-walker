"""Actor and critic networks for the Go1.

This file answers questions about the policy: which action, how likely is it,
how random is the policy, how good is this state? The PPO maths is in ppo.py.

Shapes: N = number of robots (or minibatch size), 48 observations, 12 joints.
"""

import math

import torch
import torch.nn as nn
from torch.distributions import Normal


def mlp(in_dim, out_dim, hidden=(512, 256, 128)):
    """Build in_dim -> 512 -> 256 -> 128 -> out_dim, with ELU between layers."""
    layers = []
    for size in hidden:
        layers += [nn.Linear(in_dim, size), nn.ELU()]
        in_dim = size
    layers.append(nn.Linear(in_dim, out_dim))  # no activation: output is any real number
    return nn.Sequential(*layers)


def init_weights(net, last_gain):
    """Orthogonal weights and zero biases. `last_gain` scales the output layer."""
    linears = [layer for layer in net if isinstance(layer, nn.Linear)]
    for layer in linears:
        # sqrt(2) is the usual gain for hidden layers with ReLU-like activations.
        gain = last_gain if layer is linears[-1] else math.sqrt(2)
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)


class Actor(nn.Module):
    """Policy pi(a|s): an independent Gaussian for each joint.

    The mean depends on the observation. The std does not: it is 12 learnable
    numbers shared by all states.
    """

    def __init__(self, obs_dim=48, act_dim=12, init_std=1.0):
        super().__init__()
        self.net = mlp(obs_dim, act_dim)
        # Small gain: the first means are near 0, so the robot starts near its home pose.
        init_weights(self.net, last_gain=0.01)
        # We learn log(std) because exp(log_std) is always positive.
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_std)))

    def forward(self, obs):
        """obs [N, 48] -> mean action [N, 12]."""
        return self.net(obs)

    def std(self):
        """Standard deviation of each joint [12]."""
        return self.log_std.exp()

    def distribution(self, obs):
        """The Gaussian policy for these observations."""
        return Normal(self(obs), self.std())


class Critic(nn.Module):
    """Value function V(s): the expected discounted return from this state."""

    def __init__(self, obs_dim=48):
        super().__init__()
        self.net = mlp(obs_dim, 1)
        init_weights(self.net, last_gain=1.0)

    def forward(self, obs):
        """obs [N, 48] -> value [N]."""
        return self.net(obs).squeeze(-1)  # [N, 1] -> [N]


class ObsNormalizer(nn.Module):
    """Rescales each observation to mean 0 and std 1, using running statistics.

    The statistics change only when update() is called. ppo.py does that during
    training, so they stay frozen when you test a policy.
    """

    def __init__(self, obs_dim=48, min_std=0.01):
        super().__init__()
        self.min_std = min_std
        # Buffers are saved in checkpoints but are not trained by the optimizer.
        self.register_buffer("mean", torch.zeros(obs_dim))
        self.register_buffer("var", torch.ones(obs_dim))
        self.register_buffer("count", torch.tensor(0))  # samples seen so far

    def forward(self, obs):
        # An input that barely changes has std near 0, and dividing by that would
        # blow up tiny changes. So we never divide by less than min_std.
        std = self.var.sqrt().clamp(min=self.min_std)
        return (obs - self.mean) / std

    @torch.no_grad()
    def update(self, obs):
        """Merge a batch of raw observations [..., obs_dim] into the statistics."""
        obs = obs.reshape(-1, obs.shape[-1])
        batch_var, batch_mean = torch.var_mean(obs, dim=0, correction=0)
        self.count += obs.shape[0]
        w = obs.shape[0] / self.count  # share of all samples that are in this batch
        delta = batch_mean - self.mean
        self.mean += w * delta
        # Average the two variances, plus a term for the gap between the two means.
        self.var.copy_((1 - w) * self.var + w * batch_var + w * (1 - w) * delta**2)


class ActorCritic(nn.Module):
    """The actor and the critic together. They share no layers.

    Pass raw observations to every method: they are normalized in here.
    """

    def __init__(self, obs_dim=48, act_dim=12, init_std=1.0):
        super().__init__()
        self.normalizer = ObsNormalizer(obs_dim)
        self.actor = Actor(obs_dim, act_dim, init_std)
        self.critic = Critic(obs_dim)

    @torch.no_grad()
    def act(self, obs):
        """Rollout: sample actions. Returns action [N, 12], log_prob [N], value [N]."""
        obs = self.normalizer(obs)
        dist = self.actor.distribution(obs)
        action = dist.sample()
        # Joints are independent, so the joint probability is a product,
        # and the log probability is a sum over the 12 joints.
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob, self.critic(obs)

    def evaluate(self, obs, actions):
        """PPO update: score old actions with the current policy, keeping gradients.

        Returns log_prob [N], entropy [N], value [N].
        """
        obs = self.normalizer(obs)
        dist = self.actor.distribution(obs)
        log_prob = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().sum(-1)
        return log_prob, entropy, self.critic(obs)

    @torch.no_grad()
    def act_deterministic(self, obs):
        """Testing: the mean action [N, 12], with no random exploration."""
        return self.actor(self.normalizer(obs))

    @torch.no_grad()
    def value(self, obs):
        """V(s) [N] without choosing an action."""
        return self.critic(self.normalizer(obs))

    def get_weights(self):
        """All weights and the observation mean/std, for saving with torch.save().

        These are references to the live weights, not copies. Save them to disk
        (or copy.deepcopy them) if you need a snapshot while training continues.
        """
        return self.state_dict()

    def load_weights(self, weights):
        """Restore the values returned by get_weights()."""
        self.load_state_dict(weights)
