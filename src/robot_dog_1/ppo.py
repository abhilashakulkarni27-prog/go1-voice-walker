"""PPO: collect a rollout, compute advantages with GAE, update the networks.

Nothing here knows about the Go1. Any batched environment works if it has:

    env.get_obs()     -> obs [N, obs_dim]
    env.step(action)  -> obs [N, obs_dim], reward [N], fell [N], timeout [N]

`fell` and `timeout` are bool. The environment resets finished robots itself, so
for them the returned obs is the first one of the new episode. Each obs must be a
new tensor, not one the environment later changes in place.

Shapes: T = rollout steps, N = number of robots.
"""

import torch
import torch.nn as nn


class RolloutBuffer:
    """Everything that happened in one rollout: T steps of N robots."""

    def __init__(self, T, N, obs_dim, act_dim, device):
        self.T = T
        self.step = 0  # next row to fill
        self.obs = torch.zeros(T, N, obs_dim, device=device)
        self.actions = torch.zeros(T, N, act_dim, device=device)
        self.log_probs = torch.zeros(T, N, device=device)
        self.values = torch.zeros(T, N, device=device)
        self.rewards = torch.zeros(T, N, device=device)
        self.dones = torch.zeros(T, N, device=device)  # 1 if the episode ended
        self.timeouts = torch.zeros(T, N, device=device)  # 1 if it ended only by time
        # Filled in by compute_gae()
        self.advantages = torch.zeros(T, N, device=device)
        self.returns = torch.zeros(T, N, device=device)

    def add(self, obs, action, log_prob, value, reward, fell, timeout):
        """Store one step of all robots."""
        t = self.step
        self.obs[t] = obs
        self.actions[t] = action
        self.log_probs[t] = log_prob
        self.values[t] = value
        self.rewards[t] = reward
        self.dones[t] = (fell | timeout).float()
        # A robot that falls on its very last step did fall, so it gets no bootstrap.
        self.timeouts[t] = (timeout & ~fell).float()
        self.step += 1

    def compute_gae(self, last_value, gamma, lam):
        """Fill in advantages and returns. `last_value` is V of the state after step T."""
        # Timeout: the robot would have kept going, so add the future it lost.
        # The real next state is gone after the reset, so V(s_t) stands in for V(s_t+1).
        # self.rewards itself is not changed, so the logged reward stays honest.
        rewards = self.rewards + gamma * self.values * self.timeouts

        next_value = last_value
        next_advantage = torch.zeros_like(last_value)
        for t in reversed(range(self.T)):
            alive = 1.0 - self.dones[t]  # 0 cuts the link to the next episode
            # TD error: how much better this step went than the critic expected
            delta = rewards[t] + gamma * alive * next_value - self.values[t]
            # A_t = delta_t + (gamma * lambda) * A_t+1
            self.advantages[t] = delta + gamma * lam * alive * next_advantage
            next_value = self.values[t]
            next_advantage = self.advantages[t]

        # A = return - V, so return = A + V. This is the critic's target.
        self.returns = self.advantages + self.values

    def minibatches(self, num_minibatches):
        """Shuffle all T*N samples and yield them in `num_minibatches` parts."""
        data = (self.obs, self.actions, self.log_probs, self.advantages, self.returns)
        flat = [x.flatten(0, 1) for x in data]  # [T, N, ...] -> [T*N, ...]
        order = torch.randperm(flat[0].shape[0], device=self.obs.device)
        for idx in order.chunk(num_minibatches):
            yield [x[idx] for x in flat]


class PPO:
    """Trains an ActorCritic. Call collect(env) and then update(), again and again."""

    def __init__(self, actor_critic, config):
        self.model = actor_critic
        self.cfg = config
        self.lr = config.learning_rate
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        device = next(self.model.parameters()).device
        self.buffer = RolloutBuffer(
            config.rollout_steps, config.num_envs, config.obs_dim, config.act_dim, device
        )
        self.obs = None  # latest observation, kept because episodes span many rollouts

    @torch.no_grad()
    def collect(self, env):
        """Play T steps with the current policy, then compute the advantages."""
        if self.obs is None:
            self.obs = env.get_obs()

        self.buffer.step = 0  # overwrite the previous rollout
        for _ in range(self.cfg.rollout_steps):
            action, log_prob, value = self.model.act(self.obs)
            next_obs, reward, fell, timeout = env.step(action)
            self.buffer.add(self.obs, action, log_prob, value, reward, fell, timeout)
            self.obs = next_obs

        last_value = self.model.value(self.obs)
        self.buffer.compute_gae(last_value, self.cfg.gamma, self.cfg.gae_lambda)

    def update(self):
        """Train on the rollout. Returns a dict of numbers to log."""
        cfg = self.cfg
        totals = {"policy_loss": 0, "value_loss": 0, "entropy": 0, "approx_kl": 0, "clip_fraction": 0}
        num_updates = 0

        for _ in range(cfg.num_epochs):
            for obs, actions, old_log_probs, advantages, returns in self.buffer.minibatches(
                cfg.num_minibatches
            ):
                log_probs, entropy, values = self.model.evaluate(obs, actions)

                # ratio r = pi_new(a|s) / pi_old(a|s)
                log_ratio = log_probs - old_log_probs
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_fraction = ((ratio - 1).abs() > cfg.clip_eps).float().mean()

                # On the first minibatch the policy has not changed yet, so KL is 0
                # and says nothing about the learning rate.
                if cfg.adaptive_lr and num_updates > 0:
                    self.adapt_lr(approx_kl.item())

                # Clipped policy loss. The minus sign is there because the optimizer
                # minimizes and we want to maximize.
                adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                clipped_ratio = ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps)
                policy_loss = -torch.min(ratio * adv, clipped_ratio * adv).mean()

                value_loss = ((values - returns) ** 2).mean()
                entropy = entropy.mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                totals["policy_loss"] += policy_loss.detach()
                totals["value_loss"] += value_loss.detach()
                totals["entropy"] += entropy.detach()
                totals["approx_kl"] += approx_kl
                totals["clip_fraction"] += clip_fraction
                num_updates += 1

        # Only now change the observation mean/std. Doing it earlier would change the
        # networks' inputs, and the ratio would no longer compare the same states.
        if cfg.normalize_obs:
            self.model.normalizer.update(self.buffer.obs)

        logs = {name: (total / num_updates).item() for name, total in totals.items()}
        # 1 = the critic predicted the returns perfectly, 0 = no better than a constant
        errors = self.buffer.returns - self.buffer.values
        logs["explained_variance"] = (1 - errors.var() / (self.buffer.returns.var() + 1e-8)).item()
        logs["mean_std"] = self.model.actor.std().mean().item()
        logs["mean_reward"] = self.buffer.rewards.mean().item()  # per step
        logs["lr"] = self.lr
        return logs

    def adapt_lr(self, approx_kl):
        """Lower the learning rate if the policy moves too fast, raise it if too slowly."""
        cfg = self.cfg
        if approx_kl > 2 * cfg.target_kl:
            self.lr = max(self.lr / cfg.lr_factor, cfg.min_lr)
        elif approx_kl < cfg.target_kl / 2:
            self.lr = min(self.lr * cfg.lr_factor, cfg.max_lr)
        for group in self.optimizer.param_groups:
            group["lr"] = self.lr
