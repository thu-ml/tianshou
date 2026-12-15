"""Off-policy actor-critic algorithms for continuous and discrete actions."""

import math
from collections.abc import Iterable
from copy import deepcopy
from typing import Literal, Unpack

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical, Independent
from torch.optim import Adam

from .._types import Array, Columns, Input, OptimizerFactory, State
from ..data import ReplayBuffer
from ..utils.net.common import features, optimize
from .base import (
    _forward,
    _stateless,
    index,
    mask,
    masked,
    normal,
    soft_update,
    tanh_entropy,
    tanh_log_det,
    weighted,
)
from .returns import NStepArgs, NStepFields, NStepPolicy, NStepReturn, bootstrap


class _ACFields(NStepFields, total=False):
    tau: float
    gamma: float
    optim: OptimizerFactory
    actor_optim: OptimizerFactory
    critic_optim: OptimizerFactory


class _ACArgs(_ACFields, closed=True): ...


class _ActorCritic(NStepPolicy):
    """Share the critic update and target networks across actor-critic methods."""

    delay = 1
    use_actor_target = True
    critic_count: int | None = 2
    critic_coef = 1.0

    def __init__(
        self,
        actor: nn.Module,
        critics: Iterable[nn.Module],
        *,
        tau: float = 0.005,
        gamma: float = 0.99,
        optim: OptimizerFactory = Adam,
        actor_optim: OptimizerFactory | None = None,
        critic_optim: OptimizerFactory | None = None,
        **opts: Unpack[NStepArgs],
    ) -> None:
        super().__init__(gamma=gamma, **opts)
        self.actor = actor
        self.critics = nn.ModuleList(critics)
        n = len(self.critics)
        if self.critic_count is not None and n != self.critic_count:
            raise ValueError(f"expected {self.critic_count} critics")
        if not n or len(set(self.critics)) != n or not 0 <= tau <= 1:
            raise ValueError("expected distinct critics and tau in [0, 1]")
        self.critics_old = self._target(self.critics)
        self.actor_old = self._target(actor) if self.use_actor_target else None
        self.actor_optim = (actor_optim or optim)(actor.parameters())
        self.critic_optim = (critic_optim or optim)(self.critics.parameters())
        self.tau, self.updates = tau, 0

    def values(self, nets: Iterable[nn.Module], x: Input, a: Tensor) -> Tensor:
        return torch.stack([_forward(net, x, action=a)[0].squeeze(-1) for net in nets])

    def target_q(self, y: Input, valid: Tensor | None) -> Tensor:
        raise NotImplementedError

    def update_actor(self, x: Input, a: Tensor, valid: Tensor | None) -> dict[str, float]:
        raise NotImplementedError

    def update_critic(
        self, batch: Columns, x: Input, y: Input, q: Tensor, td: Tensor
    ) -> dict[str, float]:
        loss = self.critic_coef * len(self.critics) * weighted(td.square(), batch.get("weight"))
        return {"critic": optimize(self.critic_optim, loss)}

    def _step_critic(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        a = batch["act"]
        with torch.no_grad():
            v_B = self.target_q(returns.obs_next, returns.mask_next)
            target_B = bootstrap(returns.reward, returns.discount, v_B)
        # All C critics share one target per batch row.
        q_CB = self.values(self.critics, x, a)
        td_CB = q_CB - target_B
        stats = self.update_critic(batch, x, returns.obs_next, q_CB, td_CB)
        self.updates += 1
        return stats, td_CB.detach().abs().amax(0)

    def _sync_targets(self) -> None:
        soft_update(self.critics_old, self.critics, self.tau)
        if self.actor_old is not None:
            soft_update(self.actor_old, self.actor, self.tau)

    def optimize_batch(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        stats, priority = self._step_critic(batch, x, returns)
        if self.updates % self.delay == 0:
            stats.update(self.update_actor(x, batch["act"], mask(batch.get("info", {}))))
            self._sync_targets()
        return stats, priority


class DDPGPolicy(_ActorCritic):
    """Train a deterministic continuous actor with one Q-network.

    Args:
        actor: Predicts one pre-tanh value per action coordinate.
        critics: A one-element sequence. The critic accepts ``action=`` and
            returns one Q-value per row.
        exploration_noise: Standard deviation of Gaussian noise in normalized
            action units during training. None disables noise.
        **opts: Shared actor-critic and n-step options.
    """

    critic_count = 1

    def __init__(
        self,
        actor: nn.Module,
        critics: Iterable[nn.Module],
        *,
        exploration_noise: float | None = 0.1,
        **opts: Unpack[_ACArgs],
    ) -> None:
        super().__init__(actor, critics, **opts)
        if exploration_noise is not None and not 0 <= exploration_noise < math.inf:
            raise ValueError("invalid exploration noise")
        self.exploration_noise = exploration_noise

    def act(self, obs: Input, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        """Squash the actor output and add clipped exploration during training."""
        z, state = _forward(self.actor, obs, state)
        a = z.tanh()
        if self.training and self.exploration_noise:
            a = (a + self.exploration_noise * torch.randn_like(a)).clamp(-1, 1)
        return a, state

    def target_q(self, y: Input, valid: Tensor | None) -> Tensor:
        """Evaluate the target actor's action with the target critic."""
        assert self.actor_old is not None
        action = _forward(self.actor_old, y)[0].tanh()
        return self.values(self.critics_old, y, action)[0]

    def actor_loss(self, x: Input, a: Tensor, valid: Tensor | None) -> Tensor:
        """Maximize the first critic's mean value at the actor's actions."""
        action = _forward(self.actor, x)[0].tanh()
        return -_forward(self.critics[0], x, action=action)[0].mean()

    def update_actor(self, x: Input, a: Tensor, valid: Tensor | None) -> dict[str, float]:
        """Take one deterministic policy gradient step."""
        return {"actor": optimize(self.actor_optim, self.actor_loss(x, a, valid))}


class _DDPGFields(_ACFields, total=False):
    exploration_noise: float | None


class _DDPGArgs(_DDPGFields, closed=True): ...


class _TD3Args(_DDPGFields, total=False, closed=True):
    policy_noise: float
    noise_clip: float
    update_actor_freq: int


class TD3Policy(DDPGPolicy):
    """Train twin critics with target policy smoothing and delayed actor updates.

    Args:
        actor: Deterministic actor as in DDPG.
        critics: Two distinct action-conditioned Q-networks.
        policy_noise: Standard deviation of noise added to the target action.
        noise_clip: Bound on the magnitude of the noise per coordinate.
        update_actor_freq: Critic steps per actor and target update.
        **opts: DDPG exploration, actor-critic and n-step options.
    """

    critic_count = 2

    def __init__(
        self,
        actor: nn.Module,
        critics: Iterable[nn.Module],
        *,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        update_actor_freq: int = 2,
        **opts: Unpack[_DDPGArgs],
    ) -> None:
        super().__init__(actor, critics, **opts)
        if not (0 <= policy_noise < math.inf and 0 <= noise_clip < math.inf):
            raise ValueError("invalid target policy noise")
        if type(update_actor_freq) is not int or update_actor_freq < 1:
            raise ValueError("update_actor_freq must be a positive integer")
        self.policy_noise, self.noise_clip, self.delay = policy_noise, noise_clip, update_actor_freq

    def target_q(self, y: Input, valid: Tensor | None) -> Tensor:
        """Use the smaller target Q-value at a smoothed action."""
        assert self.actor_old is not None
        a = _forward(self.actor_old, y)[0].tanh()
        if self.policy_noise and self.noise_clip:
            noise = (self.policy_noise * torch.randn_like(a)).clamp(
                -self.noise_clip, self.noise_clip
            )
            a = (a + noise).clamp(-1, 1)
        return self.values(self.critics_old, y, a).amin(0)


class _SACArgs(_ACFields, total=False, closed=True):
    alpha: float
    target_entropy: float | None
    alpha_lr: float


class SACPolicy(_ActorCritic):
    """Optimize a tanh-squashed Gaussian actor and two soft Q-functions.

    Args:
        actor: Predicts means followed by log standard deviations.
        critics: Two distinct networks accepting ``action=`` and returning
            a scalar Q-value for each observation and action.
        alpha: Entropy coefficient, or its positive initial value when tuning.
        target_entropy: Set a target in nats to learn ``alpha``. Omit for fixed temperature.
        alpha_lr: Learning rate for the log temperature.
        **opts: Shared actor-critic and n-step options.
    """

    use_actor_target = False
    critic_coef = 0.5
    _soft_backup = True
    actor_mode = "min"
    target_mode = "min"

    def __init__(
        self,
        actor: nn.Module,
        critics: Iterable[nn.Module],
        *,
        alpha: float = 0.2,
        target_entropy: float | None = None,
        alpha_lr: float = 3e-4,
        **opts: Unpack[_ACArgs],
    ) -> None:
        super().__init__(actor, critics, **opts)
        if not 0 <= alpha < math.inf:
            raise ValueError("alpha must be finite and nonnegative")
        self._alpha, self.target_entropy = alpha, target_entropy
        if target_entropy is not None:
            if not alpha or not math.isfinite(target_entropy) or not 0 < alpha_lr < math.inf:
                raise ValueError(
                    "automatic temperature needs positive alpha and learning rate, and finite target entropy"
                )
            self.log_alpha = nn.Parameter(torch.tensor(math.log(alpha), device=self.device))
            self.alpha_optim = Adam([self.log_alpha], lr=alpha_lr)

    @property
    def alpha(self) -> float | Tensor:
        """Current entropy coefficient, detached from the temperature update."""
        return self._alpha if self.target_entropy is None else self.log_alpha.detach().exp()

    def draw(
        self, x: Input, state: State = None, *, candidates: int | None = None
    ) -> tuple[Tensor, Tensor, State]:
        """Sample normalized actions and return their log densities and the next memory."""
        params, state = _forward(self.actor, x, state)
        if candidates is not None:
            params = params[:, None].expand(-1, candidates, -1)
        dist = normal(params)
        raw = dist.rsample()
        a = raw.tanh()
        logp = dist.log_prob(raw).sum(-1) - tanh_log_det(raw, a)
        return a, logp, state

    def act(self, obs: Input, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        """Sample during training and apply tanh to the Gaussian mean during evaluation."""
        if self.training:
            a, _, state = self.draw(obs, state)
            return a, state
        params, state = _forward(self.actor, obs, state)
        return params.chunk(2, -1)[0].tanh(), state

    def policy_terms(
        self, nets: Iterable[nn.Module], x: Input, valid: Tensor | None, mode: str
    ) -> tuple[Tensor, Tensor]:
        """Return the aggregated Q-value and log density of a fresh action per row."""
        act_BA, logp_B, _ = self.draw(x)
        q_CB = self.values(nets, x, act_BA)
        return (q_CB.mean(0) if mode == "mean" else q_CB.amin(0)), logp_B

    def soft_value(self, nets: Iterable[nn.Module], x: Input, valid: Tensor | None) -> Tensor:
        """Include the entropy bonus when using a soft Bellman backup."""
        q, logp = self.policy_terms(nets, x, valid, self.target_mode)
        return q - self.alpha * logp if self._soft_backup else q

    def _entropy(self, params: Tensor, valid: Tensor | None) -> Tensor:
        return tanh_entropy(Independent(normal(params), 1))

    @torch.no_grad()
    def _add_intermediate_rewards(
        self,
        reward: Tensor,
        batch: Columns,
        buffer: ReplayBuffer,
        ids: Array,
        extra: Array,
        preview: bool,
    ) -> None:
        if not self._soft_backup or not self._alpha or not self.gamma:
            return
        j, rows = np.nonzero(extra.T >= 0)
        if not len(rows):
            return
        data = buffer.read(extra[rows, j], ("obs", "info"))
        goal = batch["obs"]["desired_goal"][rows] if self.her else None
        if goal is not None:
            data.obs["desired_goal"] = goal
        x = features(data.obs, reward.device)
        if not _stateless(self.actor):
            # Start at the anchor's history and append only the decisions preceding this one.
            prefix = np.where(np.arange(extra.shape[1]) < j[:, None], extra[rows], -1)
            x, _ = self.inputs(buffer, batch, ids[rows], x, prefix, goal=goal)
        actor = deepcopy(self.actor) if preview else self.actor
        entropy = self._entropy(_forward(actor, x)[0], mask(data.get("info", {})))
        bonus = reward.new_tensor(self.gamma ** (j + 1)) * self.alpha * entropy
        reward.index_add_(0, torch.as_tensor(rows, device=reward.device), bonus.to(reward))

    def target_q(self, y: Input, valid: Tensor | None) -> Tensor:
        """Evaluate the current policy with the target critics."""
        return self.soft_value(self.critics_old, y, valid)

    def actor_loss(self, q: Tensor, logp: Tensor) -> Tensor:
        """Compute the entropy-regularized actor objective.

        Args:
            q: One aggregated action value per row.
            logp: Matching log densities. Discrete SAC averages both arguments
                under the current action probabilities.

        Returns:
            A scalar loss. Override it to customize the actor step while
            leaving temperature tuning to the policy.
        """
        return (self.alpha * logp - q).mean()

    def _tune(self, coefficient: Tensor, logp: Tensor) -> dict[str, float]:
        assert self.target_entropy is not None
        dual = -coefficient * (logp.detach().mean() + self.target_entropy)
        return {"alpha_loss": optimize(self.alpha_optim, dual), "alpha": float(self.alpha)}

    def _tune_after_actor(self, x: Input, logp: Tensor) -> dict[str, float]:
        # SAC Algorithm 1 and softlearning evaluate the updated policy.
        with torch.no_grad():
            _, logp, _ = self.draw(x)
        return self._tune(self.log_alpha.exp(), logp)

    def update_actor(self, x: Input, a: Tensor, valid: Tensor | None) -> dict[str, float]:
        """Optimize the actor and update the optional temperature."""
        q, logp = self.policy_terms(self.critics, x, valid, self.actor_mode)
        stats = {"actor": optimize(self.actor_optim, self.actor_loss(q, logp))}
        if self.target_entropy is not None:
            stats.update(self._tune_after_actor(x, logp))
        return stats


class REDQPolicy(SACPolicy):
    """Fit an ensemble with a fresh random subset of target critics per update.

    The actor uses the mean over the full ensemble. Set ``update_per_step``
    on the trainer to control the number of critic updates per environment step.

    Args:
        actor: Gaussian actor as in SAC.
        critics: Ensemble of distinct action-conditioned networks.
        subset_size: Number of target critics drawn without replacement.
        actor_delay: Critic updates per actor update. Targets follow every critic step.
        target_mode: Use the minimum over the subset, or the mean as a variant.
        **opts: SAC temperature, actor-critic and n-step options.
    """

    actor_mode = "mean"
    critic_count = None
    critic_coef = 1.0

    def __init__(
        self,
        actor: nn.Module,
        critics: Iterable[nn.Module],
        *,
        subset_size: int = 2,
        actor_delay: int = 20,
        target_mode: Literal["min", "mean"] = "min",
        **opts: Unpack[_SACArgs],
    ) -> None:
        super().__init__(actor, critics, **opts)
        if type(subset_size) is not int or not 1 <= subset_size <= len(self.critics):
            raise ValueError("invalid REDQ subset size")
        if type(actor_delay) is not int or actor_delay < 1 or target_mode not in ("min", "mean"):
            raise ValueError("invalid actor delay or target mode")
        self.subset_size, self.delay, self.target_mode = subset_size, actor_delay, target_mode

    def target_q(self, y: Input, valid: Tensor | None) -> Tensor:
        """Form the soft value from a random subset of the target critics."""
        ids = np.random.choice(len(self.critics_old), self.subset_size, replace=False)
        return self.soft_value((self.critics_old[i] for i in ids), y, valid)

    def _tune_after_actor(self, x: Input, logp: Tensor) -> dict[str, float]:
        return self._tune(self.log_alpha, logp)

    def optimize_batch(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        """Update all critics and their targets before any scheduled actor step."""
        stats, priority = self._step_critic(batch, x, returns)
        self._sync_targets()
        if self.updates % self.delay == 0:
            stats.update(self.update_actor(x, batch["act"], mask(batch.get("info", {}))))
        return stats, priority


def _categorical_action(
    actor: nn.Module, obs: Input, state: State, valid: Tensor | None, sample: bool
) -> tuple[Tensor, State]:
    logits, state = _forward(actor, obs, state)
    logits = masked(logits, valid)
    return (Categorical(logits=logits).sample() if sample else logits.argmax(-1)), state


def _categorical_terms(
    actor: nn.Module, nets: Iterable[nn.Module], x: Input, valid: Tensor | None
) -> tuple[Tensor, Tensor]:
    q_BA = torch.stack([_forward(net, x)[0] for net in nets]).amin(0).detach()
    logp_BA = masked(_forward(actor, x)[0], valid).log_softmax(-1)
    prob_BA = logp_BA.exp()
    zero_BA = prob_BA == 0
    q_BA = q_BA.masked_fill(zero_BA, 0)
    logp_BA = logp_BA.masked_fill(zero_BA, 0)
    return (prob_BA * q_BA).sum(-1), (prob_BA * logp_BA).sum(-1)


class DiscreteSACPolicy(SACPolicy):
    """Compute SAC expectations by summing over legal actions.

    Args:
        actor: Predicts one logit per action.
        critics: Two distinct networks, each predicting one Q-value per action.
        alpha: Fixed temperature or initial value when tuning.
        target_entropy: Desired categorical entropy in nats, or None to fix ``alpha``.
        alpha_lr: Learning rate for the log temperature.
        **opts: Shared actor-critic and n-step options.
    """

    def _tune_after_actor(self, x: Input, logp: Tensor) -> dict[str, float]:
        return self._tune(self.log_alpha.exp(), logp)

    def _entropy(self, params: Tensor, valid: Tensor | None) -> Tensor:
        return Categorical(logits=masked(params, valid)).entropy()

    def act(self, obs: Input, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        """Sample a legal action in training and pick the most likely one in evaluation."""
        return _categorical_action(self.actor, obs, state, valid, self.training)

    def values(self, nets: Iterable[nn.Module], x: Input, a: Tensor) -> Tensor:
        """Select each critic's scalar value at the recorded action."""
        return torch.stack([index(_forward(net, x)[0], a) for net in nets])

    def policy_terms(
        self, nets: Iterable[nn.Module], x: Input, valid: Tensor | None, mode: str
    ) -> tuple[Tensor, Tensor]:
        """Sum the minimum Q-value and the log probability under the masked policy."""
        return _categorical_terms(self.actor, nets, x, valid)
