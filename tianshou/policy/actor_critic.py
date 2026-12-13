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
            v = self.target_q(returns.obs_next, returns.mask_next)
            target = bootstrap(returns.reward, returns.discount, v)
        q = self.values(self.critics, x, a)
        td = q - target
        stats = self.update_critic(batch, x, returns.obs_next, q, td)
        self.updates += 1
        return stats, td.detach().abs().amax(0)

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
        z, state = _forward(self.actor, obs, state)
        a = z.tanh()
        if self.training and self.exploration_noise:
            a = (a + self.exploration_noise * torch.randn_like(a)).clamp(-1, 1)
        return a, state

    def target_q(self, y: Input, valid: Tensor | None) -> Tensor:
        assert self.actor_old is not None
        action = _forward(self.actor_old, y)[0].tanh()
        return self.values(self.critics_old, y, action)[0]

    def actor_loss(self, x: Input, a: Tensor, valid: Tensor | None) -> Tensor:
        action = _forward(self.actor, x)[0].tanh()
        return -_forward(self.critics[0], x, action=action)[0].mean()

    def update_actor(self, x: Input, a: Tensor, valid: Tensor | None) -> dict[str, float]:
        return {"actor": optimize(self.actor_optim, self.actor_loss(x, a, valid))}


class _DDPGFields(_ACFields, total=False):
    exploration_noise: float | None


class _DDPGArgs(_DDPGFields, closed=True): ...


class _TD3Args(_DDPGFields, total=False, closed=True):
    policy_noise: float
    noise_clip: float
    update_actor_freq: int


class TD3Policy(DDPGPolicy):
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
    """A fixed entropy coefficient, or a learnable one initialized at alpha."""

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
        return self._alpha if self.target_entropy is None else self.log_alpha.detach().exp()

    def draw(
        self, x: Input, state: State = None, *, candidates: int | None = None
    ) -> tuple[Tensor, Tensor, State]:
        params, state = _forward(self.actor, x, state)
        if candidates is not None:
            params = params[:, None].expand(-1, candidates, -1)
        dist = normal(params)
        raw = dist.rsample()
        a = raw.tanh()
        logp = dist.log_prob(raw).sum(-1) - tanh_log_det(raw, a)
        return a, logp, state

    def act(self, obs: Input, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        if self.training:
            a, _, state = self.draw(obs, state)
            return a, state
        params, state = _forward(self.actor, obs, state)
        return params.chunk(2, -1)[0].tanh(), state

    def policy_terms(
        self, nets: Iterable[nn.Module], x: Input, valid: Tensor | None, mode: str
    ) -> tuple[Tensor, Tensor]:
        a, logp, _ = self.draw(x)
        q = self.values(nets, x, a)
        return (q.mean(0) if mode == "mean" else q.amin(0)), logp

    def soft_value(self, nets: Iterable[nn.Module], x: Input, valid: Tensor | None) -> Tensor:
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
        return self.soft_value(self.critics_old, y, valid)

    def actor_loss(self, q: Tensor, logp: Tensor) -> Tensor:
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
        q, logp = self.policy_terms(self.critics, x, valid, self.actor_mode)
        stats = {"actor": optimize(self.actor_optim, self.actor_loss(q, logp))}
        if self.target_entropy is not None:
            stats.update(self._tune_after_actor(x, logp))
        return stats


class REDQPolicy(SACPolicy):
    """Use update_per_step=20 in OffpolicyTrainer for the paper's UTD ratio."""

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
        ids = np.random.choice(len(self.critics_old), self.subset_size, replace=False)
        return self.soft_value((self.critics_old[i] for i in ids), y, valid)

    def _tune_after_actor(self, x: Input, logp: Tensor) -> dict[str, float]:
        return self._tune(self.log_alpha, logp)

    def optimize_batch(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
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
    q = torch.stack([_forward(net, x)[0] for net in nets]).amin(0).detach()
    logp = masked(_forward(actor, x)[0], valid).log_softmax(-1)
    prob = logp.exp()
    zero = prob == 0
    q = q.masked_fill(zero, 0)
    logp = logp.masked_fill(zero, 0)
    return (prob * q).sum(-1), (prob * logp).sum(-1)


class DiscreteSACPolicy(SACPolicy):
    def _tune_after_actor(self, x: Input, logp: Tensor) -> dict[str, float]:
        return self._tune(self.log_alpha.exp(), logp)

    def _entropy(self, params: Tensor, valid: Tensor | None) -> Tensor:
        return Categorical(logits=masked(params, valid)).entropy()

    def act(self, obs: Input, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        return _categorical_action(self.actor, obs, state, valid, self.training)

    def values(self, nets: Iterable[nn.Module], x: Input, a: Tensor) -> Tensor:
        return torch.stack([index(_forward(net, x)[0], a) for net in nets])

    def policy_terms(
        self, nets: Iterable[nn.Module], x: Input, valid: Tensor | None, mode: str
    ) -> tuple[Tensor, Tensor]:
        return _categorical_terms(self.actor, nets, x, valid)
