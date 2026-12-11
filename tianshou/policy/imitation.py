"""Imitation learning and offline variants of Q-learning and actor-critic methods."""

import math
from collections.abc import Callable, Iterable
from typing import Literal, Unpack

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical
from torch.nn import functional as F
from torch.optim import Adam

from .._types import Array, Columns, Input, OptimizerFactory, State
from ..data import Batch, ReplayBuffer
from ..utils.net import MLP
from ..utils.net.common import discrete_action, features, optimize
from .actor_critic import (
    SACPolicy,
    TD3Policy,
    _ACArgs,
    _ActorCritic,
    _categorical_action,
    _categorical_terms,
    _SACArgs,
    _TD3Args,
)
from .base import (
    BasePolicy,
    _forward,
    batch_size,
    index,
    mask,
    masked,
    split_state,
    states,
    weighted,
)
from .dqn import DQNPolicy, QRDQNPolicy, Quantiles, _DQNArgs, _QFields
from .returns import NStepFields, NStepReturn


def _action_mse(pred: Tensor, action: Tensor) -> Tensor:
    if pred.shape != action.shape:
        raise ValueError(
            f"expected actions of shape {tuple(pred.shape)}, got {tuple(action.shape)}"
        )
    return (pred - action.to(pred)).square().mean(-1)


class ImitationPolicy(BasePolicy):
    def __init__(
        self, model: nn.Module, *, continuous: bool = False, optim: OptimizerFactory = Adam
    ) -> None:
        super().__init__()
        self.model, self.continuous = model, continuous
        self.optim = optim(model.parameters())

    def act(self, obs: Input, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        out, state = _forward(self.model, obs, state)
        action = out.tanh() if self.continuous else masked(out, valid).argmax(-1)
        return action, state

    def learn(
        self,
        batch: Batch | Columns,
        *,
        buffer: ReplayBuffer | None = None,
        indices: Array | None = None,
    ) -> dict[str, float]:
        if not len(batch["act"]):
            raise ValueError("cannot learn from an empty batch")
        device = self.device
        if buffer is not None and indices is not None:
            indices = buffer._check_indices(indices, len(batch["act"]))
        x, _ = self.inputs(buffer, batch, indices)
        a = features(batch["act"], device)
        if self.continuous:
            loss = _action_mse(_forward(self.model, x)[0].tanh(), a)
        else:
            loss = F.cross_entropy(
                masked(_forward(self.model, x)[0], mask(batch.get("info", {}))),
                discrete_action(a),
                reduction="none",
            )
        return {"bc": optimize(self.optim, weighted(loss, batch.get("weight")))}


class TD3BCPolicy(TD3Policy):
    def __init__(
        self,
        actor: nn.Module,
        critics: Iterable[nn.Module],
        *,
        alpha: float = 2.5,
        **opts: Unpack[_TD3Args],
    ) -> None:
        super().__init__(actor, critics, **opts)
        if not 0 <= alpha < math.inf:
            raise ValueError("invalid TD3+BC coefficient")
        self.alpha = alpha

    def actor_loss(self, x: Input, a: Tensor, valid: Tensor | None) -> Tensor:
        pred = _forward(self.actor, x)[0].tanh()
        q = _forward(self.critics[0], x, action=pred)[0]
        scale = self.alpha / q.detach().abs().mean().clamp_min(1e-6)
        return _action_mse(pred, a).mean() - scale * q.mean()


class _BCQArgs(NStepFields, total=False, closed=True):
    tau: float
    gamma: float
    actor_optim: OptimizerFactory
    critic_optim: OptimizerFactory


class _DiscreteBCQArgs(_QFields, closed=True): ...


class CQLPolicy(SACPolicy):
    def __init__(
        self,
        actor: nn.Module,
        critics: Iterable[nn.Module],
        *,
        cql_weight: float = 1.0,
        temperature: float = 1.0,
        num_repeat_actions: int = 10,
        lagrange_threshold: float | None = None,
        cql_alpha_lr: float = 1e-4,
        alpha_min: float = 0.0,
        alpha_max: float = 1e6,
        **opts: Unpack[_SACArgs],
    ) -> None:
        super().__init__(actor, critics, **opts)
        if not (0 <= cql_weight < math.inf and 0 < temperature < math.inf):
            raise ValueError("invalid conservative weight or temperature")
        if type(num_repeat_actions) is not int or num_repeat_actions < 1:
            raise ValueError("expected a positive number of CQL candidates")
        self.cql_weight, self.temperature = cql_weight, temperature
        self.num_repeat_actions = num_repeat_actions
        self.lagrange_threshold = lagrange_threshold
        if lagrange_threshold is not None:
            if not math.isfinite(lagrange_threshold) or not 0 < cql_alpha_lr < math.inf:
                raise ValueError("invalid Lagrange threshold or learning rate")
            if not 0 <= alpha_min < alpha_max < math.inf:
                raise ValueError("invalid CQL multiplier bounds")
            self.log_min = math.log(alpha_min) if alpha_min else -math.inf
            self.log_max = math.log(alpha_max)
            initial = min(self.log_max, max(self.log_min, 0.0))
            self.cql_log_alpha = nn.Parameter(torch.tensor(initial, device=self.device))
            self.cql_alpha_optim = Adam([self.cql_log_alpha], lr=cql_alpha_lr)

    def penalty(self, x: Input, y: Input, a: Tensor, q: Tensor) -> Tensor:
        with torch.no_grad():
            act, logp, _ = self.draw(x, candidates=self.num_repeat_actions)
            next_act, next_logp, _ = self.draw(y, candidates=self.num_repeat_actions)
            random = torch.empty_like(act).uniform_(-1, 1)
        sampled = self.values(self.critics, x, act) - logp
        next_sampled = self.values(self.critics, x, next_act) - next_logp
        uniform = self.values(self.critics, x, random) + a.shape[-1] * np.log(2)
        candidates = torch.cat([sampled, next_sampled, uniform], -1) / self.temperature
        return self.cql_weight * (self.temperature * candidates.logsumexp(-1) - q)

    def update_critic(
        self, batch: Columns, x: Input, y: Input, q: Tensor, td: Tensor
    ) -> dict[str, float]:
        if self.cql_weight == 0:
            return super().update_critic(batch, x, y, q, td)
        weight = batch.get("weight")
        penalty = weighted(self.penalty(x, y, batch["act"], q), weight)
        stats = {}
        if self.lagrange_threshold is not None:
            gap = penalty - self.lagrange_threshold
            multiplier = self.cql_log_alpha.exp()
            stats["cql_alpha_loss"] = optimize(self.cql_alpha_optim, -multiplier * gap.detach())
            with torch.no_grad():
                self.cql_log_alpha.clamp_(self.log_min, self.log_max)
            stats["cql_alpha"] = multiplier.detach().item()
            penalty = multiplier.detach() * gap
        stats["critic"] = optimize(self.critic_optim, weighted(td.square(), weight) + penalty)
        return stats


class BCQPolicy(_ActorCritic):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        net: Callable[..., nn.Module] = MLP,
        *,
        optim: OptimizerFactory = Adam,
        lmbda: float = 0.75,
        phi: float = 0.05,
        kl_weight: float = 0.5,
        forward_sampled_times: int = 10,
        num_sampled_action: int = 10,
        latent_dim: int | None = None,
        latent_clip: float = 0.5,
        **opts: Unpack[_BCQArgs],
    ) -> None:
        latent = 2 * act_dim if latent_dim is None else latent_dim
        if any(
            type(n) is not int or n < 1 for n in (forward_sampled_times, num_sampled_action, latent)
        ):
            raise ValueError("invalid BCQ candidate count or latent dimension")
        if not 0 <= lmbda <= 1 or not all(0 <= v < math.inf for v in (phi, kl_weight, latent_clip)):
            raise ValueError("invalid BCQ coefficient")
        actor = net(obs_dim, act_dim, cond=act_dim)
        super().__init__(
            actor,
            [net(obs_dim, 1, cond=act_dim) for _ in range(2)],
            optim=optim,
            **opts,
        )
        self.latent, self.latent_clip = latent, latent_clip
        self.lmbda, self.phi, self.kl_weight = lmbda, phi, kl_weight
        self.forward_sampled_times, self.num_sampled_action = (
            forward_sampled_times,
            num_sampled_action,
        )
        self.encoder = net(obs_dim, 2 * self.latent, cond=act_dim)
        self.decoder = net(obs_dim, act_dim, cond=self.latent)
        self.vae_optim = optim(nn.ModuleList([self.encoder, self.decoder]).parameters())

    def perturb(
        self,
        actor: nn.Module,
        x: Input,
        candidates: int | None = None,
        d: State = None,
        h: State = None,
    ) -> tuple[Tensor, State, State]:
        shape = (batch_size(x),) if candidates is None else (batch_size(x), candidates)
        z = torch.randn(*shape, self.latent, device=self.device).clamp(
            -self.latent_clip, self.latent_clip
        )
        raw, d = _forward(self.decoder, x, d, action=z, history_action=None)
        a = raw.tanh().detach()
        delta, h = _forward(actor, x, h, action=a)
        return (a + self.phi * delta.tanh()).clamp(-1, 1), d, h

    def act(self, obs: Input, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        d0, h0, c0 = split_state(state, 3)
        a, d, h = self.perturb(self.actor, obs, self.forward_sampled_times, d0, h0)
        scores, c = _forward(self.critics[0], obs, c0, action=a)
        chosen = index(a, scores.squeeze(-1).argmax(-1))
        # Only actor and critic memory can depend on the chosen action.
        if h is not None:
            _, h = _forward(self.actor, obs, h0, action=chosen)
        if c is not None:
            _, c = _forward(self.critics[0], obs, c0, action=chosen)
        return chosen, states(d, h, c)

    def target_q(self, y: Input, valid: Tensor | None) -> Tensor:
        assert self.actor_old is not None
        a, _, _ = self.perturb(self.actor_old, y, candidates=self.num_sampled_action)
        q = self.values(self.critics_old, y, a)
        value = self.lmbda * q.amin(0) + (1 - self.lmbda) * q.amax(0)
        return value.amax(-1)

    def actor_loss(self, x: Input, a: Tensor, valid: Tensor | None) -> Tensor:
        actions, _, _ = self.perturb(self.actor, x)
        return -_forward(self.critics[0], x, action=actions)[0].mean()

    def update_actor(self, x: Input, a: Tensor, valid: Tensor | None) -> dict[str, float]:
        return {"actor": optimize(self.actor_optim, self.actor_loss(x, a, valid))}

    def optimize_batch(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        a = batch["act"]
        mu, log_std = _forward(self.encoder, x, action=a)[0].chunk(2, -1)
        log_std = log_std.clamp(-4, 4)
        z = mu + log_std.exp() * torch.randn_like(mu)
        kl = (mu.square() + (2 * log_std).exp() - 1 - 2 * log_std).mean(-1) / 2
        raw, _ = _forward(self.decoder, x, action=z, history_action=None)
        mse = _action_mse(raw.tanh(), a)
        vae = optimize(self.vae_optim, weighted(mse + self.kl_weight * kl, batch.get("weight")))
        metrics, error = super().optimize_batch(batch, x, returns)
        return dict(metrics, vae=vae), error


class DiscreteBCQPolicy(DQNPolicy):
    def __init__(
        self,
        model: nn.Module,
        imitator: nn.Module,
        *,
        unlikely_action_threshold: float = 0.3,
        imitation_logits_penalty: float = 0.0,
        optim: OptimizerFactory = Adam,
        **opts: Unpack[_DiscreteBCQArgs],
    ) -> None:
        super().__init__(model, eps=0, optim=optim, **opts)
        if not 0 <= unlikely_action_threshold <= 1:
            raise ValueError("expected a relative threshold in [0, 1]")
        self.unlikely_action_threshold = unlikely_action_threshold
        if not 0 <= imitation_logits_penalty < math.inf:
            raise ValueError("invalid imitation logit penalty")
        self.imitation_logits_penalty = imitation_logits_penalty
        self.imitator, self.imitator_optim = imitator, optim(imitator.parameters())

    def _action_scores(
        self, net: nn.Module, obs: Input, state: State = None, valid: Tensor | None = None
    ) -> tuple[Tensor, State]:
        behavior, q = split_state(state)
        logits, behavior = _forward(self.imitator, obs, behavior)
        p = masked(logits, valid).softmax(-1)
        value, q = _forward(net, obs, q)
        allowed = p >= self.unlikely_action_threshold * p.amax(-1, keepdim=True)
        return masked(masked(value, valid), allowed), states(behavior, q)

    def optimize_batch(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        a = discrete_action(batch["act"])
        logits = masked(_forward(self.imitator, x)[0], mask(batch.get("info", {})))
        ce = F.cross_entropy(logits, a, reduction="none")
        if self.imitation_logits_penalty:
            legal = torch.isfinite(logits)
            norm = logits.masked_fill(~legal, 0).square().sum(-1) / legal.sum(-1)
            ce = ce + self.imitation_logits_penalty * norm
        bc = optimize(self.imitator_optim, weighted(ce, batch.get("weight")))
        metrics, error = super().optimize_batch(batch, x, returns)
        return {"loss/q": metrics["loss"], "loss/bc": bc}, error


class DiscreteCQLPolicy(QRDQNPolicy):
    def __init__(
        self,
        model: nn.Module,
        num_quantiles: int = 200,
        *,
        min_q_weight: float = 10.0,
        **opts: Unpack[_DQNArgs],
    ) -> None:
        super().__init__(model, num_quantiles, **opts)
        if not 0 <= min_q_weight < math.inf:
            raise ValueError("invalid conservative weight")
        self.min_q_weight = min_q_weight

    def quantile_loss(
        self, out: Quantiles, a: Tensor, target: Tensor, current: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        loss, priority = super().quantile_loss(out, a, target, current)
        if self.min_q_weight:
            q = masked(out["q"].mean(-1), current)
            loss = loss + self.min_q_weight * F.cross_entropy(
                q, discrete_action(a), reduction="none"
            )
        return loss, priority


class DiscreteCRRPolicy(_ActorCritic):
    use_actor_target = False
    critic_count = None

    def __init__(
        self,
        actor: nn.Module,
        critics: Iterable[nn.Module],
        *,
        policy_improvement_mode: Literal["binary", "exp", "all"] = "exp",
        beta: float = 1.0,
        ratio_upper_bound: float = 20.0,
        **opts: Unpack[_ACArgs],
    ) -> None:
        super().__init__(actor, critics, **opts)
        if policy_improvement_mode not in ("binary", "exp", "all"):
            raise ValueError("unknown CRR policy improvement mode")
        if not (0 < beta < math.inf and 0 < ratio_upper_bound < math.inf):
            raise ValueError("invalid CRR temperature or weight bound")
        self.policy_improvement_mode = policy_improvement_mode
        self.beta, self.ratio_upper_bound = beta, ratio_upper_bound

    def act(self, obs: Input, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        return _categorical_action(self.actor, obs, state, valid, self.training)

    def values(self, nets: Iterable[nn.Module], x: Input, a: Tensor) -> Tensor:
        return torch.stack([index(_forward(net, x)[0], a) for net in nets])

    def target_q(self, y: Input, valid: Tensor | None) -> Tensor:
        return _categorical_terms(self.actor, self.critics_old, y, valid)[0]

    def update_actor(self, x: Input, a: Tensor, valid: Tensor | None) -> dict[str, float]:
        return {"actor": optimize(self.actor_optim, self.actor_loss(x, a, valid))}

    def actor_loss(self, x: Input, a: Tensor, valid: Tensor | None) -> Tensor:
        a = discrete_action(a)
        dist = Categorical(logits=masked(_forward(self.actor, x)[0], valid))
        if self.policy_improvement_mode == "all":
            return -dist.log_prob(a).mean()
        with torch.no_grad():
            q = _forward(self.critics[0], x)[0]
            expected = (dist.probs * q.masked_fill(dist.probs == 0, 0)).sum(-1)
            advantage = index(q, a) - expected
            if self.policy_improvement_mode == "binary":
                weight = advantage > 0
            else:
                weight = (advantage / self.beta).exp().clamp_max(self.ratio_upper_bound)
        return -(dist.log_prob(a) * weight).mean()
