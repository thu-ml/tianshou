"""Segmented advantages, policy gradients and adversarial imitation."""

import math
from collections.abc import Callable
from contextlib import nullcontext
from typing import Unpack

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical, Distribution, Independent, Normal, kl_divergence
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.optim import Adam
from typing_extensions import TypedDict

from .._types import Array, Columns, Input, OptimizerFactory, State
from ..data import Batch, ReplayBuffer, take
from ..utils.net import IntrinsicCuriosityModule
from ..utils.net.common import features, optimize
from .base import BasePolicy, _forward, mask, masked, split_state, states


def gae(
    batch: Batch | Columns, value: Tensor, tail: Tensor, gamma: float, gae_lambda: float
) -> Tensor:
    terminated = torch.as_tensor(batch["terminated"], device=value.device, dtype=torch.bool)
    tail = tail.masked_fill(terminated, 0)
    reward = torch.as_tensor(batch["rew"], device=value.device, dtype=value.dtype)
    td = reward + gamma * tail - value
    out = td if td.requires_grad or td.dtype == torch.bfloat16 else td.cpu().numpy()
    decay = gamma * gae_lambda
    for i in reversed(range(len(td) - 1)):
        if not batch["end"][i]:
            out[i] += decay * out[i + 1]
    return torch.as_tensor(out, device=td.device)


class PGPolicy(BasePolicy):
    save_state = True
    save_behavior = False
    return_mean: Tensor
    return_var: Tensor
    return_count: Tensor

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module | None = None,
        *,
        continuous: bool = False,
        discount_factor: float = 0.99,
        gae_lambda: float = 0.95,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: float | None = None,
        reward_normalization: bool = False,
        icm: IntrinsicCuriosityModule | None = None,
        optim: OptimizerFactory = Adam,
    ) -> None:
        super().__init__()
        if not 0 <= discount_factor <= 1 or not 0 <= gae_lambda <= 1:
            raise ValueError("invalid discount or GAE parameter")
        if not (0 <= vf_coef < math.inf and 0 <= ent_coef < math.inf):
            raise ValueError("invalid value or entropy coefficient")
        if max_grad_norm is not None and not 0 < max_grad_norm < math.inf:
            raise ValueError("expected a positive max_grad_norm")
        self.actor, self.critic = actor, critic
        self.continuous, self.gamma = continuous, discount_factor
        self.gae_lambda = gae_lambda
        self.vf_coef, self.ent_coef, self.max_grad_norm = vf_coef, ent_coef, max_grad_norm
        self.reward_normalization = reward_normalization
        if reward_normalization:
            self.register_buffer("return_mean", torch.zeros((), device=self.device))
            self.register_buffer("return_var", torch.ones((), device=self.device))
            self.register_buffer(
                "return_count", torch.zeros((), device=self.device, dtype=torch.float64)
            )
        self.optim = optim(self.parameters())
        self.icm = icm

    def evaluate(
        self, obs: Input, state: State, valid: Tensor | None
    ) -> tuple[Distribution, Tensor | None, State]:
        if self.critic is None:
            params, state = _forward(self.actor, obs, state)
            return self.distribution(params, valid), None, state
        h, c = split_state(state)
        params, h = _forward(self.actor, obs, h)
        value, c = _forward(self.critic, obs, c)
        return self.distribution(params, valid), value.flatten(), states(h, c)

    def value(self, obs: Input, state: State) -> Tensor:
        if self.critic is None:
            (_, value), _ = _forward(self.actor, obs, state)
        else:
            value, _ = _forward(self.critic, obs, split_state(state)[1])
        return value.flatten()

    def distribution(self, params: Tensor, valid: Tensor | None) -> Distribution:
        if self.continuous:
            mu, log_std = params.chunk(2, -1)
            return Independent(Normal(mu, log_std.clamp(-5, 2).exp()), 1)
        return Categorical(logits=masked(params, valid))

    def act(
        self, obs: Input, state: State, valid: Tensor | None
    ) -> tuple[Tensor, State] | tuple[Tensor, State, Columns]:
        dist, value, state = self.evaluate(obs, state, valid)
        a = dist.sample() if self.training else dist.mode
        if self.continuous:
            a = a.tanh()
        if self.save_behavior:
            assert value is not None
            logp = self.likelihood(dist, {"act": a})
            return (
                a,
                state,
                {"logp": logp.detach().cpu().numpy(), "value_old": value.detach().cpu().numpy()},
            )
        return a, state

    def likelihood(self, dist: Distribution, batch: Columns) -> Tensor:
        a = torch.as_tensor(batch["act"])
        if self.continuous:
            a = a.clamp(-1 + 1e-6, 1 - 1e-6)
            return dist.log_prob(a.atanh()) - torch.log(1 - a.square()).sum(-1)
        return dist.log_prob(a)

    def prepare(self, batch: Columns, x: tuple[Input, State]) -> dict[str, float]:
        return {}

    @torch.no_grad()
    def compute_returns(self, batch: Columns, value: Tensor | None, state: State) -> Tensor:
        device = self.device
        has_value = value is not None
        if value is None:
            value = tail = torch.zeros(len(batch["act"]), device=device)
            gae_lambda = 1.0
        else:
            tail = self.value(features(batch["obs_next"], device), state)
            value = value.to(tail)
            gae_lambda = self.gae_lambda
        if self.reward_normalization:
            scale = self.return_var.clamp_min(1e-8).sqrt()
            value, tail = value * scale, tail * scale
        adv = gae(batch, value, tail, self.gamma, gae_lambda)
        raw = adv + value
        if self.reward_normalization and not has_value:
            adv = (raw - self.return_mean) / scale
        batch["adv"] = adv
        batch["returns"] = raw / scale if self.reward_normalization else raw
        return raw

    @torch.no_grad()
    def update_return_stats(self, returns: Tensor) -> None:
        var, mean = torch.var_mean(returns, correction=0)
        self.return_count.add_(len(returns))
        fraction = (len(returns) / self.return_count).to(self.return_mean)
        delta = mean - self.return_mean
        self.return_var.lerp_(var, fraction).add_(delta.square() * fraction * (1 - fraction))
        self.return_mean.add_(delta * fraction)

    def learn(
        self, batch: Batch | Columns, *, buffer: ReplayBuffer, indices: Array
    ) -> dict[str, float]:
        ids = buffer._check_indices(indices, len(batch["act"]))
        if "end" not in batch or not len(ids):
            raise ValueError("expected a nonempty rollout from buffer.sample() or buffer[ids]")
        device = self.device
        batch = dict(batch)
        batch.setdefault("info", {})
        x = self.inputs(buffer, batch, ids)
        # A row selection can remove a successor or put a different stream next.
        end = batch["end"].copy()
        end[:-1] |= buffer.next(ids[:-1]) != ids[1:]
        end[-1] = True
        batch["end"] = end
        extra = self.prepare(batch, x)
        if self.icm is not None:
            batch["rew"], loss = self.icm(batch)
            extra["icm"] = optimize(self.icm.optim, loss)
        batch["act"] = features(batch["act"], device)
        with torch.no_grad():
            old = v = state = None
            saved = self.save_behavior and "logp" in batch and "value_old" in batch
            if not saved or x[1] is not None:
                old, v, state = self.evaluate(*x, mask(batch["info"]))
            if self.save_behavior and "logp" in batch:
                batch["logp"] = torch.as_tensor(batch["logp"], device=device)
            else:
                assert old is not None
                batch["logp"] = self.likelihood(old, batch)
            if self.save_behavior:
                v = torch.as_tensor(batch.get("value_old", v), device=device)
                batch["value_old"] = v
            raw = self.compute_returns(batch, v, state)
        metrics = self.optimize_rollout(buffer, batch, ids, old, x)
        if self.reward_normalization:
            self.update_return_stats(raw)
        return metrics | extra

    def loss(self, batch: Columns, logp: Tensor) -> Tensor:
        return -(batch["adv"] * logp).mean()

    def value_loss(self, batch: Columns, value: Tensor) -> Tensor:
        return F.mse_loss(value, batch["returns"])

    def optimize_rollout(
        self,
        buffer: ReplayBuffer,
        batch: Columns,
        ids: Array,
        old: Distribution | None,
        x: tuple[Input, State],
    ) -> dict[str, float]:
        return {"policy": self.update_minibatch(batch, x)}

    def update_minibatch(self, batch: Columns, x: tuple[Input, State]) -> float:
        dist, value, _ = self.evaluate(*x, mask(batch["info"]))
        loss = self.loss(batch, self.likelihood(dist, batch))
        if value is not None:
            loss += (
                self.vf_coef * self.value_loss(batch, value) - self.ent_coef * dist.entropy().mean()
            )
        return optimize(self.optim, loss, self.max_grad_norm)


class A2CPolicy(PGPolicy):
    def evaluate(
        self, obs: Input, state: State, valid: Tensor | None
    ) -> tuple[Distribution, Tensor | None, State]:
        if self.critic is not None:
            return super().evaluate(obs, state, valid)
        (params, value), state = _forward(self.actor, obs, state)
        return self.distribution(params, valid), value.flatten(), state


class _PGFields(TypedDict, total=False):
    continuous: bool
    discount_factor: float
    gae_lambda: float
    reward_normalization: bool
    icm: IntrinsicCuriosityModule | None


class _A2CFields(_PGFields, total=False):
    vf_coef: float
    ent_coef: float
    max_grad_norm: float | None


class _A2CArgs(_A2CFields, total=False, closed=True):
    optim: OptimizerFactory


class _GAILArgs(_A2CFields, total=False, closed=True):
    repeat: int
    batch_size: int
    eps_clip: float
    dual_clip: float | None
    value_clip: bool
    advantage_normalization: bool
    recompute_advantage: bool


class PPOPolicy(A2CPolicy):
    save_behavior = True

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module | None = None,
        *,
        repeat: int = 2,
        batch_size: int = 32,
        eps_clip: float = 0.2,
        dual_clip: float | None = None,
        value_clip: bool = False,
        advantage_normalization: bool = True,
        recompute_advantage: bool = False,
        **opts: Unpack[_A2CArgs],
    ) -> None:
        super().__init__(actor, critic, **opts)
        if any(type(k) is not int or k < 1 for k in (repeat, batch_size)):
            raise ValueError("repeat and batch_size must be positive integers")
        if not 0 <= eps_clip < math.inf or (dual_clip is not None and not 1 < dual_clip < math.inf):
            raise ValueError("expected nonnegative eps_clip and dual_clip greater than one")
        self.repeat, self.batch_size = repeat, batch_size
        self.eps_clip, self.dual_clip, self.value_clip = eps_clip, dual_clip, value_clip
        self.advantage_normalization = advantage_normalization
        self.recompute_advantage = recompute_advantage

    def loss(self, batch: Columns, logp: Tensor) -> Tensor:
        adv = batch["adv"]
        if self.advantage_normalization and len(adv) > 1:
            adv = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-8)
        ratio = (logp - batch["logp"]).exp()
        clipped = ratio.clamp(1 - self.eps_clip, 1 + self.eps_clip)
        gain = torch.minimum(adv * ratio, adv * clipped)
        if self.dual_clip is not None:
            gain = torch.where(adv < 0, torch.maximum(gain, self.dual_clip * adv), gain)
        return -gain.mean()

    def value_loss(self, batch: Columns, value: Tensor) -> Tensor:
        if not self.value_clip:
            return super().value_loss(batch, value)
        old, target = batch["value_old"], batch["returns"]
        clipped = old + (value - old).clamp(-self.eps_clip, self.eps_clip)
        return torch.maximum((value - target).square(), (clipped - target).square()).mean()

    def optimize_rollout(
        self,
        buffer: ReplayBuffer,
        batch: Columns,
        ids: Array,
        old: Distribution | None,
        x: tuple[Input, State],
    ) -> dict[str, float]:
        values = []
        device = batch["act"].device
        tensors = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}
        arrays = {k: v for k, v in batch.items() if k not in tensors}
        for epoch in range(self.repeat):
            if epoch and self.recompute_advantage:
                with torch.no_grad():
                    _, value, state = self.evaluate(*x, mask(batch["info"]))
                    self.compute_returns(batch, value, state)
                    tensors.update(adv=batch["adv"], returns=batch["returns"])
            order = np.random.permutation(len(batch["act"]))
            index = torch.as_tensor(order, device=device)
            shuffled = {k: v.index_select(0, index) for k, v in tensors.items()}
            for start in range(0, len(order), self.batch_size):
                sl = slice(start, start + self.batch_size)
                rows = order[sl]
                part = take(arrays, rows)
                part.update({k: v[sl] for k, v in shuffled.items()})
                values.append(self.update_minibatch(part, self.inputs(buffer, part, ids[rows])))
        return {"policy": float(np.mean(values))}


def flatgrad(y: Tensor, params: list[nn.Parameter], graph: bool = False) -> Tensor:
    grads = torch.autograd.grad(y, params, create_graph=graph, retain_graph=graph)
    return parameters_to_vector(grads)


def conjugate_gradient(product: Callable[[Tensor], Tensor], g: Tensor, iterations: int) -> Tensor:
    x = torch.zeros_like(g)
    residual = direction = g
    for _ in range(iterations):
        mag = residual.dot(residual)
        if mag < 1e-12:
            break
        v = product(direction)
        step = mag / direction.dot(v).clamp_min(1e-12)
        x += step * direction
        residual = residual - step * v
        direction = residual + (residual.dot(residual) / mag) * direction
    return x


class _PGArgs(_PGFields, total=False, closed=True):
    optim: OptimizerFactory


class _TRPOArgs(_PGFields, total=False, closed=True):
    optim: OptimizerFactory
    damping: float
    cg_iters: int
    optim_critic_iters: int
    advantage_normalization: bool


class NPGPolicy(A2CPolicy):
    backtracks = 0
    backtrack_coeff = 1.0
    max_kl: float | None = None

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        *,
        actor_step_size: float = 0.01,
        damping: float = 0.1,
        cg_iters: int = 10,
        optim_critic_iters: int = 1,
        advantage_normalization: bool = False,
        **opts: Unpack[_PGArgs],
    ) -> None:
        super().__init__(actor, critic, **opts)
        if not (0 < actor_step_size < math.inf and 0 <= damping < math.inf):
            raise ValueError("invalid natural gradient step or damping")
        if any(type(n) is not int or n < 1 for n in (cg_iters, optim_critic_iters)):
            raise ValueError("expected positive iteration counts")
        self.actor_step_size, self.damping = actor_step_size, damping
        self.cg_iters, self.optim_critic_iters = cg_iters, optim_critic_iters
        self.advantage_normalization = advantage_normalization

    def optimize_rollout(
        self,
        buffer: ReplayBuffer,
        batch: Columns,
        ids: Array,
        old: Distribution | None,
        x: tuple[Input, State],
    ) -> dict[str, float]:
        assert old is not None
        obs, state = x
        h = split_state(state)[0]
        params = list(self.actor.parameters())
        adv = batch["adv"]
        if self.advantage_normalization and len(adv) > 1:
            adv = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-8)

        def objective() -> tuple[Tensor, Tensor]:
            dist = self.distribution(_forward(self.actor, obs, h)[0], mask(batch["info"]))
            ratio = (self.likelihood(dist, batch) - batch["logp"]).exp()
            gain = (ratio * adv).mean()
            return gain, kl_divergence(old, dist).mean()

        gain, _ = objective()
        gradient = flatgrad(gain, params)
        cuda_rnn = gradient.is_cuda and any(isinstance(m, nn.RNNBase) for m in self.actor.modules())

        def fisher(v: Tensor) -> Tensor:
            # cuDNN's RNN backward cannot be differentiated for the Fisher product.
            with torch.backends.cudnn.flags(enabled=False) if cuda_rnn else nullcontext():
                slope = flatgrad(objective()[1], params, True)
                return flatgrad(slope.dot(v), params) + self.damping * v

        step = conjugate_gradient(fisher, gradient, self.cg_iters)
        start = parameters_to_vector(params).detach()
        if self.max_kl is not None:
            step *= torch.sqrt(2 * self.max_kl / step.dot(fisher(step)).clamp_min(1e-12))
        else:
            step *= self.actor_step_size
        with torch.no_grad():
            for j in range(self.backtracks + 1):
                vector_to_parameters(start + step * self.backtrack_coeff**j, params)
                better, kl = objective()
                if self.max_kl is None or (better > gain and kl <= self.max_kl):
                    break
            else:
                vector_to_parameters(start, params)
            new, kl = objective()
        value_loss = 0.0
        for _ in range(self.optim_critic_iters):
            value_loss += optimize(self.optim, self.value_loss(batch, self.value(*x)))
        return {
            "value": value_loss / self.optim_critic_iters,
            "gain": new.item(),
            "kl": kl.item(),
        }


class TRPOPolicy(NPGPolicy):
    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        *,
        max_kl: float = 0.01,
        backtrack_coeff: float = 0.5,
        max_backtracks: int = 10,
        **opts: Unpack[_TRPOArgs],
    ) -> None:
        super().__init__(actor, critic, **opts)
        if not (0 < max_kl < math.inf and 0 < backtrack_coeff < 1):
            raise ValueError("invalid KL bound or backtracking coefficient")
        if type(max_backtracks) is not int or max_backtracks < 0:
            raise ValueError("expected a nonnegative number of backtracks")
        self.max_kl, self.backtrack_coeff, self.backtracks = max_kl, backtrack_coeff, max_backtracks


class GAILPolicy(PPOPolicy):
    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module | None,
        expert_buffer: ReplayBuffer,
        disc_net: nn.Module,
        actions: int,
        *,
        optim: OptimizerFactory = Adam,
        **opts: Unpack[_GAILArgs],
    ) -> None:
        super().__init__(actor, critic, optim=optim, **opts)
        self.expert_buffer, self.disc_net, self.actions = (
            expert_buffer,
            disc_net,
            actions,
        )
        self.disc_optim = optim(disc_net.parameters())

    def _disc_action(self, a: Tensor) -> Tensor:
        return a if self.continuous else F.one_hot(a.long(), self.actions).float()

    def score(self, batch: Batch | Columns, x: Input) -> Tensor:
        a = self._disc_action(features(batch["act"], self.device))
        scores, _ = _forward(self.disc_net, x, action=a, history_action=self._disc_action)
        return scores.flatten()

    def prepare(self, batch: Columns, x: tuple[Input, State]) -> dict[str, float]:
        expert, ids = self.expert_buffer.sample(
            len(batch["act"]), history_len=batch.get("history_len")
        )
        x_expert, _ = self.inputs(self.expert_buffer, expert, ids)
        obs, _ = x
        loss = (
            F.softplus(-self.score(expert, x_expert)).mean()
            + F.softplus(self.score(batch, obs)).mean()
        )
        disc_loss = optimize(self.disc_optim, loss)
        batch["rew"] = F.softplus(self.score(batch, obs)).detach().cpu().numpy()
        return {"discriminator": disc_loss}
