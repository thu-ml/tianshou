"""Segmented advantages, policy gradients and adversarial imitation."""

import math
from collections.abc import Callable
from contextlib import nullcontext
from typing import Self, Unpack

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical, Distribution, Independent, kl_divergence
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.optim import Adam
from typing_extensions import TypedDict

from .._types import Array, Columns, Input, OptimizerFactory, State
from ..data import Batch, ReplayBuffer, take
from ..utils.net import IntrinsicCuriosityModule
from ..utils.net.common import discrete_action, features, optimize
from .base import (
    BasePolicy,
    _forward,
    _stateless,
    bootstrap_obs,
    mask,
    masked,
    normal,
    split_state,
    states,
    tanh_entropy,
    tanh_log_det,
)


def gae(
    batch: Batch | Columns, value: Tensor, tail: Tensor, gamma: float, gae_lambda: float
) -> Tensor:
    """Estimate advantages by summing discounted TD residuals within each segment.

    Args:
        batch: Chronological rows with ``rew``, ``terminated`` and ``end``.
            Mark each gap or change of trajectory with ``end`` on the preceding row.
            ``end`` stops the recursion. Only ``terminated`` suppresses the
            bootstrap value. Flags accept booleans or 0/1.
        value: Value of the current observation, one scalar per row.
        tail: Value of the following observation, including at a time limit.
        gamma: Discount per step.
        gae_lambda: Trace decay. Zero uses only the current residual.

    Returns:
        A tensor of advantages in input order.
    """
    reward = torch.as_tensor(batch["rew"], device=value.device, dtype=value.dtype)
    if gamma == 0:
        return reward - value
    terminated = torch.as_tensor(batch["terminated"], device=value.device, dtype=torch.bool)
    td = reward + gamma * tail.masked_fill(terminated, 0) - value
    if gae_lambda == 0:
        return td
    out = td if td.requires_grad or td.dtype == torch.bfloat16 else td.cpu().numpy()
    decay = gamma * gae_lambda
    for i in reversed(range(len(td) - 1)):
        if not batch["end"][i]:
            out[i] += decay * out[i + 1]
    return torch.as_tensor(out, device=td.device)


def _advantage(adv: Tensor, normalize: bool) -> Tensor:
    if not normalize or len(adv) == 1:
        return adv
    std, mean = torch.std_mean(adv, correction=0)
    return (adv - mean) / (std + 1e-8)


def _pre_tanh(action: Tensor, raw: Tensor | Array | None) -> Tensor:
    if raw is not None:
        return torch.as_tensor(raw, device=action.device)
    if (action.abs() >= 1).any():
        raise ValueError("saturated actions require the original pre-tanh samples in act_raw")
    return action.atanh()


class PGPolicy(BasePolicy):
    """Optimize a policy gradient on a rollout from the current policy.

    Without a critic, use complete episodes for Monte Carlo returns.
    With a critic, estimate advantages and fit the value function.

    Args:
        actor: Network returning action logits or Gaussian parameters and memory.
        critic: Optional network predicting one state value per row.
        continuous: Read means followed by log standard deviations and apply
            tanh to the Gaussian sample. Otherwise use categorical actions.
        discount_factor: Discount per environment step.
        gae_lambda: Trace decay when a value estimate is available.
        vf_coef: Weight of the value loss in the joint update.
        ent_coef: Weight of the entropy bonus in the joint actor-critic update.
        max_grad_norm: Optional bound on the joint gradient norm.
        reward_normalization: Use running return statistics to scale value
            targets or standardize Monte Carlo advantages.
        icm: Optional curiosity module for a single discrete action.
        optim: Optimizer factory for the policy parameters.
    """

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
        """Return the action distribution, optional state value and next memory."""
        if self.critic is None:
            params, state = _forward(self.actor, obs, state)
            return self.distribution(params, valid), None, state
        h, c = split_state(state)
        params, h = _forward(self.actor, obs, h)
        value, c = _forward(self.critic, obs, c)
        return self.distribution(params, valid), value.flatten(), states(h, c)

    def value(self, obs: Input, state: State) -> Tensor:
        """Read one state value per row from a separate critic or a shared network."""
        if self.critic is None:
            (_, value), _ = _forward(self.actor, obs, state)
        else:
            value, _ = _forward(self.critic, obs, split_state(state)[1])
        return value.flatten()

    def distribution(self, params: Tensor, valid: Tensor | None) -> Distribution:
        """Build a masked categorical or an independent Gaussian before squashing."""
        if self.continuous:
            return Independent(normal(params), 1)
        return Categorical(logits=masked(params, valid))

    def act(
        self, obs: Input, state: State, valid: Tensor | None
    ) -> tuple[Tensor, State] | tuple[Tensor, State, Columns]:
        """Sample in training mode and use the mode of the base distribution in evaluation."""
        dist, value, state = self.evaluate(obs, state, valid)
        raw = dist.sample() if self.training else dist.mode
        a = raw.tanh() if self.continuous else raw
        extra: Columns = {}
        if self.continuous and (self.training or self.save_behavior):
            extra["act_raw"] = raw.detach().cpu().numpy()
        if self.save_behavior:
            assert value is not None
            logp = self.likelihood(dist, {"act": a, "act_raw": raw})
            extra.update(logp=logp.detach().cpu().numpy(), value_old=value.detach().cpu().numpy())
        return (a, state, extra) if extra else (a, state)

    def likelihood(self, dist: Distribution, batch: Columns) -> Tensor:
        """Return log probabilities of recorded actions, including the tanh Jacobian."""
        a = torch.as_tensor(batch["act"])
        if self.continuous:
            raw = _pre_tanh(a, batch.get("act_raw"))
            if a.shape != dist.batch_shape + dist.event_shape or raw.shape != a.shape:
                raise ValueError("expected one continuous action vector per observation")
            return dist.log_prob(raw) - tanh_log_det(raw, a)
        return dist.log_prob(discrete_action(a))

    @torch.no_grad()
    def compute_returns(self, batch: Columns, value: Tensor | None, state: State) -> Tensor:
        """Set ``adv`` and ``returns`` in the working batch and return unscaled value targets."""
        device = self.device
        has_value = value is not None
        if value is None or self.gamma == 0:
            tail = next(self.parameters()).new_zeros(len(batch["act"]))
            value = tail if value is None else value.to(tail)
        else:
            obs = features(batch["obs_next"], device)
            tail = self.value(bootstrap_obs(obs, np.asarray(batch["terminated"])), state)
            # Adjacent GAE residuals must share the very same intermediate value.
            value = value.to(tail)
            end = torch.as_tensor(batch["end"], device=device, dtype=torch.bool)
            tail = torch.where(end, tail, value.roll(-1))
        if self.reward_normalization:
            scale = self.return_var.clamp_min(1e-8).sqrt()
            value, tail = value * scale, tail * scale
        adv = gae(batch, value, tail, self.gamma, self.gae_lambda if has_value else 1.0)
        raw = adv + value
        if self.reward_normalization and not has_value:
            adv = (raw - self.return_mean) / scale
        batch["adv"] = adv
        batch["returns"] = raw / scale if self.reward_normalization else raw
        return raw

    @torch.no_grad()
    def update_return_stats(self, returns: Tensor) -> None:
        """Merge one rollout of unscaled returns into the running mean and variance."""
        var, mean = torch.var_mean(returns, correction=0)
        self.return_count.add_(len(returns))
        fraction = (len(returns) / self.return_count).to(self.return_mean)
        delta = mean - self.return_mean
        self.return_var.lerp_(var, fraction).add_(delta.square() * fraction * (1 - fraction))
        self.return_mean.add_(delta * fraction)

    def learn(
        self, batch: Batch | Columns, *, buffer: ReplayBuffer, indices: Array
    ) -> dict[str, float]:
        """Prepare advantages and optimize on a nonempty rollout.

        Use ``buffer.sample()`` or ``buffer[ids]`` to get ``batch.end``.
        A gap between successive slots in the selected trajectory cuts
        the advantage trace. Without a critic, include rewards through
        the end of each episode.
        """
        return self._learn(batch, buffer, indices)

    def _learn(
        self,
        batch: Batch | Columns,
        buffer: ReplayBuffer,
        indices: Array,
        prepare: Callable[[Columns, Input], dict[str, float]] | None = None,
    ) -> dict[str, float]:
        ids = buffer._check_indices(indices, len(batch["act"]))
        if "end" not in batch or not len(ids):
            raise ValueError("expected a nonempty rollout from buffer.sample() or buffer[ids]")
        device = self.device
        batch = dict(batch)
        batch.setdefault("info", {})
        x = self.inputs(buffer, batch, ids)
        # A selection can skip a step or switch to another trajectory.
        end = batch["end"].copy()
        end[:-1] |= buffer.next(ids[:-1]) != ids[1:]
        end[-1] = True
        batch["end"] = end
        with torch.no_grad():
            old = v = state = None
            saved = self.save_behavior and "logp" in batch and "value_old" in batch
            if not (saved and _stateless(self.actor) and _stateless(self.critic)):
                old, v, state = self.evaluate(*x, mask(batch["info"]))
                if v is None:
                    done = np.logical_or(batch["terminated"], batch.get("truncated", False))
                    if (end & ~done).any():
                        raise ValueError("PG requires rewards through the end of each episode")
                if state is not None:
                    before = (x[1],) if self.critic is None else split_state(x[1])
                    after = (state,) if self.critic is None else split_state(state)
                    missing = any(
                        h0 is None and h1 is not None for h0, h1 in zip(before, after, strict=True)
                    )
                    length = batch.get("history_len", 1)
                    if missing and (buffer.history(ids, length + 1)[:, 0] >= 0).any():
                        raise ValueError(
                            "provide pre-action state or history from the episode start"
                        )
        batch["act"] = features(batch["act"], device)
        if self.continuous:
            batch["act_raw"] = _pre_tanh(batch["act"], batch.get("act_raw")).float()
        with torch.no_grad():
            if self.save_behavior and "logp" in batch:
                batch["logp"] = torch.as_tensor(batch["logp"], device=device)
            else:
                assert old is not None
                batch["logp"] = self.likelihood(old, batch)
            if self.save_behavior:
                v = torch.as_tensor(batch.get("value_old", v), device=device)
                batch["value_old"] = v
        extra = {} if prepare is None else prepare(batch, x[0])
        if self.icm is not None:
            batch["rew"], loss = self.icm(batch)
            extra["icm"] = optimize(self.icm.optim, loss)
        raw = self.compute_returns(batch, v, state)
        metrics = self.optimize_rollout(buffer, batch, ids, old, x)
        if self.reward_normalization:
            self.update_return_stats(raw)
        return metrics | extra

    def loss(self, batch: Columns, logp: Tensor) -> Tensor:
        """Return the negative mean of advantage times log probability."""
        return -(batch["adv"] * logp).mean()

    def value_loss(self, batch: Columns, value: Tensor) -> Tensor:
        """Fit state values to the prepared returns by mean squared error."""
        return F.mse_loss(value, batch["returns"])

    def optimize_rollout(
        self,
        buffer: ReplayBuffer,
        batch: Columns,
        ids: Array,
        old: Distribution | None,
        x: tuple[Input, State],
    ) -> dict[str, float]:
        """Take a single joint gradient step on the full rollout."""
        return {"policy": self.update_minibatch(batch, x)}

    def update_minibatch(self, batch: Columns, x: tuple[Input, State]) -> float:
        """Apply the policy loss and, when there is a critic, value and entropy terms."""
        dist, value, _ = self.evaluate(*x, mask(batch["info"]))
        loss = self.loss(batch, self.likelihood(dist, batch))
        if value is not None:
            loss += self.vf_coef * self.value_loss(batch, value)
            if self.ent_coef:
                entropy = tanh_entropy(dist) if self.continuous else dist.entropy()
                loss -= self.ent_coef * entropy.mean()
        return optimize(self.optim, loss, self.max_grad_norm)


class A2CPolicy(PGPolicy):
    """Use a state-value baseline for the policy gradient.

    Supply a separate critic or have the actor return ``((params, value), state)``.
    """

    def evaluate(
        self, obs: Input, state: State, valid: Tensor | None
    ) -> tuple[Distribution, Tensor | None, State]:
        """Read the action distribution and value from separate or shared networks."""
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


class PPOPolicy(A2CPolicy):
    """Optimize PPO's clipped surrogate over shuffled minibatches of one rollout.

    Collection saves ``logp`` and ``value_old`` for the behavior policy.
    For continuous actions it also saves the Gaussian draw as ``act_raw``.

    Args:
        actor: Policy network, or a shared network returning ``((params, value), state)``.
        critic: Separate state-value network. Omit for a shared network.
        repeat: Number of passes over the rollout.
        batch_size: Maximum rows per optimizer step.
        eps_clip: Half-width of the ratio clipping interval around one.
        dual_clip: Optional floor on the surrogate for negative advantages,
            expressed as a multiple greater than one of the advantage.
        value_clip: Clip value changes around ``value_old`` using ``eps_clip``.
        advantage_normalization: Standardize advantages within each minibatch.
        recompute_advantage: Refresh targets and advantages before each later pass.
        **opts: Action distribution, GAE, loss and optimizer options from ``PGPolicy``.
    """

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
        """Compare current and saved log probabilities in the clipped surrogate."""
        adv = _advantage(batch["adv"], self.advantage_normalization)
        ratio = (logp - batch["logp"]).exp()
        clipped = ratio.clamp(1 - self.eps_clip, 1 + self.eps_clip)
        gain = torch.minimum(adv * ratio, adv * clipped)
        if self.dual_clip is not None:
            gain = torch.where(adv < 0, torch.maximum(gain, self.dual_clip * adv), gain)
        return -gain.mean()

    def value_loss(self, batch: Columns, value: Tensor) -> Tensor:
        """Use the larger squared error when value clipping is enabled."""
        if not self.value_clip:
            return super().value_loss(batch, value)
        old, target = batch["value_old"].to(value), batch["returns"]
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
        """Shuffle rows and their indices together for each pass over the rollout."""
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
    """Flatten gradients in parameter order, inserting zeros for unused parameters."""
    grads = torch.autograd.grad(
        y, params, create_graph=graph, retain_graph=graph, materialize_grads=True
    )
    return parameters_to_vector(grads)


def conjugate_gradient(product: Callable[[Tensor], Tensor], g: Tensor, iterations: int) -> Tensor:
    """Solve a linear system approximately using only matrix-vector products."""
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
    """Update the actor along a natural gradient and fit the critic separately.

    Args:
        actor: Network producing action distribution parameters.
        critic: Separate state-value network.
        actor_step_size: Multiplier of the natural gradient direction.
        damping: Diagonal damping of the Fisher matrix.
        cg_iters: Maximum conjugate gradient iterations.
        optim_critic_iters: Critic updates per rollout.
        advantage_normalization: Standardize advantages over the rollout.
        **opts: Distribution and return options from ``PGPolicy``.
            ``optim`` supplies the critic optimizer.
    """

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
        """Solve for the actor direction, take an accepted step and fit the value targets."""
        assert old is not None
        obs, state = x
        h = split_state(state)[0]
        params = [p for p in self.actor.parameters() if p.requires_grad]
        adv = _advantage(batch["adv"], self.advantage_normalization)

        cuda_rnn = adv.is_cuda and any(isinstance(m, nn.RNNBase) for m in self.actor.modules())
        valid = mask(batch["info"])

        def objective() -> tuple[Tensor, Tensor]:
            # Native RNNs support both eval-mode gradients and the Fisher product.
            with torch.backends.cudnn.flags(enabled=False) if cuda_rnn else nullcontext():
                dist = self.distribution(_forward(self.actor, obs, h)[0], valid)
            ratio = (self.likelihood(dist, batch) - batch["logp"]).exp()
            gain = (ratio * adv).mean()
            return gain, kl_divergence(old, dist).mean()

        gain, _ = objective()
        gradient = flatgrad(gain, params)

        def fisher(v: Tensor) -> Tensor:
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
    """Use a KL bound and line search to accept or reject a natural gradient step.

    Args:
        actor: Policy with no trainable parameters shared with the critic or ICM.
        critic: Separate state-value network.
        max_kl: Maximum mean KL divergence from the old to the proposed policy.
        backtrack_coeff: Factor by which to shrink a rejected step.
        max_backtracks: Maximum retries after the initial proposal.
        **opts: Solver, critic and rollout options from ``NPGPolicy``.
    """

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
        trained = {p for p in actor.parameters() if p.requires_grad}
        for net in (critic, opts.get("icm")):
            if net is not None and not trained.isdisjoint(net.parameters()):
                raise ValueError("TRPO actor cannot share trainable parameters with critic or ICM")
        super().__init__(actor, critic, **opts)
        if not (0 < max_kl < math.inf and 0 < backtrack_coeff < 1):
            raise ValueError("invalid KL bound or backtracking coefficient")
        if type(max_backtracks) is not int or max_backtracks < 0:
            raise ValueError("expected a nonnegative number of backtracks")
        self.max_kl, self.backtrack_coeff, self.backtracks = max_kl, backtrack_coeff, max_backtracks
        self.actor.eval()

    def train(self, mode: bool = True) -> Self:
        """Keep the actor in evaluation mode for comparisons during line search."""
        super().train(mode)
        # Compare the same action distributions during collection and line search.
        self.actor.eval()
        return self


class GAILPolicy(BasePolicy):
    """Fit a discriminator and train the supplied policy on its rewards.

    Args:
        policy: Policy gradient learner for fresh rollouts. Use TRPO for the
            original GAIL update.
        expert_buffer: Separate replay of expert observations and actions.
        disc_net: Network returning one logit per observation and action.
            Positive logits favor the expert. Keep actor parameters separate.
        actions: Number of classes for one-hot discrete actions. Continuous
            actions go to the discriminator in normalized coordinates.
        ent_coef: Weight of the causal entropy term in the rollout rewards.
        optim: Factory for the discriminator optimizer.
    """

    save_state = True

    def __init__(
        self,
        policy: PGPolicy,
        expert_buffer: ReplayBuffer,
        disc_net: nn.Module,
        actions: int,
        *,
        ent_coef: float = 0.0,
        optim: OptimizerFactory = Adam,
    ) -> None:
        super().__init__()
        trained = {p for p in policy.actor.parameters() if p.requires_grad}
        if not trained.isdisjoint(disc_net.parameters()):
            raise ValueError("the discriminator must not update the behavior policy")
        if not 0 <= ent_coef < math.inf:
            raise ValueError("invalid causal entropy coefficient")
        self.ent_coef = ent_coef
        self.policy, self.expert_buffer = policy, expert_buffer
        self.disc_net, self.actions = disc_net, actions
        self.disc_optim = optim(disc_net.parameters())

    def act(
        self, obs: Input, state: State, valid: Tensor | None
    ) -> tuple[Tensor, State] | tuple[Tensor, State, Columns]:
        """Use the wrapped policy, including any saved behavior statistics."""
        return self.policy.act(obs, state, valid)

    def _disc_action(self, a: Tensor) -> Tensor:
        return a if self.policy.continuous else F.one_hot(discrete_action(a), self.actions).float()

    def score(self, batch: Batch | Columns, x: Input) -> Tensor:
        """Score recorded actions as expert logits, preserving their order."""
        a = self._disc_action(features(batch["act"], self.device))
        scores, _ = _forward(self.disc_net, x, action=a, history_action=self._disc_action)
        return scores.flatten()

    def _discriminator_step(self, batch: Columns, obs: Input) -> dict[str, float]:
        expert, ids = self.expert_buffer.sample(
            len(batch["act"]), history_len=batch.get("history_len")
        )
        x_expert, _ = self.inputs(self.expert_buffer, expert, ids)
        loss = (
            F.softplus(-self.score(expert, x_expert)).mean()
            + F.softplus(self.score(batch, obs)).mean()
        )
        disc_loss = optimize(self.disc_optim, loss)
        with torch.no_grad():
            reward = F.softplus(self.score(batch, obs))
            if self.ent_coef:
                # GAIL Lemma A.1 adds the return of -log pi, including future decisions.
                reward = reward - self.ent_coef * batch["logp"]
            batch["rew"] = reward.cpu().numpy()
        return {"discriminator": disc_loss}

    def learn(
        self, batch: Batch | Columns, *, buffer: ReplayBuffer, indices: Array
    ) -> dict[str, float]:
        """Fit the discriminator on both sources and update the policy on the rollout."""
        return self.policy._learn(batch, buffer, indices, self._discriminator_step)
