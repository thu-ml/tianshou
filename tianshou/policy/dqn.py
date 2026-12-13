"""Discrete Q-learning with scalar, categorical and quantile targets."""

import math
from functools import partial
from typing import NotRequired, Unpack, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Adam, RMSprop
from typing_extensions import TypedDict

from .._types import Columns, Input, OptimizerFactory, State
from ..utils.net import QuantileHead
from ..utils.net.common import optimize
from .base import (
    _forward,
    batch_size,
    index,
    mask,
    masked,
    soft_update,
    weighted,
)
from .returns import NStepArgs, NStepFields, NStepPolicy, NStepReturn, bootstrap


class DQNPolicy(NStepPolicy):
    def __init__(
        self,
        model: nn.Module,
        *,
        discount_factor: float = 0.99,
        is_double: bool = True,
        eps: float = 0.1,
        tau: float | None = None,
        target_update_freq: int | None = None,
        clip_loss_grad: bool = False,
        optim: OptimizerFactory = Adam,
        **opts: Unpack[NStepArgs],
    ) -> None:
        super().__init__(gamma=discount_factor, **opts)
        if target_update_freq is not None:
            if type(target_update_freq) is not int or target_update_freq < 0 or tau is not None:
                raise ValueError("use either tau or a nonnegative target_update_freq")
            tau = 1.0
        self.tau = 0.05 if tau is None else tau
        if not 0 <= self.tau <= 1:
            raise ValueError("tau must be in [0, 1]")
        self.target_update_freq = 1 if target_update_freq is None else target_update_freq
        self.updates = 0
        self.model = model
        self.model_old = self._target(model) if self.target_update_freq else model
        self.optim = optim(model.parameters())
        self.is_double, self.clip_loss_grad = is_double, clip_loss_grad
        self.set_eps(eps)

    def set_eps(self, eps: float) -> None:
        """Set the probability of choosing a random legal action during training."""
        if not 0 <= eps <= 1:
            raise ValueError("eps must be in [0, 1]")
        self.eps = eps

    def _action_scores(
        self, net: nn.Module, obs: Input, state: State = None, valid: Tensor | None = None
    ) -> tuple[Tensor, State]:
        q, state = _forward(net, obs, state)
        return masked(q, valid), state

    def act(self, obs: Input, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        q, state = self._action_scores(self.model, obs, state, valid)
        greedy = q.argmax(-1)
        if self.training and self.eps:
            random = masked(torch.rand_like(q), valid).argmax(-1)
            explore = torch.rand_like(greedy, dtype=torch.float32) < self.eps
            greedy = torch.where(explore, random, greedy)
        return greedy, state

    def greedy(self, y: Input, valid: Tensor | None) -> Tensor:
        q, _ = self._action_scores(self.model if self.is_double else self.model_old, y, valid=valid)
        return q.argmax(-1)

    def objective(
        self, x: Input, a: Tensor, returns: NStepReturn, current: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        y, valid = returns.obs_next, returns.mask_next
        with torch.no_grad():
            if self.is_double:
                v = index(_forward(self.model_old, y)[0], self.greedy(y, valid))
            else:
                v = self._action_scores(self.model_old, y, valid=valid)[0].amax(-1)
            target = bootstrap(returns.reward, returns.discount, v)
        q = _forward(self.model, x)[0]
        chosen = index(q, a)
        error = chosen - target
        return self.td_loss(masked(q, current), chosen, error), error

    def td_loss(self, q: Tensor, chosen: Tensor, error: Tensor) -> Tensor:
        if self.clip_loss_grad:
            return F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
        return error.square()

    def _fit(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        loss, error = self.objective(x, batch["act"].long(), returns, mask(batch.get("info", {})))
        return {"loss": optimize(self.optim, weighted(loss, batch.get("weight")))}, error

    def optimize_batch(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        result = self._fit(batch, x, returns)
        self.updates += 1
        if self.target_update_freq and self.updates % self.target_update_freq == 0:
            soft_update(self.model_old, self.model, self.tau)
        return result


class _QFields(NStepFields, total=False):
    discount_factor: float
    is_double: bool
    tau: float | None
    target_update_freq: int | None


class _DQNArgs(_QFields, total=False, closed=True):
    eps: float
    optim: OptimizerFactory


class BranchingDQNPolicy(DQNPolicy):
    def __init__(self, model: nn.Module, num_branches: int, **opts: Unpack[_DQNArgs]) -> None:
        super().__init__(model, **opts)
        self.num_branches = num_branches

    def _advantages(self, z: Tensor) -> Tensor:
        return z[:, 1:].reshape(len(z), self.num_branches, -1)

    def _action_scores(
        self, net: nn.Module, obs: Input, state: State = None, valid: Tensor | None = None
    ) -> tuple[Tensor, State]:
        z, state = _forward(net, obs, state)
        # A large offset shared by the branch can round distinct advantages to a tie.
        return masked(self._advantages(z), valid), state

    def _values(self, z: Tensor, action: Tensor) -> Tensor:
        adv = self._advantages(z)
        return z[:, :1] + adv.gather(-1, action[..., None]).squeeze(-1) - adv.mean(-1)

    def objective(
        self, x: Input, a: Tensor, returns: NStepReturn, current: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        y, valid = returns.obs_next, returns.mask_next
        with torch.no_grad():
            z, _ = _forward(self.model_old, y)
            action = (
                self.greedy(y, valid)
                if self.is_double
                else masked(self._advantages(z), valid).argmax(-1)
            )
            target = bootstrap(returns.reward, returns.discount, self._values(z, action).mean(-1))
        error = self._values(_forward(self.model, x)[0], a) - target[:, None]
        return error.square().mean(-1), error.abs().sum(-1)


def _support(num_atoms: int, low: float, high: float, device: torch.device) -> Tensor:
    if type(num_atoms) is not int or num_atoms < 2:
        raise ValueError("num_atoms must be an integer of at least two")
    if not -math.inf < low < high < math.inf:
        raise ValueError("expected finite v_min < v_max")
    z = torch.linspace(low, high, num_atoms, device=device)
    if not torch.isfinite(z).all() or not (z[1:] > z[:-1]).all():
        raise ValueError("support atoms must be finite and distinct at the chosen precision")
    return z


def _categorical_loss(
    z: Tensor, logits: Tensor, prob: Tensor, returns: NStepReturn
) -> tuple[Tensor, Tensor]:
    r, d = returns.reward, returns.discount
    prob = torch.where(d[:, None] == 0, 1 / len(z), prob)
    ret = (r[:, None] + d[:, None] * z).clamp(z[0], z[-1])
    hi = torch.searchsorted(z, ret).clamp_(1, len(z) - 1)
    lo = hi - 1
    right = (ret - z[lo]) / (z[hi] - z[lo])
    mass = torch.zeros_like(prob)
    mass.scatter_add_(1, lo, prob * (1 - right))
    mass.scatter_add_(1, hi, prob * right)
    logp = logits.log_softmax(-1)
    ce = -(mass * logp.masked_fill(mass == 0, 0)).sum(-1)
    # Sum m log(m/p) + p - m. This avoids subtracting two entropies near equality.
    m = mass.clamp_min(torch.finfo(mass.dtype).tiny)
    diff = logp.detach() - m.log()
    kl = torch.where(mass > 0, m * (diff.expm1() - diff), logp.detach().exp())
    return ce, kl.sum(-1).clamp_min(0)


class C51Policy(DQNPolicy):
    support: Tensor

    def __init__(
        self,
        model: nn.Module,
        num_atoms: int = 51,
        *,
        v_min: float = -10.0,
        v_max: float = 10.0,
        **opts: Unpack[_DQNArgs],
    ) -> None:
        super().__init__(model, **opts)
        self.register_buffer("support", _support(num_atoms, v_min, v_max, self.device))

    def logits(self, net: nn.Module, x: Input, state: State = None) -> tuple[Tensor, State]:
        z, state = _forward(net, x, state)
        return z.view(len(z), -1, len(self.support)), state

    def _action_scores(
        self, net: nn.Module, obs: Input, state: State = None, valid: Tensor | None = None
    ) -> tuple[Tensor, State]:
        logits, state = self.logits(net, obs, state)
        return masked(logits.softmax(-1) @ self.support, valid), state

    def objective(
        self, x: Input, a: Tensor, returns: NStepReturn, current: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        y, valid = returns.obs_next, returns.mask_next
        with torch.no_grad():
            logits, _ = self.logits(self.model_old, y)
            if self.is_double:
                prob = index(logits, self.greedy(y, valid)).softmax(-1)
            else:
                dist = logits.softmax(-1)
                prob = index(dist, masked(dist @ self.support, valid).argmax(-1))
        chosen = index(self.logits(self.model, x)[0], a)
        return _categorical_loss(self.support, chosen, prob, returns)


class Quantiles(TypedDict):
    q: Tensor
    tau: Tensor
    mass: float | Tensor
    loss: NotRequired[Tensor]


class _QuantilePolicy(DQNPolicy):
    def distribution(
        self, net: nn.Module, x: Input, state: State = None
    ) -> tuple[Quantiles, State]:
        raise NotImplementedError

    def _action_scores(
        self, net: nn.Module, obs: Input, state: State = None, valid: Tensor | None = None
    ) -> tuple[Tensor, State]:
        out, state = self.distribution(net, obs, state)
        return masked((out["q"] * out["mass"]).sum(-1), valid), state

    def _target_quantiles(self, y: Input, valid: Tensor | None, tau: Tensor) -> Tensor:
        old, _ = self.distribution(self.model_old, y)
        if self.is_double:
            action = self.greedy(y, valid)
        else:
            action = masked((old["q"] * old["mass"]).sum(-1), valid).argmax(-1)
        return index(old["q"], action)

    def _prediction_and_target(self, x: Input, returns: NStepReturn) -> tuple[Quantiles, Tensor]:
        out, _ = self.distribution(self.model, x)
        with torch.no_grad():
            v = self._target_quantiles(returns.obs_next, returns.mask_next, out["tau"])
            target = bootstrap(returns.reward[:, None], returns.discount[:, None], v)
        return out, target

    def objective(
        self, x: Input, a: Tensor, returns: NStepReturn, current: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        out, target = self._prediction_and_target(x, returns)
        return self.quantile_loss(out, a, target, current)

    def quantile_loss(
        self, out: Quantiles, a: Tensor, target: Tensor, current: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        pred = index(out["q"], a)
        diff = target[:, None, :] - pred[:, :, None]
        huber = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none")
        quantile = (out["tau"][:, :, None] - (diff.detach() < 0).float()).abs()
        loss = (huber * quantile).mean(-1).sum(-1)
        priority = loss.detach()
        if "loss" in out:
            loss = loss + index(out["loss"], a)
        return loss, priority


class QRDQNPolicy(_QuantilePolicy):
    def __init__(self, model: nn.Module, num_quantiles: int = 16, **opts: Unpack[_DQNArgs]) -> None:
        super().__init__(model, **opts)
        if type(num_quantiles) is not int or num_quantiles < 1:
            raise ValueError("num_quantiles must be a positive integer")
        self.num_quantiles = num_quantiles

    def distribution(
        self, net: nn.Module, x: Input, state: State = None
    ) -> tuple[Quantiles, State]:
        raw, state = _forward(net, x, state)
        tau = (torch.arange(self.num_quantiles, device=raw.device) + 0.5) / self.num_quantiles
        q = raw.view(len(raw), -1, self.num_quantiles)
        return {"q": q, "tau": tau.expand(len(raw), -1), "mass": 1 / self.num_quantiles}, state


class IQNPolicy(QRDQNPolicy):
    def _target_quantiles(self, y: Input, valid: Tensor | None, tau: Tensor) -> Tensor:
        action = self.greedy(y, valid)
        # IQN Algorithm 1 samples fresh fractions after selecting the action.
        old, _ = self.distribution(self.model_old, y)
        return index(old["q"], action)

    def distribution(
        self, net: nn.Module, x: Input, state: State = None
    ) -> tuple[Quantiles, State]:
        net = cast(QuantileHead, net)
        tau = torch.rand(batch_size(x), self.num_quantiles, device=self.device)
        h, state = _forward(net.encoder, x, state)
        return {"q": net(h, tau), "tau": tau, "mass": 1 / self.num_quantiles}, state


class FQFPolicy(_QuantilePolicy):
    def __init__(
        self,
        model: nn.Module,
        *,
        fraction_optim: OptimizerFactory | None = None,
        **opts: Unpack[_DQNArgs],
    ) -> None:
        proposal = getattr(model, "proposal", None)
        if not isinstance(proposal, nn.Module):
            raise ValueError("FQF needs a fraction proposal. Set num_fractions on QuantileHead.")
        fractions = set(proposal.parameters())
        optim = opts.get("optim", partial(Adam, lr=5e-5, eps=3.125e-4))
        opts["optim"] = lambda params: optim(p for p in params if p not in fractions)
        super().__init__(model, **opts)
        if fraction_optim is None:
            fraction_optim = partial(RMSprop, lr=2.5e-9, alpha=0.95, eps=1e-5, centered=True)
        self.fraction_optim = fraction_optim(proposal.parameters())

    def _fit(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        self.fraction_optim.zero_grad()
        result = super()._fit(batch, x, returns)
        self.fraction_optim.step()
        return result

    def _target_quantiles(self, y: Input, valid: Tensor | None, tau: Tensor) -> Tensor:
        action = self.greedy(y, valid)
        net = cast(QuantileHead, self.model_old)
        h, _ = _forward(net.encoder, y)
        # FQF Algorithm 1 reuses the current midpoints for the regression target.
        return index(net(h, tau), action)

    def distribution(
        self, net: nn.Module, x: Input, state: State = None
    ) -> tuple[Quantiles, State]:
        net = cast(QuantileHead, net)
        h, state = _forward(net.encoder, x, state)
        mass = net.proposal(h.detach()).softmax(-1)
        edges = mass.cumsum(-1)
        tau = (edges - 0.5 * mass).detach()
        q = net(h, tau)
        out: Quantiles = {"q": q, "tau": tau, "mass": mass.detach()[:, None]}
        if torch.is_grad_enabled():
            interior = edges[:, :-1]
            with torch.no_grad():
                grad = 2 * net(h, interior) - q[:, :, :-1] - q[:, :, 1:]
            # Inject the prescribed derivative without adding an arbitrary value to L.
            out["loss"] = ((interior - interior.detach())[:, None] * grad).sum(-1)
        return out, state
