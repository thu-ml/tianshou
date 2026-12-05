"""Discrete Q-learning with scalar, categorical and quantile targets."""

import torch
from torch.nn import functional as F
from torch.optim import Adam

from ..utils.net.common import optimize
from .base import (
    _forward,
    batch_size,
    frozen,
    index,
    mask,
    masked,
    soft_update,
    weighted,
)
from .returns import NStepPolicy, bootstrap


class DQNPolicy(NStepPolicy):
    def __init__(
        self,
        model,
        *,
        discount_factor=0.99,
        is_double=True,
        eps=0.1,
        optim=Adam,
        **opts,
    ):
        super().__init__(gamma=discount_factor, **opts)
        self.model, self.model_old, self.optim = (
            model,
            frozen(model),
            optim(model.parameters()),
        )
        self.is_double, self.eps = is_double, eps

    def set_eps(self, eps):
        """Set the probability of choosing a random legal action during training."""
        self.eps = eps

    def scores(self, net, obs, state=None, valid=None):
        q, state = _forward(net, obs, state)
        return masked(q, valid), state

    def act(self, obs, state, valid):
        q, state = self.scores(self.model, obs, state, valid)
        greedy = q.argmax(-1)
        if self.training and self.eps:
            random = masked(torch.rand_like(q), valid).argmax(-1)
            explore = torch.rand_like(greedy, dtype=torch.float32) < self.eps
            greedy = torch.where(explore, random, greedy)
        return greedy, state

    def greedy(self, y, valid):
        q, _ = self.scores(
            self.model if self.is_double else self.model_old, y, valid=valid
        )
        return q.argmax(-1)

    def objective(self, x, a, r, d, y, valid, current=None):
        with torch.no_grad():
            target = bootstrap(
                r, d, index(_forward(self.model_old, y)[0], self.greedy(y, valid))
            )
        q = _forward(self.model, x)[0]
        chosen = index(q, a)
        error = chosen - target
        return self.td_loss(masked(q, current), chosen, error), error

    def td_loss(self, q, chosen, error):
        return error.square()

    def learn(self, batch, x, r, d, y, valid):
        loss, error = self.objective(
            x, batch["act"].long(), r, d, y, valid, mask(batch.get("info", {}))
        )
        value = optimize(self.optim, weighted(loss, batch))
        soft_update(self.model_old, self.model, 0.05)
        return {"q": value}, error


class BranchingDQNPolicy(DQNPolicy):
    def __init__(self, model, num_branches, **opts):
        super().__init__(model, **opts)
        self.num_branches = num_branches

    def scores(self, net, x, state=None, valid=None):
        z, state = _forward(net, x, state)
        adv = z[:, 1:].reshape(len(z), self.num_branches, -1)
        q = z[:, :1, None] + adv - adv.mean(-1, keepdim=True)
        return masked(q, valid), state

    def objective(self, x, a, r, d, y, valid, current=None):
        with torch.no_grad():
            action = self.greedy(y, valid)
            v = self.scores(self.model_old, y)[0].gather(-1, action[..., None])
            target = bootstrap(r, d, v.squeeze(-1).mean(-1))
        error = (
            self.scores(self.model, x)[0].gather(-1, a[..., None]).squeeze(-1)
            - target[:, None]
        )
        return error.square().mean(-1), error.abs().mean(-1)


class C51Policy(DQNPolicy):
    def __init__(self, model, num_atoms=51, limit=10, **opts):
        super().__init__(model, **opts)
        if type(num_atoms) is not int or num_atoms < 2 or limit <= 0:
            raise ValueError("need at least two atoms and a positive support limit")
        self.register_buffer(
            "support", torch.linspace(-limit, limit, num_atoms, device=self.device)
        )

    def logits(self, net, x, state=None):
        z, state = _forward(net, x, state)
        return z.view(len(z), -1, len(self.support)), state

    def scores(self, net, x, state=None, valid=None):
        logits, state = self.logits(net, x, state)
        return masked(logits.softmax(-1) @ self.support, valid), state

    def objective(self, x, a, r, d, y, valid, current=None):
        with torch.no_grad():
            prob = index(
                self.logits(self.model_old, y)[0], self.greedy(y, valid)
            ).softmax(-1)
            z = self.support
            prob = torch.where(d[:, None] == 0, 1 / len(z), prob)
            ret = (r[:, None] + d[:, None] * z).clamp(z[0], z[-1])
            pos = (ret - z[0]) * (len(z) - 1) / (z[-1] - z[0])
            lo = pos.floor().long().clamp(0, len(z) - 1)
            hi = (lo + 1).clamp(max=len(z) - 1)
            mass = torch.zeros_like(prob)
            mass.scatter_add_(1, lo, prob * (1 - (pos - lo)))
            mass.scatter_add_(1, hi, prob * (pos - lo))
        ce = -(mass * index(self.logits(self.model, x)[0], a).log_softmax(-1)).sum(-1)
        return ce, ce


class QRDQNPolicy(DQNPolicy):
    def __init__(self, model, num_quantiles=16, **opts):
        super().__init__(model, **opts)
        self.num_quantiles = num_quantiles

    def distribution(self, net, x, state=None):
        raw, state = _forward(net, x, state)
        tau = (
            torch.arange(self.num_quantiles, device=raw.device) + 0.5
        ) / self.num_quantiles
        q = raw.view(len(raw), -1, self.num_quantiles)
        return dict(
            q=q, tau=tau.expand(len(raw), -1), mass=1 / self.num_quantiles
        ), state

    def scores(self, net, x, state=None, valid=None):
        out, state = self.distribution(net, x, state)
        return masked((out["q"] * out["mass"]).sum(-1), valid), state

    def objective(self, x, a, r, d, y, valid, current=None):
        with torch.no_grad():
            old, _ = self.distribution(self.model_old, y)
            target = bootstrap(
                r[:, None], d[:, None], index(old["q"], self.greedy(y, valid))
            )
        out, _ = self.distribution(self.model, x)
        pred = index(out["q"], a)
        diff = target[:, None, :] - pred[:, :, None]
        huber = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none")
        quantile = (out["tau"][:, :, None] - (diff.detach() < 0).float()).abs()
        loss = (huber * quantile).mean(-1).sum(-1)
        if "loss" in out:
            loss = loss + index(out["loss"], a)
        return loss, diff.detach().abs().mean((1, 2))


class IQNPolicy(QRDQNPolicy):
    def distribution(self, net, x, state=None):
        tau = torch.rand(batch_size(x), self.num_quantiles, device=self.device)
        h, state = _forward(net.encoder, x, state)
        return dict(q=net(h, tau), tau=tau, mass=1 / self.num_quantiles), state


class FQFPolicy(QRDQNPolicy):
    def distribution(self, net, x, state=None):
        h, state = _forward(net.encoder, x, state)
        mass = net.proposal(h.detach()).softmax(-1)
        edges = mass.cumsum(-1)
        tau = (edges - 0.5 * mass).detach()
        q = net(h, tau)
        out = dict(q=q, tau=tau, mass=mass.detach()[:, None])
        if torch.is_grad_enabled():
            interior = edges[:, :-1]
            with torch.no_grad():
                grad = 2 * net(h, interior) - q[:, :, :-1] - q[:, :, 1:]
            out["loss"] = (interior[:, None] * grad).sum(-1)
        return out, state
