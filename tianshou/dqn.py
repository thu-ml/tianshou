"""Discrete Q-learning with scalar, categorical and quantile targets."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam

from .policy import (
    _forward,
    batch_size,
    frozen,
    index,
    mask,
    masked,
    optimize,
    sync,
    weighted,
)
from .returns import NStepPolicy, bootstrap


class DQN(NStepPolicy):
    def __init__(self, q, *, double=True, eps=0.1, optim=Adam, **opts):
        super().__init__(**opts)
        self.q, self.old, self.opt = q, frozen(q), optim(q.parameters())
        self.double, self.eps = double, eps

    def scores(self, net, obs, state=None, valid=None):
        q, state = _forward(net, obs, state)
        return masked(q, valid), state

    def act(self, obs, state, valid):
        q, state = self.scores(self.q, obs, state, valid)
        greedy = q.argmax(-1)
        if self.training and self.eps:
            random = masked(torch.rand_like(q), valid).argmax(-1)
            explore = torch.rand_like(greedy, dtype=torch.float32) < self.eps
            greedy = torch.where(explore, random, greedy)
        return greedy, state

    def greedy(self, y, valid):
        q, _ = self.scores(self.q if self.double else self.old, y, valid=valid)
        return q.argmax(-1)

    def objective(self, x, a, r, d, y, valid, current=None):
        with torch.no_grad():
            target = bootstrap(
                r, d, index(_forward(self.old, y)[0], self.greedy(y, valid))
            )
        q = _forward(self.q, x)[0]
        chosen = index(q, a)
        error = chosen - target
        return self.td_loss(masked(q, current), chosen, error), error

    def td_loss(self, q, chosen, error):
        return error.square()

    def learn(self, b, x, r, d, y, valid):
        loss, error = self.objective(
            x, b["act"].long(), r, d, y, valid, mask(b.get("info", {}))
        )
        value = optimize(self.opt, weighted(loss, b))
        sync(self.old, self.q, 0.05)
        return {"q": value}, error


class Dueling(nn.Module):
    def __init__(self, dim, actions, atoms=1, layer=nn.Linear):
        super().__init__()
        self.atoms = atoms
        self.advantage = layer(dim, actions * atoms)
        self.value = layer(dim, atoms)

    def forward(self, z):
        a = self.advantage(z).view(len(z), -1, self.atoms)
        return (self.value(z)[:, None] + a - a.mean(1, keepdim=True)).flatten(1)


class BranchingDQN(DQN):
    def __init__(self, q, branches, **opts):
        super().__init__(q, **opts)
        self.branches = branches

    def scores(self, net, x, state=None, valid=None):
        z, state = _forward(net, x, state)
        adv = z[:, 1:].reshape(len(z), self.branches, -1)
        q = z[:, :1, None] + adv - adv.mean(-1, keepdim=True)
        return masked(q, valid), state

    def objective(self, x, a, r, d, y, valid, current=None):
        with torch.no_grad():
            action = self.greedy(y, valid)
            v = self.scores(self.old, y)[0].gather(-1, action[..., None])
            target = bootstrap(r, d, v.squeeze(-1).mean(-1))
        error = (
            self.scores(self.q, x)[0].gather(-1, a[..., None]).squeeze(-1)
            - target[:, None]
        )
        return error.square().mean(-1), error.abs().mean(-1)


class C51(DQN):
    def __init__(self, q, atoms=51, limit=10, **opts):
        super().__init__(q, **opts)
        if type(atoms) is not int or atoms < 2 or limit <= 0:
            raise ValueError("need at least two atoms and a positive support limit")
        self.register_buffer(
            "support", torch.linspace(-limit, limit, atoms, device=self.device)
        )

    def logits(self, net, x, state=None):
        z, state = _forward(net, x, state)
        return z.view(len(z), -1, len(self.support)), state

    def scores(self, net, x, state=None, valid=None):
        logits, state = self.logits(net, x, state)
        return masked(logits.softmax(-1) @ self.support, valid), state

    def objective(self, x, a, r, d, y, valid, current=None):
        with torch.no_grad():
            prob = index(self.logits(self.old, y)[0], self.greedy(y, valid)).softmax(-1)
            z = self.support
            prob = torch.where(d[:, None] == 0, 1 / len(z), prob)
            ret = (r[:, None] + d[:, None] * z).clamp(z[0], z[-1])
            pos = (ret - z[0]) * (len(z) - 1) / (z[-1] - z[0])
            lo = pos.floor().long().clamp(0, len(z) - 1)
            hi = (lo + 1).clamp(max=len(z) - 1)
            mass = torch.zeros_like(prob)
            mass.scatter_add_(1, lo, prob * (1 - (pos - lo)))
            mass.scatter_add_(1, hi, prob * (pos - lo))
        ce = -(mass * index(self.logits(self.q, x)[0], a).log_softmax(-1)).sum(-1)
        return ce, ce


class QRDQN(DQN):
    def __init__(self, q, count=16, **opts):
        super().__init__(q, **opts)
        self.count = count

    def distribution(self, net, x, state=None):
        raw, state = _forward(net, x, state)
        tau = (torch.arange(self.count, device=raw.device) + 0.5) / self.count
        q = raw.view(len(raw), -1, self.count)
        return dict(q=q, tau=tau.expand(len(raw), -1), mass=1 / self.count), state

    def scores(self, net, x, state=None, valid=None):
        out, state = self.distribution(net, x, state)
        return masked((out["q"] * out["mass"]).sum(-1), valid), state

    def objective(self, x, a, r, d, y, valid, current=None):
        with torch.no_grad():
            old, _ = self.distribution(self.old, y)
            target = bootstrap(
                r[:, None], d[:, None], index(old["q"], self.greedy(y, valid))
            )
        out, _ = self.distribution(self.q, x)
        pred = index(out["q"], a)
        diff = target[:, None, :] - pred[:, :, None]
        huber = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none")
        quantile = (out["tau"][:, :, None] - (diff.detach() < 0).float()).abs()
        loss = (huber * quantile).mean(-1).sum(-1)
        if "loss" in out:
            loss = loss + index(out["loss"], a)
        return loss, diff.detach().abs().mean((1, 2))


class QuantileHead(nn.Module):
    def __init__(self, encoder, dim, actions, fractions=None):
        super().__init__()
        self.encoder = encoder
        self.embedding = nn.Sequential(nn.Linear(32, dim), nn.ReLU())
        self.head = nn.Linear(dim, actions)
        if fractions is not None:
            self.proposal = nn.Linear(dim, fractions)

    def forward(self, h, tau):
        cos = (torch.pi * torch.arange(1, 33, device=tau.device) * tau[..., None]).cos()
        return self.head(self.embedding(cos) * h[:, None]).transpose(1, 2)


class IQN(QRDQN):
    def distribution(self, net, x, state=None):
        tau = torch.rand(batch_size(x), self.count, device=self.device)
        h, state = _forward(net.encoder, x, state)
        return dict(q=net(h, tau), tau=tau, mass=1 / self.count), state


class FQF(QRDQN):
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
