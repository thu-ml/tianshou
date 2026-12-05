"""Imitation learning and offline variants of Q-learning and actor-critic methods."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F
from torch.optim import Adam

from ..utils.net import MLP
from ..utils.net.common import optimize
from .actor_critic import DDPGPolicy, DiscreteSACPolicy, SACPolicy, TD3Policy
from .base import (
    BasePolicy,
    _forward,
    batch_size,
    index,
    mask,
    masked,
    states,
    weighted,
)
from .dqn import DQNPolicy


class ImitationPolicy(BasePolicy):
    def __init__(self, model, continuous=False, *, optim=Adam):
        super().__init__()
        self.model, self.continuous = model, continuous
        self.optim = optim(model.parameters())

    def act(self, obs, state, valid):
        out, state = _forward(self.model, obs, state)
        action = out.tanh() if self.continuous else masked(out, valid).argmax(-1)
        return action, state

    def update(self, batch, *, buffer=None):
        device = self.device
        x, _ = self.inputs(buffer, batch)
        a = torch.as_tensor(batch["act"], device=device)
        if self.continuous:
            loss = (_forward(self.model, x)[0].tanh() - a).square().mean(-1)
        else:
            loss = F.cross_entropy(
                masked(_forward(self.model, x)[0], mask(batch.get("info", {}))),
                a.long(),
                reduction="none",
            )
        return {"bc": optimize(self.optim, weighted(loss, batch))}


class TD3BCPolicy(TD3Policy):
    def actor_loss(self, x, a, valid):
        pred = _forward(self.actor, x)[0].tanh()
        q = self.values(self.critics, x, pred)[0]
        scale = 2.5 / q.detach().abs().mean().clamp_min(1e-6)
        return F.mse_loss(pred, a) - scale * q.mean()


class CQLPolicy(SACPolicy):
    def __init__(self, *args, cql_weight=1.0, **opts):
        super().__init__(*args, **opts)
        self.cql_weight = cql_weight

    def penalty(self, x, a, q):
        if self.cql_weight == 0:
            return 0
        with torch.no_grad():
            act, logp, _ = self.draw(x, candidates=10)
            random = torch.empty_like(act).uniform_(-1, 1)
        sampled = self.values(self.critics, x, act) - logp
        uniform = self.values(self.critics, x, random) + a.shape[-1] * np.log(2)
        candidates = torch.stack([sampled, uniform], -1)
        return self.cql_weight * (candidates.logsumexp((-2, -1)) - q)


class BCQPolicy(DDPGPolicy):
    def __init__(self, obs_dim, act_dim, net=MLP, *, optim=Adam, **opts):
        actor = net(obs_dim, act_dim, cond=act_dim)
        super().__init__(
            actor,
            [net(obs_dim, 1, cond=act_dim) for _ in range(2)],
            optim=optim,
            **opts,
        )
        self.latent = 2 * act_dim
        self.encoder = net(obs_dim, 2 * self.latent, cond=act_dim)
        self.decoder = net(obs_dim, act_dim, cond=self.latent)
        self.vae_optim = optim(nn.ModuleList([self.encoder, self.decoder]).parameters())

    def perturb(self, actor, x, candidates=None, d=None, h=None):
        shape = (batch_size(x),) if candidates is None else (batch_size(x), candidates)
        z = torch.randn(*shape, self.latent, device=self.device).clamp(-0.5, 0.5)
        raw, d = _forward(self.decoder, x, d, action=z)
        a = raw.tanh().detach()
        delta, h = _forward(actor, x, h, action=a)
        return (a + 0.05 * delta.tanh()).clamp(-1, 1), d, h

    def act(self, obs, state, valid):
        d, h, critic = (None, None, None) if state is None else state
        a, d, h = self.perturb(self.actor, obs, 10, d, h)
        scores, critic = _forward(self.critics[0], obs, critic, action=a)
        best = scores.squeeze(-1).argmax(-1)
        return index(a, best), states(d, h, critic)

    def target_q(self, y, valid):
        a, _, _ = self.perturb(self.actor_old, y, candidates=10)
        q = self.values(self.critics_old, y, a)
        value = 0.75 * q.amin(0) + 0.25 * q.amax(0)
        return value.amax(-1)

    def actor_loss(self, x, a, valid):
        actions, _, _ = self.perturb(self.actor, x)
        return -self.values(self.critics, x, actions)[0].mean()

    def learn(self, batch, x, *target):
        a = batch["act"]
        mu, log_std = _forward(self.encoder, x, action=a)[0].chunk(2, -1)
        log_std = log_std.clamp(-4, 4)
        z = mu + log_std.exp() * torch.randn_like(mu)
        kl = (mu.square() + (2 * log_std).exp() - 1 - 2 * log_std).mean(-1) / 2
        mse = (_forward(self.decoder, x, action=z)[0].tanh() - a).square().mean(-1)
        vae = optimize(self.vae_optim, weighted(mse + 0.5 * kl, batch))
        metrics, error = super().learn(batch, x, *target)
        return dict(metrics, vae=vae), error


class DiscreteBCQPolicy(DQNPolicy):
    def __init__(
        self, model, imitator, *, unlikely_action_threshold=0.3, optim=Adam, **opts
    ):
        super().__init__(model, eps=0, optim=optim, **opts)
        if not 0 <= unlikely_action_threshold <= 1:
            raise ValueError("expected a relative threshold in [0, 1]")
        self.unlikely_action_threshold = unlikely_action_threshold
        self.imitator, self.imitator_optim = imitator, optim(imitator.parameters())

    def scores(self, net, x, state=None, valid=None):
        behavior, q = (None, None) if state is None else state
        logits, behavior = _forward(self.imitator, x, behavior)
        p = masked(logits, valid).softmax(-1)
        value, q = _forward(net, x, q)
        allowed = p >= self.unlikely_action_threshold * p.amax(-1, keepdim=True)
        return masked(masked(value, valid), allowed), states(behavior, q)

    def learn(self, batch, x, *target):
        a = batch["act"].long()
        logits = masked(_forward(self.imitator, x)[0], mask(batch.get("info", {})))
        ce = F.cross_entropy(logits, a, reduction="none")
        bc = optimize(self.imitator_optim, weighted(ce, batch))
        metrics, error = super().learn(batch, x, *target)
        return dict(metrics, bc=bc), error


class DiscreteCQLPolicy(DQNPolicy):
    def td_loss(self, q, chosen, error):
        return error.square() + q.logsumexp(-1) - chosen


class DiscreteCRRPolicy(DiscreteSACPolicy):
    alpha = 0.0

    def actor_loss(self, x, a, valid):
        dist = Categorical(logits=masked(_forward(self.actor, x)[0], valid))
        with torch.no_grad():
            q = _forward(self.critics[0], x)[0]
            advantage = index(q, a) - (dist.probs * q).sum(-1)
        return -(dist.log_prob(a) * advantage.exp().clamp_max(20)).mean()
