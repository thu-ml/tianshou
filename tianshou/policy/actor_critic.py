"""Off-policy actor-critic algorithms for continuous and discrete actions."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal
from torch.optim import Adam

from ..utils.net.common import optimize
from .base import _forward, frozen, index, mask, masked, soft_update, weighted
from .returns import NStepPolicy, bootstrap


class DDPGPolicy(NStepPolicy):
    delay = 1
    use_actor_target = True

    def __init__(self, actor, critics, *, tau=0.005, gamma=0.99, optim=Adam, **opts):
        super().__init__(gamma=gamma, **opts)
        self.actor = actor
        self.critics = nn.ModuleList(critics)
        self.critics_old = frozen(self.critics)
        self.actor_old = frozen(actor) if self.use_actor_target else None
        self.actor_optim, self.critic_optim = (
            optim(actor.parameters()),
            optim(self.critics.parameters()),
        )
        self.tau, self.updates = tau, 0

    def act(self, obs, state, valid):
        z, state = _forward(self.actor, obs, state)
        a = z.tanh()
        if self.training:
            a = (a + 0.1 * torch.randn_like(a)).clamp(-1, 1)
        return a, state

    def values(self, nets, x, a):
        return torch.stack([_forward(net, x, action=a)[0].squeeze(-1) for net in nets])

    def target_q(self, y, valid):
        action = _forward(self.actor_old, y)[0].tanh()
        return self.values(self.critics_old, y, action)[0]

    def actor_loss(self, x, a, valid):
        action = _forward(self.actor, x)[0].tanh()
        return -self.values(self.critics, x, action)[0].mean()

    def penalty(self, x, a, q):
        return 0

    def learn(self, batch, x, r, d, y, valid):
        a = batch["act"]
        with torch.no_grad():
            target = bootstrap(r, d, self.target_q(y, valid))
        q = self.values(self.critics, x, a)
        td = q - target
        loss = weighted(td.square() + self.penalty(x, a, q), batch)
        stats = {"critic": optimize(self.critic_optim, loss)}
        self.updates += 1
        if self.updates % self.delay == 0:
            stats["actor"] = optimize(
                self.actor_optim, self.actor_loss(x, a, mask(batch.get("info", {})))
            )
            soft_update(self.critics_old, self.critics, self.tau)
            if self.actor_old is not None:
                soft_update(self.actor_old, self.actor, self.tau)
        return stats, td.abs().amax(0)


class TD3Policy(DDPGPolicy):
    delay = 2

    def target_q(self, y, valid):
        a = _forward(self.actor_old, y)[0].tanh()
        noise = (0.2 * torch.randn_like(a)).clamp(-0.5, 0.5)
        return self.values(self.critics_old, y, (a + noise).clamp(-1, 1)).amin(0)


class SACPolicy(DDPGPolicy):
    use_actor_target = False
    alpha = 0.2

    def draw(self, x, state=None, *, candidates=None):
        params, state = _forward(self.actor, x, state)
        if candidates is not None:
            params = params[:, None].expand(-1, candidates, -1)
        mu, log_std = params.chunk(2, -1)
        dist = Normal(mu, log_std.clamp(-5, 2).exp())
        raw = dist.rsample()
        a = raw.tanh()
        logp = (dist.log_prob(raw) - torch.log(1 - a.square() + 1e-6)).sum(-1)
        return a, logp, state

    def act(self, obs, state, valid):
        if self.training:
            a, _, state = self.draw(obs, state)
            return a, state
        params, state = _forward(self.actor, obs, state)
        return params.chunk(2, -1)[0].tanh(), state

    def soft_value(self, nets, x, valid):
        a, logp, _ = self.draw(x)
        return self.values(nets, x, a).amin(0) - self.alpha * logp

    def target_q(self, y, valid):
        return self.soft_value(self.critics_old, y, valid)

    def actor_loss(self, x, a, valid):
        return -self.soft_value(self.critics, x, valid).mean()


class REDQPolicy(SACPolicy):
    def target_q(self, y, valid):
        i, j = np.random.choice(len(self.critics_old), 2, replace=False)
        return self.soft_value((self.critics_old[i], self.critics_old[j]), y, valid)

    def actor_loss(self, x, a, valid):
        act, logp, _ = self.draw(x)
        return (self.alpha * logp - self.values(self.critics, x, act).mean(0)).mean()


class DiscreteSACPolicy(DDPGPolicy):
    use_actor_target = False
    alpha = 0.2

    def target_q(self, y, valid):
        return self.soft_value(self.critics_old, y, valid)

    def actor_loss(self, x, a, valid):
        return -self.soft_value(self.critics, x, valid).mean()

    def act(self, obs, state, valid):
        logits, state = _forward(self.actor, obs, state)
        logits = masked(logits, valid)
        action = (
            Categorical(logits=logits).sample() if self.training else logits.argmax(-1)
        )
        return action, state

    def values(self, nets, x, a):
        return torch.stack([index(_forward(net, x)[0], a) for net in nets])

    def soft_value(self, nets, x, valid):
        q = torch.stack([_forward(net, x)[0] for net in nets]).amin(0).detach()
        logp = masked(_forward(self.actor, x)[0], valid).log_softmax(-1)
        prob = logp.exp()
        if valid is not None:
            illegal = ~valid.to(q.device)
            logp = logp.masked_fill(illegal, 0)
            q = q.masked_fill(illegal, 0)
        return (prob * (q - self.alpha * logp)).sum(-1)
