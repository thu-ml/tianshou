"""Off-policy actor-critic algorithms for continuous and discrete actions."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal
from torch.optim import Adam

from .policy import _forward, frozen, index, mask, masked, optimize, sync, weighted
from .returns import NStepPolicy, bootstrap


class DDPG(NStepPolicy):
    delay = 1
    use_actor_target = True

    def __init__(self, actor, critics, *, tau=0.005, optim=Adam, **opts):
        super().__init__(**opts)
        self.actor = actor
        self.q = nn.ModuleList(critics)
        self.old = frozen(self.q)
        self.actor_old = frozen(actor) if self.use_actor_target else None
        self.actor_opt, self.q_opt = (
            optim(actor.parameters()),
            optim(self.q.parameters()),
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
        return self.values(self.old, y, _forward(self.actor_old, y)[0].tanh())[0]

    def actor_loss(self, x, a, valid):
        return -self.values(self.q, x, _forward(self.actor, x)[0].tanh())[0].mean()

    def penalty(self, x, a, q):
        return 0

    def learn(self, b, x, r, d, y, valid):
        a = b["act"]
        with torch.no_grad():
            target = bootstrap(r, d, self.target_q(y, valid))
        q = self.values(self.q, x, a)
        td = q - target
        loss = weighted(td.square() + self.penalty(x, a, q), b)
        stats = {"critic": optimize(self.q_opt, loss)}
        self.updates += 1
        if self.updates % self.delay == 0:
            stats["actor"] = optimize(
                self.actor_opt, self.actor_loss(x, a, mask(b.get("info", {})))
            )
            sync(self.old, self.q, self.tau)
            if self.actor_old is not None:
                sync(self.actor_old, self.actor, self.tau)
        return stats, td.abs().amax(0)


class TD3(DDPG):
    delay = 2

    def target_q(self, y, valid):
        a = _forward(self.actor_old, y)[0].tanh()
        noise = (0.2 * torch.randn_like(a)).clamp(-0.5, 0.5)
        return self.values(self.old, y, (a + noise).clamp(-1, 1)).amin(0)


class SAC(DDPG):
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
        return self.soft_value(self.old, y, valid)

    def actor_loss(self, x, a, valid):
        return -self.soft_value(self.q, x, valid).mean()


class REDQ(SAC):
    def target_q(self, y, valid):
        i, j = np.random.choice(len(self.old), 2, replace=False)
        return self.soft_value((self.old[i], self.old[j]), y, valid)

    def actor_loss(self, x, a, valid):
        act, logp, _ = self.draw(x)
        return (self.alpha * logp - self.values(self.q, x, act).mean(0)).mean()


class DiscreteSAC(DDPG):
    use_actor_target = False
    alpha = 0.2

    def target_q(self, y, valid):
        return self.soft_value(self.old, y, valid)

    def actor_loss(self, x, a, valid):
        return -self.soft_value(self.q, x, valid).mean()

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
