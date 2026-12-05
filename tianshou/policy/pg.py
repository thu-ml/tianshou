"""Segmented advantages, policy gradients and adversarial imitation."""

import numpy as np
import torch
from torch.distributions import Categorical, Independent, Normal, kl_divergence
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.optim import Adam

from ..data import take
from ..utils.net.common import features, optimize
from .base import BasePolicy, _forward, mask, masked, states


def gae(batch, value, tail, gamma, gae_lambda):
    tail = tail.masked_fill(
        torch.as_tensor(batch["terminated"], device=value.device), 0
    )
    td = torch.as_tensor(batch["rew"], device=value.device) + gamma * tail - value
    for i in reversed(range(len(td) - 1)):
        if not batch["end"][i]:
            td[i] += gamma * gae_lambda * td[i + 1]
    return td


class PGPolicy(BasePolicy):
    save_state = True

    def __init__(
        self,
        actor,
        critic=None,
        *,
        continuous=False,
        discount_factor=0.99,
        gae_lambda=0.95,
        icm=None,
        optim=Adam,
    ):
        super().__init__()
        if not 0 <= discount_factor <= 1 or not 0 <= gae_lambda <= 1:
            raise ValueError("invalid discount or GAE parameter")
        self.actor, self.critic = actor, critic
        self.continuous, self.gamma = continuous, discount_factor
        self.gae_lambda = gae_lambda
        self.optim = optim(self.parameters())
        self.icm = icm

    def evaluate(self, obs, state, valid):
        if self.critic is None:
            params, state = _forward(self.actor, obs, state)
            return self.distribution(params, valid), None, state
        h, c = (None, None) if state is None else state
        params, h = _forward(self.actor, obs, h)
        value, c = _forward(self.critic, obs, c)
        return self.distribution(params, valid), value.flatten(), states(h, c)

    def value(self, obs, state):
        if self.critic is None:
            (_, value), _ = _forward(self.actor, obs, state)
        else:
            value, _ = _forward(self.critic, obs, None if state is None else state[1])
        return value.flatten()

    def distribution(self, params, valid):
        if self.continuous:
            mu, log_std = params.chunk(2, -1)
            return Independent(Normal(mu, log_std.clamp(-5, 2).exp()), 1)
        return Categorical(logits=masked(params, valid))

    def act(self, obs, state, valid):
        dist, _, state = self.evaluate(obs, state, valid)
        a = dist.sample() if self.training else dist.mode
        return (a.tanh() if self.continuous else a), state

    def likelihood(self, dist, batch):
        a = torch.as_tensor(batch["act"])
        if self.continuous:
            a = a.clamp(-1 + 1e-6, 1 - 1e-6)
            return dist.log_prob(a.atanh()) - torch.log(1 - a.square()).sum(-1)
        return dist.log_prob(a)

    def prepare(self, batch, x):
        return {} if self.icm is None else {"icm": self.icm.augment(batch)}

    def update(self, batch, *, buffer):
        device = self.device
        x = self.inputs(buffer, batch)
        batch = dict(batch)
        extra = self.prepare(batch, x)
        batch["act"] = torch.as_tensor(batch["act"], device=device)
        with torch.no_grad():
            old, v, state = self.evaluate(*x, mask(batch["info"]))
            batch["logp"] = self.likelihood(old, batch)
            if v is None:
                v = tail = torch.zeros(len(batch["act"]), device=device)
                gae_lambda = 1.0
            else:
                tail = self.value(features(batch["obs_next"], device), state)
                gae_lambda = self.gae_lambda
            adv = gae(batch, v, tail, self.gamma, gae_lambda)
            batch["adv"], batch["returns"] = adv, adv + v
        return self.learn(buffer, batch, old, x) | extra

    def loss(self, batch, logp):
        return -(batch["adv"] * logp).mean()

    def learn(self, buffer, batch, old, x):
        return {"policy": self.update_minibatch(batch, x)}

    def update_minibatch(self, batch, x):
        dist, value, _ = self.evaluate(*x, mask(batch["info"]))
        loss = self.loss(batch, self.likelihood(dist, batch))
        if value is not None:
            mse = F.mse_loss(value, batch["returns"])
            loss += 0.5 * mse - 0.01 * dist.entropy().mean()
        return optimize(self.optim, loss)


class A2CPolicy(PGPolicy):
    def evaluate(self, obs, state, valid):
        if self.critic is not None:
            return super().evaluate(obs, state, valid)
        (params, value), state = _forward(self.actor, obs, state)
        return self.distribution(params, valid), value.flatten(), state


class PPOPolicy(A2CPolicy):
    def __init__(self, *args, repeat=2, batch_size=32, **opts):
        super().__init__(*args, **opts)
        if any(type(k) is not int or k < 1 for k in (repeat, batch_size)):
            raise ValueError("repeat and batch_size must be positive integers")
        self.repeat, self.batch_size = repeat, batch_size

    def loss(self, batch, logp):
        adv = batch["adv"]
        ratio = (logp - batch["logp"]).exp()
        return -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()

    def learn(self, buffer, batch, old, x):
        values = []
        device = batch["act"].device
        tensors = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}
        arrays = {k: v for k, v in batch.items() if k not in tensors}
        for _ in range(self.repeat):
            order = np.random.permutation(len(batch["act"]))
            index = torch.as_tensor(order, device=device)
            shuffled = {k: v.index_select(0, index) for k, v in tensors.items()}
            for start in range(0, len(order), self.batch_size):
                sl = slice(start, start + self.batch_size)
                part = take(arrays, order[sl])
                part.update({k: v[sl] for k, v in shuffled.items()})
                values.append(self.update_minibatch(part, self.inputs(buffer, part)))
        return {"policy": float(np.mean(values))}


def flatgrad(y, params, graph=False):
    grads = torch.autograd.grad(y, params, create_graph=graph, retain_graph=graph)
    return parameters_to_vector(grads)


def conjugate_gradient(product, g):
    x = torch.zeros_like(g)
    residual = direction = g
    for _ in range(10):
        mag = residual.dot(residual)
        if mag < 1e-12:
            break
        v = product(direction)
        step = mag / direction.dot(v).clamp_min(1e-12)
        x += step * direction
        residual = residual - step * v
        direction = residual + (residual.dot(residual) / mag) * direction
    return x


class NPGPolicy(A2CPolicy):
    backtracks = 0

    def __init__(self, actor, critic, **opts):
        super().__init__(actor, critic, **opts)

    def learn(self, buffer, batch, old, x):
        obs, state = x
        h = None if state is None else state[0]
        params = list(self.actor.parameters())

        def objective():
            dist = self.distribution(
                _forward(self.actor, obs, h)[0], mask(batch["info"])
            )
            ratio = (self.likelihood(dist, batch) - batch["logp"]).exp()
            gain = (ratio * batch["adv"]).mean()
            return gain, kl_divergence(old, dist).mean()

        gain, _ = objective()
        gradient = flatgrad(gain, params)

        def fisher(v):
            slope = flatgrad(objective()[1], params, True)
            return flatgrad(slope.dot(v), params) + 0.1 * v

        step = conjugate_gradient(fisher, gradient)
        start = parameters_to_vector(params).detach()
        if self.backtracks:
            step *= torch.sqrt(0.02 / step.dot(fisher(step)).clamp_min(1e-12))
        else:
            step *= 0.01
        with torch.no_grad():
            for j in range(self.backtracks + 1):
                vector_to_parameters(start + step * 0.5**j, params)
                better, kl = objective()
                if not self.backtracks or (better > gain and kl <= 0.01):
                    break
            else:
                vector_to_parameters(start, params)
            new, kl = objective()
        loss = F.mse_loss(self.value(*x), batch["returns"])
        return {
            "value": optimize(self.optim, loss),
            "gain": new.item(),
            "kl": kl.item(),
        }


class TRPOPolicy(NPGPolicy):
    backtracks = 10


class GAILPolicy(PPOPolicy):
    def __init__(
        self, actor, critic, expert_buffer, disc_net, actions, *, optim=Adam, **opts
    ):
        super().__init__(actor, critic, optim=optim, **opts)
        self.expert_buffer, self.disc_net, self.actions = (
            expert_buffer,
            disc_net,
            actions,
        )
        self.disc_optim = optim(disc_net.parameters())

    def score(self, batch, x):
        a = torch.as_tensor(batch["act"], device=self.device)
        if not self.continuous:
            a = F.one_hot(a.long(), self.actions).float()
        return _forward(self.disc_net, x, action=a)[0].flatten()

    def prepare(self, batch, x):
        expert = self.expert_buffer.sample(
            len(batch["act"]), history_len=batch.get("history_len")
        )
        x_expert, _ = self.inputs(self.expert_buffer, expert)
        obs, _ = x
        loss = (
            F.softplus(-self.score(expert, x_expert)).mean()
            + F.softplus(self.score(batch, obs)).mean()
        )
        disc_loss = optimize(self.disc_optim, loss)
        batch["rew"] = F.softplus(self.score(batch, obs)).detach().cpu().numpy()
        return dict(super().prepare(batch, x), discriminator=disc_loss)
