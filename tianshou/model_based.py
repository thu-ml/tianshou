"""Examples of planning and learning from short model rollouts."""

import torch
from optree import tree_map
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam

from .net import _mlp
from .policy import Policy, features, masked, optimize


class Dynamics(nn.Module):
    # Discrete actions, continuous observations. Local to the example.
    def __init__(self, dim, actions, *, optim=Adam):
        super().__init__()
        self.actions = actions
        self.net = _mlp(dim + actions, dim + 2)
        self.opt = optim(self.net.parameters())

    def forward(self, x, a):
        raw = self.net(torch.cat([x, F.one_hot(a.long(), self.actions).float()], -1))
        return x + raw[:, :-2], raw[:, -2], raw[:, -1]

    def fit(self, b):
        device = next(self.parameters()).device
        y, r, logit = self(
            features(b["obs"], device), torch.as_tensor(b["act"], device=device)
        )
        loss = F.mse_loss(y, features(b["obs_next"], device)) + F.mse_loss(
            r, torch.as_tensor(b["rew"], device=device)
        )
        loss += F.binary_cross_entropy_with_logits(
            logit, torch.as_tensor(b["terminated"], dtype=torch.float32, device=device)
        )
        return {"model": optimize(self.opt, loss)}


class Planner(Policy):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def act(self, x, state, valid):
        # Two-step lookahead. Replan after the next real observation.
        n = self.model.actions
        actions = torch.arange(n, device=x.device).repeat(len(x))
        y, reward, logit = self.model(x.repeat_interleave(n, 0), actions)
        _, r2, _ = self.model(y.repeat_interleave(n, 0), actions.repeat(n))
        score = reward + 0.99 * (1 - logit.sigmoid()) * r2.view(-1, n).amax(-1)
        return masked(score.view(-1, n), valid).argmax(-1), None

    def update(self, b, *, replay=None):
        if replay is not None:
            replay.check(b)
        return self.model.fit(b)


class ShortRollout(Policy):
    def __init__(self, inner, model, virtual):
        super().__init__()
        self.inner, self.model, self.virtual = inner, model, virtual

    def act(self, obs, state, valid):
        return self.inner.act(obs, state, valid)

    @torch.no_grad()
    def imagine(self, x):
        stream = torch.arange(len(x), device=x.device)
        state = None
        for t in range(2):
            a, state = self.inner.act(x, state, None)
            y, r, logit = self.model(x, a)
            done = logit > 0
            self.virtual.add(
                {
                    "obs": x.cpu().numpy(),
                    "act": a.int().cpu().numpy(),
                    "rew": r.cpu().numpy(),
                    "obs_next": y.cpu().numpy(),
                    "terminated": done.cpu().numpy(),
                    "truncated": ((t == 1) & ~done).cpu().numpy(),
                    "stream": stream.cpu().numpy(),
                    "info": {},
                    "info_next": {},
                }
            )
            x, stream = y[~done], stream[~done]
            state = tree_map(lambda h, done=done: h[~done], state)
            if not len(x):
                break

    def update(self, b, *, replay):
        replay.check(b)
        fit = self.model.fit(b)
        self.imagine(features(b["obs"], self.device))
        real = self.inner.update(b, replay=replay)
        imagined = self.virtual.sample(len(b["act"]), history_len=b.get("history_len"))
        return {
            "fit": fit,
            "real": real,
            "simulated": self.inner.update(imagined, replay=self.virtual),
        }
