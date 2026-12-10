"""Two policies for the discrete control example. Run with python -m examples.discrete."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Adam

from tianshou._types import Array, Columns, Metrics, Obs, OptimizerFactory, State
from tianshou.data import Batch, ReplayBuffer, take
from tianshou.policy import BasePolicy
from tianshou.policy.base import masked
from tianshou.utils.net import MLP
from tianshou.utils.net.common import features, optimize


class Dynamics(nn.Module):
    """Predict the next observation, reward and termination logit for a discrete action."""

    def __init__(self, dim: int, actions: int, *, optim: OptimizerFactory = Adam) -> None:
        super().__init__()
        self.actions = actions
        self.net = MLP(dim + actions, dim + 2)
        self.optim = optim(self.net.parameters())

    def forward(self, x: Tensor, a: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        raw, _ = self.net(torch.cat([x, F.one_hot(a.long(), self.actions).float()], -1))
        return x + raw[:, :-2], raw[:, -2], raw[:, -1]

    def fit(self, batch: Batch | Columns) -> dict[str, float]:
        device = next(self.parameters()).device
        y, r, logit = self(
            features(batch["obs"], device), torch.as_tensor(batch["act"], device=device)
        )
        loss = F.mse_loss(y, features(batch["obs_next"], device)) + F.mse_loss(
            r, torch.as_tensor(batch["rew"], device=device)
        )
        loss += F.binary_cross_entropy_with_logits(
            logit,
            torch.as_tensor(batch["terminated"], dtype=torch.float32, device=device),
        )
        return {"model": optimize(self.optim, loss)}


class Planner(BasePolicy):
    def __init__(self, model: Dynamics, *, gamma: float = 0.99) -> None:
        super().__init__()
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        self.model, self.gamma = model, gamma

    def act(self, obs: Obs, state: State, valid: Tensor | None) -> tuple[Tensor, None]:
        # Two-step lookahead. Replan after the next real observation.
        if not isinstance(obs, Tensor):
            raise TypeError("planning expects vector observations")
        n = self.model.actions
        actions = torch.arange(n, device=obs.device).repeat(len(obs))
        y, reward, logit = self.model(obs.repeat_interleave(n, 0), actions)
        _, r2, _ = self.model(y.repeat_interleave(n, 0), actions.repeat(n))
        score = reward + self.gamma * (1 - logit.sigmoid()) * r2.view(-1, n).amax(-1)
        return masked(score.view(-1, n), valid).argmax(-1), None

    def learn(
        self,
        batch: Batch | Columns,
        *,
        buffer: ReplayBuffer | None = None,
        indices: Array | None = None,
    ) -> dict[str, float]:
        return self.model.fit(batch)


class ShortRollout(BasePolicy):
    def __init__(
        self, policy: BasePolicy, model: Dynamics, model_buffer: ReplayBuffer, *, horizon: int = 2
    ) -> None:
        super().__init__()
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        self.horizon = horizon
        self.policy, self.model, self.model_buffer = policy, model, model_buffer

    def act(self, obs: Obs, state: State, valid: Tensor | None) -> tuple[Tensor, State]:
        return self.policy.act(obs, state, valid)[:2]

    @torch.no_grad()
    def imagine(self, x: Tensor) -> None:
        stream = torch.arange(len(x), device=x.device)
        state = None
        for t in range(self.horizon):
            a, state = self.policy.act(x, state, None)[:2]
            y, r, logit = self.model(x, a)
            done = logit > 0
            self.model_buffer.add(
                {
                    "obs": x.cpu().numpy(),
                    "act": a.int().cpu().numpy(),
                    "rew": r.cpu().numpy(),
                    "obs_next": y.cpu().numpy(),
                    "terminated": done.cpu().numpy(),
                    "truncated": ((t + 1 == self.horizon) & ~done).cpu().numpy(),
                    "stream": stream.cpu().numpy(),
                    "info": {},
                    "info_next": {},
                }
            )
            x, stream = y[~done], stream[~done]
            state = take(state, ~done)
            if not len(x):
                break

    def learn(self, batch: Batch | Columns, *, buffer: ReplayBuffer, indices: Array) -> Metrics:
        if buffer is self.model_buffer:
            raise ValueError("model rollouts need a separate replay buffer")
        fit = self.model.fit(batch)
        self.imagine(features(batch["obs"], self.device))
        real = self.policy.learn(batch, buffer=buffer, indices=indices)
        return {
            "fit": fit,
            "real": real,
            "simulated": self.policy.update(
                len(batch["act"]), self.model_buffer, history_len=batch.get("history_len")
            ),
        }
