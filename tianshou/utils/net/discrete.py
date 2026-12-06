"""Networks and heads for discrete actions."""

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Adam

from ..._types import Batch, OptimizerFactory, State
from .common import _mlp, features, optimize, vector


class Atari(nn.Sequential):
    @staticmethod
    def encoder(channels: int = 4) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(channels, 32, 8, 4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
        )

    def __init__(self, actions: int, channels: int = 4) -> None:
        super().__init__(self.encoder(channels), nn.Linear(512, actions))

    def forward(self, input: Tensor, state: State = None) -> tuple[Tensor, None]:
        return super().forward(input), None


class NoisyLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features)
        self.ws = nn.Parameter(torch.full_like(self.weight, 0.5 / in_features**0.5))
        self.bs = nn.Parameter(torch.full_like(self.bias, 0.5 / out_features**0.5))

    def noise(self, n: int) -> Tensor:
        x = self.weight.new_empty(n).normal_()
        return x.sign() * x.abs().sqrt()

    def forward(self, input: Tensor) -> Tensor:
        if not self.training:
            return super().forward(input)
        u, v = self.noise(self.in_features), self.noise(self.out_features)
        return F.linear(input, self.weight + self.ws * torch.outer(v, u), self.bias + self.bs * v)


class Dueling(nn.Module):
    def __init__(
        self,
        dim: int,
        actions: int,
        num_atoms: int = 1,
        layer: Callable[[int, int], nn.Module] = nn.Linear,
    ) -> None:
        super().__init__()
        self.num_atoms = num_atoms
        self.advantage = layer(dim, actions * num_atoms)
        self.value = layer(dim, num_atoms)

    def forward(self, z: Tensor) -> Tensor:
        a = self.advantage(z).view(len(z), -1, self.num_atoms)
        return (self.value(z)[:, None] + a - a.mean(1, keepdim=True)).flatten(1)


class QuantileHead(nn.Module):
    def __init__(
        self, encoder: nn.Module, dim: int, actions: int, num_fractions: int | None = None
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.embedding = nn.Sequential(nn.Linear(32, dim), nn.ReLU())
        self.head = nn.Linear(dim, actions)
        if num_fractions is not None:
            self.proposal = nn.Linear(dim, num_fractions)

    def forward(self, h: Tensor, tau: Tensor) -> Tensor:
        cos = (torch.pi * torch.arange(1, 33, device=tau.device) * tau[..., None]).cos()
        return self.head(self.embedding(cos) * h[:, None]).transpose(1, 2)


class IntrinsicCuriosityModule(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        feature_dim: int = 16,
        *,
        optim: OptimizerFactory = Adam,
    ) -> None:
        super().__init__()
        self.encoder = _mlp(obs_dim, feature_dim)
        self.inverse = _mlp(feature_dim * 2, action_dim)
        self.predictor = _mlp(feature_dim + action_dim, feature_dim)
        self.action_dim = action_dim
        self.optim = optim(self.parameters())

    def augment(self, batch: Batch) -> float:
        device = next(self.parameters()).device
        x = self.encoder(vector(features(batch["obs"], device)))
        y = self.encoder(vector(features(batch["obs_next"], device)))
        a = torch.as_tensor(batch["act"], device=device).long()
        logits = self.inverse(torch.cat([x, y], -1))
        pred = self.predictor(torch.cat([x, F.one_hot(a, self.action_dim).float()], -1))
        intrinsic = (pred - y.detach()).square().mean(-1)
        batch["rew"] = batch["rew"] + 0.1 * intrinsic.detach().cpu().numpy()
        return optimize(self.optim, 0.8 * F.cross_entropy(logits, a) + 0.2 * intrinsic.mean())
