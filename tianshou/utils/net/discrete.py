"""Networks and heads for discrete actions."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam

from .common import _mlp, features, optimize, vector


class Atari(nn.Sequential):
    @staticmethod
    def encoder(channels=4):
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

    def __init__(self, actions, channels=4):
        super().__init__(self.encoder(channels), nn.Linear(512, actions))

    def forward(self, obs, state=None):
        return super().forward(obs), None


class NoisyLinear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features)
        self.ws = nn.Parameter(torch.full_like(self.weight, 0.5 / in_features**0.5))
        self.bs = nn.Parameter(torch.full_like(self.bias, 0.5 / out_features**0.5))

    def noise(self, n):
        x = self.weight.new_empty(n).normal_()
        return x.sign() * x.abs().sqrt()

    def forward(self, x):
        if not self.training:
            return super().forward(x)
        u, v = self.noise(self.in_features), self.noise(self.out_features)
        return F.linear(
            x, self.weight + self.ws * torch.outer(v, u), self.bias + self.bs * v
        )


class Dueling(nn.Module):
    def __init__(self, dim, actions, num_atoms=1, layer=nn.Linear):
        super().__init__()
        self.num_atoms = num_atoms
        self.advantage = layer(dim, actions * num_atoms)
        self.value = layer(dim, num_atoms)

    def forward(self, z):
        a = self.advantage(z).view(len(z), -1, self.num_atoms)
        return (self.value(z)[:, None] + a - a.mean(1, keepdim=True)).flatten(1)


class QuantileHead(nn.Module):
    def __init__(self, encoder, dim, actions, num_fractions=None):
        super().__init__()
        self.encoder = encoder
        self.embedding = nn.Sequential(nn.Linear(32, dim), nn.ReLU())
        self.head = nn.Linear(dim, actions)
        if num_fractions is not None:
            self.proposal = nn.Linear(dim, num_fractions)

    def forward(self, h, tau):
        cos = (torch.pi * torch.arange(1, 33, device=tau.device) * tau[..., None]).cos()
        return self.head(self.embedding(cos) * h[:, None]).transpose(1, 2)


class IntrinsicCuriosityModule(nn.Module):
    def __init__(self, obs_dim, action_dim, feature_dim=16, *, optim=Adam):
        super().__init__()
        self.encoder = _mlp(obs_dim, feature_dim)
        self.inverse = _mlp(feature_dim * 2, action_dim)
        self.predictor = _mlp(feature_dim + action_dim, feature_dim)
        self.action_dim = action_dim
        self.optim = optim(self.parameters())

    def augment(self, batch):
        device = next(self.parameters()).device
        x = self.encoder(vector(features(batch["obs"], device)))
        y = self.encoder(vector(features(batch["obs_next"], device)))
        a = torch.as_tensor(batch["act"], device=device).long()
        logits = self.inverse(torch.cat([x, y], -1))
        pred = self.predictor(torch.cat([x, F.one_hot(a, self.action_dim).float()], -1))
        intrinsic = (pred - y.detach()).square().mean(-1)
        batch["rew"] = batch["rew"] + 0.1 * intrinsic.detach().cpu().numpy()
        return optimize(
            self.optim, 0.8 * F.cross_entropy(logits, a) + 0.2 * intrinsic.mean()
        )
