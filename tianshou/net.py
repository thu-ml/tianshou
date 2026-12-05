"""Feedforward networks and heads for the single-step model interface."""

import torch
from torch import nn
from torch.nn import functional as F


def vector(obs):
    if isinstance(obs, dict):
        obs = torch.cat((obs["observation"], obs["desired_goal"]), -1)
    return obs.float()


def _mlp(inputs, outputs, hidden=(64, 64), activation=nn.ReLU):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), activation()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class MLP(nn.Sequential):
    def __init__(
        self, inputs, outputs, hidden=(64, 64), activation=nn.ReLU, *, cond=0, head=None
    ):
        super().__init__(*_mlp(inputs + cond, outputs, hidden, activation))
        if head is not None:
            self.append(head())

    def forward(self, obs, state=None, *, action=None):
        x = vector(obs)
        if action is not None:
            if action.ndim == 3:
                x = x[:, None].expand(-1, action.shape[1], -1)
            x = torch.cat((x, action), dim=-1)
        return super().forward(x), None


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
    def __init__(self, inputs, outputs):
        super().__init__(inputs, outputs)
        self.ws = nn.Parameter(torch.full_like(self.weight, 0.5 / inputs**0.5))
        self.bs = nn.Parameter(torch.full_like(self.bias, 0.5 / outputs**0.5))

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
