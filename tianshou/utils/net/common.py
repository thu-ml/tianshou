"""Tensor conversion, optimization and feedforward networks."""

import torch
from optree import tree_map
from torch import nn


def features(x, device=None):
    if isinstance(x, (dict, tuple)):
        return tree_map(lambda a: features(a, device), x)
    x = torch.as_tensor(x, device=device)
    if x.dtype == torch.uint8 and x.ndim >= 3:
        return x.float() / 255
    return x.float() if x.is_floating_point() else x


def optimize(optimizer, loss):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.detach().item()


def vector(obs):
    if isinstance(obs, dict):
        obs = torch.cat((obs["observation"], obs["desired_goal"]), -1)
    return obs.float()


def _mlp(input_dim, output_dim, hidden_sizes=(64, 64), activation=nn.ReLU):
    layers = []
    for width in hidden_sizes:
        layers.extend((nn.Linear(input_dim, width), activation()))
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, output_dim))


class MLP(nn.Sequential):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_sizes=(64, 64),
        activation=nn.ReLU,
        *,
        cond=0,
        head=None,
    ):
        super().__init__(*_mlp(input_dim + cond, output_dim, hidden_sizes, activation))
        if head is not None:
            self.append(head())

    def forward(self, obs, state=None, *, action=None):
        x = vector(obs)
        if action is not None:
            if action.ndim == 3:
                x = x[:, None].expand(-1, action.shape[1], -1)
            x = torch.cat((x, action), dim=-1)
        return super().forward(x), None
