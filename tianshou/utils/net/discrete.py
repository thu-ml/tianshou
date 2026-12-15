"""Networks and heads for discrete actions."""

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Adam

from ..._types import Array, Columns, OptimizerFactory, State
from ...data import Batch
from .common import _mlp, discrete_action, features


class _AtariEncoder(nn.Sequential):
    def forward(self, input: Tensor) -> Tensor:
        if input.dtype == torch.uint8:
            input = input / 255
        return super().forward(input)


class Atari(nn.Sequential):
    """Map ``[batch, channels, 84, 84]`` observations to action values.

    Args:
        actions: Number of output values per observation.
        channels: Number of input channels across the stacked frames.
            Byte pixels are divided by 255. Supply floats already scaled.
    """

    @staticmethod
    def encoder(channels: int = 4) -> nn.Sequential:
        """Build the convolutional encoder alone, with 512 output features per row."""
        return _AtariEncoder(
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
        """Return action values and None for memory."""
        return super().forward(input), None


class NoisyLinear(nn.Linear):
    """Learn the scale of factorized Gaussian noise in a linear layer.

    Args:
        in_features: Input width.
        out_features: Output width.
        noisy_std: Initial noise scale before division by the square root of the input width.
    """

    def __init__(self, in_features: int, out_features: int, noisy_std: float = 0.5) -> None:
        super().__init__(in_features, out_features)
        if not 0 <= noisy_std < math.inf:
            raise ValueError("invalid noise scale")
        scale = noisy_std / in_features**0.5
        self.ws = nn.Parameter(torch.full_like(self.weight, scale))
        self.bs = nn.Parameter(torch.full_like(self.bias, scale))

    def noise(self, n: int) -> Tensor:
        """Transform independent standard normal draws into noise factors."""
        x = self.weight.new_empty(n).normal_()
        return x.sign() * x.abs().sqrt()

    def forward(self, input: Tensor) -> Tensor:
        """Draw fresh factors per forward pass in training. In evaluation use the mean weights."""
        if not self.training:
            return super().forward(input)
        u, v = self.noise(self.in_features), self.noise(self.out_features)
        return F.linear(input, self.weight + self.ws * torch.outer(v, u), self.bias + self.bs * v)


class Dueling(nn.Module):
    """Combine a state value with action advantages centered across actions.

    Args:
        dim: Input feature width.
        actions: Number of actions.
        num_atoms: Values per action. Use one for scalar Q-learning.
        layer: Linear layer factory for both branches, such as ``NoisyLinear``.
    """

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
        """Return flattened action scores with the atom index varying fastest."""
        adv_BAZ = self.advantage(z).view(len(z), -1, self.num_atoms)
        return (self.value(z)[:, None] + adv_BAZ - adv_BAZ.mean(1, keepdim=True)).flatten(1)


class QuantileHead(nn.Module):
    """Evaluate IQN or FQF quantile values at supplied fractions.

    Args:
        encoder: Single-step network returning a feature vector and memory.
        dim: Feature width of the encoder.
        actions: Number of discrete actions.
        num_fractions: Create a fraction proposal for FQF with this many intervals.
            Leave unset for IQN.
        num_cosines: Width of the cosine embedding of each fraction.
    """

    frequencies: Tensor

    def __init__(
        self,
        encoder: nn.Module,
        dim: int,
        actions: int,
        num_fractions: int | None = None,
        *,
        num_cosines: int = 64,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        if type(num_cosines) is not int or num_cosines < 1:
            raise ValueError("num_cosines must be a positive integer")
        self.embedding = nn.Sequential(nn.Linear(num_cosines, dim), nn.ReLU())
        self.register_buffer("frequencies", torch.arange(num_cosines) * torch.pi, persistent=False)
        self.head = nn.Linear(dim, actions)
        if num_fractions is not None:
            if type(num_fractions) is not int or num_fractions < 1:
                raise ValueError("num_fractions must be a positive integer")
            self.proposal = nn.Linear(dim, num_fractions)
            nn.init.zeros_(self.proposal.weight)
            nn.init.zeros_(self.proposal.bias)

    def forward(self, h: Tensor, tau: Tensor) -> Tensor:
        """Map encoded features and fractions to values of shape ``[batch, actions, fractions]``."""
        cos = (self.frequencies * tau[..., None]).cos()
        q_BNA = self.head(self.embedding(cos) * h[:, None])
        return q_BNA.transpose(1, 2)


class IntrinsicCuriosityModule(nn.Module):
    """Augment discrete-action rewards with next-feature prediction error.

    Args:
        feature_net: Encoder returning a feature tensor directly from an
            observation batch. It sees the same numeric structure as the policy.
        feature_dim: Width of the encoded observations.
        action_dim: Number of discrete actions.
        reward_scale: Multiplier of the intrinsic reward.
        forward_loss_weight: Fraction of the auxiliary loss assigned to forward
            prediction. The rest trains the inverse action classifier.
        optim: Optimizer factory for the encoder and prediction networks.
    """

    def __init__(
        self,
        feature_net: nn.Module,
        feature_dim: int,
        action_dim: int,
        *,
        reward_scale: float = 0.1,
        forward_loss_weight: float = 0.2,
        optim: OptimizerFactory = Adam,
    ) -> None:
        super().__init__()
        if not (0 <= reward_scale < math.inf and 0 <= forward_loss_weight <= 1):
            raise ValueError("invalid intrinsic reward or loss weight")
        self.reward_scale, self.forward_loss_weight = reward_scale, forward_loss_weight
        self.encoder = feature_net
        self.inverse = _mlp(feature_dim * 2, action_dim)
        self.predictor = _mlp(feature_dim + action_dim, feature_dim)
        self.action_dim = action_dim
        self.optim = optim(self.parameters())

    def forward(self, batch: Batch | Columns) -> tuple[Array, Tensor]:
        """Return augmented NumPy rewards and a differentiable scalar loss without stepping."""
        device = next(self.parameters()).device
        x = self.encoder(features(batch["obs"], device))
        y = self.encoder(features(batch["obs_next"], device))
        a = discrete_action(torch.as_tensor(batch["act"], device=device))
        logits = self.inverse(torch.cat([x, y], -1))
        pred = self.predictor(torch.cat([x, F.one_hot(a, self.action_dim).float()], -1))
        intrinsic = (pred - y).square().sum(-1) / 2
        rewards = batch["rew"] + self.reward_scale * intrinsic.detach().cpu().numpy()
        w = self.forward_loss_weight
        return rewards, (1 - w) * F.cross_entropy(logits, a) + w * intrinsic.mean()
