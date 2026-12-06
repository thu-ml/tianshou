"""Tensor conversion, optimization and vector networks."""

from collections.abc import Callable, Sequence
from typing import Any, overload

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from ..._tree import tree_map
from ..._types import Array, Obs, State


@overload
def features(x: Array | Tensor, device: torch.device | str | None = None) -> Tensor: ...


@overload
def features(
    x: dict[str, Any] | tuple[Any, ...], device: torch.device | str | None = None
) -> Obs: ...


def features(x: Any, device: torch.device | str | None = None) -> Obs:
    if isinstance(x, (dict, tuple)):
        return tree_map(lambda a: features(a, device), x)
    x = torch.as_tensor(x, device=device)
    if x.dtype == torch.uint8 and x.ndim >= 3:
        return x.float() / 255
    return x.float() if x.is_floating_point() else x


def optimize(optimizer: Optimizer, loss: Tensor, max_grad_norm: float | None = None) -> float:
    optimizer.zero_grad()
    loss.backward()
    if max_grad_norm is not None:
        params = (p for group in optimizer.param_groups for p in group["params"])
        nn.utils.clip_grad_norm_(params, max_grad_norm)
    optimizer.step()
    return loss.detach().item()


def vector(obs: Tensor | dict[str, Tensor]) -> Tensor:
    if isinstance(obs, dict):
        obs = torch.cat((obs["observation"], obs["desired_goal"]), -1)
    return obs.float()


def _with_action(x: Tensor, action: Tensor | None) -> Tensor:
    if action is None:
        return x
    if action.ndim == 3:
        x = x[:, None].expand(-1, action.shape[1], -1)
    return torch.cat((x, action), dim=-1)


def _mlp(
    input_dim: int,
    output_dim: int,
    hidden_sizes: Sequence[int] = (64, 64),
    activation: Callable[[], nn.Module] = nn.ReLU,
) -> nn.Sequential:
    layers = []
    for width in hidden_sizes:
        layers.extend((nn.Linear(input_dim, width), activation()))
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, output_dim))


class MLP(nn.Sequential):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: Sequence[int] = (64, 64),
        activation: Callable[[], nn.Module] = nn.ReLU,
        *,
        cond: int = 0,
        head: Callable[[], nn.Module] | None = None,
    ) -> None:
        super().__init__(*_mlp(input_dim + cond, output_dim, hidden_sizes, activation))
        if head is not None:
            self.append(head())

    def forward(
        self,
        input: Tensor | dict[str, Tensor],
        state: State = None,
        *,
        action: Tensor | None = None,
    ) -> tuple[Tensor, None]:
        return super().forward(_with_action(vector(input), action)), None


class Recurrent(nn.Module):
    """Optional single-step GRU or LSTM with batch-first memory and one or two heads."""

    def __init__(
        self, core: nn.GRU | nn.LSTM, head: nn.Module, critic: nn.Module | None = None
    ) -> None:
        super().__init__()
        if core.bidirectional:
            raise ValueError("online decisions require a unidirectional network")
        self.core, self.head, self.critic = core, head, critic
        self.time_dim = 1 if core.batch_first else 0

    def forward(
        self,
        obs: Tensor | dict[str, Tensor],
        state: State = None,
        *,
        action: Tensor | None = None,
    ) -> tuple[Tensor | tuple[Tensor, Tensor], State]:
        h = tree_map(lambda x: x.transpose(0, 1).contiguous(), state)
        y, h = self.core(vector(obs).unsqueeze(self.time_dim), h)
        x = _with_action(y.squeeze(self.time_dim), action)
        output = self.head(x) if self.critic is None else (self.head(x), self.critic(x))
        return output, tree_map(lambda x: x.transpose(0, 1), h)
