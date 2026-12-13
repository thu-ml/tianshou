"""Tensor conversion, optimization and vector networks."""

from collections.abc import Callable, Sequence
from typing import Any, overload

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from ..._tree import tree_map
from ..._types import Array, Obs, State


def discrete_action(a: Tensor) -> Tensor:
    """Return one index per row, retaining the batch axis when B = 1."""
    return (a if a.ndim == 1 else a.reshape(len(a))).long()


@overload
def features(x: Array | Tensor, device: torch.device | str | None = None) -> Tensor: ...


@overload
def features(
    x: dict[str, Any] | tuple[Any, ...], device: torch.device | str | None = None
) -> Obs: ...


def features(x: Any, device: torch.device | str | None = None) -> Obs:
    """Convert numeric leaves to tensors while preserving dictionaries and tuples.

    Floating-point leaves become float32. Integer and boolean leaves keep
    their dtype. Pass the policy's device to move all leaves together.
    """
    if isinstance(x, (dict, tuple)):
        return tree_map(lambda a: features(a, device), x)
    x = torch.as_tensor(x, device=device)
    return x.float() if x.is_floating_point() else x


def optimize(optimizer: Optimizer, loss: Tensor, max_grad_norm: float | None = None) -> float:
    """Take one optimizer step with optional gradient clipping. Return the loss as a float."""
    optimizer.zero_grad()
    loss.backward()
    if max_grad_norm is not None:
        params = (p for group in optimizer.param_groups for p in group["params"])
        nn.utils.clip_grad_norm_(params, max_grad_norm)
    optimizer.step()
    return loss.detach().item()


def with_action(x: Tensor, action: Tensor | None) -> Tensor:
    """Append an action to each row of features.

    For actions shaped ``[batch, candidates, action_dim]``, broadcast the
    features across candidates. Return the input unchanged for ``action=None``.
    """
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
    """Map a batch of vectors to predictions with optional action conditioning.

    Args:
        input_dim: Observation width before appending any action.
        output_dim: Width of the final linear layer.
        hidden_sizes: Hidden layer widths. An empty sequence gives a linear map.
        activation: Zero-argument factory for each hidden activation.
        cond: Width of the vector passed via ``action=``, such as a critic's action.
        head: Optional zero-argument factory for a layer after the last linear map.

    Examples:
        Score five candidate actions for each of two observations.

        >>> import torch
        >>> from tianshou.utils.net import MLP
        >>> critic = MLP(3, 1, cond=2)
        >>> q, state = critic(torch.zeros(2, 3), action=torch.zeros(2, 5, 2))
        >>> tuple(q.shape), state
        ((2, 5, 1), None)
    """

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
        input: Tensor,
        state: State = None,
        *,
        action: Tensor | None = None,
    ) -> tuple[Tensor, None]:
        """Return predictions and None. A candidate action axis is preserved."""
        return super().forward(with_action(input.float(), action)), None
