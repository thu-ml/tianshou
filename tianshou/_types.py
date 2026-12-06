"""Types shared by collection, networks and policies."""

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from numpy.typing import NDArray
from torch import Tensor, nn
from torch.optim import Optimizer

# Batches are open dictionaries. Environments and algorithms own their extra fields.
type Array = NDArray[Any]
type Batch = dict[str, Any]
type Metrics = Mapping[str, float | Metrics]
type Tree[T] = T | dict[str, Tree[T]] | tuple[Tree[T], ...]
type Obs = Tree[Tensor]
type Input = Obs | list[tuple[Tensor | None, Obs]]
type State = Tree[Tensor | None]
type OptimizerFactory = Callable[[Iterable[nn.Parameter]], Optimizer]
