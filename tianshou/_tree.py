"""Types for the subset of optree used with nested observations and batches."""

from typing import TYPE_CHECKING

from optree import tree_leaves, tree_map, tree_map_

__all__ = ["tree_leaves", "tree_map", "tree_map_"]

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from ._types import Obs, Tree

    # optree builds PyTree dynamically, so a checker cannot see its container types.
    def tree_map[T](fn: Callable[..., T], tree: object, /, *rest: object) -> Tree[T]: ...
    def tree_map_[T](fn: Callable[..., object], tree: T, /, *rest: object) -> T: ...
    def tree_leaves(tree: Obs, /) -> list[Tensor]: ...
