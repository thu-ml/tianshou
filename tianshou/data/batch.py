"""Row selection for aligned columns of arrays and tensors."""

from collections.abc import Callable, ItemsView, Iterator, KeysView, Sequence
from copy import deepcopy
from typing import Any, cast, overload

import numpy as np
from torch import Tensor

from .._tree import tree_leaves, tree_map, tree_map_
from .._types import Array, Columns

type Index = Array | slice | Sequence[int] | int | np.integer[Any] | Tensor


class Batch:
    """Iterate over rows. Use b.keys() for names, b[0] for a row and b[:1] for a batch."""

    __slots__ = ("_data",)
    _data: Columns

    def __init__(
        self, batch_dict: "Batch | Columns | None" = None, copy: bool = False, **fields: Any
    ) -> None:
        """Share column values by default. Pass copy=True for independent nested data."""
        if type(copy) is not bool:
            raise TypeError("copy must be a bool. Pass a column named 'copy' in batch_dict.")
        columns = fields if batch_dict is None else dict(batch_dict, **fields)
        object.__setattr__(self, "_data", deepcopy(columns) if copy else columns)

    def __len__(self) -> int:
        return min((len(x) for x in tree_leaves(self._data) if hasattr(x, "ndim")), default=0)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setitem__(self, name: str, value: Any) -> None:
        if not isinstance(name, str):
            raise TypeError("assign a column by name")
        self._data[name] = value

    __setattr__ = __setitem__

    def update(self, data: "Columns | Batch | None" = None, /, **fields: Any) -> None:
        if data is not None:
            self._data.update(data)
        self._data.update(fields)

    @overload
    def __getitem__(self, key: str) -> Any: ...
    @overload
    def __getitem__(self, key: Index) -> "Batch": ...

    def __getitem__(self, key: str | Index) -> Any:
        if isinstance(key, str):
            return self._data[key]
        # NumPy interprets a one-element tensor as an integer, dropping the row axis.
        if isinstance(key, Tensor):
            key = key.numpy(force=True)
        if isinstance(key, slice) and key.step is not None and key.step < 0:
            key = np.arange(*key.indices(len(self)))
        elif not isinstance(key, (slice, list, int, np.integer)):
            key = np.asarray(key)
            # Even a contiguous one-element view can have a negative stride, which torch rejects.
            if min(key.strides, default=0) < 0:
                key = key.copy()
        return Batch(take(self._data, key))

    def __iter__(self) -> Iterator["Batch"]:
        return (self[i] for i in range(len(self)))

    def __contains__(self, name: object) -> bool:
        return name in self._data

    def get(self, name: str, default: Any = None) -> Any:
        return self._data.get(name, default)

    def keys(self) -> KeysView[str]:
        return self._data.keys()

    def items(self) -> ItemsView[str, Any]:
        return self._data.items()

    def __reduce__(self) -> tuple[type["Batch"], tuple[Columns]]:
        return Batch, (self._data,)


def own[T](x: T) -> T:
    if not hasattr(x, "dtype"):
        return deepcopy(x)
    return deepcopy(x) if getattr(x.dtype, "hasobject", False) else x


def take[T](batch: T, ids: Index) -> T:
    """Index every column, preserving batch-wide metadata such as history length."""
    if isinstance(batch, Batch):
        return cast(T, batch[ids])
    return cast(T, tree_map(lambda x: own(x[ids]) if getattr(x, "ndim", 0) else x, batch))


def put(
    dst: Columns, ids: Array, rows: Columns, size: int, allocate: Callable[..., Array] = np.empty
) -> None:
    if not dst:
        columns = tree_map(lambda x: allocate((size, *x.shape[1:]), x.dtype), rows)
        dst.update(cast(Columns, columns))
    tree_map_(lambda x, y: x.__setitem__(ids, own(y)), dst, rows)
