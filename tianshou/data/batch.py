"""Row selection for aligned columns of arrays and tensors."""

from collections.abc import Callable, ItemsView, Iterator, KeysView, Sequence, ValuesView
from copy import deepcopy
from typing import Any, cast, overload

import numpy as np
from torch import Tensor

from .._tree import tree_leaves, tree_map, tree_map_
from .._types import Array, Columns

type Index = Array | slice | Sequence[int] | int | np.integer[Any] | Tensor


def _column(value: Any) -> Any:
    if isinstance(value, list):
        return np.asarray(value)
    if type(value) is dict:
        return {k: _column(v) for k, v in value.items()}
    if type(value) is tuple:
        return tuple(map(_column, value))
    return value


class Batch:
    """Hold aligned columns and optional scalar metadata.

    An integer selects one row and removes the batch axis. Use ``batch[:1]``
    to keep it. Iteration yields rows, and ``batch.keys()`` yields column names.
    Use ``batch["name"]`` for names that overlap with methods. Each array
    has the same number of rows. A scalar such as ``history_len`` applies
    to the whole batch and survives slicing.

    Args:
        batch_dict: Columns or a batch to share. Nested dictionaries and tuples
            preserve their structure. Lists become NumPy arrays.
        copy: Deep-copy the columns after applying keyword arguments.
        **fields: Additional or replacement columns.

    Examples:
        >>> from tianshou.data import Batch
        >>> b = Batch(obs=[[2, 4], [5, 6]], act=[0, 1])
        >>> b[0].obs.shape, b[:1].obs.shape
        ((2,), (1, 2))
        >>> [int(row.act) for row in b]
        [0, 1]
    """

    __slots__ = ("_data",)
    _data: Columns

    def __init__(
        self, batch_dict: "Batch | Columns | None" = None, copy: bool = False, **fields: Any
    ) -> None:
        """Share arrays and tensors by default. Convert list columns to NumPy arrays."""
        if type(copy) is not bool:
            raise TypeError("copy must be a bool. Pass a column named 'copy' in batch_dict.")
        object.__setattr__(self, "_data", {})
        if batch_dict is not None:
            self.update(batch_dict)
        if fields:
            self.update(fields)
        if copy:
            object.__setattr__(self, "_data", deepcopy(self._data))

    def __repr__(self) -> str:
        return f"Batch({self._data!r})"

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
        self._data[name] = _column(value)

    __setattr__ = __setitem__

    def update(self, batch: "Columns | Batch | None" = None, **fields: Any) -> None:
        """Add or replace columns in place. Keyword arguments take precedence."""
        if isinstance(batch, Batch):
            self._data.update(batch._data)
        elif batch is not None:
            fields = batch | fields if fields else batch
        for name, value in fields.items():
            self[name] = value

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
        if not self._data and not isinstance(key, slice) and np.size(key):
            raise IndexError("no rows in an empty Batch")
        # A selected object can itself be a list. Preserve it as a row value.
        rows = Batch()
        rows._data.update(take(self._data, key))
        return rows

    def __iter__(self) -> Iterator["Batch"]:
        return (self[i] for i in range(len(self)))

    def __contains__(self, name: object) -> bool:
        return name in self._data

    def get(self, name: str, default: Any = None) -> Any:
        """Return a column or ``default`` if the name is absent."""
        return self._data.get(name, default)

    def keys(self) -> KeysView[str]:
        """Return a view of the column names."""
        return self._data.keys()

    def values(self) -> ValuesView[Any]:
        """Return a view of the columns."""
        return self._data.values()

    def items(self) -> ItemsView[str, Any]:
        """Return a view of the (name, column) pairs."""
        return self._data.items()

    def __getstate__(self) -> Columns:
        return self._data.copy()

    def __setstate__(self, state: Columns) -> None:
        object.__setattr__(self, "_data", state)


def own[T](x: T) -> T:
    """Isolate mutable objects when copying into or out of replay."""
    if not hasattr(x, "dtype"):
        return deepcopy(x)
    return deepcopy(x) if getattr(x.dtype, "hasobject", False) else x


def take[T](batch: T, ids: Index) -> T:
    """Index a batch or nested columns while keeping scalar metadata such as ``history_len``."""
    if isinstance(batch, Batch):
        return cast(T, batch[ids])
    return cast(T, tree_map(lambda x: own(x[ids]) if getattr(x, "ndim", 0) else x, batch))


def put(
    dst: Columns, ids: Array, rows: Columns, size: int, allocate: Callable[..., Array] = np.empty
) -> None:
    """Write aligned rows, allocating storage from the first batch's shapes and dtypes."""
    if not dst:
        columns = tree_map(lambda x: allocate((size, *x.shape[1:]), x.dtype), rows)
        dst.update(cast(Columns, columns))
    tree_map_(lambda x, y: x.__setitem__(ids, own(y)), dst, rows)
