from collections.abc import Sequence
from typing import Any

import numpy as np
from numba import njit

from tianshou.data.utils.converter import _to_numba_array


class SegmentTree:
    """Implementation of Segment Tree.

    The segment tree stores an array ``arr`` with size ``n``. It supports value
    update and fast query of the sum for the interval ``[left, right)`` in
    O(log n) time. The smallest positive value is available in O(1) time.
    The detailed procedure is as follows:

    1. Pad the array to have length of power of 2, so that leaf nodes in the \
    segment tree have the same depth.
    2. Store the segment tree in a binary heap.

    :param size: the size of segment tree.
    """

    def __init__(self, size: int) -> None:
        bound = 1
        while bound < size:
            bound *= 2
        self._size = size
        self._bound = bound
        self._value = np.zeros([bound * 2])
        self._min = np.full_like(self._value, np.inf)
        self._compile()

    def __getstate__(self) -> dict[str, Any]:
        # Keep the original checkpoint format. The leaves already contain all priorities.
        return {key: value for key, value in vars(self).items() if key != "_min"}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._min = np.where(self._value > 0, self._value, np.inf)
        end = self._bound
        while end > 1:
            children = self._min[end : 2 * end]
            self._min[end // 2 : end] = np.minimum(children[::2], children[1::2])
            end //= 2

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int | slice | np.ndarray | Sequence[int]) -> float | np.ndarray:
        """Return self[index]."""
        if isinstance(index, slice):
            return self._value[self._bound : self._bound + self._size][index]
        if isinstance(index, int | np.integer) and not isinstance(index, bool):
            return self._value[int(index) + self._bound]
        return self._value[np.asarray(index) + self._bound]

    def __setitem__(self, index: int | np.ndarray, value: float | np.ndarray) -> None:
        """Update values in segment tree.

        Duplicate values in ``index`` are handled by numpy: later index
        overwrites previous ones.
        ::

            >>> a = np.array([1, 2, 3, 4])
            >>> a[[0, 1, 0, 1]] = [4, 5, 6, 7]
            >>> print(a)
            [6 7 3 4]
        """
        if isinstance(index, int | np.integer) and not isinstance(index, bool):
            index_arr = np.array([index], dtype=np.int64)
            raw_value = _to_numba_array(value)
            if raw_value.ndim == 0:
                value_arr = np.array([raw_value.item()], dtype=np.float64)
            else:
                value_arr = raw_value.astype(np.float64, copy=False).reshape(1)
        else:
            index_arr = np.asarray(index, dtype=np.int64).reshape(-1)
            raw_value = _to_numba_array(value)
            if raw_value.dtype != np.float64:
                raw_value = raw_value.astype(np.float64)
            value_arr = (
                np.full(index_arr.shape, raw_value.item(), dtype=np.float64)
                if raw_value.ndim == 0
                else np.broadcast_to(raw_value, index_arr.shape).reshape(-1)
            )
        assert np.all(index_arr >= 0)
        assert np.all(index_arr < self._size)
        _setitem(self._value, self._min, index_arr + self._bound, value_arr)

    def min_positive(self) -> float:
        """Return the smallest positive leaf, or infinity if there is none."""
        return self._min[1]

    def reduce(self, start: int = 0, end: int | None = None) -> float:
        """Return operation(value[start:end])."""
        if start == 0 and end is None:
            return self._value[1]
        if end is None:
            end_i = self._size
        elif end < 0:
            end_i = max(0, int(end) + self._size)
        else:
            end_i = min(self._size, int(end))
        start_i = max(0, int(start) + self._size) if start < 0 else int(start)
        if start_i >= end_i:
            return 0.0
        return _reduce(self._value, start_i + self._bound - 1, end_i + self._bound)

    def get_prefix_sum_idx(self, value: float | np.ndarray) -> int | np.ndarray:
        r"""Find the index with given value.

        Return the minimum index for each ``v`` in ``value`` so that
        :math:`v \le \mathrm{sums}_i`, where
        :math:`\mathrm{sums}_i = \sum_{j = 0}^{i} \mathrm{arr}_j`.

        .. warning::

            Please make sure all of the values inside the segment tree are
            non-negative when using this function.
        """
        values = _to_numba_array(value)
        single = values.ndim == 0
        if single:
            values = values[None]
        assert np.all(values >= 0.0)
        assert np.all(values < self._value[1])
        values = np.array(values, dtype=np.float64, copy=True)
        index = _get_prefix_sum_idx(values, self._bound, self._value)
        return index.item() if single else index

    def _compile(self) -> None:
        f64 = np.array([0, 1], dtype=np.float64)
        i64 = np.array([0, 1], dtype=np.int64)
        minima = np.full_like(f64, np.inf)
        _setitem(f64, minima, i64, f64)
        _reduce(f64, 0, 1)
        _get_prefix_sum_idx(f64, 1, f64)


@njit
def _setitem(tree: np.ndarray, minima: np.ndarray, index: np.ndarray, value: np.ndarray) -> None:
    tree[index] = value
    for node in index:
        minima[node] = tree[node] if tree[node] > 0 else np.inf
        while node > 1:
            node //= 2
            left = 2 * node
            tree[node] = tree[left] + tree[left + 1]
            minima[node] = min(minima[left], minima[left + 1])


@njit
def _reduce(tree: np.ndarray, start: int, end: int) -> float:
    """Numba version, 2x faster: 0.009 -> 0.005."""
    # nodes in (start, end) should be aggregated
    result = 0.0
    while end - start > 1:  # (start, end) interval is not empty
        if start % 2 == 0:
            result += tree[start + 1]
        start //= 2
        if end % 2 == 1:
            result += tree[end - 1]
        end //= 2
    return result


@njit
def _get_prefix_sum_idx(value: np.ndarray, bound: int, sums: np.ndarray) -> np.ndarray:
    """Numba version (v0.51), 5x speed up with size=100000 and bsz=64.

    vectorized np: 0.0923 (numpy best) -> 0.024 (now)
    for-loop: 0.2914 -> 0.019 (but not so stable)
    """
    index = np.ones(value.shape, dtype=np.int64)
    while index.size and index[0] < bound:
        index *= 2
        lsons = sums[index]
        direct = lsons < value
        value -= lsons * direct
        index += direct
    index -= bound
    return index
