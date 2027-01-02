from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch
from numba import njit

from tianshou.data import ReplayBuffer, SegmentTree
from tianshou.data.batch import IndexType
from tianshou.data.types import PrioBatchProtocol, RolloutBatchProtocol
from tianshou.data.utils.converter import _to_numba_array


@njit
def _eval_single_slot_avail(
    slot: int,
    start: int,
    n: int,
    stack_num: int,
    last: int,
    done: np.ndarray,
) -> bool:
    """Return whether a single local slot has a complete frame stack."""
    if n <= 1 or slot >= n:
        return False
    cur = slot
    for _ in range(stack_num - 2):
        cur = (cur - 1) % n
        gcur = start + cur
        if done[gcur] or gcur == last:
            cur = (cur + 1) % n
    nxt = (cur - 1) % n
    gnxt = start + nxt
    if done[gnxt] or gnxt == last:
        nxt = (nxt + 1) % n
    return nxt != cur


@njit
def _find_subbuffer(g: int, offsets: np.ndarray, n_buf: int) -> int:
    lo = 0
    hi = n_buf - 1
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if offsets[mid] <= g:
            lo = mid
        else:
            hi = mid - 1
    return lo


@njit
def _collect_candidate_slots(
    indices: np.ndarray,
    offsets: np.ndarray,
    buf_caps: np.ndarray,
    buf_ins: np.ndarray,
    maxsize: int,
    stack_num: int,
) -> np.ndarray:
    """Collect deduplicated global indices whose frame-stack availability may have changed."""
    n_idx = len(indices)
    n_buf = len(offsets)
    if n_idx == 0 or maxsize <= 0:
        return np.empty(0, dtype=np.int64)

    raw = np.empty(n_idx * (stack_num + 1), dtype=np.int64)
    count = 0
    for i in range(n_idx):
        g = int(indices[i])
        if g < 0 or g >= maxsize:
            continue
        raw[count] = g
        count += 1
        if n_buf == 0:
            cap = buf_caps[0]
            for step in range(1, stack_num):
                raw[count] = (g + step) % cap
                count += 1
            raw[count] = buf_ins[0]
            count += 1
        else:
            b = _find_subbuffer(g, offsets, n_buf)
            start = offsets[b]
            cap = buf_caps[b]
            local_p = g - start
            for step in range(1, stack_num):
                raw[count] = start + (local_p + step) % cap
                count += 1
            raw[count] = start + buf_ins[b]
            count += 1

    if count == 0:
        return np.empty(0, dtype=np.int64)
    for i in range(1, count):
        key = raw[i]
        j = i - 1
        while j >= 0 and raw[j] > key:
            raw[j + 1] = raw[j]
            j -= 1
        raw[j + 1] = key
    write = 1
    for read in range(1, count):
        if raw[read] != raw[write - 1]:
            raw[write] = raw[read]
            write += 1
    out = np.empty(write, dtype=np.int64)
    for j in range(write):
        out[j] = raw[j]
    return out


@njit
def _eval_candidates_prios(
    cands: np.ndarray,
    prios: np.ndarray,
    offsets: np.ndarray,
    buf_sizes: np.ndarray,
    buf_caps: np.ndarray,
    done: np.ndarray,
    last_index: np.ndarray,
    stack_num: int,
    use_direct_prios: bool,
) -> np.ndarray:
    """Evaluate availability-masked priorities for candidate global slots."""
    out = np.zeros(len(cands), dtype=np.float64)
    n_buf = len(offsets)
    for i in range(len(cands)):
        g = cands[i]
        if n_buf == 0:
            if _eval_single_slot_avail(g, 0, buf_sizes[0], stack_num, last_index[0], done):
                val = prios[i] if use_direct_prios else prios[g]
                if val > 0.0:
                    out[i] = val
        else:
            b = _find_subbuffer(g, offsets, n_buf)
            start = offsets[b]
            local_slot = g - start
            if _eval_single_slot_avail(
                local_slot,
                start,
                buf_sizes[b],
                stack_num,
                last_index[b],
                done,
            ):
                val = prios[i] if use_direct_prios else prios[g]
                if val > 0.0:
                    out[i] = val
    return out


@njit
def _rebuild_avail_leaves(
    avail_indices: np.ndarray,
    prios: np.ndarray,
    offsets: np.ndarray,
    buf_sizes: np.ndarray,
    done: np.ndarray,
    last_index: np.ndarray,
    stack_num: int,
    bound: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build SegmentTree leaf indices and values for a set of available global indices."""
    n = len(avail_indices)
    n_buf = len(offsets)
    out_idx = np.empty(n, dtype=np.int64)
    out_val = np.empty(n, dtype=np.float64)
    count = 0
    for i in range(n):
        g = int(avail_indices[i])
        val = prios[g]
        if val <= 0.0:
            continue
        if n_buf == 0:
            ok = _eval_single_slot_avail(g, 0, buf_sizes[0], stack_num, last_index[0], done)
        else:
            b = _find_subbuffer(g, offsets, n_buf)
            start = offsets[b]
            ok = _eval_single_slot_avail(
                g - start,
                start,
                buf_sizes[b],
                stack_num,
                last_index[b],
                done,
            )
        if ok:
            out_idx[count] = g + bound
            out_val[count] = val
            count += 1
    return out_idx[:count], out_val[:count]


class PrioritizedReplayBuffer(ReplayBuffer):
    """Implementation of Prioritized Experience Replay. arXiv:1511.05952.

    With ``sample_avail=True`` and ``stack_num > 1``, only transitions with a complete
    frame stack contribute to the sampling distribution and its minimum priority.
    Requesting a positive batch size raises ``ValueError`` if none are available.

    :param alpha: the prioritization exponent.
    :param beta: the importance sample soft coefficient.
    :param weight_norm: whether to normalize returned weights with the maximum
        weight value within the batch. Default to True.

    .. seealso::

        Please refer to :class:`~tianshou.data.ReplayBuffer` for other APIs' usage.
    """

    def __init__(
        self,
        size: int,
        alpha: float,
        beta: float,
        weight_norm: bool = True,
        **kwargs: Any,
    ) -> None:
        # will raise KeyError in PrioritizedVectorReplayBuffer
        # super().__init__(size, **kwargs)
        self._avail_weight: SegmentTree | None = None
        ReplayBuffer.__init__(self, size, **kwargs)
        assert alpha > 0.0
        assert beta >= 0.0
        self._alpha, self._beta = alpha, beta
        self._max_prio = 1.0
        # save weight directly in this class instead of self._meta
        self.weight = SegmentTree(size)
        self.__eps = np.finfo(np.float32).eps.item()
        self.options.update(alpha=alpha, beta=beta, weight_norm=weight_norm)
        self._weight_norm = weight_norm
        if self.stack_num > 1 and self._sample_avail and size > 0:
            children = getattr(self, "buffers", None)
            if children is not None:
                for child in children:
                    child._avail_weight = None
            self._avail_weight = SegmentTree(size)

    def __setstate__(self, state: dict[str, Any]) -> None:
        has_avail_tree = "_avail_weight" in state
        super().__setstate__(state)
        if "weight_norm" not in self.options:
            # Older vector buffers retained the requested setting only on their children.
            if "buffers" in state:
                self._weight_norm = self.buffers[0]._weight_norm
            self.options["weight_norm"] = self._weight_norm
        if not has_avail_tree:
            self._avail_weight = None

    def reset(self, keep_statistics: bool = False) -> None:
        super().reset(keep_statistics=keep_statistics)
        self._max_prio = 1.0
        # A prioritized buffer manager owns the tree; its children have no weight attribute.
        if "weight" in self.__dict__:
            self.weight = SegmentTree(self.maxsize)
            if self.stack_num > 1 and self._sample_avail and self.maxsize > 0:
                self._avail_weight = SegmentTree(self.maxsize)
            else:
                self._avail_weight = None

    def set_batch(self, batch: RolloutBatchProtocol) -> None:
        super().set_batch(batch)
        # Invalidate incrementally maintained availability tree; rebuilt lazily if needed.
        self._avail_weight = None

    def _buffer_layout(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (offsets, buf_sizes, buf_caps, buf_ins) for standalone or managed buffers."""
        children = getattr(self, "buffers", None)
        if children is not None:
            mgr = cast(Any, self)
            offsets = mgr._offset
            buf_sizes = mgr._lengths
            buf_caps = np.array([b.maxsize for b in children], dtype=np.int64)
            buf_ins = np.array([b._insertion_idx for b in children], dtype=np.int64)
            return offsets, buf_sizes, buf_caps, buf_ins
        return (
            np.empty(0, dtype=np.int64),
            np.array([len(self)], dtype=np.int64),
            np.array([self.maxsize], dtype=np.int64),
            np.array([self._insertion_idx], dtype=np.int64),
        )

    def _rebuild_avail_weight(self) -> SegmentTree | None:
        if not (self.stack_num > 1 and self._sample_avail and self.maxsize > 0):
            self._avail_weight = None
            return None
        tree = SegmentTree(self.maxsize)
        if len(self) > 0 and len(self._meta.get_keys()) > 0:
            avail_indices = super().sample_indices(0)
            if len(avail_indices) > 0:
                offsets, buf_sizes, _, _ = self._buffer_layout()
                prios = self.weight._value[self.weight._bound :]
                leaf_idx, leaf_val = _rebuild_avail_leaves(
                    np.asarray(avail_indices, dtype=np.int64),
                    prios,
                    offsets,
                    buf_sizes,
                    self.done,
                    self.last_index,
                    self.stack_num,
                    tree._bound,
                )
                if len(leaf_idx) > 0:
                    _build_tree_from_leaves(tree._value, tree._min, leaf_idx, leaf_val, tree._bound)
        self._avail_weight = tree
        return tree

    def _ensure_avail_weight(self) -> SegmentTree | None:
        if "weight" not in self.__dict__ or not (
            self.stack_num > 1 and self._sample_avail and self.maxsize > 0
        ):
            return None
        if self._avail_weight is None:
            return self._rebuild_avail_weight()
        return self._avail_weight

    def _update_avail_slots(self, indices: np.ndarray) -> None:
        aw = self._ensure_avail_weight()
        if aw is None or len(indices) == 0:
            return
        offsets, buf_sizes, buf_caps, buf_ins = self._buffer_layout()
        cands = _collect_candidate_slots(
            np.asarray(indices, dtype=np.int64),
            offsets,
            buf_caps,
            buf_ins,
            self.maxsize,
            self.stack_num,
        )
        if len(cands) > 0:
            aw[cands] = _eval_candidates_prios(
                cands,
                self.weight._value[self.weight._bound :],
                offsets,
                buf_sizes,
                buf_caps,
                self.done,
                self.last_index,
                self.stack_num,
                False,
            )

    def init_weight(self, index: int | np.ndarray) -> None:
        had_tree = self._avail_weight is not None
        prio = self._max_prio if self._alpha == 1.0 else self._max_prio**self._alpha
        self.weight[index] = prio
        if self.stack_num > 1 and self._sample_avail and self.maxsize > 0:
            if had_tree:
                self._update_avail_slots(np.atleast_1d(np.asarray(index, dtype=np.int64)))
            else:
                self._rebuild_avail_weight()

    def update(self, buffer: ReplayBuffer) -> np.ndarray:
        indices = super().update(buffer)
        self.init_weight(indices)
        return indices

    def add(
        self,
        batch: RolloutBatchProtocol,
        buffer_ids: np.ndarray | list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ptr, ep_rew, ep_len, ep_idx = super().add(batch, buffer_ids)
        self.init_weight(ptr)
        return ptr, ep_rew, ep_len, ep_idx

    def _available_priorities(self) -> tuple[np.ndarray, np.ndarray]:
        indices = self.sample_indices(0)
        priorities = np.asarray(self.weight[indices])
        positive = priorities > 0
        if not positive.all():
            return indices[positive], priorities[positive]
        return indices, priorities

    def sample_indices(self, batch_size: int | None) -> np.ndarray:
        if batch_size is None or batch_size <= 0:
            if (
                "weight" in self.__dict__
                and len(self)
                and self.stack_num > 1
                and self._sample_avail
            ):
                self._ensure_avail_weight()
            return super().sample_indices(batch_size) if len(self) else self._indices[:0]
        aw = self._ensure_avail_weight()
        if aw is not None:
            total = aw.reduce()
            if total <= 0.0:
                raise ValueError("No transition with a complete frame stack has positive priority.")
            scalar = self._random_state.rand(batch_size) * total
            return cast(np.ndarray, aw.get_prefix_sum_idx(scalar))
        if not len(self):
            raise ValueError("Cannot sample from an empty replay buffer.")
        scalar = self._random_state.rand(batch_size) * self.weight.reduce()
        return cast(np.ndarray, self.weight.get_prefix_sum_idx(scalar))

    def get_weight(self, index: int | np.ndarray) -> float | np.ndarray:
        """Get the importance sampling weight.

        The "weight" in the returned Batch is the weight on loss function to debias
        the sampling process (some transition tuples are sampled more often so their
        losses are weighted less).
        """
        aw = self._ensure_avail_weight()
        if aw is not None:
            minimum = aw.min_positive()
            if not np.isfinite(minimum):
                # The collector can read a short episode before any stack is complete.
                return np.ones_like(self.weight[index])
        else:
            minimum = self.weight.min_positive()
        return self._importance_weight(index, minimum)

    def _importance_weight(self, index: int | np.ndarray, minimum: float) -> float | np.ndarray:
        weights = self.weight[index]
        if self._beta == 0.0:
            return np.ones_like(weights, dtype=np.float64)
        if self._beta == 1.0:
            return minimum / weights
        return (weights / minimum) ** (-self._beta)

    def update_weight(self, index: np.ndarray, new_weight: np.ndarray | torch.Tensor) -> None:
        """Update sampling priorities from TD errors.

        :param index: indices of the transitions to update.
        :param new_weight: TD errors as a NumPy array or PyTorch tensor. ``float16``
            inputs are promoted to ``float32`` before computing priorities.
        """
        # Promoting only at the tree write would let the power overflow in float16.
        if isinstance(new_weight, np.ndarray) and new_weight.dtype.type is not np.float16:
            weight = np.abs(new_weight)
        else:
            weight = np.abs(_to_numba_array(new_weight))
        weight += self.__eps
        if self._alpha == 1.0:
            prios = weight
        elif self._alpha == 0.5:
            prios = np.sqrt(weight)
        elif self._alpha == 2.0:
            prios = weight * weight
        else:
            prios = weight**self._alpha
        self.weight[index] = prios
        self._max_prio = max(self._max_prio, float(weight.max()))
        aw = self._ensure_avail_weight()
        if aw is not None:
            cands = np.asarray(index, dtype=np.int64)
            if len(cands) > 0:
                offsets, buf_sizes, buf_caps, _ = self._buffer_layout()
                aw[cands] = _eval_candidates_prios(
                    cands,
                    prios,
                    offsets,
                    buf_sizes,
                    buf_caps,
                    self.done,
                    self.last_index,
                    self.stack_num,
                    True,
                )

    def __getitem__(self, index: IndexType) -> PrioBatchProtocol:
        indices: Sequence[int] | np.ndarray
        if isinstance(index, slice):  # change slice to np array
            # buffer[:] will get all available data
            indices = (
                self.sample_indices(0)
                if index == slice(None)
                else self._indices[: len(self)][index]
            )
        else:
            indices = cast(np.ndarray, index)
        return self._weighted_batch(indices)

    def _weighted_batch(
        self, indices: np.ndarray, minimum: float | None = None
    ) -> PrioBatchProtocol:
        batch = super().__getitem__(indices)
        weight = (
            self.get_weight(indices)
            if minimum is None
            else self._importance_weight(indices, minimum)
        )
        # ref: https://github.com/Kaixhin/Rainbow/blob/master/memory.py L154
        batch.weight = weight / np.max(weight) if self._weight_norm and np.size(weight) else weight
        return cast(PrioBatchProtocol, batch)

    def sample(self, batch_size: int | None) -> tuple[PrioBatchProtocol, np.ndarray]:
        if batch_size is not None and batch_size > 0:
            aw = self._ensure_avail_weight()
            if aw is not None:
                total = aw.reduce()
                if total <= 0.0:
                    raise ValueError(
                        "No transition with a complete frame stack has positive priority.",
                    )
                scalar = self._random_state.rand(batch_size) * total
                indices = cast(np.ndarray, aw.get_prefix_sum_idx(scalar))
                return self._weighted_batch(indices, aw.min_positive()), indices
        return cast(tuple[PrioBatchProtocol, np.ndarray], super().sample(batch_size=batch_size))

    def set_beta(self, beta: float) -> None:
        """Set the importance sampling exponent for subsequent samples."""
        self._beta = beta


@njit
def _build_tree_from_leaves(
    tree: np.ndarray,
    minima: np.ndarray,
    leaf_idx: np.ndarray,
    leaf_val: np.ndarray,
    bound: int,
) -> None:
    """Populate leaves and rebuild internal sums/minima in one bottom-up O(N) pass."""
    for i in range(len(leaf_idx)):
        idx = leaf_idx[i]
        val = leaf_val[i]
        tree[idx] = val
        minima[idx] = val if val > 0.0 else np.inf
    end = bound
    while end > 1:
        for node in range(end // 2, end):
            left = 2 * node
            right = left + 1
            tree[node] = tree[left] + tree[right]
            minima[node] = min(minima[left], minima[right])
        end //= 2
