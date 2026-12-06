from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch

from tianshou.data import ReplayBuffer, SegmentTree, to_numpy
from tianshou.data.batch import IndexType
from tianshou.data.types import PrioBatchProtocol, RolloutBatchProtocol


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

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        if "weight_norm" not in self.options:
            # Older vector buffers retained the requested setting only on their children.
            if "buffers" in state:
                self._weight_norm = self.buffers[0]._weight_norm
            self.options["weight_norm"] = self._weight_norm

    def reset(self, keep_statistics: bool = False) -> None:
        super().reset(keep_statistics=keep_statistics)
        self._max_prio = 1.0
        # A prioritized buffer manager owns the tree; its children have no weight attribute.
        if "weight" in self.__dict__:
            self.weight = SegmentTree(self.maxsize)

    def init_weight(self, index: int | np.ndarray) -> None:
        self.weight[index] = self._max_prio**self._alpha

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

    def _sample_available(self, batch_size: int) -> tuple[np.ndarray, float]:
        """Draw indices and find the population minimum in the same frame-stack scan."""
        available, priorities = self._available_priorities()
        if not available.size:
            raise ValueError("No transition with a complete frame stack has positive priority.")
        cumulative = np.cumsum(priorities)
        scalar = np.random.rand(batch_size) * cumulative[-1]
        position = np.searchsorted(cumulative, scalar, side="right")
        return available.take(position, mode="clip"), priorities.min()

    def sample_indices(self, batch_size: int | None) -> np.ndarray:
        if batch_size is None or batch_size <= 0:
            return super().sample_indices(batch_size) if len(self) else self._indices[:0]
        if self.stack_num > 1 and self._sample_avail:
            return self._sample_available(batch_size)[0]
        if not len(self):
            raise ValueError("Cannot sample from an empty replay buffer.")
        scalar = np.random.rand(batch_size) * self.weight.reduce()
        return cast(np.ndarray, self.weight.get_prefix_sum_idx(scalar))

    def get_weight(self, index: int | np.ndarray) -> float | np.ndarray:
        """Get the importance sampling weight.

        The "weight" in the returned Batch is the weight on loss function to debias
        the sampling process (some transition tuples are sampled more often so their
        losses are weighted less).
        """
        if self.stack_num > 1 and self._sample_avail:
            _, priorities = self._available_priorities()
            if not priorities.size:
                # The collector can read a short episode before any stack is complete.
                return np.ones_like(self.weight[index])
            minimum = priorities.min()
        else:
            minimum = self.weight.min_positive()
        return self._importance_weight(index, minimum)

    def _importance_weight(self, index: int | np.ndarray, minimum: float) -> float | np.ndarray:
        return (self.weight[index] / minimum) ** (-self._beta)

    def update_weight(self, index: np.ndarray, new_weight: np.ndarray | torch.Tensor) -> None:
        """Update sampling priorities from TD errors.

        :param index: indices of the transitions to update.
        :param new_weight: TD errors as a NumPy array or PyTorch tensor. ``float16``
            inputs are promoted to ``float32`` before computing priorities.
        """
        td_error = to_numpy(new_weight)
        # Casting only at the Numba boundary would let the power overflow in float16.
        dtype = np.float32 if td_error.dtype.type is np.float16 else None
        weight = np.abs(td_error, dtype=dtype) + self.__eps
        self.weight[index] = weight**self._alpha
        self._max_prio = max(self._max_prio, weight.max())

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
        if self.stack_num > 1 and self._sample_avail and batch_size is not None and batch_size > 0:
            indices, minimum = self._sample_available(batch_size)
            return self._weighted_batch(indices, minimum), indices
        return cast(tuple[PrioBatchProtocol, np.ndarray], super().sample(batch_size=batch_size))

    def set_beta(self, beta: float) -> None:
        """Set the importance sampling exponent for subsequent samples."""
        self._beta = beta
