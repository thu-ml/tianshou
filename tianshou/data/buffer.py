"""Columnar batches and a shared FIFO replay with per-stream links."""

from collections import deque
from collections.abc import Collection, Hashable

import numpy as np
from numpy.typing import ArrayLike
from torch import Tensor

from .._types import Array, Columns
from .batch import Batch, put, take


class Priorities:
    """Sum, minimum and maximum over live masses in the same binary tree."""

    def __init__(self, capacity: int, alpha: float, beta: float) -> None:
        if not (0 <= alpha < np.inf and 0 <= beta < np.inf):
            raise ValueError("invalid PER parameters")
        self.alpha, self.beta = alpha, beta
        self.base = 1 << (capacity - 1).bit_length()
        self.total = np.zeros(2 * self.base)
        self.low = np.full_like(self.total, np.inf)
        self.high = np.zeros_like(self.total)

    def set(self, ids: Array, error: Array | None = None) -> None:
        if len(ids) == 0:
            return
        i = self.base + ids
        mass = (self.high[1] or 1.0) if error is None else (np.abs(error) + 1e-6) ** self.alpha
        # Combine duplicates within this update only. A previous, larger error
        # must be allowed to decrease.
        self.total[i] = 0
        np.maximum.at(self.total, i, mass)
        self.low[i] = self.high[i] = self.total[i]
        while i[0] > 1:
            i = i // 2
            left = 2 * i
            right = left + 1
            self.total[i] = self.total[left] + self.total[right]
            self.low[i] = np.minimum(self.low[left], self.low[right])
            self.high[i] = np.maximum(self.high[left], self.high[right])

    def draw(self, size: int) -> tuple[Array, Array]:
        x = np.random.random(size) * self.total[1]
        i = np.ones(size, dtype=np.intp)
        while i[0] < self.base:
            i *= 2
            left = self.total[i]
            right = x >= left
            x[right] -= left[right]
            i += right
        return i - self.base, (self.low[1] / self.total[i]) ** self.beta


class ReplayBuffer:
    """One ring shared by all streams. Serialize writes and learning.

    Each stream ID identifies a source, environment and player. A terminal or
    truncated transition closes its segment. Unordered demonstration pairs
    can omit the stream and all transition fields.
    """

    def __init__(
        self,
        size: int,
        *,
        alpha: float | None = None,
        beta: float = 0.4,
        stack_num: int | None = None,
    ) -> None:
        if (
            type(size) is not int
            or size < 1
            or (stack_num is not None and (type(stack_num) is not int or stack_num < 1))
        ):
            raise ValueError("capacity and frame stack must be positive")
        self.maxsize, self.stack_num = size, stack_num
        self.priorities = None if alpha is None else Priorities(size, alpha, beta)
        # Links and tails hold insertion numbers. Only array access wraps at capacity.
        self.prev = np.full(size, -1, np.intp)
        self.succ = self.prev.copy()
        self.data: Columns = {}
        self.tail: dict[Hashable, int] = {}
        self.prefix: dict[int, deque[Array]] = {}
        self.count = 0
        self._version = object()

    def __len__(self) -> int:
        return min(self.count, self.maxsize)

    def reset(self) -> None:
        self.count = 0
        self._version = object()
        self.tail.clear()
        self.prefix.clear()
        self.prev.fill(-1)
        self.succ.fill(-1)
        if self.priorities is not None:
            p = self.priorities
            self.priorities = Priorities(self.maxsize, p.alpha, p.beta)

    def add(self, batch: Batch | Columns, *, overwrite: bool = True) -> None:
        """Copy one batch. Rows from each stream must be in chronological order."""
        if "buffer_indices" in batch or "buffer_version" in batch:
            raise ValueError("buffer_indices and buffer_version are reserved for replay samples")
        if isinstance(batch, Batch):
            batch = dict(batch)
        n = len(batch["act"])
        if not overwrite and len(self) + n > self.maxsize:
            raise OverflowError("rollout would overwrite unlearned rows")
        if n > self.maxsize:
            for start in range(0, n, self.maxsize):
                self.add(take(batch, slice(start, start + self.maxsize)))
            return
        if self.stack_num:
            obs = batch["obs"]
            c, remainder = divmod(obs.shape[1], self.stack_num)
            if not c or remainder or obs.shape != batch["obs_next"].shape:
                raise ValueError("expected matching K-frame stacks")
        ids = (self.count + np.arange(n)) % self.maxsize
        if "stream" in batch:
            self._link(batch, ids)
        elif self.stack_num or "rew" in batch:
            raise ValueError("trajectory data needs a stream ID per row")
        else:
            self.count += n
        if self.stack_num:
            batch = dict(batch)
            del batch["obs"]
            batch["frame"] = batch.pop("obs_next")[:, -c:]
        put(self.data, ids, batch, self.maxsize)
        if self.priorities is not None:
            self.priorities.set(ids)

    def _link(self, rows: Columns, ids: Array) -> None:
        end = rows["terminated"] | rows["truncated"]
        for j, (i, key) in enumerate(zip(ids.tolist(), rows["stream"].tolist(), strict=True)):
            if self.count >= self.maxsize:
                old = self.data["stream"][i]
                if self.tail.get(old) == self.count - self.maxsize:
                    del self.tail[old]
                if self.stack_num:
                    nxt = self.succ[i]
                    history = self.prefix.pop(i)
                    if nxt >= 0:
                        history.append(self.data["frame"][i].copy())
                        self.prefix[nxt % self.maxsize] = history
            prev = self.tail.pop(key, -1)
            self.prev[i], self.succ[i] = prev, -1
            if prev >= 0:
                self.succ[prev % self.maxsize] = self.count
            elif self.stack_num:
                frames = np.split(rows["obs"][j], self.stack_num)
                if all(np.array_equal(x, frames[0]) for x in frames[1:]):
                    frames = [frames[0].copy()] * self.stack_num
                else:
                    frames = [x.copy() for x in frames]
                self.prefix[i] = deque(frames, maxlen=self.stack_num)
            if not end[j]:
                self.tail[key] = self.count
            self.count += 1

    def next(self, index: Array, *, at: int | None = None) -> Array:
        """Return the next slot visible at the given write count, or the same slot at the end."""
        j = self.succ[index]
        limit = self.count if at is None else at
        return np.where((j >= 0) & (j < limit), j % self.maxsize, index)

    def history(self, ids: Array, length: int, *, at: int | None = None) -> Array:
        """Look back within the sampled window, rejecting missing steps that were visible then."""
        rows = [ids]
        oldest = max(0, self.count - self.maxsize)
        first = oldest if at is None else max(0, at - self.maxsize)
        for _ in range(1, length):
            prev = self.prev[rows[-1]]
            valid = (rows[-1] >= 0) & (prev >= first)
            if first < oldest and (valid & (prev < oldest)).any():
                raise ValueError("part of the sampled history was evicted")
            rows.append(np.where(valid, prev % self.maxsize, -1))
        return np.stack(rows[::-1], axis=1)

    def _stack(self, ids: Array, after: bool) -> Array:
        assert self.stack_num is not None
        slots = (
            self.history(ids, self.stack_num)
            if after
            else self.history(ids, self.stack_num + 1)[:, :-1]
        )
        frames = self.data["frame"][slots]
        # On an episode start, splice only the missing leading frames.
        for row in np.flatnonzero(slots[:, 0] < 0):
            n = int((slots[row] < 0).sum())
            first = ids[row] if n == self.stack_num else slots[row, n]
            frames[row, :n] = list(self.prefix[first])[-n:]
        return frames.reshape(len(ids), self.stack_num * frames.shape[2], *frames.shape[3:])

    def read(self, ids: Array, fields: Collection[str] | None = None) -> Batch:
        if np.asarray(ids).dtype == bool:
            ids = np.flatnonzero(ids)
        cols = {
            k: v
            for k, v in self.data.items()
            if (not self.stack_num or k != "frame") and (fields is None or k in fields)
        }
        batch = take(cols, ids)
        if self.stack_num:
            for key in ("obs", "obs_next"):
                if fields is None or key in fields:
                    batch[key] = self._stack(ids, key == "obs_next")

        return Batch(**batch)

    def sample(self, batch_size: int | None = None, *, history_len: int | None = None) -> Batch:
        """Draw with replacement, or return all rows in stream order if batch_size is omitted."""
        if not len(self) or (
            batch_size is not None and (type(batch_size) is not int or batch_size <= 0)
        ):
            raise ValueError("cannot draw a nonpositive or empty batch")
        length = 4 if history_len is None else history_len
        if type(length) is not int or length < 1:
            raise ValueError("history_len must be a positive integer")
        weight = None
        if batch_size is None:
            ids = np.arange(self.count - len(self), self.count) % self.maxsize
            if "stream" in self.data:
                ids = ids[self.data["stream"][ids].argsort(kind="stable")]
        elif self.priorities is not None:
            ids, weight = self.priorities.draw(batch_size)
        else:
            ids = np.random.randint(len(self), size=batch_size)
        batch = self.read(ids)
        if weight is not None:
            batch["weight"] = weight.astype(np.float32)
        if "stream" in self.data:
            if batch_size is None:
                batch["end"] = self.succ[ids] < 0
            batch["history_len"] = length
        batch["buffer_indices"] = ids
        batch["buffer_version"] = self._version, self.count
        return batch

    def _check_rows(self, batch: Batch | Columns) -> int:
        source, count = batch["buffer_version"]
        if source is not self._version:
            raise ValueError("the sample is stale or belongs to another buffer")
        if count < self.count and self.count > self.maxsize:
            # Writes start at count % maxsize and advance one slot per row.
            offset = (batch["buffer_indices"] - count) % self.maxsize
            if (offset < self.count - count).any():
                raise ValueError("a sampled row has been overwritten")
        return count

    def check(self, batch: Batch | Columns) -> int:
        """Check the selected rows and requested history. Return the write count at sampling."""
        at = self._check_rows(batch)
        if at < self.count and self.count > self.maxsize and batch.get("history_len", 1) > 1:
            self.history(np.atleast_1d(batch["buffer_indices"]), batch["history_len"], at=at)
        return at

    def update_weight(self, batch: Batch | Columns, new_weight: ArrayLike | Tensor | None) -> None:
        """Write back only to the sampled anchors, even after reordering or grouping."""
        self._check_rows(batch)
        if self.priorities is not None and new_weight is not None:
            if isinstance(new_weight, Tensor):
                new_weight = new_weight.detach().cpu().numpy()
            new_weight = np.asarray(new_weight)
            ids = batch["buffer_indices"]
            if new_weight.shape != ids.shape or not np.isfinite(new_weight).all():
                raise ValueError("expected one finite error per sampled row")
            self.priorities.set(ids, new_weight)
