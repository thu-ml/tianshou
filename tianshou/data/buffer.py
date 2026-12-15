"""A shared FIFO replay with links between consecutive steps."""

from collections import deque
from collections.abc import Collection

import numpy as np
from numpy.typing import ArrayLike
from torch import Tensor

from .._types import Array, Columns
from .batch import Batch, Index, put, take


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
        """Set new masses, using the live maximum for insertions and the largest error for ties."""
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
        """Draw slots with replacement and normalize weights by the smallest live mass."""
        x = np.random.random(size) * self.total[1]
        i = np.ones(size, dtype=np.intp)
        while i[0] < self.base:
            i *= 2
            left = self.total[i]
            right = x >= left
            x[right] -= left[right]
            i += right
        return i - self.base, (self.low[1] / self.total[i]) ** self.beta


def _id_columns(info: Columns) -> tuple[Array, ...]:
    player = info.get("players", {}).get("id")
    return (info["env_id"],) if player is None else (info["env_id"], player)


class ReplayBuffer:
    """Store a fixed number of transitions shared across all environments.

    The oldest rows are overwritten first. ``buffer[ids]`` selects physical
    slots. ``buffer[:]`` reads all live rows in trajectory order.

    Args:
        size: Total capacity in rows. Simultaneous players each occupy a row.
        alpha: Priority exponent. Leave unset for uniform sampling.
        beta: Exponent for importance weights in prioritized replay.
        stack_num: Number of overlapping frames in each observation, stacked
            along the channel axis. Store one new frame per step and retain
            the starting stack of each live segment. Requires ordered writes.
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
        self._prev = np.full(size, -1, np.intp)
        self.succ = self._prev.copy()
        self.data: Columns = {}
        self.tail: dict[tuple[int, ...], int] = {}
        self._ordered = False
        self.prefix: dict[int, deque[Array]] = {}
        self.count = 0

    def __len__(self) -> int:
        return min(self.count, self.maxsize)

    def __setstate__(self, state: Columns) -> None:
        # Older v3 pickles stored an array under the name of the prev() method.
        if "prev" in state:
            state["_prev"] = state.pop("prev")
        state.setdefault("_ordered", "stream" in state["data"])
        self.__dict__.update(state)
        if "stream" in self.data:
            info = self.data.setdefault("info", {})
            info.setdefault("env_id", self.data.pop("stream"))
            cols = _id_columns(info)
            self.tail = {tuple(c[i] for c in cols): i for i in self.tail.values()}

    def _reset_envs(self, num_envs: int) -> None:
        """Detach unfinished trajectories only for the environments being reset."""
        self.tail = {key: i for key, i in self.tail.items() if not 0 <= key[0] < num_envs}

    def reset(self) -> None:
        """Discard all live rows, links and priorities. Retain the allocated column schema."""
        self.count = 0
        self.tail.clear()
        self.prefix.clear()
        self._prev.fill(-1)
        self.succ.fill(-1)
        if self.priorities is not None:
            p = self.priorities
            self.priorities = Priorities(self.maxsize, p.alpha, p.beta)

    def add(
        self, batch: Batch | Columns, *, env_id: ArrayLike | None = None, overwrite: bool = True
    ) -> None:
        """Copy rows into replay, optionally linking successive steps.

        Args:
            batch: Aligned NumPy columns with an ``act`` column. Keep their keys,
                trailing shapes and dtypes consistent across writes.
            env_id (numpy.typing.ArrayLike | None): One integer per row,
                matching ``info["env_id"]`` if present.
                Pass it on every write to link rows in time. Omit it on every
                write for independent data, even if ``info`` contains IDs.
            overwrite: Allow eviction of the oldest rows. If false, a write that
                exceeds capacity raises ``OverflowError``.

        For linked rows, ``terminated`` and ``truncated`` accept booleans or 0/1.
        Either ends the trajectory. ``info["players"]["id"]`` separates players
        in the same environment.
        """
        if "stream" in batch:
            raise ValueError("replace the stream column with add(batch, env_id=...)")
        for key in ("history_len", "end"):
            if key in batch:
                raise ValueError(f"{key} is reserved for replay samples")
        if self.priorities is not None and "weight" in batch:
            raise ValueError("weight is reserved for prioritized samples")
        if self.data and (env_id is not None) != self._ordered:
            raise ValueError("pass env_id on every write or omit it on every write")
        if isinstance(batch, Batch):
            batch = dict(batch)
        n = len(batch["act"])
        if not overwrite and len(self) + n > self.maxsize:
            raise OverflowError("rollout would overwrite unlearned rows")
        if env_id is not None:
            info = batch.get("info", {})
            if "env_id" not in info:
                batch = dict(batch, info=dict(info, env_id=np.asarray(env_id)))
            elif info["env_id"] is not env_id and not np.array_equal(info["env_id"], env_id):
                raise ValueError("env_id must match info['env_id']")
            cols = _id_columns(batch["info"])
            if any(col.shape != (n,) or col.dtype.kind not in "iu" for col in cols):
                raise ValueError("expected one integer per row in each ID column")
        if n > self.maxsize:
            for start in range(0, n, self.maxsize):
                part = take(batch, slice(start, start + self.maxsize))
                self.add(part, env_id=None if env_id is None else part["info"]["env_id"])
            return
        if self.stack_num:
            if env_id is None or "frame" in batch:
                raise ValueError("frame compression needs env_id and reserves the frame column")
            obs = batch["obs"]
            c, remainder = divmod(obs.shape[1], self.stack_num)
            if not c or remainder or obs.shape != batch["obs_next"].shape:
                raise ValueError("expected matching K-frame stacks")
        ids = (self.count + np.arange(n)) % self.maxsize
        if env_id is not None:
            self._link(batch, ids, cols)
            self._ordered = True
        else:
            self.count += n
        if self.stack_num:
            batch = dict(batch)
            del batch["obs"]
            batch["frame"] = batch.pop("obs_next")[:, -c:]
        put(self.data, ids, batch, self.maxsize)
        if self.priorities is not None:
            self.priorities.set(ids)

    def _link(self, rows: Columns, ids: Array, cols: tuple[Array, ...]) -> None:
        end = np.logical_or(rows["terminated"], rows["truncated"])
        stored = _id_columns(self.data["info"]) if self.data else ()
        if stored and len(stored) != len(cols):
            raise ValueError("provide player IDs consistently across writes")
        keys = zip(*(c.tolist() for c in cols), strict=True)
        for j, (i, key) in enumerate(zip(ids.tolist(), keys, strict=True)):
            if self.count >= self.maxsize:
                nxt = self.succ[i]
                if nxt >= 0:
                    self._prev[nxt] = -1
                else:
                    old = tuple(c[i] for c in stored)
                    if self.tail.get(old) == i:
                        del self.tail[old]
                if self.stack_num:
                    history = self.prefix.pop(i)
                    if nxt >= 0:
                        history.append(self.data["frame"][i].copy())
                        self.prefix[nxt] = history
            prev = self.tail.pop(key, -1)
            self._prev[i], self.succ[i] = prev, -1
            if prev >= 0:
                self.succ[prev] = i
            elif self.stack_num:
                frames = np.split(rows["obs"][j], self.stack_num)
                if all(np.array_equal(x, frames[0]) for x in frames[1:]):
                    frames = [frames[0].copy()] * self.stack_num
                else:
                    frames = [x.copy() for x in frames]
                self.prefix[i] = deque(frames, maxlen=self.stack_num)
            if not end[j]:
                self.tail[key] = i
            self.count += 1

    def prev(self, index: int | Array) -> Array:
        """Return the preceding slot, or the same slot at the start of a segment."""
        j = self._prev[index]
        return np.where(j < 0, index, j)

    def next(self, index: int | Array) -> Array:
        """Return the next slot in the trajectory, or the same slot at its end."""
        j = self.succ[index]
        return np.where(j < 0, index, j)

    def history(self, ids: Array, length: int) -> Array:
        """Return ``[len(ids), length]`` slot indices, oldest first. Pad missing steps with -1."""
        rows = [ids]
        for _ in range(1, length):
            current = rows[-1]
            rows.append(np.where(current < 0, -1, self._prev[current]))
        return np.stack(rows[::-1], axis=1)

    def _stack(self, ids: Array, after: bool) -> Array:
        assert self.stack_num is not None
        slots_BT = (
            self.history(ids, self.stack_num)
            if after
            else self.history(ids, self.stack_num + 1)[:, :-1]
        )
        frames = self.data["frame"][slots_BT]
        # On an episode start, splice only the missing leading frames.
        for row in np.flatnonzero(slots_BT[:, 0] < 0):
            n = int((slots_BT[row] < 0).sum())
            first = ids[row] if n == self.stack_num else slots_BT[row, n]
            frames[row, :n] = list(self.prefix[first])[-n:]
        return frames.reshape(len(ids), self.stack_num * frames.shape[2], *frames.shape[3:])

    def read(self, ids: Array, fields: Collection[str] | None = None) -> Batch:
        """Read columns at live slots without sampling metadata. Omit ``fields`` for all."""
        if np.asarray(ids).dtype == bool:
            ids = np.flatnonzero(ids)
        cols = {
            k: v
            for k, v in self.data.items()
            if (not self.stack_num or k != "frame") and (fields is None or k in fields)
        }
        batch = take(cols, ids)
        if self.stack_num and self.data:
            for key in ("obs", "obs_next"):
                if fields is None or key in fields:
                    batch[key] = self._stack(ids, key == "obs_next")

        return Batch(batch)

    def _batch(self, ids: Array, length: int, *, with_end: bool) -> Batch:
        batch = self.read(ids)
        if self._ordered or "rew" in self.data:
            batch["history_len"] = length
            if with_end:
                batch["end"] = self.succ[ids] < 0
        return batch

    def __getitem__(self, index: Index) -> Batch:
        """Select live slots. As in 0.4.x, buffer[:] reads all rows in trajectory order."""
        if isinstance(index, slice):
            if index == slice(None) and len(self):
                return self.sample()[0]
            ids = np.arange(*index.indices(len(self)))
        else:
            ids = np.asarray(index.numpy(force=True) if isinstance(index, Tensor) else index)
            if ids.dtype == bool:
                if ids.shape != (len(self),):
                    raise IndexError("expected one boolean per live slot")
                ids = np.flatnonzero(ids)
            if ids.ndim > 1 or (ids.size and ids.dtype.kind not in "iu"):
                raise IndexError("expected a slot or a vector of slots")
            if ((ids < 0) | (ids >= len(self))).any():
                raise IndexError("replay index out of range")
            ids = ids.astype(np.intp)
        batch = self._batch(ids.reshape(-1), 1, with_end=True)
        return batch[0] if ids.ndim == 0 else batch

    def sample(
        self, batch_size: int | None = None, *, history_len: int | None = None
    ) -> tuple[Batch, Array]:
        """Select rows and return their matching replay indices.

        Args:
            batch_size: Positive number of draws with replacement. Omit it to
                visit every live row once, in time order within each trajectory.
            history_len: Maximum steps visible to a recurrent model, including
                the selected step. Omit it for one step.

        Returns:
            A pair ``(batch, ids)``. Ordered rollout reads mark segment boundaries
            with ``batch.end``. Prioritized draws carry ``batch.weight``.
            Reorder or slice both outputs together. Finish learning and priority
            feedback before the next ``add`` or ``reset`` on this buffer.
        """
        if not len(self) or (
            batch_size is not None and (type(batch_size) is not int or batch_size <= 0)
        ):
            raise ValueError("cannot draw a nonpositive or empty batch")
        length = 1 if history_len is None else history_len
        if type(length) is not int or length < 1:
            raise ValueError("history_len must be a positive integer")
        weight = None
        if batch_size is None:
            ids = np.arange(self.count - len(self), self.count) % self.maxsize
            if self._ordered:
                cols = _id_columns(self.data["info"])
                ids = ids[np.lexsort([col[ids] for col in reversed(cols)])]
        elif self.priorities is not None:
            ids, weight = self.priorities.draw(batch_size)
        else:
            ids = np.random.randint(len(self), size=batch_size)
        batch = self._batch(ids, length, with_end=batch_size is None)
        if weight is not None:
            batch["weight"] = weight.astype(np.float32)
        return batch, ids

    def set_beta(self, beta: float) -> None:
        """Change the importance-weight exponent on a prioritized buffer."""
        if self.priorities is None or not 0 <= beta < np.inf:
            raise ValueError("set_beta requires PER and a finite nonnegative exponent")
        self.priorities.beta = beta

    def _check_indices(self, index: Array, size: int) -> Array:
        index = np.asarray(index)
        if index.shape != (size,) or index.dtype.kind not in "iu":
            raise ValueError("expected one integer replay index per row")
        if ((index < 0) | (index >= len(self))).any():
            raise IndexError("replay index out of range")
        return index.astype(np.intp, copy=False)

    def update_weight(self, index: Array, new_weight: ArrayLike | Tensor | None) -> None:
        """Update priorities from one unweighted error per sampled slot.

        Duplicate slots take the largest absolute error in this update.
        Uniform replay and ``new_weight=None`` leave priorities unchanged.
        """
        if self.priorities is None or new_weight is None:
            return
        if isinstance(new_weight, Tensor):
            new_weight = new_weight.detach().cpu().numpy()
        errors = np.asarray(new_weight, dtype=np.float64)
        if errors.ndim != 1 or not np.isfinite(errors).all():
            raise ValueError("expected one finite error per sampled row")
        self.priorities.set(self._check_indices(index, len(errors)), errors)
