"""Columnar batches and a shared FIFO replay with per-stream links."""

from collections import deque
from copy import deepcopy

import numpy as np
from optree import tree_map, tree_map_


def own(x):
    if not hasattr(x, "dtype"):
        return deepcopy(x)
    return deepcopy(x) if getattr(x.dtype, "hasobject", False) else x


def take(batch, ids):
    """Index every column, preserving batch-wide metadata such as history length."""
    return tree_map(lambda x: own(x[ids]) if hasattr(x, "shape") else x, batch)


def put(dst, ids, rows, size, allocate=np.empty):
    if not dst:
        dst.update(tree_map(lambda x: allocate((size, *x.shape[1:]), x.dtype), rows))
    tree_map_(lambda x, y: x.__setitem__(ids, own(y)), dst, rows)


class Priorities:
    """Sum, minimum and maximum over live masses in the same binary tree."""

    def __init__(self, capacity, alpha, beta):
        if not (0 <= alpha < np.inf and 0 <= beta < np.inf):
            raise ValueError("invalid PER parameters")
        self.alpha, self.beta = alpha, beta
        self.base = 1 << (capacity - 1).bit_length()
        self.total = np.zeros(2 * self.base)
        self.low = np.full_like(self.total, np.inf)
        self.high = np.zeros_like(self.total)

    def set(self, ids, error=None):
        if len(ids) == 0:
            return
        i = self.base + ids
        mass = (
            (self.high[1] or 1.0)
            if error is None
            else (np.abs(error) + 1e-6) ** self.alpha
        )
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

    def draw(self, size):
        x = np.random.random(size) * self.total[1]
        i = np.ones(size, dtype=np.intp)
        while i[0] < self.base:
            i *= 2
            left = self.total[i]
            right = x >= left
            x[right] -= left[right]
            i += right
        return i - self.base, (self.low[1] / self.total[i]) ** self.beta


class Replay:
    """One ring shared by all streams. Finish an update before the next write.

    Each stream ID identifies a source, environment and player. A terminal or
    truncated transition closes its segment. Unordered demonstration pairs
    can omit the stream and all transition fields.
    """

    def __init__(self, capacity, *, alpha=None, beta=0.4, frames=None):
        if (
            type(capacity) is not int
            or capacity < 1
            or (frames is not None and (type(frames) is not int or frames < 1))
        ):
            raise ValueError("capacity and frame stack must be positive")
        self.capacity, self.frames = capacity, frames
        self.priorities = None if alpha is None else Priorities(capacity, alpha, beta)
        self.prev = np.full(capacity, -1, np.intp)
        self.succ = self.prev.copy()
        self.data, self.tail, self.prefix = {}, {}, {}
        self.count = 0
        self._version = object()

    def __len__(self):
        return min(self.count, self.capacity)

    def clear(self):
        self.count = 0
        self._version = object()
        self.tail.clear()
        self.prefix.clear()
        self.prev.fill(-1)
        self.succ.fill(-1)
        if self.priorities is not None:
            p = self.priorities
            self.priorities = Priorities(self.capacity, p.alpha, p.beta)

    def add_without_overwrite(self, rows):
        if len(self) + len(rows["act"]) > self.capacity:
            raise OverflowError("rollout would overwrite unlearned rows")
        self.add(rows)

    def add(self, rows):
        """Copy one batch. Rows from each stream must be in chronological order."""
        n = len(rows["act"])
        if n > self.capacity:
            for start in range(0, n, self.capacity):
                self.add(take(rows, slice(start, start + self.capacity)))
            return
        if self.frames:
            obs = rows["obs"]
            c, remainder = divmod(obs.shape[1], self.frames)
            if not c or remainder or obs.shape != rows["obs_next"].shape:
                raise ValueError("expected matching K-frame stacks")
        ids = (self.count + np.arange(n)) % self.capacity
        self._version = object()
        if "stream" in rows:
            self._link(rows, ids)
        elif self.frames or "rew" in rows:
            raise ValueError("trajectory data needs a stream ID per row")
        else:
            self.count += n
        if self.frames:
            rows = dict(rows)
            del rows["obs"]
            rows["frame"] = rows.pop("obs_next")[:, -c:]
        put(self.data, ids, rows, self.capacity)
        if self.priorities is not None:
            self.priorities.set(ids)

    def _link(self, rows, ids):
        end = rows["terminated"] | rows["truncated"]
        for j, (i, key) in enumerate(
            zip(ids.tolist(), rows["stream"].tolist(), strict=True)
        ):
            if self.count >= self.capacity:
                old = self.data["stream"][i]
                if self.tail.get(old) == i:
                    del self.tail[old]
                nxt = self.succ[i]
                if nxt >= 0:
                    self.prev[nxt] = -1
                if self.frames:
                    history = self.prefix.pop(i)
                    if nxt >= 0:
                        history.append(self.data["frame"][i].copy())
                        self.prefix[nxt] = history
            prev = self.tail.pop(key, -1)
            self.prev[i], self.succ[i] = prev, -1
            if prev >= 0:
                self.succ[prev] = i
            elif self.frames:
                frames = np.split(rows["obs"][j], self.frames)
                if all(np.array_equal(x, frames[0]) for x in frames[1:]):
                    frames = [frames[0].copy()] * self.frames
                else:
                    frames = [x.copy() for x in frames]
                self.prefix[i] = deque(frames, maxlen=self.frames)
            if not end[j]:
                self.tail[key] = i
            self.count += 1

    def next(self, ids):
        j = self.succ[ids]
        return np.where(j < 0, ids, j)

    def history(self, ids, length):
        rows = [ids]
        for _ in range(1, length):
            prev = rows[-1]
            rows.append(np.where(prev < 0, -1, self.prev[prev]))
        return np.stack(rows[::-1], axis=1)

    def _stack(self, ids, after):
        cursor = ids
        planes = []
        for _ in range(self.frames):
            prev = np.where(cursor < 0, -1, self.prev[cursor])
            planes.append(cursor if after else prev)
            cursor = prev
        slots = np.stack(planes[::-1], axis=1)
        frames = self.data["frame"][slots]
        # On an episode start, splice only the missing leading frames.
        for row in np.flatnonzero(slots[:, 0] < 0):
            n = int((slots[row] < 0).sum())
            first = ids[row] if n == self.frames else slots[row, n]
            frames[row, :n] = list(self.prefix[first])[-n:]
        return frames.reshape(
            len(ids), self.frames * frames.shape[2], *frames.shape[3:]
        )

    def read(self, ids, fields=None):
        if np.asarray(ids).dtype == bool:
            ids = np.flatnonzero(ids)
        cols = {
            k: v
            for k, v in self.data.items()
            if (not self.frames or k != "frame") and (fields is None or k in fields)
        }
        b = take(cols, ids)
        if self.frames:
            for key in ("obs", "obs_next"):
                if fields is None or key in fields:
                    b[key] = self._stack(ids, key == "obs_next")

        return b

    def sample(self, size=None, *, history_len=None):
        """Draw with replacement, or return all rows in stream order if size is omitted."""
        if not len(self) or (size is not None and (type(size) is not int or size <= 0)):
            raise ValueError("cannot draw a nonpositive or empty batch")
        length = 4 if history_len is None else history_len
        if type(length) is not int or length < 1:
            raise ValueError("history_len must be a positive integer")
        weight = None
        if size is None:
            ids = np.arange(self.count - len(self), self.count) % self.capacity
            if "stream" in self.data:
                ids = ids[self.data["stream"][ids].argsort(kind="stable")]
        elif self.priorities is not None:
            ids, weight = self.priorities.draw(size)
        else:
            ids = np.random.randint(len(self), size=size)
        b = self.read(ids)
        if weight is not None:
            b["weight"] = weight.astype(np.float32)
        if "stream" in self.data:
            if size is None:
                b["end"] = self.succ[ids] < 0
            b["history_len"] = length
        b["indices"] = ids
        b["version"] = self._version
        return b

    def check(self, batch):
        if batch["version"] is not self._version:
            raise ValueError("the sample is stale or belongs to another replay")

    def update_priority(self, batch, error):
        """Write back only to the sampled anchors, even after reordering or grouping."""
        self.check(batch)
        if self.priorities is not None and error is not None:
            if hasattr(error, "detach"):
                error = error.detach().cpu().numpy()
            error = np.asarray(error)
            if error.shape != batch["indices"].shape or not np.isfinite(error).all():
                raise ValueError("expected one finite error per sampled row")
            self.priorities.set(batch["indices"], error)
