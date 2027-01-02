from typing import Any, cast

import numpy as np
from numba import njit

from tianshou.data import Batch, ReplayBuffer, ReplayBufferManager
from tianshou.data.batch import BatchProtocol, alloc_by_keys_diff, create_value
from tianshou.data.buffer.buffer_base import MalformedBufferError
from tianshou.data.types import RolloutBatchProtocol


@njit
def _advance_cached_states(
    cached_ids: np.ndarray,
    rew_1d: np.ndarray,
    done_1d: np.ndarray,
    offsets: np.ndarray,
    ep_maxsize: int,
    sizes: np.ndarray,
    ins_idxs: np.ndarray,
    ep_rets: np.ndarray,
    ep_lens: np.ndarray,
    ep_starts: np.ndarray,
    last_indices: np.ndarray,
    lengths: np.ndarray,
    out_ins: np.ndarray,
    out_ret: np.ndarray,
    out_len: np.ndarray,
    out_start: np.ndarray,
) -> int:
    n_batch = len(cached_ids)
    for i in range(n_batch):
        b_id = cached_ids[i]
        ins = ins_idxs[i]
        ep_rets[i] += float(rew_1d[i])
        ep_lens[i] += 1
        nxt_size = sizes[i] + 1
        if nxt_size > ep_maxsize:
            nxt_size = ep_maxsize
        if ep_starts[i] > nxt_size:
            return i
        g_ins = ins + offsets[b_id]
        g_start = ep_starts[i] + offsets[b_id]
        out_ins[i] = g_ins
        last_indices[b_id] = g_ins
        sizes[i] = nxt_size
        lengths[b_id] = nxt_size
        ins_idxs[i] = (ins + 1) % ep_maxsize
        if done_1d[i]:
            out_ret[i] = ep_rets[i]
            out_len[i] = ep_lens[i]
            out_start[i] = g_start
            ep_rets[i] = 0.0
            ep_lens[i] = 0
            ep_starts[i] = ins
        else:
            out_ret[i] = 0.0
            out_len[i] = 0
            out_start[i] = g_start
    return -1


def _batch_matches_schema(dst: BatchProtocol, src: BatchProtocol) -> bool:
    dst_dict = dst.__dict__
    src_dict = src.__dict__
    if dst_dict.keys() != src_dict.keys():
        return False
    for key, dst_val in dst_dict.items():
        src_val = src_dict[key]
        if type(dst_val) is Batch and type(src_val) is Batch:
            if len(dst_val.__dict__) == 0 and len(src_val.__dict__) == 0:
                continue
            if not _batch_matches_schema(dst_val, src_val):
                return False
        elif type(dst_val) is Batch or type(src_val) is Batch:
            return False
    return True


def _copy_batch_slices(
    dst: BatchProtocol,
    src: BatchProtocol,
    dst_slices: tuple[slice, ...],
    src_slices: tuple[slice, ...],
) -> None:
    dst_dict = dst.__dict__
    src_dict = src.__dict__
    for key, dst_val in dst_dict.items():
        src_val = src_dict[key]
        if type(dst_val) is Batch and type(src_val) is Batch:
            if len(dst_val.__dict__) == 0 and len(src_val.__dict__) == 0:
                continue
            _copy_batch_slices(dst_val, src_val, dst_slices, src_slices)
        else:
            for ds, ss in zip(dst_slices, src_slices, strict=True):
                dst_val[ds] = src_val[ss]


def _copy_batch_rows(dst: BatchProtocol, src: BatchProtocol, global_rows: np.ndarray) -> None:
    dst_dict = dst.__dict__
    src_dict = src.__dict__
    n = len(global_rows)
    for key, dst_val in dst_dict.items():
        src_val = src_dict[key]
        if type(dst_val) is Batch and type(src_val) is Batch:
            if len(dst_val.__dict__) == 0 and len(src_val.__dict__) == 0:
                continue
            _copy_batch_rows(dst_val, src_val, global_rows)
        else:
            for i in range(n):
                dst_val[global_rows[i]] = src_val[i]


def _flush_cached_buffer(cbuf: "CachedReplayBuffer", buffer_idx: int) -> tuple[int, int]:
    main = cbuf.main_buffer
    buf = cast(ReplayBuffer, cbuf.buffers[buffer_idx])
    maxsize = main.maxsize
    n = buf._size
    if n == 0 or maxsize == 0:
        buf.reset()
        cbuf._lengths[buffer_idx] = 0
        cbuf.last_index[buffer_idx] = cbuf._offset[buffer_idx]
        return -1, -1

    src_ins = buf._insertion_idx
    main_meta = main._meta
    buf_meta = buf._meta
    can_fast = (
        getattr(type(main), "update", None) is ReplayBuffer.update
        and "update" not in main.__dict__
        and type(buf) is ReplayBuffer
        and buf.stack_num == 1
        and n <= maxsize
        and (src_ins == n or src_ins == 0)
        and (len(main_meta.__dict__) == 0 or _batch_matches_schema(main_meta, buf_meta))
    )
    if not can_fast:
        idx = main.update(buf)
        first = int(idx[0])
        last = int(idx[-1])
    else:
        if len(main_meta.__dict__) == 0:
            main._meta = cast(
                RolloutBatchProtocol,
                create_value(buf_meta, maxsize, stack=False),
            )
            main_meta = main._meta
        ins = main._insertion_idx
        if ins + n <= maxsize:
            first = ins
            last = ins + n - 1
            main._size = min(main._size + n, maxsize)
            main._insertion_idx = (ins + n) % maxsize
            dst_slices: tuple[slice, ...] = (slice(ins, ins + n),)
            src_slices: tuple[slice, ...] = (slice(0, n),)
        else:
            first = ins
            last = (ins + n - 1) % maxsize
            rem = maxsize - ins
            wrap = n - rem
            main._size = maxsize
            main._insertion_idx = wrap
            dst_slices = (slice(ins, maxsize), slice(0, wrap))
            src_slices = (slice(0, rem), slice(rem, n))

        main.last_index[0] = last
        _copy_batch_slices(main_meta, buf_meta, dst_slices, src_slices)

        done_slice = buf_meta.done[0:n]
        rew_slice = buf_meta.rew[0:n]
        done_positions = np.flatnonzero(done_slice)
        if done_positions.size:
            last_done = int(done_positions[-1])
            tail_rewards = rew_slice[last_done + 1 :]
            main._ep_start_idx = (first + last_done + 1) % maxsize
            main._ep_return = 0.0
            main._ep_len = 0
        else:
            tail_rewards = rew_slice
        if tail_rewards.ndim == 1:
            if tail_rewards.size:
                main._ep_return += float(np.sum(tail_rewards, dtype=np.float64))
        else:
            for rew in tail_rewards:
                main._ep_return += rew
        main._ep_len += len(tail_rewards)

    buf.reset()
    cbuf._lengths[buffer_idx] = 0
    cbuf.last_index[buffer_idx] = cbuf._offset[buffer_idx]
    return first, last


class CachedReplayBuffer(ReplayBufferManager):
    """CachedReplayBuffer contains a given main buffer and n cached buffers, ``cached_buffer_num * ReplayBuffer(size=max_episode_length)``.

    The memory layout is: ``| main_buffer | cached_buffers[0] | cached_buffers[1] | ...
    | cached_buffers[cached_buffer_num - 1] |``.

    The data is first stored in cached buffers. When an episode is terminated, the data
    will move to the main buffer and the corresponding cached buffer will be reset.

    :param main_buffer: the main buffer whose ``.update()`` function
        behaves normally.
    :param cached_buffer_num: number of ReplayBuffer needs to be created for cached
        buffer.
    :param max_episode_length: the maximum length of one episode, used in each
        cached buffer's maxsize.

    .. seealso::

        Please refer to :class:`~tianshou.data.ReplayBuffer` for other APIs' usage.
    """

    def __init__(
        self,
        main_buffer: ReplayBuffer,
        cached_buffer_num: int,
        max_episode_length: int,
    ) -> None:
        assert cached_buffer_num > 0
        assert max_episode_length > 0
        assert isinstance(main_buffer, ReplayBuffer)
        kwargs = main_buffer.options
        buffers = [main_buffer] + [
            ReplayBuffer(max_episode_length, **kwargs) for _ in range(cached_buffer_num)
        ]
        super().__init__(buffer_list=buffers)
        self.main_buffer = self.buffers[0]
        self.cached_buffers = self.buffers[1:]
        self.cached_buffer_num = cached_buffer_num

    def _compile(self) -> None:
        super()._compile()
        cid = np.array([1], dtype=np.intp)
        rew = np.array([0.0], dtype=np.float64)
        done = np.array([False], dtype=np.bool_)
        off = np.array([0, 1], dtype=np.intp)
        z_i = np.zeros(1, dtype=np.intp)
        z_f = np.zeros(1, dtype=np.float64)
        li = np.array([0, 1], dtype=np.intp)
        _advance_cached_states(
            cid,
            rew,
            done,
            off,
            1,
            z_i,
            z_i,
            z_f,
            z_i,
            z_i,
            li,
            li,
            z_i,
            z_f,
            z_i,
            z_i,
        )

    def _add_fallback(
        self,
        batch: RolloutBatchProtocol,
        cached_buffer_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        insertion_idx, ep_return, ep_len, ep_start_idx = super().add(
            batch,
            buffer_ids=cached_buffer_ids,
        )
        done = np.logical_or(batch.terminated, batch.truncated)
        done_pos = np.flatnonzero(done)
        if done_pos.size == 0:
            return insertion_idx, ep_return, ep_len, ep_start_idx

        updated_insertion_idx: list[int] = []
        updated_ep_start_idx: list[int] = []
        for buffer_idx in cached_buffer_ids[done_pos]:
            first, last = _flush_cached_buffer(self, int(buffer_idx))
            updated_ep_start_idx.append(first)
            updated_insertion_idx.append(last)
        self._lengths[0] = len(self.main_buffer)
        self.last_index[0] = updated_insertion_idx[-1]
        insertion_idx[done] = updated_insertion_idx
        ep_start_idx[done] = updated_ep_start_idx
        return insertion_idx, ep_return, ep_len, ep_start_idx

    def add(
        self,
        batch: RolloutBatchProtocol,
        buffer_ids: np.ndarray | list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Add a batch of data into CachedReplayBuffer.

        Each of the data's length (first dimension) must equal to the length of
        buffer_ids. By default the buffer_ids is [0, 1, ..., cached_buffer_num - 1].

        Return (current_index, episode_reward, episode_length, episode_start_index)
        with each of the shape (len(buffer_ids), ...), where (current_index[i],
        episode_reward[i], episode_length[i], episode_start_index[i]) refers to the
        cached_buffer_ids[i]th cached buffer's corresponding episode result.
        """
        n_batch = len(batch)
        if buffer_ids is None:
            cached_buffer_ids = np.arange(1, 1 + self.cached_buffer_num, dtype=np.intp)
            unique_ids = n_batch == self.cached_buffer_num
        else:  # make sure it is np.ndarray, +1 means it's never the main buffer
            cached_buffer_ids = np.asarray(buffer_ids, dtype=np.intp) + 1
            unique_ids = n_batch == len(cached_buffer_ids)

        if n_batch == 0 or not unique_ids:
            return self._add_fallback(batch, cached_buffer_ids)

        if cached_buffer_ids.min() < 1 or cached_buffer_ids.max() > self.cached_buffer_num:
            return self._add_fallback(batch, cached_buffer_ids)
        if n_batch > 1 and len(np.unique(cached_buffer_ids)) != n_batch:
            return self._add_fallback(batch, cached_buffer_ids)

        buffers = self.buffers
        sizes = np.empty(n_batch, dtype=np.intp)
        ins_idxs = np.empty(n_batch, dtype=np.intp)
        ep_rets = np.empty(n_batch, dtype=np.float64)
        ep_lens = np.empty(n_batch, dtype=np.intp)
        ep_starts = np.empty(n_batch, dtype=np.intp)
        for i, b_id in enumerate(cached_buffer_ids):
            buf = cast(ReplayBuffer, buffers[b_id])
            ep_ret: Any = buf._ep_return
            if isinstance(ep_ret, np.ndarray):
                return self._add_fallback(batch, cached_buffer_ids)
            sizes[i] = buf._size
            ins_idxs[i] = buf._insertion_idx
            ep_rets[i] = ep_ret
            ep_lens[i] = buf._ep_len
            ep_starts[i] = buf._ep_start_idx

        keys = set(self._reserved_keys).intersection(batch.get_keys())
        prepared = self._prepare_batch_for_add(batch, keys)
        if self._save_only_last_obs:
            prepared.obs = prepared.obs[:, -1]
        if not self._save_obs_next:
            prepared.pop("obs_next", None)
        elif self._save_only_last_obs:
            prepared.obs_next = prepared.obs_next[:, -1]

        if prepared.rew.ndim > 1:
            return self._add_fallback(batch, cached_buffer_ids)

        rew_1d = np.asarray(prepared.rew).reshape(n_batch)
        done_1d = np.asarray(prepared.done, dtype=np.bool_).reshape(n_batch)
        out_ins = np.empty(n_batch, dtype=np.intp)
        out_ret = np.empty(n_batch, dtype=np.float64)
        out_len = np.empty(n_batch, dtype=np.intp)
        out_start = np.empty(n_batch, dtype=np.intp)
        ep_maxsize = cast(ReplayBuffer, buffers[1]).maxsize

        bad_idx = _advance_cached_states(
            cached_buffer_ids,
            rew_1d,
            done_1d,
            self._offset,
            ep_maxsize,
            sizes,
            ins_idxs,
            ep_rets,
            ep_lens,
            ep_starts,
            self.last_index,
            self._lengths,
            out_ins,
            out_ret,
            out_len,
            out_start,
        )
        if bad_idx >= 0:
            bad_b_id = int(cached_buffer_ids[bad_idx])
            bad_buf = cast(ReplayBuffer, buffers[bad_b_id])
            raise MalformedBufferError(
                f"Encountered a starting index {int(ep_starts[bad_idx])} that is outside "
                f"the currently available samples {len(bad_buf)=}. "
                f"The buffer is malformed. This might be caused by a bug or by manual modifications of the buffer "
                f"by users.",
            )

        for i, b_id in enumerate(cached_buffer_ids):
            buf = cast(ReplayBuffer, buffers[b_id])
            buf.last_index[0] = int(out_ins[i] - self._offset[b_id])
            buf._size = int(sizes[i])
            buf._insertion_idx = int(ins_idxs[i])
            buf._ep_return = float(ep_rets[i])
            buf._ep_len = int(ep_lens[i])
            buf._ep_start_idx = int(ep_starts[i])

        meta = self._meta
        if len(meta.__dict__) == 0:
            prepared.rew = prepared.rew.astype(float)
            prepared.done = prepared.done.astype(bool)
            prepared.terminated = prepared.terminated.astype(bool)
            prepared.truncated = prepared.truncated.astype(bool)
            self._meta = cast(
                RolloutBatchProtocol,
                create_value(prepared, self.maxsize, stack=False),
            )
            self._set_batch_for_children()
            _copy_batch_rows(self._meta, prepared, out_ins)
        elif _batch_matches_schema(meta, prepared):
            _copy_batch_rows(meta, prepared, out_ins)
        else:
            try:
                meta[out_ins] = prepared
            except ValueError:
                prepared.rew = prepared.rew.astype(float)
                prepared.done = prepared.done.astype(bool)
                prepared.terminated = prepared.terminated.astype(bool)
                prepared.truncated = prepared.truncated.astype(bool)
                alloc_by_keys_diff(self._meta, prepared, self.maxsize, False)
                self._set_batch_for_children()
                self._meta[out_ins] = prepared

        done_pos = np.flatnonzero(done_1d)
        if done_pos.size == 0:
            return out_ins, out_ret, out_len, out_start

        for pos in done_pos:
            flush_b_id = int(cached_buffer_ids[pos])
            first, last = _flush_cached_buffer(self, flush_b_id)
            out_start[pos] = first
            out_ins[pos] = last
        self._lengths[0] = len(self.main_buffer)
        self.last_index[0] = int(out_ins[done_pos[-1]])
        return out_ins, out_ret, out_len, out_start
