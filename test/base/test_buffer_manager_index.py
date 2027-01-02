from typing import Any, cast

import numpy as np
import pytest

from tianshou.data import (
    Batch,
    CachedReplayBuffer,
    PrioritizedVectorReplayBuffer,
    ReplayBuffer,
    ReplayBufferManager,
    VectorReplayBuffer,
)
from tianshou.data.buffer.manager import _next_index, _prev_index
from tianshou.data.types import RolloutBatchProtocol


def _reference_prev(
    index: np.ndarray,
    offset: np.ndarray,
    done: np.ndarray,
    last_index: np.ndarray,
    lengths: np.ndarray,
) -> np.ndarray:
    index = index % offset[-1]
    prev_index = np.zeros_like(index)
    for start, end, cur_len, last in zip(offset[:-1], offset[1:], lengths, last_index, strict=True):
        mask = (start <= index) & (index < end)
        correct_cur_len = max(1, int(cur_len))
        if np.sum(mask) > 0:
            subind = index[mask]
            subind = (subind - start - 1) % correct_cur_len
            end_flag = done[subind + start] | (subind + start == last)
            prev_index[mask] = (subind + end_flag) % correct_cur_len + start
    return prev_index


def _reference_next(
    index: np.ndarray,
    offset: np.ndarray,
    done: np.ndarray,
    last_index: np.ndarray,
    lengths: np.ndarray,
) -> np.ndarray:
    index = index % offset[-1]
    next_index = np.zeros_like(index)
    for start, end, cur_len, last in zip(offset[:-1], offset[1:], lengths, last_index, strict=True):
        mask = (start <= index) & (index < end)
        correct_cur_len = max(1, int(cur_len))
        if np.sum(mask) > 0:
            subind = index[mask]
            end_flag = done[subind] | (subind == last)
            next_index[mask] = (subind - start + 1 - end_flag) % correct_cur_len + start
    return next_index


@pytest.mark.parametrize(
    "sizes",
    [
        [5],
        [5, 5, 5, 5],
        [3, 7, 2, 11, 4],
        [1, 1, 1, 1],
    ],
)
def test_prev_next_matches_reference_across_layouts(sizes: list[int]) -> None:
    rng = np.random.default_rng(2027)
    for _ in range(30):
        offset = np.concatenate((np.array([0], dtype=np.int64), np.cumsum(sizes, dtype=np.int64)))
        total = int(offset[-1])
        done = rng.integers(0, 2, size=total).astype(np.bool_)
        lengths = np.array([int(rng.integers(0, s + 1)) for s in sizes], dtype=np.int64)
        last_index = np.array(
            [
                int(offset[b] + (lengths[b] - 1) % sizes[b]) if lengths[b] > 0 else int(offset[b])
                for b in range(len(sizes))
            ],
            dtype=np.int64,
        )
        index = rng.integers(-total, 2 * total, size=int(rng.integers(0, 64)), dtype=np.int64)

        np.testing.assert_array_equal(
            _prev_index(index, offset, done, last_index, lengths),
            _reference_prev(index, offset, done, last_index, lengths),
        )
        np.testing.assert_array_equal(
            _next_index(index, offset, done, last_index, lengths),
            _reference_next(index, offset, done, last_index, lengths),
        )

    offset = np.concatenate((np.array([0], dtype=np.int64), np.cumsum(sizes, dtype=np.int64)))
    total = int(offset[-1])
    done = rng.integers(0, 2, size=total).astype(np.bool_)
    lengths = np.array([int(rng.integers(0, s + 1)) for s in sizes], dtype=np.int64)
    last_index = np.array(
        [
            int(offset[b] + (lengths[b] - 1) % sizes[b]) if lengths[b] > 0 else int(offset[b])
            for b in range(len(sizes))
        ],
        dtype=np.int64,
    )
    for dtype in (np.int64, np.int32):
        for n_queries in (0, 1, 5, 64):
            idx = rng.integers(
                -total, 2 * total, size=n_queries, dtype=np.int64 if dtype is np.int64 else np.int32
            )
            ref_p = _reference_prev(idx.astype(np.int64), offset, done, last_index, lengths)
            ref_n = _reference_next(idx.astype(np.int64), offset, done, last_index, lengths)
            out_p = _prev_index(idx, offset, done, last_index, lengths)
            out_n = _next_index(idx, offset, done, last_index, lengths)
            assert out_p.dtype == dtype
            assert out_n.dtype == dtype
            np.testing.assert_array_equal(out_p, ref_p.astype(dtype))
            np.testing.assert_array_equal(out_n, ref_n.astype(dtype))


def test_prev_next_multidimensional_and_empty_arrays() -> None:
    offset = np.array([0, 4, 8], dtype=np.int64)
    done = np.array([False, True, False, False, False, False, True, False])
    lengths = np.array([4, 3], dtype=np.int64)
    last_index = np.array([3, 6], dtype=np.int64)

    empty = np.array([], dtype=np.int64)
    assert _prev_index(empty, offset, done, last_index, lengths).shape == (0,)
    assert _next_index(empty, offset, done, last_index, lengths).shape == (0,)

    idx_2d = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int64)
    ref_p = _reference_prev(idx_2d.ravel(), offset, done, last_index, lengths).reshape(2, 4)
    ref_n = _reference_next(idx_2d.ravel(), offset, done, last_index, lengths).reshape(2, 4)
    np.testing.assert_array_equal(_prev_index(idx_2d, offset, done, last_index, lengths), ref_p)
    np.testing.assert_array_equal(_next_index(idx_2d, offset, done, last_index, lengths), ref_n)


def test_vector_cached_and_prioritized_managers_prev_next_end_to_end() -> None:
    # Uniform VectorReplayBuffer (both large B >= M and small B < M)
    vbuf = VectorReplayBuffer(total_size=64, buffer_num=8, stack_num=4)
    rng = np.random.default_rng(11)
    for step in range(25):
        batch = cast(
            RolloutBatchProtocol,
            Batch(
                obs=np.full((8, 2), step, dtype=np.float32),
                obs_next=np.full((8, 2), step + 1, dtype=np.float32),
                act=np.zeros(8, dtype=np.int64),
                rew=np.ones(8, dtype=np.float32),
                terminated=rng.random(8) < 0.2,
                truncated=np.zeros(8, dtype=bool),
            ),
        )
        vbuf.add(batch)

    all_idx = np.arange(64, dtype=np.int64)
    small_idx = np.array([0, 7, 8, 15, 63], dtype=np.int64)
    for idx in (all_idx, small_idx):
        np.testing.assert_array_equal(
            vbuf.prev(idx),
            _reference_prev(idx, vbuf._extend_offset, vbuf.done, vbuf.last_index, vbuf._lengths),
        )
        np.testing.assert_array_equal(
            vbuf.next(idx),
            _reference_next(idx, vbuf._extend_offset, vbuf.done, vbuf.last_index, vbuf._lengths),
        )

    # Scalar queries
    assert vbuf.prev(9) == int(
        _reference_prev(
            np.array([9]), vbuf._extend_offset, vbuf.done, vbuf.last_index, vbuf._lengths
        )[0]
    )
    assert vbuf.next(9) == int(
        _reference_next(
            np.array([9]), vbuf._extend_offset, vbuf.done, vbuf.last_index, vbuf._lengths
        )[0]
    )

    # Non-uniform CachedReplayBuffer
    cbuf = CachedReplayBuffer(ReplayBuffer(20), cached_buffer_num=4, max_episode_length=5)
    for step in range(8):
        batch = cast(
            RolloutBatchProtocol,
            Batch(
                obs=np.full((4, 2), step, dtype=np.float32),
                obs_next=np.full((4, 2), step + 1, dtype=np.float32),
                act=np.zeros(4, dtype=np.int64),
                rew=np.ones(4, dtype=np.float32),
                terminated=np.full(4, step % 3 == 2),
                truncated=np.zeros(4, dtype=bool),
            ),
        )
        cbuf.add(batch)
    c_idx = np.arange(cbuf.maxsize, dtype=np.int64)
    np.testing.assert_array_equal(
        cbuf.prev(c_idx),
        _reference_prev(c_idx, cbuf._extend_offset, cbuf.done, cbuf.last_index, cbuf._lengths),
    )
    np.testing.assert_array_equal(
        cbuf.next(c_idx),
        _reference_next(c_idx, cbuf._extend_offset, cbuf.done, cbuf.last_index, cbuf._lengths),
    )

    # PrioritizedVectorReplayBuffer with sample_avail=True
    pbuf = PrioritizedVectorReplayBuffer(
        total_size=40, buffer_num=5, alpha=0.6, beta=0.4, stack_num=3, sample_avail=True
    )
    for step in range(12):
        batch = cast(
            RolloutBatchProtocol,
            Batch(
                obs=np.full((5, 2), step, dtype=np.float32),
                obs_next=np.full((5, 2), step + 1, dtype=np.float32),
                act=np.zeros(5, dtype=np.int64),
                rew=np.ones(5, dtype=np.float32),
                terminated=np.full(5, step % 4 == 3),
                truncated=np.zeros(5, dtype=bool),
            ),
        )
        pbuf.add(batch)
    p_idx = np.arange(pbuf.maxsize, dtype=np.int64)
    np.testing.assert_array_equal(
        pbuf.prev(p_idx),
        _reference_prev(p_idx, pbuf._extend_offset, pbuf.done, pbuf.last_index, pbuf._lengths),
    )
    np.testing.assert_array_equal(
        pbuf.next(p_idx),
        _reference_next(p_idx, pbuf._extend_offset, pbuf.done, pbuf.last_index, pbuf._lengths),
    )

    # Non-uniform general ReplayBufferManager with an empty child (length == 0)
    children: list[Any] = [ReplayBuffer(3), ReplayBuffer(5), ReplayBuffer(2)]
    mgr = ReplayBufferManager(children)
    mgr.add(
        cast(
            RolloutBatchProtocol,
            Batch(
                obs=[1.0, 2.0],
                act=[0, 1],
                rew=[1.0, 2.0],
                terminated=[False, True],
                truncated=[False, False],
            ),
        ),
        buffer_ids=[0, 1],
    )
    m_idx = np.arange(mgr.maxsize, dtype=np.int64)
    np.testing.assert_array_equal(
        mgr.prev(m_idx),
        _reference_prev(m_idx, mgr._extend_offset, mgr.done, mgr.last_index, mgr._lengths),
    )
    np.testing.assert_array_equal(
        mgr.next(m_idx),
        _reference_next(m_idx, mgr._extend_offset, mgr.done, mgr.last_index, mgr._lengths),
    )
