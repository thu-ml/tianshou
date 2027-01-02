from typing import Any, cast

import numpy as np
import pytest

from tianshou.data import Batch, CachedReplayBuffer, ReplayBuffer
from tianshou.data.types import RolloutBatchProtocol


def _reference_flush_add(
    cbuf: CachedReplayBuffer,
    batch: RolloutBatchProtocol,
    buffer_ids: np.ndarray | list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if buffer_ids is None:
        cached_buffer_ids = np.arange(1, 1 + cbuf.cached_buffer_num)
    else:
        cached_buffer_ids = np.asarray(buffer_ids) + 1
    insertion_idx, ep_return, ep_len, ep_start_idx = super(CachedReplayBuffer, cbuf).add(
        batch,
        buffer_ids=cached_buffer_ids,
    )
    updated_ins: list[Any] = []
    updated_start: list[Any] = []
    done = np.logical_or(batch.terminated, batch.truncated)
    for buffer_idx in cached_buffer_ids[done]:
        index = cbuf.main_buffer.update(cbuf.buffers[buffer_idx])
        if len(index) == 0:
            index = [-1]
        updated_start.append(index[0])
        updated_ins.append(index[-1])
        cbuf.buffers[buffer_idx].reset()
        cbuf._lengths[0] = len(cbuf.main_buffer)
        cbuf._lengths[buffer_idx] = 0
        cbuf.last_index[0] = index[-1]
        cbuf.last_index[buffer_idx] = cbuf._offset[buffer_idx]
    insertion_idx[done] = updated_ins
    ep_start_idx[done] = updated_start
    return insertion_idx, ep_return, ep_len, ep_start_idx


@pytest.mark.parametrize(
    ("main_size", "n_env", "max_ep_len", "ignore_obs_next", "save_only_last_obs"),
    [
        (25, 4, 7, False, False),
        (10, 4, 7, True, False),
        (0, 4, 5, False, False),
        (40, 4, 8, True, True),
    ],
)
def test_cached_buffer_exact_state_equivalence_random_rollouts(
    main_size: int,
    n_env: int,
    max_ep_len: int,
    ignore_obs_next: bool,
    save_only_last_obs: bool,
) -> None:
    rng = np.random.default_rng(2027)
    m_ref = ReplayBuffer(
        main_size,
        ignore_obs_next=ignore_obs_next,
        save_only_last_obs=save_only_last_obs,
    )
    m_opt = ReplayBuffer(
        main_size,
        ignore_obs_next=ignore_obs_next,
        save_only_last_obs=save_only_last_obs,
    )
    c_ref = CachedReplayBuffer(m_ref, n_env, max_ep_len)
    c_opt = CachedReplayBuffer(m_opt, n_env, max_ep_len)

    obs_tail = (4, 8, 8) if save_only_last_obs else (6,)
    for step in range(45):
        # Vary episode termination probability to hit both short and wrapped cached episodes
        done = rng.random(n_env) < (0.6 if step % 7 == 0 else 0.15)
        obs_shape = (n_env, 4, 8, 8) if save_only_last_obs else (n_env, *obs_tail)
        obs = rng.integers(0, 255, size=obs_shape, dtype=np.uint8)
        batch_kwargs: dict[str, Any] = {
            "obs": obs,
            "act": rng.integers(0, 5, size=n_env, dtype=np.int64),
            "rew": rng.standard_normal(n_env).astype(np.float32),
            "terminated": done,
            "truncated": np.zeros(n_env, dtype=bool),
            "info": Batch(step=np.full(n_env, step, dtype=np.int64)),
            "policy": Batch(),
        }
        if save_only_last_obs:
            batch_kwargs["obs_next"] = obs
        batch = cast(RolloutBatchProtocol, Batch(batch_kwargs))

        r_ref = _reference_flush_add(c_ref, batch)
        r_opt = c_opt.add(batch)
        np.testing.assert_array_equal(r_ref[0], r_opt[0])
        np.testing.assert_allclose(r_ref[1], r_opt[1], rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(r_ref[2], r_opt[2])
        np.testing.assert_array_equal(r_ref[3], r_opt[3])
        np.testing.assert_array_equal(c_ref._lengths, c_opt._lengths)
        np.testing.assert_array_equal(c_ref.last_index, c_opt.last_index)
        assert m_ref._size == m_opt._size
        assert m_ref._insertion_idx == m_opt._insertion_idx
        assert m_ref._ep_start_idx == m_opt._ep_start_idx
        assert m_ref._ep_len == m_opt._ep_len
        assert np.isclose(m_ref._ep_return, m_opt._ep_return)
        if m_ref._size > 0:
            np.testing.assert_array_equal(c_ref.done, c_opt.done)
            np.testing.assert_array_equal(c_ref.obs, c_opt.obs)
            np.testing.assert_array_equal(c_ref.act, c_opt.act)
            np.testing.assert_allclose(c_ref.rew, c_opt.rew)


def test_cached_buffer_single_step_init_subset_and_wrapped_fallback() -> None:
    # First flush on step 0 with subset buffer_ids=[2]
    m1 = ReplayBuffer(6)
    m2 = ReplayBuffer(6)
    c1 = CachedReplayBuffer(m1, 4, 3)
    c2 = CachedReplayBuffer(m2, 4, 3)

    b0 = cast(
        RolloutBatchProtocol,
        Batch(
            obs=np.array([[1.0, 2.0]]),
            act=np.array([0]),
            rew=np.array([3.5]),
            terminated=np.array([True]),
            truncated=np.array([False]),
        ),
    )
    r1 = _reference_flush_add(c1, b0, buffer_ids=[2])
    r2 = c2.add(b0, buffer_ids=[2])
    for a, b in zip(r1, r2, strict=True):
        np.testing.assert_array_equal(a, b)

    # Overflow max_episode_length=3 so cached buffer wraps (src_ins=1 != size=3) -> fallback to main.update
    for step in range(5):
        b_wrap = cast(
            RolloutBatchProtocol,
            Batch(
                obs=np.array([[float(step), float(step + 1)]]),
                act=np.array([step]),
                rew=np.array([1.0]),
                terminated=np.array([step == 4]),
                truncated=np.array([False]),
            ),
        )
        r1 = _reference_flush_add(c1, b_wrap, buffer_ids=[2])
        r2 = c2.add(b_wrap, buffer_ids=[2])
        for a, b_ in zip(r1, r2, strict=True):
            np.testing.assert_array_equal(a, b_)
    np.testing.assert_array_equal(c1.obs, c2.obs)
    np.testing.assert_allclose(c1.rew, c2.rew)


def test_cached_buffer_dynamic_keys_matrix_rew_and_custom_update() -> None:
    # Dynamic key introduced after initial allocation
    m1 = ReplayBuffer(20)
    m2 = ReplayBuffer(20)
    c1 = CachedReplayBuffer(m1, 2, 5)
    c2 = CachedReplayBuffer(m2, 2, 5)
    for step in range(4):
        extra: dict[str, Any] = {"bonus": np.array([step, step + 1])} if step >= 2 else {}
        b_dyn = cast(
            RolloutBatchProtocol,
            Batch(
                obs=np.zeros((2, 3), dtype=np.float32),
                act=np.array([0, 1]),
                rew=np.array([1.0, 2.0]),
                terminated=np.array([step == 3, step == 2]),
                truncated=np.array([False, False]),
                info=Batch(**extra),
            ),
        )
        r1 = _reference_flush_add(c1, b_dyn)
        r2 = c2.add(b_dyn)
        for a, b_ in zip(r1, r2, strict=True):
            np.testing.assert_array_equal(a, b_)
    np.testing.assert_array_equal(c1.info.bonus, c2.info.bonus)

    # 2D matrix rewards (MARL) with main_size > 0
    rng = np.random.default_rng(9)
    m3 = ReplayBuffer(12)
    m4 = ReplayBuffer(12)
    c3 = CachedReplayBuffer(m3, 3, 5)
    c4 = CachedReplayBuffer(m4, 3, 5)
    for step in range(4):
        b_ma = cast(
            RolloutBatchProtocol,
            Batch(
                obs=np.zeros((3, 2), dtype=np.float32),
                act=np.zeros(3, dtype=np.int64),
                rew=rng.standard_normal((3, 4)),
                terminated=np.array([step == 2, step == 3, False]),
                truncated=np.array([False, False, step == 3]),
            ),
        )
        r3 = _reference_flush_add(c3, b_ma)
        r4 = c4.add(b_ma)
        for a, b_ in zip(r3, r4, strict=True):
            np.testing.assert_allclose(a, b_)
    np.testing.assert_allclose(c3.rew, c4.rew)

    # Custom update() on main_buffer must still be invoked on flush
    calls: list[int] = []
    m_custom = ReplayBuffer(10)
    orig_update = m_custom.update

    def _tracking_update(buffer: ReplayBuffer) -> np.ndarray:
        calls.append(len(buffer))
        return orig_update(buffer)

    m_custom.update = _tracking_update  # type: ignore[method-assign]
    c_custom = CachedReplayBuffer(m_custom, 2, 4)
    c_custom.add(
        cast(
            RolloutBatchProtocol,
            Batch(
                obs=np.zeros((2, 2)),
                act=np.zeros(2, dtype=np.int64),
                rew=np.ones(2),
                terminated=np.array([True, False]),
                truncated=np.array([False, False]),
            ),
        ),
    )
    assert calls == [1]

    # Missing required key still raises ValueError
    with pytest.raises(ValueError, match="missing required keys"):
        c_custom.add(cast(RolloutBatchProtocol, Batch(obs=np.zeros((2, 2)))))
