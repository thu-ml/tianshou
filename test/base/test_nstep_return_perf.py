from typing import Any, cast

import numpy as np
import pytest
import torch

from tianshou.algorithm.algorithm_base import Algorithm, Policy, _nstep_return
from tianshou.data import Batch, ReplayBuffer, VectorReplayBuffer, to_numpy
from tianshou.data.types import RolloutBatchProtocol


def _reference_nstep_return(
    buffer: ReplayBuffer,
    indices: np.ndarray,
    target_q: torch.Tensor,
    gamma: float,
    n_step: int,
) -> torch.Tensor:
    stacked = [indices]
    for _ in range(1, n_step):
        stacked.append(buffer.next(stacked[-1]))
    stacked_ni = np.stack(stacked)
    last_indices = stacked_ni[-1]

    target_ia = target_q.reshape(len(indices), -1).cpu().numpy().astype(np.float64)
    bootstrap = Algorithm.value_mask(buffer, last_indices).reshape(-1, 1)
    end_flag_b = buffer.done.copy()
    end_flag_b[buffer.unfinished_index()] = True
    rew_ni = buffer.rew[stacked_ni].astype(np.float64)
    end_ni = end_flag_b[stacked_ni] > 0

    n_steps = len(rew_ni)
    batch_size = len(target_ia)
    gamma_pows = gamma ** np.arange(n_steps + 1, dtype=np.float64)
    horizon = np.full(batch_size, n_steps, dtype=np.int64)
    returns = np.zeros_like(target_ia, dtype=np.float64)
    for n in range(n_steps - 1, -1, -1):
        ended = end_ni[n]
        horizon[ended] = n + 1
        returns[ended] = 0.0
        returns = rew_ni[n].reshape(batch_size, 1) + gamma * returns
    out = np.where(bootstrap, target_ia, 0.0) * gamma_pows[horizon].reshape(batch_size, 1) + returns
    return torch.as_tensor(out, dtype=target_q.dtype)


def _populate_buffer(
    buf: ReplayBuffer,
    n_steps: int,
    *,
    seed: int = 0,
    rew_dtype: Any = np.float32,
) -> None:
    rng = np.random.default_rng(seed)
    obs = rng.standard_normal((n_steps, 4)).astype(np.float32)
    act = rng.integers(0, 3, size=n_steps, dtype=np.int64)
    rew = rng.standard_normal(n_steps).astype(rew_dtype)
    terminated = rng.random(n_steps) < 0.15
    truncated = (~terminated) & (rng.random(n_steps) < 0.1)
    done = np.logical_or(terminated, truncated)
    buf._meta.obs = obs
    buf._meta.obs_next = obs
    buf._meta.act = act
    buf._meta.rew = rew
    buf._meta.terminated = terminated
    buf._meta.truncated = truncated
    buf._meta.done = done
    buf._size = n_steps
    buf._insertion_idx = n_steps % buf.maxsize


@pytest.mark.parametrize("n_step", [1, 2, 3, 5, 10])
@pytest.mark.parametrize("rew_dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("target_shape", [(64,), (64, 1), (64, 51)])
@pytest.mark.parametrize("ignore_obs_next", [False, True])
def test_compute_nstep_return_equivalence_replay_buffer(
    n_step: int,
    rew_dtype: Any,
    target_shape: tuple[int, ...],
    ignore_obs_next: bool,
) -> None:
    buf = ReplayBuffer(256, ignore_obs_next=ignore_obs_next)
    # Keep partially filled so unfinished_index() is non-empty
    _populate_buffer(buf, 200, seed=42, rew_dtype=rew_dtype)
    indices = buf.sample_indices(64)
    batch = buf[indices]
    batch.weight = torch.ones(64, dtype=torch.float32)
    torch.manual_seed(7)
    target_q = torch.randn(target_shape, dtype=torch.float32)

    ref = _reference_nstep_return(buf, indices, target_q, gamma=0.95, n_step=n_step)
    out = Algorithm.compute_nstep_return(
        batch,
        buf,
        indices,
        lambda _b, _i: target_q,
        gamma=0.95,
        n_step=n_step,
    )
    torch.testing.assert_close(out.returns, ref)
    assert out.returns.dtype == target_q.dtype
    assert out.weight.dtype == target_q.dtype


def test_compute_nstep_return_vector_buffer_small_and_large_unfinished() -> None:
    # <= 64 unfinished indices (scalar Numba marker path)
    buf_small = VectorReplayBuffer(total_size=20, buffer_num=4)
    for step in range(3):
        buf_small.add(
            cast(
                RolloutBatchProtocol,
                Batch(
                    obs=np.full((4, 2), float(step), dtype=np.float32),
                    act=np.zeros(4, dtype=np.int64),
                    rew=np.arange(1, 5, dtype=np.float32) + step,
                    terminated=np.array([step == 2, False, step == 1, False]),
                    truncated=np.array([False, step == 2, False, False]),
                ),
            ),
        )
    assert 0 < buf_small.unfinished_index().size <= 64
    idx = buf_small.sample_indices(16)
    batch = buf_small[idx]
    tq = torch.randn(16, 7, dtype=torch.float32)
    for n_step in (1, 3, 6):
        ref = _reference_nstep_return(buf_small, idx, tq, gamma=0.9, n_step=n_step)
        out = Algorithm.compute_nstep_return(
            batch,
            buf_small,
            idx,
            lambda _b, _i: tq,
            gamma=0.9,
            n_step=n_step,
        )
        torch.testing.assert_close(out.returns, ref)

    # > 64 unfinished indices (np.isin fallback path)
    buf_large = VectorReplayBuffer(total_size=240, buffer_num=80)
    for step in range(2):
        buf_large.add(
            cast(
                RolloutBatchProtocol,
                Batch(
                    obs=np.zeros((80, 2), dtype=np.float32),
                    act=np.zeros(80, dtype=np.int64),
                    rew=np.ones(80, dtype=np.float32) * (step + 1),
                    terminated=np.zeros(80, dtype=bool),
                    truncated=np.zeros(80, dtype=bool),
                ),
            ),
        )
    assert buf_large.unfinished_index().size == 80
    idx2 = buf_large.sample_indices(32)
    batch2 = buf_large[idx2]
    tq2 = torch.randn(32, 5, dtype=torch.float32)
    for n_step in (1, 3):
        ref = _reference_nstep_return(buf_large, idx2, tq2, gamma=0.9, n_step=n_step)
        out = Algorithm.compute_nstep_return(
            batch2,
            buf_large,
            idx2,
            lambda _b, _i: tq2,
            gamma=0.9,
            n_step=n_step,
        )
        torch.testing.assert_close(out.returns, ref)


def test_compute_nstep_return_masks_nan_and_inf_on_non_bootstrapping_entries() -> None:
    buf = ReplayBuffer(32)
    buf._meta.obs = np.zeros((16, 2), dtype=np.float32)
    buf._meta.obs_next = np.zeros((16, 2), dtype=np.float32)
    buf._meta.act = np.zeros(16, dtype=np.int64)
    buf._meta.rew = np.ones(16, dtype=np.float32)
    buf._meta.terminated = np.array([i % 2 == 0 for i in range(16)], dtype=bool)
    buf._meta.truncated = np.zeros(16, dtype=bool)
    buf._meta.done = buf._meta.terminated.copy()
    buf._size = 16
    buf._insertion_idx = 16

    indices = np.array([0, 1, 14, 15], dtype=np.int64)
    # Index 0 is terminated; index 15 is unfinished; indices 1 and 14 can bootstrap
    target_q = torch.tensor(
        [
            [float("nan"), float("inf")],
            [2.0, 3.0],
            [4.0, 5.0],
            [float("inf"), float("-inf")],
        ],
        dtype=torch.float32,
    )
    for n_step in (1, 3):
        batch = buf[indices]
        ref = _reference_nstep_return(buf, indices, target_q, gamma=0.5, n_step=n_step)
        out = Algorithm.compute_nstep_return(
            batch,
            buf,
            indices,
            lambda _b, _i: target_q,
            gamma=0.5,
            n_step=n_step,
        )
        torch.testing.assert_close(out.returns, ref)
        assert torch.isfinite(out.returns[0]).all()
        np.testing.assert_allclose(to_numpy(out.returns[0]), [1.0, 1.0])


def test_nstep_return_4arg_backward_compat_compile_and_edge_cases() -> None:
    Policy._compile()

    # 4-argument backward compatibility for _nstep_return
    rew = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    end = np.array([[False, False], [True, False]], dtype=np.bool_)
    target_q = np.array([[10.0, 20.0], [5.0, 6.0]], dtype=np.float32)
    got = _nstep_return(rew, end, target_q, 0.5)
    # Sample 0: step 1 ended (acc=3.0, g=0.25), then step 0 not ended (acc=1.0 + 0.5*3.0 = 2.5)
    #           -> 2.5 + 0.25 * [10, 20] = [5.0, 7.5]
    # Sample 1: never ended -> r=2.0 + 0.5*4.0 + 0.5^2 * [5, 6] = [5.25, 5.5]
    np.testing.assert_allclose(got, [[5.0, 7.5], [5.25, 5.5]])

    # Empty batch & 2D (Nbuf, 1) rewards
    buf = ReplayBuffer(16)
    buf._meta.obs = np.zeros((8, 2), dtype=np.float32)
    buf._meta.obs_next = np.zeros((8, 2), dtype=np.float32)
    buf._meta.act = np.zeros(8, dtype=np.int64)
    buf._meta.rew = np.ones((8, 1), dtype=np.float32) * 2.0
    buf._meta.terminated = np.zeros(8, dtype=bool)
    buf._meta.truncated = np.zeros(8, dtype=bool)
    buf._meta.done = np.zeros(8, dtype=bool)
    buf._size = 8
    buf._insertion_idx = 8

    empty_idx = np.array([], dtype=np.int64)
    for n_step in (1, 3):
        empty_out = Algorithm.compute_nstep_return(
            buf[empty_idx],
            buf,
            empty_idx,
            lambda _b, i: torch.zeros((len(i), 3), dtype=torch.float32),
            gamma=0.9,
            n_step=n_step,
        )
        assert empty_out.returns.shape == (0, 0)

    idx = np.array([0, 1, 7], dtype=np.int64)
    tq_2d = torch.tensor([[10.0], [10.0], [10.0]], dtype=torch.float32)
    out_2d = Algorithm.compute_nstep_return(
        buf[idx],
        buf,
        idx,
        lambda _b, _i: tq_2d,
        gamma=0.5,
        n_step=2,
    )
    ref_2d = _reference_nstep_return(buf, idx, tq_2d, gamma=0.5, n_step=2)
    torch.testing.assert_close(out_2d.returns, ref_2d)
    np.testing.assert_allclose(to_numpy(out_2d.returns), [[5.5], [5.5], [7.0]])

    with pytest.raises(ValueError, match="mismatch"):
        Algorithm.compute_nstep_return(
            buf[np.array([0, 1])],
            buf,
            np.array([0]),
            lambda _b, _i: torch.zeros(1),
        )
