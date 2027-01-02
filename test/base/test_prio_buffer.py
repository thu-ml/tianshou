import pickle
from typing import Any, cast

import numpy as np
import pytest
import torch

from tianshou.data import (
    Batch,
    PrioritizedReplayBuffer,
    PrioritizedVectorReplayBuffer,
    ReplayBuffer,
)
from tianshou.data.types import RolloutBatchProtocol


def _make_batch(buffer_num: int, step: int, rng: np.random.Generator) -> RolloutBatchProtocol:
    if buffer_num == 1:
        return cast(
            RolloutBatchProtocol,
            Batch(
                obs=np.full(2, step, dtype=np.float32),
                obs_next=np.full(2, step + 1, dtype=np.float32),
                act=0,
                rew=1.0,
                terminated=bool(rng.random() < 0.25),
                truncated=bool(rng.random() < 0.1),
            ),
        )
    return cast(
        RolloutBatchProtocol,
        Batch(
            obs=np.full((buffer_num, 2), step, dtype=np.float32),
            obs_next=np.full((buffer_num, 2), step + 1, dtype=np.float32),
            act=np.zeros(buffer_num, dtype=np.int64),
            rew=np.ones(buffer_num, dtype=np.float32),
            terminated=rng.random(buffer_num) < 0.25,
            truncated=rng.random(buffer_num) < 0.1,
        ),
    )


@pytest.mark.parametrize("stack_num", [2, 3, 4, 5])
@pytest.mark.parametrize(("buffer_num", "cap"), [(1, 1), (1, 5), (3, 5), (4, 7)])
def test_avail_segtree_matches_full_scan_every_step(
    stack_num: int,
    buffer_num: int,
    cap: int,
) -> None:
    rng = np.random.default_rng(100 + stack_num * 17 + buffer_num * 5 + cap)
    buf: PrioritizedReplayBuffer = (
        PrioritizedReplayBuffer(
            cap,
            alpha=0.6,
            beta=0.4,
            stack_num=stack_num,
            sample_avail=True,
            weight_norm=False,
        )
        if buffer_num == 1
        else PrioritizedVectorReplayBuffer(
            cap * buffer_num,
            buffer_num,
            alpha=0.6,
            beta=0.4,
            stack_num=stack_num,
            sample_avail=True,
            weight_norm=False,
        )
    )

    for step in range(40):
        if buffer_num == 1:
            buf.add(_make_batch(1, step, rng))
        else:
            if rng.random() < 0.3:
                ids = rng.integers(0, buffer_num, size=int(rng.integers(1, buffer_num + 2)))
                n_rows = len(ids)
                batch = cast(
                    RolloutBatchProtocol,
                    Batch(
                        obs=np.full((n_rows, 2), step, dtype=np.float32),
                        obs_next=np.full((n_rows, 2), step + 1, dtype=np.float32),
                        act=np.zeros(n_rows, dtype=np.int64),
                        rew=np.ones(n_rows, dtype=np.float32),
                        terminated=rng.random(n_rows) < 0.25,
                        truncated=rng.random(n_rows) < 0.1,
                    ),
                )
                buf.add(batch, buffer_ids=ids)
            else:
                buf.add(_make_batch(buffer_num, step, rng))

        if step % 4 == 0 and len(buf) > 0:
            u_idx = rng.integers(0, len(buf), size=min(4, len(buf)))
            u_w = rng.uniform(0.1, 10.0, size=len(u_idx))
            buf.update_weight(u_idx, u_w)

        avail = buf.sample_indices(0)
        aw = buf._avail_weight
        assert aw is not None
        expected_mask = np.zeros(buf.maxsize, dtype=bool)
        expected_mask[avail] = True
        actual_leaves = aw._value[aw._bound : aw._bound + buf.maxsize]
        weight_leaves = buf.weight._value[buf.weight._bound : buf.weight._bound + buf.maxsize]
        np.testing.assert_array_equal(actual_leaves > 0.0, expected_mask)
        np.testing.assert_allclose(actual_leaves[expected_mask], weight_leaves[expected_mask])

        if expected_mask.any():
            min_prio = float(weight_leaves[expected_mask].min())
            np.testing.assert_allclose(
                buf.get_weight(avail), buf._importance_weight(avail, min_prio)
            )
        else:
            np.testing.assert_array_equal(
                buf.get_weight(np.arange(buf.maxsize)), np.ones(buf.maxsize)
            )

        if avail.size > 0:
            sampled, s_idx = buf.sample(8)
            assert np.all(np.isin(s_idx, avail))
            expected_w = buf._importance_weight(s_idx, float(weight_leaves[expected_mask].min()))
            if buf._weight_norm:
                expected_w = expected_w / np.max(expected_w)
            np.testing.assert_allclose(sampled.weight, expected_w)
        else:
            with pytest.raises(ValueError, match="complete frame stack"):
                buf.sample_indices(1)
            with pytest.raises(ValueError, match="complete frame stack"):
                buf.sample(1)

        if step == 23:
            buf.reset(keep_statistics=True)
            assert buf._avail_weight is not None
            assert buf._avail_weight.reduce() == 0.0


def test_prioritized_update_from_single_buffer_and_set_batch() -> None:
    src = ReplayBuffer(size=6, stack_num=3, sample_avail=True)
    rng = np.random.default_rng(9)
    for step in range(6):
        src.add(_make_batch(1, step, rng))

    dst = PrioritizedReplayBuffer(
        size=6,
        alpha=0.6,
        beta=0.4,
        stack_num=3,
        sample_avail=True,
        weight_norm=False,
    )
    indices = dst.update(src)
    assert len(indices) == 6
    avail = dst.sample_indices(0)
    np.testing.assert_array_equal(avail, src.sample_indices(0))
    sampled, s_idx = dst.sample(16)
    assert np.all(np.isin(s_idx, avail))
    assert sampled.weight.shape == (16,)

    # set_batch invalidates and lazily rebuilds availability tree
    dst.done[4] = True
    dst.set_batch(dst._meta)
    assert dst._avail_weight is None
    rebuilt_avail = dst.sample_indices(0)
    assert 5 not in rebuilt_avail
    assert dst._avail_weight is not None


def test_prioritized_pickle_hdf5_and_legacy_unpickle(tmp_path: Any) -> None:
    rng = np.random.default_rng(77)
    for buf in (
        PrioritizedReplayBuffer(8, alpha=0.6, beta=0.4, stack_num=3, sample_avail=True),
        PrioritizedVectorReplayBuffer(24, 3, alpha=0.6, beta=0.4, stack_num=3, sample_avail=True),
    ):
        buf._random_state = np.random.RandomState(123)
        for step in range(10):
            buf.add(_make_batch(1 if not hasattr(buf, "buffers") else 3, step, rng))
        avail_before = buf.sample_indices(0)
        _, idx_before = buf.sample(8)
        w_before = buf.get_weight(avail_before)

        # Pickle round-trip preserves RNG state and sampling sequence identically
        raw = pickle.dumps(buf)
        _, idx_next_orig = buf.sample(8)
        restored = pickle.loads(raw)
        np.testing.assert_array_equal(restored.sample_indices(0), avail_before)
        _, idx_after = restored.sample(8)
        np.testing.assert_array_equal(idx_after, idx_next_orig)
        np.testing.assert_allclose(restored.get_weight(avail_before), w_before)

        # HDF5 round-trip
        h5_path = tmp_path / f"prio_{type(buf).__name__}.h5"
        buf.save_hdf5(str(h5_path))
        loaded = type(buf).load_hdf5(str(h5_path))
        np.testing.assert_array_equal(loaded.sample_indices(0), avail_before)
        np.testing.assert_allclose(loaded.get_weight(avail_before), w_before)

        # Legacy state dict without _avail_weight
        raw_state = buf.__getstate__()
        assert isinstance(raw_state, dict)
        legacy_state = {k: v for k, v in raw_state.items() if k != "_avail_weight"}
        legacy_buf = PrioritizedReplayBuffer.__new__(type(buf))
        legacy_buf.__setstate__(legacy_state)
        assert legacy_buf._avail_weight is None
        np.testing.assert_array_equal(legacy_buf.sample_indices(0), avail_before)
        np.testing.assert_allclose(legacy_buf.get_weight(avail_before), w_before)


@pytest.mark.parametrize("alpha,beta", [(1.0, 0.0), (1.0, 1.0), (0.5, 0.4), (2.0, 0.7), (0.6, 0.5)])
def test_update_weight_and_importance_weight_special_exponents(alpha: float, beta: float) -> None:
    buf = PrioritizedReplayBuffer(8, alpha=alpha, beta=beta, weight_norm=False)
    rng = np.random.default_rng(5)
    for step in range(4):
        buf.add(_make_batch(1, step, rng))
    idx = np.array([0, 1, 2, 3])
    td_np = np.array([0.25, 1.0, 4.0, 9.0], dtype=np.float32)
    td_th = torch.tensor(td_np)
    eps = np.finfo(np.float32).eps.item()

    buf.update_weight(idx, td_np)
    expected_prio = (np.abs(td_np.astype(np.float64) + eps)) ** alpha
    np.testing.assert_allclose(buf.weight[idx], expected_prio, rtol=1e-6)

    buf.update_weight(idx, td_th)
    np.testing.assert_allclose(buf.weight[idx], expected_prio, rtol=1e-6)

    min_weight = float(np.min(np.asarray(buf.weight[idx])))
    expected_iw = (np.asarray(buf.weight[idx]) / min_weight) ** (-beta)
    np.testing.assert_allclose(buf.get_weight(idx), expected_iw, rtol=1e-12)
