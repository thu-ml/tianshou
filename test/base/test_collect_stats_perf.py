import copy
import dataclasses
import pickle
from typing import Any, cast

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Categorical, Independent, Normal

from tianshou.algorithm.algorithm_base import Policy
from tianshou.data import Batch, Collector, CollectStats, ReplayBuffer, VectorReplayBuffer
from tianshou.data.collector import (
    CollectStepBatchProtocol,
    EpisodeBatchProtocol,
    _HACKY_create_info_batch,
    get_stddev_from_dist,
)
from tianshou.env import DummyVectorEnv


def _reference_categorical_stddev(dist: Categorical) -> torch.Tensor:
    probs = torch.atleast_2d(dist.probs)
    possible_actions = torch.arange(probs.shape[-1], device=dist.probs.device).float()
    mean = torch.sum(probs * possible_actions, dim=1)
    var = torch.sum(probs * (possible_actions - mean.unsqueeze(1)) ** 2, dim=1)
    stddev = torch.sqrt(var)
    if len(dist.batch_shape) == 0:
        return stddev
    return torch.atleast_2d(stddev).T


class _StepEnv(gym.Env):
    def __init__(self, ep_len: int) -> None:
        self.ep_len = ep_len
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(5)
        self._step = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._step = 0
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step += 1
        done = self._step >= self.ep_len
        return np.ones(4, dtype=np.float32), 1.0, done, False, {}


class _DiscretePolicy(Policy):
    def __init__(self, *, with_dist: bool = True) -> None:
        super().__init__(action_space=gym.spaces.Discrete(5))
        self.with_dist = with_dist

    def forward(
        self,
        batch: Any,
        state: Any = None,
        **kwargs: Any,
    ) -> Batch:
        n = len(batch.obs)
        act = np.zeros(n, dtype=np.int64)
        dist = Categorical(logits=torch.zeros(n, 5)) if self.with_dist else None
        return Batch(act=act, dist=dist)


class _EvenStepStats(CollectStats):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._seen = 0

    def update_at_episode_done(
        self,
        episode_batch: EpisodeBatchProtocol,
        episode_return: float,
        refresh_sequence_stats: bool = False,
    ) -> None:
        self._seen += 1
        if self._seen % 2 == 0:
            super().update_at_episode_done(episode_batch, episode_return, refresh_sequence_stats)


def test_categorical_stddev_equivalence_all_ranks_and_dtypes() -> None:
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float64):
        for shape in ((5,), (4, 5)):
            logits = torch.randn(shape, dtype=dtype)
            dist = Categorical(logits=logits)
            expected = _reference_categorical_stddev(dist)
            actual = get_stddev_from_dist(dist)
            assert actual.shape == expected.shape
            assert actual.dtype == expected.dtype
            torch.testing.assert_close(actual, expected)

        # 3D batch_shape=(B, R): verify analytical variance over the last (action) axis
        logits_3d = torch.randn((2, 3, 5), dtype=dtype)
        dist_3d = Categorical(logits=logits_3d)
        actual_3d = get_stddev_from_dist(dist_3d)
        probs_f64 = dist_3d.probs.double()
        actions_f64 = torch.arange(5, dtype=torch.float64)
        mean_f64 = (probs_f64 * actions_f64).sum(dim=-1)
        var_f64 = (probs_f64 * (actions_f64 - mean_f64.unsqueeze(-1)) ** 2).sum(dim=-1)
        expected_3d = torch.sqrt(var_f64).T.to(actual_3d.dtype)
        assert actual_3d.shape == (3, 2)
        assert actual_3d.dtype == expected_3d.dtype
        torch.testing.assert_close(actual_3d, expected_3d)


def test_collect_stats_dataclass_asdict_and_pprint_parity() -> None:
    expected_fields = [f.name for f in dataclasses.fields(CollectStats)]
    assert "_std_buf" not in expected_fields
    assert "_ret_buf" not in expected_fields
    assert "_len_buf" not in expected_fields

    stats = CollectStats()
    dist = Independent(Normal(torch.zeros(3, 4), torch.ones(3, 4)), 1)
    step_batch = cast(
        CollectStepBatchProtocol,
        Batch(obs=np.zeros((3, 2), dtype=np.float32), dist=dist),
    )
    ep_batch = cast(EpisodeBatchProtocol, Batch(obs=np.zeros((5, 2), dtype=np.float32)))

    for i in range(100):
        stats.update_at_step_batch(step_batch)
        stats.update_at_episode_done(ep_batch, float(i))

    stats.refresh_all_sequence_stats()
    as_dict = dataclasses.asdict(stats)
    assert list(as_dict.keys()) == expected_fields
    assert as_dict["n_collected_steps"] == 300
    assert as_dict["n_collected_episodes"] == 100
    np.testing.assert_allclose(as_dict["returns"], np.arange(100, dtype=float))
    np.testing.assert_array_equal(as_dict["lens"], np.full(100, 5, dtype=int))
    assert as_dict["pred_dist_std_array"].shape == (300, 4)
    np.testing.assert_allclose(as_dict["pred_dist_std_array"], 1.0)

    rendered = stats.pprints_asdict()
    assert "_std_buf" not in rendered
    assert "_ret_buf" not in rendered
    assert "_len_buf" not in rendered


def test_collect_stats_lazy_read_mutation_reassignment_and_continuation() -> None:
    stats = CollectStats()
    ep_batch = cast(EpisodeBatchProtocol, Batch(obs=np.zeros((3, 2))))

    for i in range(70):
        stats.update_at_episode_done(ep_batch, float(i))

    # Reading triggers materialization and supports identity stability
    returns_view = stats.returns
    assert stats.returns is returns_view
    np.testing.assert_allclose(returns_view, np.arange(70, dtype=float))

    # Mutating in-place persists across subsequent appends
    returns_view[0] = -99.0
    stats.update_at_episode_done(ep_batch, 70.0)
    assert stats.returns[0] == -99.0
    assert stats.returns[-1] == 70.0
    assert stats.returns.shape == (71,)

    # Direct attribute reassignment overrides buffered state cleanly
    stats.returns = np.array([1.0, 2.0])
    stats.lens = np.array([10, 20], dtype=int)
    stats.update_at_episode_done(ep_batch, 3.0)
    np.testing.assert_allclose(stats.returns, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(stats.lens, [10, 20, 3])


def test_collect_stats_copy_pickle_and_legacy_unpickle() -> None:
    stats = CollectStats()
    dist = Categorical(logits=torch.zeros(2, 4))
    step_batch = cast(
        CollectStepBatchProtocol,
        Batch(obs=np.zeros((2, 3)), dist=dist),
    )
    ep_batch = cast(EpisodeBatchProtocol, Batch(obs=np.zeros((4, 3))))

    for i in range(20):
        stats.update_at_step_batch(step_batch)
        stats.update_at_episode_done(ep_batch, float(i))

    # Round-trip pickle BEFORE refresh_all_sequence_stats (while buffers are live)
    restored = pickle.loads(pickle.dumps(stats))
    restored.refresh_all_sequence_stats()
    stats.refresh_all_sequence_stats()
    np.testing.assert_allclose(restored.returns, stats.returns)
    np.testing.assert_array_equal(restored.lens, stats.lens)
    assert restored.pred_dist_std_array is not None
    assert stats.pred_dist_std_array is not None
    np.testing.assert_allclose(restored.pred_dist_std_array, stats.pred_dist_std_array)

    # Deepcopy while live buffers exist
    stats2 = CollectStats()
    stats2.update_at_episode_done(ep_batch, 5.0)
    stats2_copy = copy.deepcopy(stats2)
    stats2_copy.update_at_episode_done(ep_batch, 6.0)
    np.testing.assert_allclose(stats2.returns, [5.0])
    np.testing.assert_allclose(stats2_copy.returns, [5.0, 6.0])

    # Legacy instance whose __dict__ lacks private buffer keys
    legacy = CollectStats()
    for attr in ("_std_buf", "_std_rows", "_ret_buf", "_ret_rows", "_len_buf", "_len_rows"):
        legacy.__dict__.pop(attr, None)
    legacy.update_at_step_batch(step_batch)
    legacy.update_at_episode_done(ep_batch, 7.0)
    legacy.refresh_all_sequence_stats()
    np.testing.assert_allclose(legacy.returns, [7.0])
    np.testing.assert_array_equal(legacy.lens, [4])
    assert legacy.pred_dist_std_array is not None
    assert legacy.pred_dist_std_array.shape == (2, 1)


def test_collect_stats_multi_agent_and_heterogeneous_fallbacks() -> None:
    stats = CollectStats()
    ep_batch = cast(EpisodeBatchProtocol, Batch(obs=np.zeros((3, 2))))

    # Multi-agent 1D array returns across buffer resize (>64 episodes)
    for i in range(80):
        stats.update_at_episode_done(ep_batch, np.full(4, float(i)))  # type: ignore[arg-type]
    assert stats.returns.shape == (80, 4)
    np.testing.assert_allclose(stats.returns[:, 0], np.arange(80, dtype=float))

    # Heterogeneous shape fallback raises ValueError just like np.concatenate
    stats_het = CollectStats()
    stats_het.update_at_episode_done(ep_batch, 1.0)
    with pytest.raises(ValueError, match="same number of dimensions"):
        stats_het.update_at_episode_done(ep_batch, np.array([2.0, 3.0]))  # type: ignore[arg-type]

    # Promoted dtype + matching trailing action dim across buffer append
    stats_dist = CollectStats()
    b1 = cast(
        CollectStepBatchProtocol,
        Batch(obs=np.zeros((2, 2)), dist=Normal(torch.zeros(2), torch.ones(2))),
    )
    b2 = cast(
        CollectStepBatchProtocol,
        Batch(
            obs=np.zeros((2, 2)),
            dist=Normal(
                torch.zeros(3, 2, dtype=torch.float64),
                torch.ones(3, 2, dtype=torch.float64),
            ),
        ),
    )
    stats_dist.update_at_step_batch(b1)
    stats_dist.update_at_step_batch(b2)
    assert stats_dist.pred_dist_std_array is not None
    assert stats_dist.pred_dist_std_array.shape == (4, 2)
    assert stats_dist.pred_dist_std_array.dtype == np.float64

    # Incompatible trailing action dim raises ValueError just like np.concatenate
    stats_bad_dim = CollectStats()
    b3 = cast(
        CollectStepBatchProtocol,
        Batch(obs=np.zeros((2, 2)), dist=Normal(torch.zeros(3), torch.ones(3))),
    )
    stats_bad_dim.update_at_step_batch(b1)
    with pytest.raises(ValueError, match="all the input array dimensions"):
        stats_bad_dim.update_at_step_batch(b3)


def test_collect_stats_interleaved_refresh_and_prepopulated_init() -> None:
    ep_batch = cast(EpisodeBatchProtocol, Batch(obs=np.zeros((2, 2))))
    stats = CollectStats(
        returns=np.array([10.0, 20.0]),
        lens=np.array([2, 2], dtype=int),
        pred_dist_std_array=np.array([[0.5, 0.5]]),
    )
    step_batch = cast(
        CollectStepBatchProtocol,
        Batch(obs=np.zeros((1, 2)), dist=Normal(torch.zeros(2), torch.ones(2))),
    )
    stats.update_at_step_batch(step_batch, refresh_sequence_stats=True)
    stats.update_at_episode_done(ep_batch, 30.0, refresh_sequence_stats=True)
    stats.update_at_episode_done(ep_batch, 40.0, refresh_sequence_stats=False)
    stats.refresh_all_sequence_stats()

    np.testing.assert_allclose(stats.returns, [10.0, 20.0, 30.0, 40.0])
    np.testing.assert_array_equal(stats.lens, [2, 2, 2, 2])
    assert stats.pred_dist_std_array is not None
    np.testing.assert_allclose(stats.pred_dist_std_array, [[0.5, 0.5], [1.0, 1.0]])
    assert stats.returns_stat is not None
    assert stats.returns_stat.mean == pytest.approx(25.0)
    assert stats.lens_stat is not None
    assert stats.lens_stat.mean == pytest.approx(2.0)


def test_hacky_info_batch_empty_and_nonempty_parity() -> None:
    empty_arr = np.empty(4, dtype=object)
    for i in range(4):
        empty_arr[i] = {}
    empty_batch = _HACKY_create_info_batch(empty_arr)
    assert len(empty_batch) == 0
    assert list(empty_batch.get_keys()) == []

    mixed = np.empty(4, dtype=object)
    mixed[0] = {}
    mixed[1] = {"a": 1}
    mixed[2] = {}
    mixed[3] = {"a": 3}
    info_batch = _HACKY_create_info_batch(mixed)
    assert len(info_batch) == 4
    assert info_batch.a[1] == 1
    assert info_batch.a[3] == 3


def test_collector_wrapped_buffer_and_subclass_end_to_end() -> None:
    env_fns = [lambda x=i: _StepEnv(ep_len=x) for i in (3, 7)]
    envs = DummyVectorEnv(env_fns)
    buf = VectorReplayBuffer(total_size=10, buffer_num=2)
    collector = Collector[_EvenStepStats](
        _DiscretePolicy(with_dist=True),
        envs,
        buf,
        collect_stats_class=_EvenStepStats,
    )
    collector.reset()
    stats = collector.collect(n_episode=10)
    assert stats.n_collected_episodes == 5
    assert stats.returns.shape == (5,)
    assert stats.lens.shape == (5,)
    assert stats.pred_dist_std_array is not None
    assert stats.pred_dist_std_array.shape == (stats.n_collected_steps, 1)
    collector.close()

    # Also verify wrapped-buffer length correction with ReplayBuffer
    envs2 = DummyVectorEnv([lambda: _StepEnv(ep_len=6)])
    c2 = Collector[CollectStats](
        _DiscretePolicy(with_dist=False),
        envs2,
        ReplayBuffer(size=4),
    )
    c2.reset()
    s2 = c2.collect(n_episode=3)
    np.testing.assert_array_equal(s2.lens, [6, 6, 6])
    np.testing.assert_allclose(s2.returns, [6.0, 6.0, 6.0])
    assert s2.pred_dist_std_array is None
    c2.close()
