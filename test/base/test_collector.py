from collections.abc import Callable, Sequence
from contextlib import closing
from functools import partial
from typing import Any, cast
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import pytest
import torch
import tqdm

import tianshou.data.collector as collector_module
from test.base.env import MoveToRightEnv, NXEnv
from tianshou.algorithm.algorithm_base import Policy, episode_mc_return_to_go
from tianshou.data import (
    AsyncCollector,
    Batch,
    CachedReplayBuffer,
    Collector,
    CollectStats,
    PrioritizedReplayBuffer,
    ReplayBuffer,
    ReplayBufferManager,
    VectorReplayBuffer,
)
from tianshou.data.batch import BatchProtocol
from tianshou.data.buffer.buffer_base import MalformedBufferError
from tianshou.data.collector import (
    CollectActionBatchProtocol,
    EpisodeBatchProtocol,
    EpisodeRolloutHookMCReturn,
    EpisodeRolloutHookMerged,
    StepHook,
)
from tianshou.data.types import ObsBatchProtocol, RolloutBatchProtocol
from tianshou.env import BaseVectorEnv, DummyVectorEnv, SubprocVectorEnv
from tianshou.env.worker import DummyEnvWorker

try:
    import envpool
except ImportError:
    envpool = None


class MaxActionPolicy(Policy):
    def __init__(
        self,
        action_space: gym.spaces.Space | None = None,
        dict_state: bool = False,
        need_state: bool = True,
        action_shape: Sequence[int] | int | None = None,
    ) -> None:
        """Mock policy for testing, will always return an array of ones of the shape of the action space.
        Note that this doesn't make much sense for discrete action space (the output is then intepreted as
        logits, meaning all actions would be equally likely).

        :param action_space: the action space of the environment. If None, a dummy Box space will be used.
        :param bool dict_state: if the observation of the environment is a dict
        :param bool need_state: if the policy needs the hidden state (for RNN)
        """
        action_space = action_space or gym.spaces.Box(-1, 1, (1,))
        super().__init__(action_space=action_space)
        self.dict_state = dict_state
        self.need_state = need_state
        self.action_shape = action_shape

    def forward(
        self,
        batch: ObsBatchProtocol,
        state: dict | BatchProtocol | np.ndarray | None = None,
        **kwargs: Any,
    ) -> Batch:
        if self.need_state:
            if state is None:
                state = np.zeros((len(batch.obs), 2))
            elif isinstance(state, np.ndarray | BatchProtocol):
                state += np.int_(1)
            elif isinstance(state, dict) and state.get("hidden") is not None:
                state["hidden"] += np.int_(1)
        if self.dict_state:
            if self.action_shape:
                action_shape = self.action_shape
            elif isinstance(batch.obs, Batch):
                action_shape = len(batch.obs["index"])
            else:
                action_shape = len(batch.obs)
            return Batch(act=np.ones(action_shape), state=state)
        action_shape = self.action_shape if self.action_shape else len(batch.obs)
        return Batch(act=np.ones(action_shape), state=state)


@pytest.fixture()
def collector_with_single_env() -> Collector[CollectStats]:
    """The env will be a MoveToRightEnv with size 5, sleep 0."""
    env = MoveToRightEnv(size=5, sleep=0)
    policy = MaxActionPolicy()
    collector = Collector[CollectStats](policy, env, ReplayBuffer(size=100))
    collector.reset()
    return collector


@pytest.mark.parametrize("image_workers", [{1}, {0, 2}])
def test_collector_resets_only_envs_that_continue_before_final_reset(
    image_workers: set[int],
) -> None:
    # Workers 0 and 1 finish together. Only worker 1 runs another episode.
    env = DummyVectorEnv(
        [
            partial(MoveToRightEnv, size=size, array_state=i in image_workers)
            for i, size in enumerate([2, 2, 4])
        ],
    )
    buf = VectorReplayBuffer(60, 3)
    collector = Collector[CollectStats](MaxActionPolicy(), env, buf)
    collector.reset()
    stats = collector.collect(n_episode=4)
    np.testing.assert_array_equal(stats.lens, [2, 2, 2, 4])
    assert env.get_env_attr("resets") == [2, 3, 2]
    obs = buf.buffers[1][:].obs
    assert np.array_equal(obs[2], obs[0])
    assert collector.collect(n_step=3).n_collected_episodes == 0
    collector.close()


@pytest.mark.parametrize(("n_step", "n_episode"), [(100, 1), (10, 0), (0, 10)])
def test_collector_rejects_n_step_and_n_episode_together(
    collector_with_single_env: Collector[CollectStats],
    n_step: int,
    n_episode: int,
) -> None:
    collector = collector_with_single_env
    with pytest.raises(ValueError, match="Only one of n_step and n_episode"):
        collector.collect(n_step=n_step, n_episode=n_episode)
    assert len(collector.buffer) == 0


def test_collector_retry_after_buffer_error(
    collector_with_single_env: Collector[CollectStats],
) -> None:
    collector = collector_with_single_env
    collector.raise_on_nan_in_buffer = True
    collector.set_on_episode_done_hook(
        lambda episode_batch: {"extra": np.full(len(episode_batch), np.nan)}
    )
    with pytest.raises(MalformedBufferError):
        collector.collect(n_episode=1)
    collector.set_on_episode_done_hook(None)
    collector.reset_buffer()
    assert collector.collect(n_episode=1).n_collected_episodes == 1


def test_collector_retry_after_first_step_error(
    collector_with_single_env: Collector[CollectStats],
) -> None:
    with closing(collector_with_single_env) as collector:
        collector.set_on_step_hook(Mock(side_effect=RuntimeError("step hook")))
        with (
            patch.object(collector.env, "step", side_effect=TimeoutError),
            pytest.raises(TimeoutError),
        ):
            collector.collect(n_episode=1)
        with pytest.raises(RuntimeError, match="step hook"):
            collector.collect(n_episode=1)
        with pytest.raises(ValueError, match="reset"):
            collector.collect(n_episode=1)
        assert collector.env.get_env_attr("steps") == [1]


@pytest.mark.parametrize("n_episode", [2, 3])
def test_collector_interrupted_episode_requires_reset(n_episode: int) -> None:
    # Worker 0 retires at the first hook for 2 episodes, but continues for 3.
    env = DummyVectorEnv([partial(MoveToRightEnv, size=size) for size in [2, 4]])
    buf = VectorReplayBuffer(60, 2)
    with closing(Collector[CollectStats](MaxActionPolicy(), env, buf)) as collector:
        collector.set_on_episode_done_hook(Mock(side_effect=RuntimeError("interrupted hook")))
        with pytest.raises(RuntimeError, match="interrupted hook"):
            collector.collect(n_episode=n_episode, reset_before_collect=True)
        collector.set_on_episode_done_hook(None)
        with pytest.raises(ValueError, match="keep unfinished episodes"):
            collector.collect(n_episode=2)
        assert len(buf) == 4
        collector.reset()
        np.testing.assert_array_equal(collector.collect(n_episode=2).lens, [2, 4])
        np.testing.assert_array_equal(buf.buffers[1][:].obs.flatten(), [0, 1, 2, 3])


def test_collector() -> None:
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0) for i in [2, 3, 4, 5]]

    subproc_venv_4_envs = SubprocVectorEnv(env_fns)
    dummy_venv_4_envs = DummyVectorEnv(env_fns)
    policy = MaxActionPolicy()
    single_env = env_fns[0]()
    c_single_env = Collector[CollectStats](
        policy,
        single_env,
        ReplayBuffer(size=100),
    )
    c_single_env.reset()
    c_single_env.collect(n_step=3)
    assert len(c_single_env.buffer) == 3
    # TODO: direct attr access is an arcane way of using the buffer, it should be never done
    #  The placeholders for entries are all zeros, so buffer.obs is an array filled with 3
    #  observations, and 97 zeros.
    #  However, buffer[:] will have all attributes with length three... The non-filled entries are removed there

    # See above. For the single env, we start with obs=0, obs_next=1.
    # We move to obs=1, obs_next=2,
    # then the env is reset and we move to obs=0
    # Making one more step results in obs_next=1
    # The final 0 in the buffer.obs is because the buffer is initialized with zeros and the direct attr access
    assert np.allclose(c_single_env.buffer.obs[:4, 0], [0, 1, 0, 0])
    obs_next = c_single_env.buffer[:].obs_next[..., 0]
    assert isinstance(obs_next, np.ndarray)
    assert np.allclose(obs_next, [1, 2, 1])
    keys = np.zeros(100)
    keys[:3] = 1
    assert np.allclose(c_single_env.buffer.info["key"], keys)
    for e in c_single_env.buffer.info["env"][:3]:
        assert isinstance(e, MoveToRightEnv)
    assert np.allclose(c_single_env.buffer.info["env_id"], 0)
    rews = np.zeros(100)
    rews[:3] = [0, 1, 0]
    assert np.allclose(c_single_env.buffer.rew, rews)
    # At this point, the buffer contains obs 0 -> 1 -> 0

    # At start we have 3 entries in the buffer
    # We collect 3 episodes, in addition to the transitions we have collected before
    # 0 -> 1 -> 0 -> 0 (reset at collection start) -> 1 -> done (0) -> 1 -> done(0)
    # obs_next: 1 -> 2 -> 1 -> 1 (reset at collection start) -> 2 -> 1 -> 2 -> 1 -> 2
    # In total, we will have 3 + 6 = 9 entries in the buffer
    c_single_env.collect(n_episode=3)
    assert len(c_single_env.buffer) == 8
    assert np.allclose(c_single_env.buffer.obs[:10, 0], [0, 1, 0, 1, 0, 1, 0, 1, 0, 0])
    obs_next = c_single_env.buffer[:].obs_next[..., 0]
    assert isinstance(obs_next, np.ndarray)
    assert np.allclose(obs_next, [1, 2, 1, 2, 1, 2, 1, 2])
    assert np.allclose(c_single_env.buffer.info["key"][:8], 1)
    for e in c_single_env.buffer.info["env"][:8]:
        assert isinstance(e, MoveToRightEnv)
    assert np.allclose(c_single_env.buffer.info["env_id"][:8], 0)
    assert np.allclose(c_single_env.buffer.rew[:8], [0, 1, 0, 1, 0, 1, 0, 1])
    c_single_env.collect(n_step=3, random=True)

    c_subproc_venv_4_envs = Collector[CollectStats](
        policy,
        subproc_venv_4_envs,
        VectorReplayBuffer(total_size=100, buffer_num=4),
    )
    c_subproc_venv_4_envs.reset()

    # Collect some steps
    c_subproc_venv_4_envs.collect(n_step=8)
    obs = np.zeros(100)
    valid_indices = [0, 1, 25, 26, 50, 51, 75, 76]
    obs[valid_indices] = [0, 1, 0, 1, 0, 1, 0, 1]
    assert np.allclose(c_subproc_venv_4_envs.buffer.obs[:, 0], obs)
    obs_next = c_subproc_venv_4_envs.buffer[:].obs_next[..., 0]
    assert isinstance(obs_next, np.ndarray)
    assert np.allclose(obs_next, [1, 2, 1, 2, 1, 2, 1, 2])
    keys = np.zeros(100)
    keys[valid_indices] = [1, 1, 1, 1, 1, 1, 1, 1]
    assert np.allclose(c_subproc_venv_4_envs.buffer.info["key"], keys)
    for e in c_subproc_venv_4_envs.buffer.info["env"][valid_indices]:
        assert isinstance(e, MoveToRightEnv)
    env_ids = np.zeros(100)
    env_ids[valid_indices] = [0, 0, 1, 1, 2, 2, 3, 3]
    assert np.allclose(c_subproc_venv_4_envs.buffer.info["env_id"], env_ids)
    rews = np.zeros(100)
    rews[valid_indices] = [0, 1, 0, 0, 0, 0, 0, 0]
    assert np.allclose(c_subproc_venv_4_envs.buffer.rew, rews)

    # we previously collected 8 steps, 2 from each env, now we collect 4 episodes
    # each env will contribute an episode, which will be of lens 2 (first env was reset), 1, 2, 3
    # So we get 8 + 2+1+2+3 = 16 steps
    c_subproc_venv_4_envs.collect(n_episode=4)
    assert len(c_subproc_venv_4_envs.buffer) == 16

    valid_indices = [2, 3, 27, 52, 53, 77, 78, 79]
    obs[valid_indices] = [0, 1, 2, 2, 3, 2, 3, 4]
    assert np.allclose(c_subproc_venv_4_envs.buffer.obs[:, 0], obs)
    obs_next = c_subproc_venv_4_envs.buffer[:].obs_next[..., 0]
    assert isinstance(obs_next, np.ndarray)
    assert np.allclose(
        obs_next,
        [1, 2, 1, 2, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 4, 5],
    )
    keys[valid_indices] = [1, 1, 1, 1, 1, 1, 1, 1]
    assert np.allclose(c_subproc_venv_4_envs.buffer.info["key"], keys)
    for e in c_subproc_venv_4_envs.buffer.info["env"][valid_indices]:
        assert isinstance(e, MoveToRightEnv)
    env_ids[valid_indices] = [0, 0, 1, 2, 2, 3, 3, 3]
    assert np.allclose(c_subproc_venv_4_envs.buffer.info["env_id"], env_ids)
    rews[valid_indices] = [0, 1, 1, 0, 1, 0, 0, 1]
    assert np.allclose(c_subproc_venv_4_envs.buffer.rew, rews)
    c_subproc_venv_4_envs.collect(n_episode=4, random=True)

    c_dummy_venv_4_envs = Collector[CollectStats](
        policy,
        dummy_venv_4_envs,
        VectorReplayBuffer(total_size=100, buffer_num=4),
    )
    c_dummy_venv_4_envs.reset()
    c_dummy_venv_4_envs.collect(n_episode=7)
    obs1 = obs.copy()
    obs1[[4, 5, 28, 29, 30]] = [0, 1, 0, 1, 2]
    obs2 = obs.copy()
    obs2[[28, 29, 30, 54, 55, 56, 57]] = [0, 1, 2, 0, 1, 2, 3]
    c2obs = c_dummy_venv_4_envs.buffer.obs[:, 0]
    assert np.all(c2obs == obs1) or np.all(c2obs == obs2)
    c_dummy_venv_4_envs.reset_env()
    c_dummy_venv_4_envs.reset_buffer()
    assert c_dummy_venv_4_envs.collect(n_episode=8).n_collected_episodes == 8
    valid_indices = [4, 5, 28, 29, 30, 54, 55, 56, 57]
    obs[valid_indices] = [0, 1, 0, 1, 2, 0, 1, 2, 3]
    assert np.all(c_dummy_venv_4_envs.buffer.obs[:, 0] == obs)
    keys[valid_indices] = [1, 1, 1, 1, 1, 1, 1, 1, 1]
    assert np.allclose(c_dummy_venv_4_envs.buffer.info["key"], keys)
    for e in c_dummy_venv_4_envs.buffer.info["env"][valid_indices]:
        assert isinstance(e, MoveToRightEnv)
    env_ids[valid_indices] = [0, 0, 1, 1, 1, 2, 2, 2, 2]
    assert np.allclose(c_dummy_venv_4_envs.buffer.info["env_id"], env_ids)
    rews[valid_indices] = [0, 1, 0, 0, 1, 0, 0, 0, 1]
    assert np.allclose(c_dummy_venv_4_envs.buffer.rew, rews)
    c_dummy_venv_4_envs.collect(n_episode=4, random=True)

    # test corner case
    with pytest.raises(ValueError):
        Collector[CollectStats](policy, dummy_venv_4_envs, ReplayBuffer(10))
    with pytest.raises(ValueError):
        Collector[CollectStats](policy, dummy_venv_4_envs, PrioritizedReplayBuffer(10, 0.5, 0.5))
    with pytest.raises(ValueError):
        c_dummy_venv_4_envs.collect()

    def get_env_factory(i: int, t: str) -> Callable[[], NXEnv]:
        return lambda: NXEnv(i, t)

    # test NXEnv
    for obs_type in ["array", "object"]:
        envs = SubprocVectorEnv([get_env_factory(i=i, t=obs_type) for i in [5, 10, 15, 20]])
        c_suproc_new = Collector[CollectStats](
            policy,
            envs,
            VectorReplayBuffer(total_size=100, buffer_num=4),
        )
        c_suproc_new.reset()
        c_suproc_new.collect(n_step=6)
        assert c_suproc_new.buffer.obs.dtype == object


@pytest.fixture()
def async_collector_and_env_lens() -> tuple[AsyncCollector, list[int]]:
    env_lens = [2, 3, 4, 5]
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0.001, random_sleep=True) for i in env_lens]

    venv = SubprocVectorEnv(env_fns, wait_num=len(env_fns) - 1)
    policy = MaxActionPolicy()
    bufsize = 60
    async_collector = AsyncCollector(
        policy,
        venv,
        VectorReplayBuffer(total_size=bufsize * 4, buffer_num=4),
    )
    async_collector.reset()
    return async_collector, env_lens


class TestAsyncCollector:
    def test_collect_without_argument_gives_error(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        with pytest.raises(ValueError):
            c1.collect()

    def test_collect_one_episode_async(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        result = c1.collect(n_episode=1)
        assert result.n_collected_episodes >= 1

    def test_enough_episodes_two_collection_cycles_n_episode_without_reset(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        n_episode = 2
        result_c1 = c1.collect(n_episode=n_episode, reset_before_collect=False)
        assert result_c1.n_collected_episodes >= n_episode
        result_c2 = c1.collect(n_episode=n_episode, reset_before_collect=False)
        assert result_c2.n_collected_episodes >= n_episode

    def test_enough_episodes_two_collection_cycles_n_episode_with_reset(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        n_episode = 2
        result_c1 = c1.collect(n_episode=n_episode, reset_before_collect=True)
        assert result_c1.n_collected_episodes >= n_episode
        result_c2 = c1.collect(n_episode=n_episode, reset_before_collect=True)
        assert result_c2.n_collected_episodes >= n_episode

    def test_enough_episodes_and_correct_obs_indices_and_obs_next_iterative_collection_cycles_n_episode(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        ptr = [0, 0, 0, 0]
        bufsize = 60
        for n_episode in tqdm.trange(1, 30, desc="test async n_episode"):
            result = c1.collect(n_episode=n_episode)
            assert result.n_collected_episodes >= n_episode
            # check buffer data, obs and obs_next, env_id
            for i, count in enumerate(np.bincount(result.lens, minlength=6)[2:]):
                env_len = i + 2
                total = env_len * count
                indices = np.arange(ptr[i], ptr[i] + total) % bufsize
                ptr[i] = (ptr[i] + total) % bufsize
                seq = np.arange(env_len)
                buf = c1.buffer.buffers[i]
                assert np.all(buf.info.env_id[indices] == i)
                assert np.all(buf.obs[indices].reshape(count, env_len) == seq)
                assert np.all(buf.obs_next[indices].reshape(count, env_len) == seq + 1)

    def test_enough_episodes_and_correct_obs_indices_and_obs_next_iterative_collection_cycles_n_step(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        bufsize = 60
        ptr = [0, 0, 0, 0]
        for n_step in tqdm.trange(1, 15, desc="test async n_step"):
            result = c1.collect(n_step=n_step)
            assert result.n_collected_steps >= n_step
            for i, count in enumerate(np.bincount(result.lens, minlength=6)[2:]):
                env_len = i + 2
                total = env_len * count
                indices = np.arange(ptr[i], ptr[i] + total) % bufsize
                ptr[i] = (ptr[i] + total) % bufsize
                seq = np.arange(env_len)
                buf = c1.buffer.buffers[i]
                assert np.all(buf.info.env_id[indices] == i)
                assert np.all(buf.obs[indices].reshape(count, env_len) == seq)
                assert np.all(buf.obs_next[indices].reshape(count, env_len) == seq + 1)

    def test_enough_episodes_and_correct_obs_indices_and_obs_next_iterative_collection_cycles_first_n_episode_then_n_step(
        self,
        async_collector_and_env_lens: tuple[AsyncCollector, list[int]],
    ) -> None:
        c1, env_lens = async_collector_and_env_lens
        bufsize = 60
        ptr = [0, 0, 0, 0]
        for n_episode in tqdm.trange(1, 30, desc="test async n_episode"):
            result = c1.collect(n_episode=n_episode)
            assert result.n_collected_episodes >= n_episode
            # check buffer data, obs and obs_next, env_id
            for i, count in enumerate(np.bincount(result.lens, minlength=6)[2:]):
                env_len = i + 2
                total = env_len * count
                indices = np.arange(ptr[i], ptr[i] + total) % bufsize
                ptr[i] = (ptr[i] + total) % bufsize
                seq = np.arange(env_len)
                buf = c1.buffer.buffers[i]
                assert np.all(buf.info.env_id[indices] == i)
                assert np.all(buf.obs[indices].reshape(count, env_len) == seq)
                assert np.all(buf.obs_next[indices].reshape(count, env_len) == seq + 1)
        # test async n_step, for now the buffer should be full of data, thus no bincount stuff as above
        for n_step in tqdm.trange(1, 15, desc="test async n_step"):
            result = c1.collect(n_step=n_step)
            assert result.n_collected_steps >= n_step
            for i in range(4):
                env_len = i + 2
                seq = np.arange(env_len)
                buf = c1.buffer.buffers[i]
                assert np.all(buf.info.env_id == i)
                assert np.all(buf.obs.reshape(-1, env_len) == seq)
                assert np.all(buf.obs_next.reshape(-1, env_len) == seq + 1)


def test_collector_with_dict_state() -> None:
    env = MoveToRightEnv(size=5, sleep=0, dict_state=True)
    policy = MaxActionPolicy(dict_state=True)
    c0 = Collector[CollectStats](policy, env, ReplayBuffer(size=100))
    c0.reset()
    c0.collect(n_step=3)
    c0.collect(n_episode=2)
    assert len(c0.buffer) == 10  # 3 + two episodes with 5 steps each
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0, dict_state=True) for i in [2, 3, 4, 5]]
    envs = DummyVectorEnv(env_fns)
    envs.seed(666)
    obs, info = envs.reset()
    assert not np.isclose(obs[0]["rand"], obs[1]["rand"])
    c1 = Collector[CollectStats](
        policy,
        envs,
        VectorReplayBuffer(total_size=100, buffer_num=4),
    )
    c1.reset()
    c1.collect(n_step=12)
    result = c1.collect(n_episode=8)
    assert result.n_collected_episodes == 8
    lens = np.bincount(result.lens)
    assert (result.n_collected_steps == 21 and np.all(lens == [0, 0, 2, 2, 2, 2])) or (
        result.n_collected_steps == 20 and np.all(lens == [0, 0, 3, 1, 2, 2])
    )
    batch, _ = c1.buffer.sample(10)
    c0.buffer.update(c1.buffer)
    assert len(c0.buffer) in [42, 43]
    cur_obs = c0.buffer[:].obs
    assert isinstance(cur_obs, Batch)
    if len(c0.buffer) == 42:
        assert np.all(
            cur_obs.index[..., 0]
            == [
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                2,
                0,
                1,
                2,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                2,
                3,
                4,
            ],
        ), cur_obs.index[..., 0]
    else:
        assert np.all(
            cur_obs.index[..., 0]
            == [
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                2,
                0,
                1,
                2,
                0,
                1,
                2,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                2,
                3,
                4,
            ],
        ), cur_obs.index[..., 0]
    c2 = Collector[CollectStats](
        policy,
        envs,
        VectorReplayBuffer(total_size=100, buffer_num=4, stack_num=4),
    )
    c2.reset()
    c2.collect(n_episode=10)
    batch, _ = c2.buffer.sample(10)


def test_collector_with_multi_agent() -> None:
    multi_agent_env = MoveToRightEnv(size=5, sleep=0, ma_rew=4)
    policy = MaxActionPolicy()
    c_single_env = Collector[CollectStats](policy, multi_agent_env, ReplayBuffer(size=100))
    c_single_env.reset()
    multi_env_returns = c_single_env.collect(n_step=3).returns
    # c_single_env has length 3
    # We have no full episodes, so no returns yet
    assert len(multi_env_returns) == 0

    single_env_returns = c_single_env.collect(n_episode=2).returns
    # now two episodes. Since we have 4 a agents, the returns have shape (2, 4)
    assert single_env_returns.shape == (2, 4)
    assert np.all(single_env_returns == 1)

    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0, ma_rew=4) for i in [2, 3, 4, 5]]
    envs = DummyVectorEnv(env_fns)
    c_multi_env_ma = Collector[CollectStats](
        policy,
        envs,
        VectorReplayBuffer(total_size=100, buffer_num=4),
    )
    c_multi_env_ma.reset()
    multi_env_returns = c_multi_env_ma.collect(n_step=12).returns
    # each env makes 3 steps, the first two envs are done and result in two finished episodes
    assert multi_env_returns.shape == (2, 4) and np.all(multi_env_returns == 1), multi_env_returns
    multi_env_returns = c_multi_env_ma.collect(n_episode=8).returns
    assert multi_env_returns.shape == (8, 4)
    assert np.all(multi_env_returns == 1)
    batch, _ = c_multi_env_ma.buffer.sample(10)
    print(batch)
    c_single_env.buffer.update(c_multi_env_ma.buffer)
    assert len(c_single_env.buffer) in [42, 43]
    if len(c_single_env.buffer) == 42:
        multi_env_returns = np.array(
            [
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                0,
                1,
                0,
                0,
                1,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
            ],
        )
    else:
        multi_env_returns = np.array(
            [
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                0,
                1,
                0,
                0,
                1,
                0,
                0,
                1,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
            ],
        )
    assert np.all(c_single_env.buffer[:].rew == [[x] * 4 for x in multi_env_returns])
    assert np.all(c_single_env.buffer[:].done == multi_env_returns)
    c2 = Collector[CollectStats](
        policy,
        envs,
        VectorReplayBuffer(total_size=100, buffer_num=4, stack_num=4),
    )
    c2.reset()
    multi_env_returns = c2.collect(n_episode=10).returns
    assert multi_env_returns.shape == (10, 4)
    assert np.all(multi_env_returns == 1)
    batch, _ = c2.buffer.sample(10)


def test_collector_with_atari_setting() -> None:
    reference_obs = np.zeros([6, 4, 84, 84])
    for i in range(6):
        reference_obs[i, 3, np.arange(84), np.arange(84)] = i
        reference_obs[i, 2, np.arange(84)] = i
        reference_obs[i, 1, :, np.arange(84)] = i
        reference_obs[i, 0] = i

    # atari single buffer
    env = MoveToRightEnv(size=5, sleep=0, array_state=True)
    policy = MaxActionPolicy()
    c0 = Collector[CollectStats](policy, env, ReplayBuffer(size=100))
    c0.reset()
    c0.collect(n_step=6)
    c0.collect(n_episode=2)
    assert c0.buffer.obs.shape == (100, 4, 84, 84)
    assert c0.buffer.obs_next.shape == (100, 4, 84, 84)
    assert len(c0.buffer) == 15  # 6 + 2 episodes with 5 steps each
    obs = np.zeros_like(c0.buffer.obs)
    obs[np.arange(15)] = reference_obs[np.arange(15) % 5]
    assert np.all(obs == c0.buffer.obs)

    c1 = Collector[CollectStats](policy, env, ReplayBuffer(size=100, ignore_obs_next=True))
    c1.collect(n_episode=3, reset_before_collect=True)
    assert np.allclose(c0.buffer.obs, c1.buffer.obs)
    with pytest.raises(AttributeError):
        c1.buffer.obs_next  # noqa: B018
    assert np.all(reference_obs[[1, 2, 3, 4, 4] * 3] == c1.buffer[:].obs_next)

    c2 = Collector[CollectStats](
        policy,
        env,
        ReplayBuffer(size=100, ignore_obs_next=True, save_only_last_obs=True),
    )
    c2.reset()
    c2.collect(n_step=8)
    assert c2.buffer.obs.shape == (100, 84, 84)
    obs = np.zeros_like(c2.buffer.obs)
    obs[np.arange(8)] = reference_obs[[0, 1, 2, 3, 4, 0, 1, 2], -1]
    assert np.all(c2.buffer.obs == obs)
    obs_next = c2.buffer[:].obs_next
    assert isinstance(obs_next, np.ndarray)
    assert np.allclose(obs_next, reference_obs[[1, 2, 3, 4, 4, 1, 2, 2], -1])

    # atari multi buffer
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0, array_state=True) for i in [2, 3, 4, 5]]
    envs = DummyVectorEnv(env_fns)
    c3 = Collector[CollectStats](policy, envs, VectorReplayBuffer(total_size=100, buffer_num=4))
    c3.reset()
    c3.collect(n_step=12)
    result_cached_buffer_collect_9_episodes = c3.collect(n_episode=9)
    assert result_cached_buffer_collect_9_episodes.n_collected_episodes == 9
    assert result_cached_buffer_collect_9_episodes.n_collected_steps == 23
    assert c3.buffer.obs.shape == (100, 4, 84, 84)
    obs = np.zeros_like(c3.buffer.obs)
    obs[np.arange(8)] = reference_obs[[0, 1, 0, 1, 0, 1, 0, 1]]
    obs[np.arange(25, 34)] = reference_obs[[0, 1, 2, 0, 1, 2, 0, 1, 2]]
    obs[np.arange(50, 58)] = reference_obs[[0, 1, 2, 3, 0, 1, 2, 3]]
    obs[np.arange(75, 85)] = reference_obs[[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]]
    assert np.all(obs == c3.buffer.obs)
    obs_next = np.zeros_like(c3.buffer.obs_next)
    obs_next[np.arange(8)] = reference_obs[[1, 2, 1, 2, 1, 2, 1, 2]]
    obs_next[np.arange(25, 34)] = reference_obs[[1, 2, 3, 1, 2, 3, 1, 2, 3]]
    obs_next[np.arange(50, 58)] = reference_obs[[1, 2, 3, 4, 1, 2, 3, 4]]
    obs_next[np.arange(75, 85)] = reference_obs[[1, 2, 3, 4, 5, 1, 2, 3, 4, 5]]
    assert np.all(obs_next == c3.buffer.obs_next)
    c4 = Collector[CollectStats](
        policy,
        envs,
        VectorReplayBuffer(
            total_size=100,
            buffer_num=4,
            stack_num=4,
            ignore_obs_next=True,
            save_only_last_obs=True,
        ),
    )
    c4.reset()
    c4.collect(n_step=12)
    result_cached_buffer_collect_9_episodes = c4.collect(n_episode=9)
    assert result_cached_buffer_collect_9_episodes.n_collected_episodes == 9
    assert result_cached_buffer_collect_9_episodes.n_collected_steps == 23
    assert c4.buffer.obs.shape == (100, 84, 84)
    obs = np.zeros_like(c4.buffer.obs)
    slice_obs = reference_obs[:, -1]
    obs[np.arange(8)] = slice_obs[[0, 1, 0, 1, 0, 1, 0, 1]]
    obs[np.arange(25, 34)] = slice_obs[[0, 1, 2, 0, 1, 2, 0, 1, 2]]
    obs[np.arange(50, 58)] = slice_obs[[0, 1, 2, 3, 0, 1, 2, 3]]
    obs[np.arange(75, 85)] = slice_obs[[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]]
    assert np.all(c4.buffer.obs == obs)
    obs_next = np.zeros([len(c4.buffer), 4, 84, 84])
    ref_index = np.array(
        [
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            2,
            2,
            1,
            2,
            2,
            1,
            2,
            2,
            1,
            2,
            3,
            3,
            1,
            2,
            3,
            3,
            1,
            2,
            3,
            4,
            4,
            1,
            2,
            3,
            4,
            4,
        ],
    )
    obs_next[:, -1] = slice_obs[ref_index]
    ref_index -= 1
    ref_index[ref_index < 0] = 0
    obs_next[:, -2] = slice_obs[ref_index]
    ref_index -= 1
    ref_index[ref_index < 0] = 0
    obs_next[:, -3] = slice_obs[ref_index]
    ref_index -= 1
    ref_index[ref_index < 0] = 0
    obs_next[:, -4] = slice_obs[ref_index]
    assert np.all(obs_next == c4.buffer[:].obs_next)

    buf = ReplayBuffer(100, stack_num=4, ignore_obs_next=True, save_only_last_obs=True)
    collector_cached_buffer = Collector[CollectStats](policy, envs, CachedReplayBuffer(buf, 4, 10))
    collector_cached_buffer.reset()
    result_cached_buffer_collect_12_steps = collector_cached_buffer.collect(n_step=12)
    assert len(buf) == 5
    assert len(collector_cached_buffer.buffer) == 12
    result_cached_buffer_collect_9_episodes = collector_cached_buffer.collect(n_episode=9)
    assert result_cached_buffer_collect_9_episodes.n_collected_episodes == 9
    assert result_cached_buffer_collect_9_episodes.n_collected_steps == 23
    assert len(buf) == 35
    assert np.all(
        buf.obs[: len(buf)]
        == slice_obs[
            [
                0,
                1,
                0,
                1,
                2,
                0,
                1,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                3,
                4,
                0,
                1,
                0,
                1,
                2,
                0,
                1,
                0,
                1,
                2,
                3,
                0,
                1,
                2,
                0,
                1,
                2,
                3,
                4,
            ]
        ],
    )
    assert np.all(
        buf[:].obs_next[:, -1]
        == slice_obs[
            [
                1,
                1,
                1,
                2,
                2,
                1,
                1,
                1,
                2,
                3,
                3,
                1,
                2,
                3,
                4,
                4,
                1,
                1,
                1,
                2,
                2,
                1,
                1,
                1,
                2,
                3,
                3,
                1,
                2,
                2,
                1,
                2,
                3,
                4,
                4,
            ]
        ],
    )
    assert len(buf) == len(collector_cached_buffer.buffer)

    # test buffer=None
    collector_default_buffer = Collector[CollectStats](policy, envs)
    collector_default_buffer.reset()
    result_default_buffer_collect_12_steps = collector_default_buffer.collect(n_step=12)
    for key in ["n_collected_episodes", "n_collected_steps", "returns", "lens"]:
        assert np.allclose(
            getattr(result_default_buffer_collect_12_steps, key),
            getattr(result_cached_buffer_collect_12_steps, key),
        )
    result2 = collector_default_buffer.collect(n_episode=9)
    for key in ["n_collected_episodes", "n_collected_steps", "returns", "lens"]:
        assert np.allclose(
            getattr(result2, key),
            getattr(result_cached_buffer_collect_9_episodes, key),
        )


@pytest.mark.skipif(envpool is None, reason="EnvPool doesn't support this platform")
def test_collector_envpool_gym_reset_return_info() -> None:
    envs = envpool.make_gymnasium("Pendulum-v1", num_envs=4, gym_reset_return_info=True)
    policy = MaxActionPolicy(action_shape=(len(envs), 1))

    c0 = Collector[CollectStats](
        policy,
        envs,
        VectorReplayBuffer(len(envs) * 10, len(envs)),
        exploration_noise=True,
    )
    c0.reset()
    c0.collect(n_step=8)
    env_ids = np.zeros(len(envs) * 10)
    env_ids[[0, 1, 10, 11, 20, 21, 30, 31]] = [0, 0, 1, 1, 2, 2, 3, 3]
    assert np.allclose(c0.buffer.info["env_id"], env_ids)


@pytest.mark.parametrize("total_size", [100, 20])
def test_collector_with_vector_env(total_size: int) -> None:
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0) for i in [1, 8, 9, 10]]

    dum = DummyVectorEnv(env_fns)
    policy = MaxActionPolicy()

    c2 = Collector[CollectStats](
        policy,
        dum,
        VectorReplayBuffer(total_size=total_size, buffer_num=4),
    )

    c2.reset()

    c1r = c2.collect(n_episode=2)
    assert np.array_equal(np.array([1, 8]), c1r.lens)
    c2r = c2.collect(n_episode=10)
    assert np.array_equal(np.array([1, 1, 1, 1, 1, 1, 1, 8, 9, 10]), c2r.lens)
    c3r = c2.collect(n_step=20)
    assert np.array_equal(np.array([1, 1, 1, 1, 1]), c3r.lens)
    c4r = c2.collect(n_step=20)
    assert np.array_equal(np.array([1, 1, 1, 8, 1, 9, 1, 10]), c4r.lens)


@pytest.mark.parametrize("total_size", [100, 20])
def test_async_collector_with_vector_env(total_size: int) -> None:
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0) for i in [1, 8, 9, 10]]

    dum = DummyVectorEnv(env_fns)
    policy = MaxActionPolicy()
    c1 = AsyncCollector(
        policy,
        dum,
        VectorReplayBuffer(total_size=total_size, buffer_num=4),
    )

    c1r = c1.collect(n_episode=10, reset_before_collect=True)
    assert np.array_equal(np.array([1, 1, 1, 1, 1, 1, 1, 1, 8, 1, 9]), c1r.lens)
    c2r = c1.collect(n_step=20)
    assert np.array_equal(np.array([1, 10, 1, 1, 1, 1]), c2r.lens)


class StatsOfSecondEnv(CollectStats):
    """Records only the episodes of env 1, as a user's stats hook may."""

    def update_at_episode_done(
        self,
        episode_batch: EpisodeBatchProtocol,
        episode_return: float,
        refresh_sequence_stats: bool = False,
    ) -> None:
        if cast(Batch, episode_batch.info).env_id[-1] == 1:
            super().update_at_episode_done(episode_batch, episode_return, refresh_sequence_stats)


def test_collector_episode_hook_with_wrapped_buffer() -> None:
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0) for i in [1, 8]]
    c = Collector[CollectStats](
        MaxActionPolicy(),
        DummyVectorEnv(env_fns),
        VectorReplayBuffer(total_size=10, buffer_num=2),
        collect_stats_class=StatsOfSecondEnv,
    )
    c.reset()
    stats = c.collect(n_episode=2)
    assert stats.returns.size == 1
    assert stats.lens.tolist() == [8]
    assert stats.lens_stat is not None
    assert stats.lens_stat.mean == 8


def test_mc_returns_when_episode_fills_subbuffer_after_wrap() -> None:
    sizes = (2, 3)
    env = DummyVectorEnv([partial(MoveToRightEnv, size=n) for n in sizes])
    buffer = ReplayBufferManager([ReplayBuffer(n) for n in sizes])
    collector = Collector[CollectStats](
        MaxActionPolicy(),
        env,
        buffer,
        on_episode_done_hook=EpisodeRolloutHookMCReturn(gamma=0.5),
    )
    collector.reset(gym_reset_kwargs={"options": {"state": 1}})
    stats = collector.collect(n_episode=4)

    np.testing.assert_array_equal(stats.lens, [1, 2, 2, 3])
    np.testing.assert_array_equal(
        buffer[:].get(EpisodeRolloutHookMCReturn.MC_RETURN_TO_GO_KEY),
        [0.5, 1.0, 0.25, 0.5, 1.0],
    )
    collector.close()


def test_cached_episode_recovery_only_for_intact_laps() -> None:
    episodes: list[list[float]] = []
    collector = Collector[CollectStats](
        MaxActionPolicy(),
        DummyVectorEnv([partial(MoveToRightEnv, size=n) for n in (3, 2)]),
        CachedReplayBuffer(ReplayBuffer(3), 2, 3),
        on_episode_done_hook=lambda episode_batch: episodes.append(episode_batch.rew.tolist()),
    )
    collector.collect(n_episode=5, reset_before_collect=True)
    # Worker 0's first lap survives. Worker 1 overwrites part of its second lap.
    assert episodes == [[0, 1], [0, 0, 1], [0, 1], [], [0, 1]]
    collector.close()


class HiddenStateCounterPolicy(Policy):
    """Moves right and returns ``first_state`` first, then the incoming hidden state plus one."""

    def __init__(self, first_state: torch.Tensor | np.ndarray | Batch) -> None:
        super().__init__(action_space=gym.spaces.Box(-1, 1, (1,)))
        self.first_state = first_state

    def forward(
        self,
        batch: ObsBatchProtocol,
        state: dict | BatchProtocol | np.ndarray | torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Batch:
        act = np.ones(len(batch.obs))
        if state is None:
            return Batch(act=act, state=self.first_state)
        if isinstance(state, Batch):
            return Batch(act=act, state=Batch(hidden=state.hidden + 1))
        assert isinstance(state, torch.Tensor | np.ndarray)
        return Batch(act=act, state=state + 1)


class WaitNumDummyEnvWorker(DummyEnvWorker):
    """Returns only ``wait_num`` of the waiting envs. `DummyEnvWorker` returns all of them."""

    @staticmethod
    def wait(  # type: ignore
        workers: list[DummyEnvWorker],
        wait_num: int,
        timeout: float | None = None,
    ) -> list[DummyEnvWorker]:
        return workers[:wait_num]


@pytest.mark.parametrize(
    ("obs", "columns", "expected"),
    [
        (np.zeros((2, 1)), {}, [{}, {}]),
        (
            np.zeros((2, 1)),
            {"metrics": np.array([{}, {}], dtype=object)},
            [{"metrics": {}}, {"metrics": {}}],
        ),
        (
            np.zeros((2, 1)),
            {"players": {"to_dict": np.array([4, 7])}},
            [{"players": {"to_dict": 4}}, {"players": {"to_dict": 7}}],
        ),
        (
            {"position": np.zeros((2, 1))},
            {"score": np.array([0, 2]), "optional": None},
            [{"score": 0, "optional": None}, {"score": 2, "optional": None}],
        ),
    ],
    ids=["empty", "empty_metrics", "nested_method_name", "dict_obs_with_none"],
)
def test_collector_reset_info_rows(
    obs: np.ndarray | dict, columns: dict, expected: list[dict]
) -> None:
    """Resetting two of three workers must return exactly two independent info rows."""
    env = DummyVectorEnv([partial(MoveToRightEnv, size=1) for _ in range(3)])
    with (
        closing(Collector[CollectStats](MaxActionPolicy(), env)) as collector,
        patch.object(env, "reset", return_value=(obs, columns)),
    ):
        _, info = collector.reset(gym_reset_kwargs={"env_id": np.array([0, 2], np.int32)})
    assert info.tolist() == expected
    assert info[0] is not info[1]


def make_dict_info_env(
    sizes: Sequence[int],
    columns: Callable[[dict[str, np.ndarray]], dict[str, Any]],
    *,
    dict_step_info: bool = True,
    wait_num: int | None = None,
) -> BaseVectorEnv:
    """Let each test choose the info columns for the workers returned by reset or step."""

    class DictInfoEnv(BaseVectorEnv):
        def reset(
            self, env_id: int | list[int] | np.ndarray | None = None, **kwargs: Any
        ) -> tuple[np.ndarray, Any]:
            obs, _ = super().reset(env_id, **kwargs)
            ids = np.asarray(self._wrap_id(env_id))
            return obs, columns({"env_id": ids, "key": 10 + ids})

        def step(self, *args: Any, **kwargs: Any) -> tuple:
            *transition, info = super().step(*args, **kwargs)
            return *transition, columns(Batch(info).to_dict()) if dict_step_info else info

    return DictInfoEnv(
        [partial(MoveToRightEnv, size=n) for n in sizes], WaitNumDummyEnvWorker, wait_num=wait_num
    )


def test_collector_reset_preserves_masked_routes() -> None:
    routes = np.ma.array([["DOWN", "LEFT"], ["DOWN", "LEFT"]], mask=[[True, False], [False, True]])
    env = make_dict_info_env([1, 1], lambda info: {"routes": routes[info["env_id"]]})
    with closing(Collector[CollectStats](MaxActionPolicy(), env)) as collector:
        _, info = collector.reset()
    assert [row["routes"].tolist() for row in info] == [[None, "LEFT"], ["DOWN", None]]


@pytest.mark.parametrize("metrics_only", [True, False], ids=["metrics_only", "with_env_id"])
def test_collector_info_dtype_before_worker_selection(metrics_only: bool) -> None:
    """Each policy call gets the common dtype of all workers in the preceding reset or step."""
    dtypes = (np.float32, np.float16, np.float64)

    def feature_columns(info: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        ids = info["env_id"]
        # Converting worker 0's feature to float16 would round 2049 down to 2048.
        records = [{"features": np.array([2049 - i], dtype=dtypes[i])} for i in ids]
        metrics = np.array(records, dtype=object)
        return {"metrics": metrics} if metrics_only else {"metrics": metrics, "env_id": ids}

    env = make_dict_info_env([1, 2, 1], feature_columns)
    policy = MaxActionPolicy(need_state=False)
    with (
        closing(Collector[CollectStats](policy, env)) as collector,
        patch.object(policy, "forward", wraps=policy.forward) as forward,
    ):
        collector.collect(n_episode=2, reset_before_collect=True)
    first, second = (call.args[0].info.metrics.features for call in forward.call_args_list)
    # Worker 2 resets but never steps. Worker 0 retires after the first step.
    np.testing.assert_array_equal(first, np.array([[2049], [2048]], dtype=np.float64), strict=True)
    np.testing.assert_array_equal(second, np.array([[2048]], dtype=np.float32), strict=True)


@pytest.mark.parametrize("collector_class", [Collector, AsyncCollector])
@pytest.mark.parametrize("dict_step_info", [False, True], ids=["array_step", "dict_step"])
def test_collector_partial_reset_with_dict_info(
    collector_class: type[Collector], dict_step_info: bool
) -> None:
    """Each worker gets its own reset info, while replay keeps the info from step."""
    # The environment reuses the same output slots for step and reset. Resetting
    # workers 0 and 2 overwrites the slot that held worker 1's step metrics.
    sizes = [1, 2, 1, 2] if collector_class is AsyncCollector else [1, 2, 1]
    scratch = np.array([{} for _ in sizes], dtype=object)
    dense = np.empty((len(sizes), 1), dtype=int)

    def reused_columns(info: dict[str, np.ndarray]) -> dict[str, Any]:
        ids = info["env_id"]
        dense[: len(ids), 0] = ids
        for i, worker_id in enumerate(ids):
            scratch[i]["worker"] = worker_id
        metrics = {"players": scratch[: len(ids), None]}
        return {**info, "metrics": metrics, "dense": dense[: len(ids)]}

    # Worker 3, if present, is still waiting on the second policy call.
    env = make_dict_info_env(sizes, reused_columns, dict_step_info=dict_step_info, wait_num=3)
    policy = MaxActionPolicy(need_state=False)
    buffer = VectorReplayBuffer(40, len(env))
    with (
        closing(collector_class(policy, env, buffer)) as collector,
        patch.object(policy, "forward", wraps=policy.forward) as forward,
    ):
        collector.collect(n_episode=5, reset_before_collect=True)
    info = forward.call_args_list[1].args[0].info
    np.testing.assert_array_equal(info.env_id, [0, 1, 2])
    np.testing.assert_array_equal(info.key, [10, 1, 12])
    if dict_step_info:
        np.testing.assert_array_equal(info.metrics.players.worker[:, 0], info.env_id)
        np.testing.assert_array_equal(info.dense[:, 0], info.env_id)
    for worker_id, child in enumerate(buffer.buffers):
        step_info = cast(Batch, child[:].info)
        np.testing.assert_array_equal(step_info.env_id, worker_id)
        np.testing.assert_array_equal(step_info.key, 1)


@pytest.mark.parametrize("collector_class", [Collector, AsyncCollector])
@pytest.mark.parametrize("wrap_in_batch", [False, True], ids=["plain", "in_batch"])
@pytest.mark.parametrize(
    "make_first_hidden",
    [
        lambda: torch.ones(1, 1).expand(2, 1),
        lambda: torch.ones(2, 1, requires_grad=True),
        lambda: np.broadcast_to(np.ones((1, 1)), (2, 1)),
    ],
    ids=["expanded", "requires_grad", "numpy_broadcast"],
)
def test_collector_resets_hidden_state_of_finished_envs(
    collector_class: type[Collector],
    wrap_in_batch: bool,
    make_first_hidden: Callable[[], torch.Tensor | np.ndarray],
) -> None:
    """Only finished envs start from a zero state, and the policy's state stays unchanged."""
    # The first env finishes after every step, the second after every 5 steps.
    env_fns = [lambda: MoveToRightEnv(size=1, sleep=0), lambda: MoveToRightEnv(size=5, sleep=0)]
    env: BaseVectorEnv
    if collector_class is AsyncCollector:
        # The envs return one at a time, so the collector keeps the state of the other env.
        env = BaseVectorEnv(env_fns, WaitNumDummyEnvWorker, wait_num=1)
    else:
        env = DummyVectorEnv(env_fns)
    first_hidden = make_first_hidden()
    first_state = Batch(hidden=first_hidden) if wrap_in_batch else first_hidden
    buffer = VectorReplayBuffer(total_size=100, buffer_num=2)
    collector = collector_class(HiddenStateCounterPolicy(first_state), env, buffer)
    collector.reset()
    collector.collect(n_step=20)
    for env_idx, episode_len in enumerate([1, 5]):
        hidden_state = buffer.buffers[env_idx][:].policy.hidden_state
        if wrap_in_batch:
            hidden_state = hidden_state.hidden
        states = hidden_state.flatten().tolist()
        assert len(states) >= 2
        assert states == [step % episode_len + 1 for step in range(len(states))]
    assert first_hidden.tolist() == [[1], [1]]


@pytest.mark.parametrize("wait_num", [1, 2])
def test_async_collector_with_stateless_policy(wait_num: int) -> None:
    """A policy that returns neither a hidden state nor a ``policy`` entry, like DQN with an MLP."""
    env_fns = [lambda x=i: MoveToRightEnv(size=x, sleep=0) for i in [1, 2, 3]]
    env = BaseVectorEnv(env_fns, WaitNumDummyEnvWorker, wait_num=wait_num)
    buffer = VectorReplayBuffer(total_size=90, buffer_num=3)
    collector = AsyncCollector(MaxActionPolicy(need_state=False), env, buffer)
    collector.reset()
    step_stats = collector.collect(n_step=10)
    episode_stats = collector.collect(n_episode=4)
    assert step_stats.n_collected_steps >= 10
    assert episode_stats.n_collected_episodes >= 4
    assert len(buffer) == step_stats.n_collected_steps + episode_stats.n_collected_steps
    # Some envs are still stepping here, and the reset has to wait for all of them.
    collector.collect(n_step=3, reset_before_collect=True)
    # Every action moves right by one, also for envs that waited between two calls.
    batch = buffer[buffer.sample_indices(0)]
    obs, obs_next = np.asarray(batch.obs), np.asarray(batch.obs_next)
    assert np.array_equal(obs_next, obs + 1)


def test_async_collector_switch_from_random_to_stateful_policy() -> None:
    """A hidden-state field can appear after collection has already started."""
    env_fns = [lambda: MoveToRightEnv(size=20, sleep=0) for _ in range(3)]
    env = BaseVectorEnv(env_fns, WaitNumDummyEnvWorker, wait_num=1)
    buffer = VectorReplayBuffer(total_size=90, buffer_num=3)

    class Counter(HiddenStateCounterPolicy):
        def forward(self, batch: ObsBatchProtocol, state: Any = None, **kwargs: Any) -> Batch:
            result = super().forward(batch, state)
            if state is not None:
                result.state.previous = state.hidden
            return result

    collector = AsyncCollector(Counter(Batch(hidden=np.ones(1))), env, buffer)
    collector.reset()
    # All three envs started a random step. Only one has returned when the policy takes over.
    collector.collect(n_step=1, random=True)
    collector.collect(n_step=8)
    for env_buffer in buffer.buffers:
        state = env_buffer[:].policy.hidden_state
        np.testing.assert_array_equal(state.hidden, [0, 1, 2])
        np.testing.assert_array_equal(state.previous, [0, 0, 1])


class ConstantActionPolicy(MaxActionPolicy):
    """Returns the same action for every env, without a hidden state or a ``policy`` entry."""

    def __init__(self, action_space: gym.Space, value: float | np.integer) -> None:
        super().__init__(action_space=action_space, need_state=False)
        self.value = value

    def forward(
        self,
        batch: ObsBatchProtocol,
        state: dict | BatchProtocol | np.ndarray | None = None,
        **kwargs: Any,
    ) -> Batch:
        assert self.action_space.shape is not None
        return Batch(act=np.full((len(batch.obs), *self.action_space.shape), self.value))


@pytest.mark.parametrize("random", [False, True])
def test_async_collector_keeps_action_dtype(random: bool) -> None:
    """Integers above 2**53 don't survive a round trip through float64."""
    start = 2**53 + 1

    class LargeActionEnv(MoveToRightEnv):
        def __init__(self) -> None:
            super().__init__(size=3, sleep=0)
            self.action_space = gym.spaces.Discrete(1, start=start)

        def step(self, action: int) -> tuple:  # type: ignore[override]
            assert action == start
            return super().step(1)

    env = BaseVectorEnv([LargeActionEnv for _ in range(3)], WaitNumDummyEnvWorker, wait_num=2)
    buffer = VectorReplayBuffer(total_size=30, buffer_num=3)
    policy = ConstantActionPolicy(env.action_space[0], np.int64(start))
    collector = AsyncCollector(policy, env, buffer)
    collector.reset()
    collector.collect(n_step=6, random=random)
    acts = buffer[:].act
    assert acts.dtype == np.int64
    assert np.all(acts == start)


@pytest.mark.parametrize("random", [False, True])
def test_async_collector_with_vector_actions(random: bool) -> None:
    """Each action has the shape (1,), like those of SAC on Pendulum."""
    env_fns = [lambda: gym.make("Pendulum-v1") for _ in range(4)]
    env = BaseVectorEnv(env_fns, WaitNumDummyEnvWorker, wait_num=2)
    buffer = VectorReplayBuffer(total_size=80, buffer_num=4)
    collector = AsyncCollector(ConstantActionPolicy(env.action_space[0], 0.5), env, buffer)
    collector.reset()
    stats = collector.collect(n_step=10, random=random)
    assert stats.n_collected_steps >= 10
    acts = buffer[:].act
    assert acts.shape[1:] == (1,)
    if not random:
        assert np.allclose(acts, 0.5)


@pytest.mark.parametrize("need_state", [False, True])
def test_async_collector_reset_env_with_pending_workers(need_state: bool) -> None:
    """`reset_env` alone starts all envs anew, also those that were still stepping."""
    env_fns = [lambda: MoveToRightEnv(size=8, sleep=0) for _ in range(3)]
    env = BaseVectorEnv(env_fns, WaitNumDummyEnvWorker, wait_num=2)
    buffer = VectorReplayBuffer(total_size=90, buffer_num=3)
    collector = AsyncCollector(MaxActionPolicy(need_state=need_state), env, buffer)
    collector.reset()
    collector.collect(n_step=2)
    assert env.waiting_id
    collector.reset_env()
    assert not env.waiting_id
    collector.reset_buffer()
    collector.collect(n_step=4)
    batch = buffer[:]
    assert np.array_equal(np.asarray(batch.obs_next), np.asarray(batch.obs) + 1)
    assert all(len(env_buffer) > 0 for env_buffer in buffer.buffers)


class StepHookAddFieldToBatch(StepHook):
    def __call__(
        self,
        action_batch: CollectActionBatchProtocol,
        rollout_batch: RolloutBatchProtocol,
    ) -> None:
        rollout_batch.set_array_at_key(np.array([1]), "added_by_hook")


class TestCollectStatsAndHooks:
    @staticmethod
    def test_on_step_hook(collector_with_single_env: Collector) -> None:
        collector_with_single_env.set_on_step_hook(StepHookAddFieldToBatch())
        collect_stats = collector_with_single_env.collect(n_step=3)
        assert collect_stats.n_collected_steps == 3
        # a was added by the hook
        assert np.array_equal(
            collector_with_single_env.buffer[:].added_by_hook,
            np.array([1, 1, 1]),
        )

    @staticmethod
    def test_episode_mc_hook(collector_with_single_env: Collector) -> None:
        collector_with_single_env.set_on_episode_done_hook(EpisodeRolloutHookMCReturn())
        collector_with_single_env.collect(n_episode=1)
        collected_batch = collector_with_single_env.buffer[:]
        return_to_go = collected_batch.get(EpisodeRolloutHookMCReturn.MC_RETURN_TO_GO_KEY)
        full_return = collected_batch.get(EpisodeRolloutHookMCReturn.FULL_EPISODE_MC_RETURN_KEY)
        assert np.array_equal(return_to_go, episode_mc_return_to_go(collected_batch.rew))
        assert np.array_equal(full_return, np.ones(5) * return_to_go[0])

    @staticmethod
    def test_merged_episode_hooks_combine_non_overlapping_results() -> None:
        episode_batch = cast(EpisodeBatchProtocol, Batch())
        first_value = np.array([1.0])
        second_value = np.array([2.0])

        merged_hook = EpisodeRolloutHookMerged(
            lambda _: {"first": first_value},
            lambda _: {"second": second_value},
        )

        result = merged_hook(episode_batch)

        assert result is not None
        assert set(result) == {"first", "second"}
        assert np.array_equal(result["first"], first_value)
        assert np.array_equal(result["second"], second_value)

    @staticmethod
    def test_merged_episode_hooks_reject_overlapping_results() -> None:
        episode_batch = cast(EpisodeBatchProtocol, Batch())
        calls: list[str] = []

        def first_hook(episode_batch: EpisodeBatchProtocol) -> dict[str, np.ndarray]:
            calls.append("first")
            return {"shared": np.array([1.0])}

        def second_hook(episode_batch: EpisodeBatchProtocol) -> dict[str, np.ndarray]:
            calls.append("second")
            return {"shared": np.array([2.0])}

        merged_hook = EpisodeRolloutHookMerged(first_hook, second_hook)

        with pytest.raises(KeyError, match="shared"):
            merged_hook(episode_batch)

        assert calls == ["first", "second"]


class _ClockWithBackwardWallTime:
    def __init__(self) -> None:
        self.wall_times = iter([10.0, 9.0])
        self.monotonic_times = iter([20.0, 21.5])

    def time(self) -> float:
        return next(self.wall_times)

    def monotonic(self) -> float:
        return next(self.monotonic_times)

    @staticmethod
    def sleep(seconds: float) -> None:
        pass


def test_collector_uses_monotonic_time_for_collect_duration(
    collector_with_single_env: Collector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(collector_module, "time", _ClockWithBackwardWallTime())

    collect_stats = collector_with_single_env.collect(n_step=3)

    assert collect_stats.collect_time == 1.5
    assert collect_stats.collect_speed == 2.0
