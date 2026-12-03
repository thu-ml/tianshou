from collections.abc import Callable
from typing import Any, cast
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch

import tianshou.data.collector as collector_module
from test.base.env import MoveToRightEnv, NXEnv
from tianshou.algorithm.algorithm_base import Policy, TrainingStats, episode_mc_return_to_go
from tianshou.data import (
    Batch,
    CachedReplayBuffer,
    Collector,
    CollectStats,
    PrioritizedReplayBuffer,
    ReplayBuffer,
    VectorReplayBuffer,
)
from tianshou.data.batch import BatchProtocol
from tianshou.data.collector import (
    EpisodeRolloutHookMCReturn,
    EpisodeRolloutHookMerged,
    StepHookAddActionDistribution,
    StepHookInput,
)
from tianshou.data.types import ObsBatchProtocol, RolloutBatchProtocol
from tianshou.env import DummyVectorEnv, SubprocVectorEnv, VectorEnvNormObs
from tianshou.trainer import (
    OfflineTrainerParams,
    OffPolicyTrainer,
    OffPolicyTrainerParams,
    OnPolicyTrainerParams,
)

try:
    import envpool
except ImportError:
    envpool = None


class MaxActionPolicy(Policy):
    def __init__(
        self,
        action_space: gym.spaces.Space | None = None,
        need_state: bool = True,
    ) -> None:
        """Mock policy for testing, will always return an array of ones of the shape of the action space.
        Note that this doesn't make much sense for discrete action space (the output is then intepreted as
        logits, meaning all actions would be equally likely).

        :param action_space: the action space of the environment. If None, a dummy Box space will be used.
        :param bool need_state: if the policy needs the hidden state (for RNN)
        """
        action_space = action_space or gym.spaces.Box(-1, 1, (1,))
        super().__init__(action_space=action_space)
        self.need_state = need_state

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
        return Batch(act=np.ones(len(batch.obs)), state=state)


@pytest.fixture()
def collector_with_single_env() -> Collector[CollectStats]:
    """The env will be a MoveToRightEnv with size 5, sleep 0."""
    env = MoveToRightEnv(size=5, sleep=0)
    policy = MaxActionPolicy()
    collector = Collector[CollectStats](policy, env, ReplayBuffer(size=100))
    collector.reset()
    return collector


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
    # Finish the live episode and collect two more without writing resets.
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
    c_subproc_venv_4_envs.close()

    c_dummy_venv_4_envs = Collector[CollectStats](
        policy,
        dummy_venv_4_envs,
        VectorReplayBuffer(total_size=100, buffer_num=4),
    )
    for n_episode in (7, 8):
        c_dummy_venv_4_envs.reset()
        stats = c_dummy_venv_4_envs.collect(n_episode=n_episode)
        assert stats.n_collected_episodes == n_episode
        for i, buf in enumerate(c_dummy_venv_4_envs.buffer.buffers):
            length = i + 2
            times = np.tile(np.arange(length), (stats.lens == length).sum())
            data = buf[:]
            np.testing.assert_array_equal(data.obs[:, 0], times)
            np.testing.assert_array_equal(data.obs_next[:, 0], times + 1)
            np.testing.assert_array_equal(data.rew, times + 1 == length)
            assert np.all(data.info.env_id == i)
            assert np.all(data.info.key == 1)
            assert all(isinstance(e, MoveToRightEnv) for e in data.info.env)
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
        c_suproc_new.close()


def test_async_subprocess_collection() -> None:
    sizes = [2, 3, 4, 5]
    env_fns = [lambda n=n: MoveToRightEnv(n, sleep=0.001, random_sleep=True) for n in sizes]
    env = SubprocVectorEnv(env_fns, wait_num=3)
    # A multiple of every episode length keeps physical slots aligned even after wrapping.
    replay = VectorReplayBuffer(60 * len(sizes), len(sizes))
    collector = Collector[CollectStats](MaxActionPolicy(), env, replay)
    try:
        collector.reset()
        with pytest.raises(ValueError):
            collector.collect()
        assert collector.collect(n_episode=1).n_collected_episodes >= 1

        # Restart with replies outstanding, then switch budgets twice without resetting.
        collector.reset()
        completed = np.zeros(len(sizes), dtype=int)
        for by_episode, limit in [(False, 15), (True, 30), (False, 15)]:
            for budget in range(1, limit):
                if by_episode:
                    stats = collector.collect(n_episode=budget)
                    assert stats.n_collected_episodes >= budget
                else:
                    stats = collector.collect(n_step=budget)
                    assert stats.n_collected_steps >= budget
                completed += np.bincount(stats.lens, minlength=6)[2:]
                transitions = 0
                for i, buf in enumerate(replay.buffers):
                    size = sizes[i]
                    slots = np.arange(len(buf))
                    if not len(slots):
                        continue
                    np.testing.assert_array_equal(buf.info.env_id[slots], i)
                    np.testing.assert_array_equal(buf.obs[slots, 0], slots % size)
                    np.testing.assert_array_equal(buf.obs_next[slots, 0], slots % size + 1)
                    np.testing.assert_array_equal(buf.info.elapsed_step[slots], slots % size + 1)
                    # Count both completed episodes and the live tail of each worker.
                    transitions += (
                        completed[i] * size + int(buf.obs_next[buf.last_index[0], 0]) % size
                    )
                assert transitions == collector.collect_step
    finally:
        collector.close()


def test_collector_with_dict_state() -> None:
    env = MoveToRightEnv(size=5, sleep=0, dict_state=True)
    policy = MaxActionPolicy()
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
    initial = c1.collect(n_step=12)
    result = c1.collect(n_episode=8)
    assert result.n_collected_episodes == 8
    assert initial.n_collected_steps >= 12
    assert len(c1.buffer) == initial.n_collected_steps + result.n_collected_steps
    c0.buffer.update(c1.buffer)
    batch = c0.buffer[:]
    assert isinstance(batch.obs, Batch)
    expected = [np.arange(5), np.arange(5)]
    for i, size in enumerate([2, 3, 4, 5]):
        count = np.count_nonzero(np.concatenate([initial.lens, result.lens]) == size)
        assert len(c1.buffer.buffers[i]) == count * size
        expected.extend([np.arange(size)] * count)
    np.testing.assert_array_equal(batch.obs.index[:, 0], np.concatenate(expected))
    assert isinstance(batch.obs_next, Batch)
    np.testing.assert_array_equal(batch.obs_next.index[:, 0], np.concatenate(expected) + 1)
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
    steps = c_multi_env_ma.collect(n_step=12)
    episodes = c_multi_env_ma.collect(n_episode=8)
    assert episodes.n_collected_episodes == 8
    for stats in (steps, episodes):
        assert stats.returns.shape == (stats.n_collected_episodes, 4)
        assert np.all(stats.returns == 1)
    c_single_env.buffer.update(c_multi_env_ma.buffer)
    data = c_single_env.buffer[:]
    assert len(data) == 10 + steps.n_collected_steps + episodes.n_collected_steps
    np.testing.assert_array_equal(
        data.done, data.info.elapsed_step == np.r_[np.full(10, 5), 2 + data.info.env_id[10:]]
    )
    np.testing.assert_array_equal(data.rew, np.repeat(data.done[:, None], 4, axis=1))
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
    buffers = [
        VectorReplayBuffer(100, 4),
        VectorReplayBuffer(100, 4, stack_num=4, ignore_obs_next=True, save_only_last_obs=True),
        CachedReplayBuffer(
            ReplayBuffer(100, stack_num=4, ignore_obs_next=True, save_only_last_obs=True), 4, 10
        ),
        None,
    ]
    for buffer in buffers:
        collector = Collector[CollectStats](policy, envs, buffer)
        collector.reset()
        initial = collector.collect(n_step=12)
        assert len(collector.buffer) == initial.n_collected_steps >= 12
        if isinstance(buffer, CachedReplayBuffer):
            assert len(buffer.main_buffer) == sum(initial.lens)

        more = collector.collect(n_episode=9)
        assert more.n_collected_episodes == 9
        assert len(collector.buffer) == initial.n_collected_steps + more.n_collected_steps
        lengths = np.concatenate([initial.lens, more.lens])
        if isinstance(buffer, CachedReplayBuffer):
            assert len(buffer.main_buffer) == len(buffer)
            expected = lengths  # Cached replay publishes episodes in completion order.
        else:
            expected = np.sort(lengths)  # Ordinary replay groups the workers by ID.
        times = np.concatenate([np.arange(length) for length in expected])
        terminal = np.concatenate([np.arange(length) == length - 1 for length in expected])
        data = collector.buffer[:]
        assert isinstance(data.obs, np.ndarray) and isinstance(data.obs_next, np.ndarray)
        np.testing.assert_array_equal(data.done, terminal)
        if buffer is not None and buffer.stack_num == 4:
            assert buffer.obs.shape[1:] == (84, 84)
            history = np.arange(-3, 1)
            last_frames = reference_obs[:, -1]
            np.testing.assert_array_equal(
                data.obs, last_frames[np.maximum(times[:, None] + history, 0)]
            )
            # Reconstructed next observations repeat the last frame at episode boundaries.
            next_times = times + ~terminal
            np.testing.assert_array_equal(
                data.obs_next, last_frames[np.maximum(next_times[:, None] + history, 0)]
            )
        else:
            np.testing.assert_array_equal(data.obs, reference_obs[times])
            np.testing.assert_array_equal(data.obs_next, reference_obs[times + 1])


@pytest.mark.skipif(envpool is None, reason="EnvPool doesn't support this platform")
@pytest.mark.parametrize("batch_size", [4, 2])
def test_collector_envpool(batch_size: int) -> None:
    envs = envpool.make_gymnasium(
        "Pendulum-v1",
        num_envs=4,
        batch_size=batch_size,
        max_episode_steps=2,
    )

    class PendulumPolicy(MaxActionPolicy):
        def forward(self, batch: ObsBatchProtocol, *args: Any, **kwargs: Any) -> Batch:
            return Batch(act=np.ones((len(batch.obs), 1), dtype=np.float32))

    replay = VectorReplayBuffer(160, 4)
    collector = Collector[CollectStats](PendulumPolicy(envs.action_space), envs, replay)
    try:
        with pytest.raises(ValueError, match="Reset options"):
            collector.reset(gym_reset_kwargs={"seed": 17})
        collector.reset()
        assert collector.is_async == (batch_size < len(envs))
        stats = [collector.collect(n_step=17) for _ in range(2)]
        if collector.is_async:
            with pytest.raises(ValueError, match="outstanding"):
                collector.reset()
        assert sum(s.n_collected_steps for s in stats) == len(replay)
        assert sum(s.n_collected_episodes for s in stats) == replay[:].done.sum()
        for i, buffer in enumerate(replay.buffers):
            data = buffer[:]
            assert data.act.shape == (len(buffer), 1)
            assert np.all(data.info.env_id == i)
            np.testing.assert_array_equal(data.info.elapsed_step, 1 + np.arange(len(buffer)) % 2)
            np.testing.assert_array_equal(data.done, data.info.elapsed_step == 2)
            mid = ~data.done[:-1]
            np.testing.assert_array_equal(data.obs[1:][mid], data.obs_next[:-1][mid])
    finally:
        collector.close()


def test_collector_with_vector_env() -> None:
    sizes = [1, 8, 9, 10]
    env_fns = [lambda size=size: MoveToRightEnv(size) for size in sizes]
    env = DummyVectorEnv(env_fns)
    replay = VectorReplayBuffer(400, 4)
    collector = Collector[CollectStats](MaxActionPolicy(), env, replay)
    collector.reset()
    np.testing.assert_array_equal(collector.collect(n_episode=2).lens, [1, 8])
    assert collector.collect(n_episode=10).n_collected_episodes == 10
    for _ in range(2):
        assert 20 <= collector.collect(n_step=20).n_collected_steps < 24
    assert len(replay) == collector.collect_step
    assert replay[:].done.sum() == collector.collect_episode
    for size, buffer in zip(sizes, replay.buffers, strict=True):
        data = buffer[:]
        times = np.arange(len(buffer)) % size
        np.testing.assert_array_equal(data.obs[:, 0], times)
        np.testing.assert_array_equal(data.obs_next[:, 0], times + 1)
        np.testing.assert_array_equal(data.done, times + 1 == size)


@pytest.mark.parametrize("wait_num", [3, 2])
def test_action_alignment_across_calls(monkeypatch: pytest.MonkeyPatch, wait_num: int) -> None:
    class Worker(gym.Env):
        action_space = gym.spaces.Discrete(40)

        def __init__(self, rank: int) -> None:
            self.rank = rank

        def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:
            self.t = 0
            return np.array([self.rank, 0]), {"x": 0.75}

        def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
            assert action == self.rank * 10 + self.t
            self.t += 1
            return np.array([self.rank, self.t]), float(action), self.t > self.rank, False, {"x": 1}

    class RecurrentPolicy(MaxActionPolicy):
        calls = 0

        def forward(self, batch: ObsBatchProtocol, state: Any = None, **kwargs: Any) -> Batch:
            ids, times = np.asarray(batch.obs).T
            np.testing.assert_array_equal(batch.info.env_id, ids)
            np.testing.assert_array_equal(batch.info.elapsed_step, times)
            np.testing.assert_array_equal(batch.info.x, np.where(times == 0, 0.75, 1))
            np.testing.assert_array_equal(0 if state is None else state[:, 0].detach(), times)
            assert np.all(times <= ids)
            self.calls += len(times)
            return Batch(
                act=10.0 * ids + times,
                state=torch.tensor(times + 1, dtype=torch.float32, requires_grad=True)[
                    :, None
                ].expand(-1, 2),
                policy=Batch(version=np.full(len(ids), version)),
            )

        def map_action(self, act: Any) -> np.ndarray:
            return act.astype(int)

    env = DummyVectorEnv(
        [lambda: Worker(0), lambda: Worker(1), lambda: Worker(2)], wait_num=wait_num
    )
    # Reverse ready IDs; the last initial reply arrives alongside an earlier worker's step.
    monkeypatch.setattr(env.worker_class, "wait", lambda workers, n, timeout: workers[:n][::-1])
    policy = RecurrentPolicy()
    noise = Mock(side_effect=lambda act, batch: act + 0.25)
    monkeypatch.setattr(policy, "add_exploration_noise", noise)
    replay = VectorReplayBuffer(120, 3)
    collector = Collector[CollectStats](policy, env, replay, exploration_noise=True)
    collector.reset()
    version = 1
    first = collector.collect(n_step=1)
    version = 2
    middle = collector.collect(n_episode=1)
    final = collector.collect(n_step=16)
    assert len(replay) == sum(s.n_collected_steps for s in (first, middle, final))
    assert sum(len(call.args[0]) for call in noise.call_args_list) == policy.calls
    assert 0 <= policy.calls - len(replay) <= 3 - wait_num
    assert middle.n_collected_episodes == (2 if collector.is_async else 1)
    versions = replay[:].policy.version
    assert np.count_nonzero(versions == 1) == wait_num
    for i, buffer in enumerate(replay.buffers):
        data = buffer[:]
        times = np.arange(len(buffer)) % (i + 1)
        np.testing.assert_array_equal(data.obs[:, 1], times)
        np.testing.assert_array_equal(data.obs_next[:, 1], times + 1)
        np.testing.assert_array_equal(data.info.elapsed_step, times + 1)
        assert not data.policy.hidden_state.requires_grad
        np.testing.assert_array_equal(data.policy.hidden_state[:, 0], times + 1)
        np.testing.assert_array_equal(data.act, i * 10 + times + 0.25)
        np.testing.assert_array_equal(data.rew, i * 10 + times)


def test_random_action_count(monkeypatch: pytest.MonkeyPatch) -> None:
    env = DummyVectorEnv([lambda: MoveToRightEnv(1), lambda: MoveToRightEnv(3)])
    collector = Collector[CollectStats](MaxActionPolicy(), env)
    sample = Mock(return_value=1)
    for space in collector.action_space:
        monkeypatch.setattr(space, "sample", sample)
    stats = collector.collect(n_step=11, random=True, reset_before_collect=True)
    assert len(collector.buffer) == stats.n_collected_steps == sample.call_count


def test_explicit_reset_and_live_statistics() -> None:
    env = MoveToRightEnv(3)
    collector = Collector[CollectStats](MaxActionPolicy(), env)
    options = {"options": {"state": 2}}
    collector.reset(gym_reset_kwargs=options)
    with pytest.raises(ValueError, match="explicit reset"):
        collector.collect(n_step=1, gym_reset_kwargs=options)
    assert env.steps == 0
    assert collector.collect(n_episode=2).lens.tolist() == [1, 3]
    collector.collect(n_step=1, reset_before_collect=True)
    assert len(collector.buffer) == 5
    with pytest.raises(ValueError, match="unfinished"):
        collector.collect(n_step=1, reset_before_collect=True)
    assert env.index == 1
    collector.reset_buffer(keep_statistics=True)
    assert collector.collect(n_episode=1).lens.tolist() == [3]
    assert len(collector.buffer) == 2
    collector.collect(n_step=2)
    collector.reset_buffer(keep_statistics=True)
    collector.reset_env()
    assert collector.collect(n_episode=1).lens.tolist() == [3]


@pytest.mark.parametrize("mixed", [False, True])
def test_failed_autoreset(monkeypatch: pytest.MonkeyPatch, mixed: bool) -> None:
    first, second = MoveToRightEnv(2 if mixed else 1), MoveToRightEnv(1)
    env = DummyVectorEnv([lambda: first, lambda: second])
    collector = Collector[CollectStats](MaxActionPolicy(), env)
    collector.collect(n_step=2, reset_before_collect=True)
    with monkeypatch.context() as patch:
        patch.setattr(second, "reset", Mock(side_effect=RuntimeError("reset failed")))
        with pytest.raises(RuntimeError, match="reset failed"):
            collector.collect(n_step=1)
    assert len(collector.buffer) == 2
    if mixed:
        with pytest.raises(ValueError, match="reset"):
            collector.collect(n_step=1)
        collector.reset()
    assert collector.collect(n_step=2).n_collected_steps == 2
    assert len(collector.buffer) == (2 if mixed else 4)


def test_trainer_continues_prefill_and_resets_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = MaxActionPolicy()
    train = Collector[CollectStats](policy, MoveToRightEnv(3))
    train.collect(n_step=2, reset_before_collect=True)
    test_env = VectorEnvNormObs(DummyVectorEnv([lambda: MoveToRightEnv(1)]), update_obs_rms=False)
    reset = Mock(wraps=test_env.reset)
    monkeypatch.setattr(test_env, "reset", reset)
    test = Collector[CollectStats](policy, test_env)
    trainer = OffPolicyTrainer(
        Mock(),
        OffPolicyTrainerParams(
            training_collector=train,
            collection_step_num_env_steps=1,
            test_collector=test,
            test_fn=lambda epoch, step: test_env.obs_rms.update(np.array([[1.0], [3.0]])),
        ),
    )
    trainer.reset()
    assert reset.call_count == 1
    np.testing.assert_allclose(np.asarray(test.buffer[:].obs), [[-2.0]])
    stats = trainer._collect_training_data()
    assert stats.lens.tolist() == [3]
    assert train.collect_step == 1
    np.testing.assert_array_equal(np.asarray(train.buffer[:].obs_next), [[1], [2], [3]])


def test_training_guards() -> None:
    invalid = MoveToRightEnv(1)
    invalid.metadata = {"autoreset_mode": "SameStep"}
    with pytest.raises(ValueError, match="next-step"):
        Collector[CollectStats](MaxActionPolicy(), invalid)
    env = DummyVectorEnv([lambda: MoveToRightEnv(1), lambda: MoveToRightEnv(2)], wait_num=1)
    policy = MaxActionPolicy()
    async_collector = Collector[CollectStats](policy, env)
    with pytest.raises(ValueError, match="On-policy"):
        OnPolicyTrainerParams(training_collector=async_collector)
    train = Collector[CollectStats](policy, MoveToRightEnv(1))
    with pytest.raises(ValueError, match="synchronous"):
        OffPolicyTrainerParams(training_collector=train, test_collector=async_collector)
    assert not async_collector.is_initialized and not len(async_collector.buffer)
    test = Collector[CollectStats](policy, VectorEnvNormObs(train.env))
    with pytest.raises(ValueError, match="separate environments"):
        OffPolicyTrainerParams(training_collector=train, test_collector=test)
    test = Collector[CollectStats](policy, MoveToRightEnv(1), train.buffer)
    with pytest.raises(ValueError, match="separate replay"):
        OffPolicyTrainerParams(training_collector=train, test_collector=test)
    with pytest.raises(ValueError, match="offline dataset"):
        OfflineTrainerParams(buffer=train.buffer, test_collector=test)


@pytest.mark.parametrize("dist_kind", ["categorical", "normal", "unsupported"])
def test_distribution_hook(dist_kind: str) -> None:
    class DistPolicy(MaxActionPolicy):
        def forward(self, batch: ObsBatchProtocol, *args: Any, **kwargs: Any) -> Batch:
            ids = torch.as_tensor(batch.info.env_id, dtype=torch.float32)
            dist: torch.distributions.Distribution
            if dist_kind == "categorical":
                dist = torch.distributions.Categorical(logits=torch.stack([ids, -ids], dim=1))
            elif dist_kind == "normal":
                dist = torch.distributions.Independent(
                    torch.distributions.Normal(ids[:, None], (1 + ids)[:, None]), 1
                )
            else:
                dist = torch.distributions.Bernoulli(logits=ids)
            return Batch(act=np.ones(len(ids)), dist=dist)

    env = DummyVectorEnv([lambda: MoveToRightEnv(1), lambda: MoveToRightEnv(3)])
    collector = Collector[CollectStats](
        DistPolicy(), env, on_step_hook=StepHookAddActionDistribution()
    )
    collector.reset()
    with pytest.raises(ValueError, match="random"):
        collector.collect(n_step=1, random=True)
    if dist_kind == "unsupported":
        with pytest.raises(TypeError, match="Bernoulli"):
            collector.collect(n_step=1)
        assert env.get_env_attr("steps") == [0, 0]
        return
    stats = collector.collect(n_episode=5)
    data = collector.buffer[:]
    fields = data.policy.step
    ids = data.info.env_id
    assert stats.pred_dist_std_array is not None
    assert stats.pred_dist_std_array.shape == (len(ids), 1)
    if dist_kind == "categorical":
        np.testing.assert_allclose(fields.probs[:, 0], 1 / (1 + np.exp(-2 * ids)))
    else:
        np.testing.assert_array_equal(fields.loc[:, 0], ids)
        np.testing.assert_array_equal(fields.scale[:, 0], 1 + ids)
        np.testing.assert_array_equal(np.sort(stats.pred_dist_std_array[:, 0]), 1 + ids)


def test_hook_failure_boundaries() -> None:
    policy = MaxActionPolicy()
    hook = EpisodeRolloutHookMCReturn()
    env = MoveToRightEnv(3)
    collector = Collector[CollectStats](policy, env, ReplayBuffer(2), on_episode_done_hook=hook)
    collector.reset()
    with pytest.raises(ValueError, match="n_episode"):
        collector.collect(n_step=1)
    assert env.steps == 0
    with pytest.raises(ValueError, match="fit"):
        collector.collect(n_episode=1)
    with pytest.raises(ValueError, match="Incomplete"):
        collector.reset_env()
    assert len(collector.buffer) == 2
    collector.reset()
    assert not len(collector.buffer)

    with pytest.raises(ValueError, match="non-cached"):
        Collector[CollectStats](
            policy, env, CachedReplayBuffer(ReplayBuffer(6), 1, 4), on_episode_done_hook=hook
        )
    with pytest.raises(ValueError, match="stack_num"):
        Collector[CollectStats](
            policy, env, ReplayBuffer(8, stack_num=2), on_episode_done_hook=hook
        )
    with pytest.raises(ValueError, match="synchronous"):
        Collector[CollectStats](
            policy,
            DummyVectorEnv([lambda: env, lambda: MoveToRightEnv(2)], wait_num=1),
            on_step_hook=lambda _: None,
        )


def test_step_hook_fields_are_fixed() -> None:
    outputs = iter([{"a": np.ones(1)}, {"a": np.ones(1, dtype=bool)}])
    collector = Collector[CollectStats](
        MaxActionPolicy(), MoveToRightEnv(1), on_step_hook=lambda _: next(outputs)
    )
    collector.collect(n_step=1, reset_before_collect=True)
    with pytest.raises(ValueError, match="fixed"):
        collector.collect(n_step=1)
    assert len(collector.buffer) == 1
    with pytest.raises(ValueError, match="another collector"):
        Collector[CollectStats](MaxActionPolicy(), MoveToRightEnv(1), collector.buffer)


def test_stats_callbacks_do_not_own_counts() -> None:
    class Observer(CollectStats):
        def update_at_step_batch(self, step_batch: RolloutBatchProtocol, dist: Any = None) -> None:
            assert np.all(step_batch.info.elapsed_step > 0)

        def update_at_episode_done(
            self, episode_lens: np.ndarray, episode_returns: np.ndarray
        ) -> None:
            assert np.all(episode_lens == 4)

    collector = Collector[Observer](
        MaxActionPolicy(), MoveToRightEnv(4), ReplayBuffer(2), collect_stats_class=Observer
    )
    result = collector.collect(n_episode=2, reset_before_collect=True)
    assert result.n_collected_steps == 8 and result.n_collected_episodes == 2
    np.testing.assert_array_equal(result.lens, [4, 4])
    np.testing.assert_array_equal(result.returns, [1, 1])


def test_episode_quota_retry_keeps_idle_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    short, long = MoveToRightEnv(1), MoveToRightEnv(4)
    env = DummyVectorEnv([lambda: short, lambda: long])
    policy = MaxActionPolicy()
    collector = Collector[CollectStats](policy, env)
    collector.collect(n_step=2, reset_before_collect=True)
    # The short worker returns FIRST while the long one sits out this call.
    with monkeypatch.context() as patch:
        patch.setattr(policy, "forward", Mock(side_effect=ValueError("policy failed")))
        with pytest.raises(ValueError, match="policy failed"):
            collector.collect(n_episode=1)
    assert (short.steps, long.steps) == (1, 1)
    assert collector.collect(n_episode=1).n_collected_steps == 1
    assert (short.steps, long.steps) == (2, 1)
    assert collector.collect(n_step=1).n_collected_steps == 1
    assert (short.steps, long.steps) == (2, 2)


def test_reset_safety_with_cached_replay() -> None:
    replay = CachedReplayBuffer(ReplayBuffer(0), 1, 4)
    collector = Collector[CollectStats](MaxActionPolicy(), MoveToRightEnv(3), replay)
    collector.collect(n_step=1, reset_before_collect=True)
    with pytest.raises(ValueError, match="unfinished"):
        collector.reset_env()
    assert collector.collect(n_episode=1).lens.tolist() == [3]
    collector.reset_env()
    assert collector.collect(n_episode=1).lens.tolist() == [3]


@pytest.mark.parametrize("async_mode", [True, False])
def test_invalid_reply(monkeypatch: pytest.MonkeyPatch, async_mode: bool) -> None:
    env = DummyVectorEnv(
        [lambda: MoveToRightEnv(1), lambda: MoveToRightEnv(2)], wait_num=1 if async_mode else 2
    )
    collector = Collector[CollectStats](MaxActionPolicy(), env)
    collector.reset()
    recv = env.recv

    def invalid() -> Any:
        *data, info = recv()
        if async_mode:
            info["elapsed_step"][1] = 0
        else:
            info["env_id"] = info["env_id"][::-1]
        return *data, info

    monkeypatch.setattr(env, "recv", invalid)
    with pytest.raises(ValueError, match=r"Unexpected|in order"):
        collector.collect(n_step=1)
    assert len(collector.buffer) == 0 and not collector.is_initialized


def test_training_uses_actual_step_count() -> None:
    env = DummyVectorEnv([lambda: MoveToRightEnv(1), lambda: MoveToRightEnv(2)])
    collector = Collector[CollectStats](MaxActionPolicy(), env)
    algorithm = Mock()
    algorithm.update.return_value = TrainingStats()
    trainer = OffPolicyTrainer(
        algorithm,
        OffPolicyTrainerParams(training_collector=collector, collection_step_num_env_steps=6),
    )
    trainer.reset()
    stats = trainer._collect_training_data()
    assert stats.n_collected_steps == len(collector.buffer) == 7
    trainer._update_step(stats)
    assert algorithm.update.call_count == stats.n_collected_steps


class TestCollectStatsAndHooks:
    @staticmethod
    def test_on_step_hook() -> None:
        def extra(step: StepHookInput) -> dict[str, np.ndarray]:
            step.rew[:] = -42
            return {"teacher": step.act.copy()}

        collector = Collector[CollectStats](
            MaxActionPolicy(), MoveToRightEnv(2), on_step_hook=extra
        )
        stats = collector.collect(n_step=3, reset_before_collect=True)
        data = collector.buffer[:]
        assert stats.n_collected_steps == 3
        np.testing.assert_array_equal(data.policy.step.teacher, [1, 1, 1])
        np.testing.assert_array_equal(data.rew, [0, 1, 0])

    @staticmethod
    def test_episode_mc_hook() -> None:
        collector = Collector[CollectStats](
            MaxActionPolicy(),
            MoveToRightEnv(5),
            ReplayBuffer(5),
            on_episode_done_hook=EpisodeRolloutHookMCReturn(),
        )
        collector.collect(n_episode=2, reset_before_collect=True)
        data = collector.buffer[:]
        fields = data.policy.episode
        expected = episode_mc_return_to_go(data.rew)
        np.testing.assert_array_equal(fields.mc_return_to_go, expected)
        np.testing.assert_array_equal(fields.full_episode_mc_return, np.full(5, expected[0]))

    @staticmethod
    def test_merged_episode_hooks_combine_non_overlapping_results() -> None:
        episode_batch = cast(RolloutBatchProtocol, Batch())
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
        episode_batch = cast(RolloutBatchProtocol, Batch())
        calls: list[str] = []

        def first_hook(episode_batch: RolloutBatchProtocol) -> dict[str, np.ndarray]:
            calls.append("first")
            return {"shared": np.array([1.0])}

        def second_hook(episode_batch: RolloutBatchProtocol) -> dict[str, np.ndarray]:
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
