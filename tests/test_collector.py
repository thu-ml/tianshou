"""Environment protocol checks. These collect decisions and feedback without training."""

from contextlib import closing
from functools import partial

import envpool
import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

from examples.recurrent import Recurrent
from tianshou.data import Collector, ReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.policy import DQNPolicy, ImitationPolicy, MultiAgentPolicyManager, PGPolicy, PPOPolicy
from tianshou.trainer import OffpolicyTrainer, OnpolicyTrainer

from .helpers import constant, pendulum


def test_exact_quotas_rotate_and_reset_only_finished_memory():
    fns = [partial(gym.make, "CartPole-v1", max_episode_steps=n) for n in (1, 3)]
    torch.manual_seed(7)
    p = PPOPolicy(Recurrent(nn.LSTM(4, 4), nn.Linear(4, 2)), constant(0, dim=4)).eval()
    buf = ReplayBuffer(8)
    with closing(SubprocVectorEnv(fns, seed=7, context="spawn")) as env:
        c = Collector(p, env, buf)
        with pytest.raises(ValueError):
            c.collect(n_step=1, n_episode=1)
        with pytest.raises(ValueError):
            c.collect(n_step=1, exact=True)
        a = c.collect(n_episode=1, exact=True)
        b = c.collect(n_episode=1, exact=True)
        assert a.lens == [1] and b.lens == [3]
        assert a.returns[0].item() == 1 and b.returns[0].item() == 3
        assert a.n_collected_steps + b.n_collected_steps == len(buf) == 5
        for memory in buf[:].state[0]:  # LSTM hidden and cell states at decision time
            assert np.any(memory, axis=(1, 2)).tolist() == [False, False, False, True, True]
        with pytest.raises(ValueError):
            env.send(np.zeros(2), np.array([1, 0]))
        with pytest.raises(ValueError):
            OnpolicyTrainer(c, step_per_collect=1).run()
        test = Collector(p, env)
        with pytest.raises(ValueError):
            OnpolicyTrainer(test, step_per_collect=1)
        assert test.collect(n_episode=2).lens == [1, 1, 3]


def test_normalized_actions_and_restarting_with_existing_replay():
    buf = ReplayBuffer(5)
    p = PGPolicy(constant(np.arctanh(0.25), 0, dim=3), continuous=True).eval()
    with closing(
        SubprocVectorEnv([partial(gym.make, "Pendulum-v1")], seed=17, context="spawn")
    ) as env:
        c = Collector(p, env, buf)
        c.collect(n_step=1)
        c.collect(n_step=1, random=True)
        Collector(p, env, buf).collect(n_step=1)
    np.testing.assert_allclose(buf[0].act, [0.25])
    np.testing.assert_allclose(buf[0].obs_next, pendulum()[0].obs_next, atol=1e-6)
    assert abs(buf[1].act.item()) <= 1
    assert buf[:].end.tolist() == [False, True, True]


def test_random_warmup_uses_taxi_masks():
    def taxi():
        return gym.wrappers.FlattenObservation(gym.make("Taxi-v3"))

    buf = ReplayBuffer(12)
    p = DQNPolicy(constant(0, 0, 0, 0, 9, 9, dim=500))
    with closing(SubprocVectorEnv([taxi], seed=7, context="spawn")) as env:
        c = Collector(p, env, buf)
        np.random.seed(7)
        c.collect(n_step=8, random=True)
        c.collect(n_step=4)
    assert len(buf) == 12 and all(row.info["action_mask"][row.act] for row in buf[:])


class Intersection:
    """Assign player IDs by seat and flatten each car's observation."""

    def __init__(self, *, seats=(0, 1), **options):
        pool = envpool.make("IntersectionMultiAgent-v0", env_type="gym", seed=7, **options)
        self.seats = np.asarray(seats, dtype=np.int64)
        self.pool = pool
        self.config = pool.config
        self.action_space = pool.action_space

    def async_reset(self):
        self.pool.async_reset()

    def send(self, action, env_id):
        assert env_id.dtype == np.int64 and action["players"]["env_id"].dtype == np.int32
        self.pool.send(action, env_id.astype(np.int32))

    def close(self):
        self.pool.close()

    def __len__(self):
        return len(self.pool)

    def recv(self):
        obs, rew, term, trunc, info = self.pool.recv()
        info["env_id"] = info["env_id"].astype(np.int64)
        info["players"]["id"] = np.tile(self.seats, len(info["env_id"]))
        return obs.reshape(len(rew), -1), rew, term.astype(np.int64), trunc.astype(np.uint64), info


def test_envpool_partial_batches_with_int64_players():
    policies = [ImitationPolicy(constant(1 - i, i, 0, dim=25)) for i in range(2)]
    team = MultiAgentPolicyManager(policies)
    buf = ReplayBuffer(64)
    with closing(Intersection(num_envs=3, batch_size=2, duration=3, seats=(1, 0))) as env:
        stats = Collector(team, env, buf).collect(n_step=17, drain=True)
    data, ids = buf.sample()
    assert stats.n_collected_steps >= 17
    assert len(data) == 2 * stats.n_collected_steps
    done = np.logical_or(data.terminated, data.truncated)
    assert stats.n_collected_episodes == done.sum() // 2
    np.testing.assert_array_equal(data.act, data.info_next["players"]["id"])
    np.testing.assert_array_equal(data.info["env_id"], data.info_next["env_id"])
    np.testing.assert_array_equal(data.info["env_id"], data.info["players"]["env_id"])
    np.testing.assert_array_equal(data.info_next["elapsed_step"], data.info["elapsed_step"] + 1)
    players = list(zip(data.info["env_id"], data.act, strict=True))
    assert players == sorted(players)
    for j, i in enumerate(ids[:-1]):
        continues = players[j] == players[j + 1] and not done[j]
        assert buf.next(i) == (ids[j + 1] if continues else i)


@pytest.mark.parametrize(("seats", "width"), [((0, 0), 2), ((0, 1), 3)])
def test_duplicate_or_missing_players_never_enter_replay(seats, width):
    with closing(Intersection(num_envs=1, seats=seats)) as env:
        env.config = dict(env.config, max_num_players=width)
        buf = ReplayBuffer(4)
        c = Collector(ImitationPolicy(constant(1, 0, 0, dim=25)), env, buf)
        with pytest.raises(ValueError):
            c.collect(n_step=1)
        assert len(buf) == 0


def test_scheduling_counts_env_steps_and_player_rows_separately():
    # Frozen players let the trainers sample and retire replay without any optimization.
    p = ImitationPolicy(constant(0, 1, 0, dim=25)).requires_grad_(False)
    team = MultiAgentPolicyManager([p, p])
    with closing(Intersection(num_envs=2, duration=1)) as env:
        buf = ReplayBuffer(12)
        c = Collector(team, env, buf)
        with pytest.raises(ValueError):
            OffpolicyTrainer(c, batch_size=2, step_per_collect=2, update_per_step=-1)
        c.collect(n_step=1, random=True)
        off = OffpolicyTrainer(c, batch_size=3, step_per_collect=1, update_per_step=0.25)
        a, b = off.run(), off.run()
        assert (a.steps, a.updates, b.steps, b.updates, b.samples) == (2, 0, 2, 1, 3)
        assert len(buf) == 12
        buf.reset()
        stats = OnpolicyTrainer(c, step_per_collect=3).run()
        assert (stats.steps, stats.episodes, stats.samples, stats.updates) == (4, 4, 8, 1)
        assert len(buf) == 0
        with pytest.raises(OverflowError):
            OnpolicyTrainer(c, step_per_collect=7).run()
        assert len(buf) == 12
