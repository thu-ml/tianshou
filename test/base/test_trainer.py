from collections.abc import Callable
from itertools import count
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

from test.base.env import MoveToRightEnv
from tianshou.algorithm import DQN, PPO
from tianshou.algorithm.algorithm_base import Algorithm
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Collector, CollectStats, VectorReplayBuffer
from tianshou.env import DummyVectorEnv
from tianshou.trainer import OffPolicyTrainerParams, OnPolicyTrainerParams
from tianshou.utils.net.common import Net
from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic


class _FakeClock:
    """Only advances with the steps of the collectors, while its wall time goes backwards."""

    def __init__(self) -> None:
        self.now = 0.0

    def time(self) -> float:
        return -self.now

    def monotonic(self) -> float:
        return self.now

    def create_on_step_hook(self, seconds: float) -> Callable[..., None]:
        def advance(*_: object) -> None:
            self.now += seconds

        return advance


# A coarse clock may not advance at all during training. The update speed is unknown then.
@pytest.mark.parametrize("training_step_time, update_speed", [(0.25, 8.0), (0.0, 0.0)])
@pytest.mark.parametrize("on_policy", [False, True])
def test_training_collect_stats_and_timing(
    on_policy: bool,
    training_step_time: float,
    update_speed: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock()
    monkeypatch.setattr("tianshou.trainer.time", clock)
    monkeypatch.setattr("tianshou.data.collector.time", clock)
    # each update reads this clock when it starts and when it ends, so it takes 0.125 s
    update_clock = SimpleNamespace(time=count(0.0, 0.125).__next__)
    monkeypatch.setattr("tianshou.algorithm.algorithm_base.time", update_clock)
    algorithm: Algorithm
    if on_policy:
        net = Net(state_shape=1, hidden_sizes=[4])
        policy = ProbabilisticActorPolicy(
            actor=DiscreteActor(preprocess_net=net, action_shape=2),
            dist_fn=torch.distributions.Categorical,
            action_space=gym.spaces.Discrete(2),
            action_scaling=False,
        )
        algorithm = PPO(
            policy=policy,
            critic=DiscreteCritic(preprocess_net=net),
            optim=AdamOptimizerFactory(lr=1e-3),
        )
    else:
        algorithm = DQN(
            policy=DiscreteQLearningPolicy(
                model=Net(state_shape=1, action_shape=2),
                action_space=gym.spaces.Discrete(2),
            ),
            optim=AdamOptimizerFactory(lr=1e-3),
        )
    envs = DummyVectorEnv([lambda: MoveToRightEnv(size=3) for _ in range(2)])
    collector = Collector[CollectStats](
        algorithm,
        envs,
        VectorReplayBuffer(100, len(envs)),
        on_step_hook=clock.create_on_step_hook(training_step_time),
    )
    # the time limit ends each test episode after one step, whatever the untrained policy does
    test_env = DummyVectorEnv([lambda: gym.wrappers.TimeLimit(MoveToRightEnv(size=3), 1)])
    test_collector = Collector[CollectStats](
        algorithm, test_env, on_step_hook=clock.create_on_step_hook(0.25)
    )
    collected: list[CollectStats] = []
    collect = collector.collect

    def recording_collect(*args, **kwargs):  # type: ignore[no-untyped-def]
        stats = collect(*args, **kwargs)
        collected.append(stats)
        return stats

    collector.collect = recording_collect  # type: ignore[method-assign]
    params_cls = OnPolicyTrainerParams if on_policy else OffPolicyTrainerParams
    params = params_cls(
        training_collector=collector,
        test_collector=test_collector,
        max_epochs=1,
        epoch_num_steps=8,
        collection_step_num_env_steps=4,
        test_step_num_episodes=1,
        batch_size=4,
        show_progress=False,
        verbose=False,
    )
    trainer = algorithm.create_trainer(params)
    trainer.reset()
    epoch_stats = trainer.execute_epoch()

    assert len(collected) == 2
    assert epoch_stats.train_collect_stat is collected[-1]

    # the last run keeps the totals of the collectors, but only reports its own time
    for info_stats in (
        epoch_stats.info_stat,
        algorithm.run_training(params),
        trainer.run(reset_collectors=False),
    ):
        timing = info_stats.timing
        # 4 steps of the training environments, and one test step before and after the epoch
        assert timing.total_time == 4 * training_step_time + 0.5
        assert timing.train_time == 4 * training_step_time
        assert timing.train_time_collect == 4 * training_step_time
        # PPO updates once per collection, DQN once per collected environment step
        assert timing.train_time_update == (0.25 if on_policy else 1.0)
        assert timing.test_time == 0.5
        assert timing.update_speed == update_speed

    # without reset(), there is no test step before the epoch
    timing = algorithm.create_trainer(params).execute_epoch().info_stat.timing
    assert timing.train_time == timing.train_time_collect == 4 * training_step_time
    assert timing.test_time == 0.25
    assert timing.update_speed == update_speed
