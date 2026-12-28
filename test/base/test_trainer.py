from dataclasses import replace

import gymnasium as gym
import pytest
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

from test.base.clock import FakeClock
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


# A coarse clock may not advance at all during training. The update speed is unknown then.
@pytest.mark.parametrize(
    "on_policy, training_step_time, optimizer_step_time, update_speed",
    [(False, 0.25, 0.125, 4.0), (True, 0.25, 0.125, 6.4), (False, 0, 0, 0), (True, 0, 0, 0)],
)
def test_training_collect_stats_and_timing(
    on_policy: bool,
    training_step_time: float,
    optimizer_step_time: float,
    update_speed: float,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    clock = FakeClock()
    monkeypatch.setattr("tianshou.trainer.time", clock)
    monkeypatch.setattr("tianshou.data.collector.time", clock)
    monkeypatch.setattr("tianshou.algorithm.algorithm_base.time", clock)
    optimizer_hook = register_optimizer_step_pre_hook(clock.create_hook(optimizer_step_time))
    request.addfinalizer(optimizer_hook.remove)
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
        on_step_hook=clock.create_hook(training_step_time),
    )
    # the time limit ends each test episode after one step, whatever the untrained policy does
    test_env = DummyVectorEnv([lambda: gym.wrappers.TimeLimit(MoveToRightEnv(size=3), 1)])
    test_collector = Collector[CollectStats](
        algorithm, test_env, on_step_hook=clock.create_hook(0.25)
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
    # PPO updates once per collection, DQN once per collected environment step
    update_time = (2 if on_policy else 8) * optimizer_step_time
    collect_time = 4 * training_step_time
    trainer = algorithm.create_trainer(params)
    trainer.reset()
    epoch_stats = trainer.execute_epoch()

    assert len(collected) == 2
    assert epoch_stats.train_collect_stat is collected[-1]

    def reset_collector_stats(*_: object) -> None:
        collector.reset_stat()
        test_collector.reset_stat()

    # collections outside the default helpers count as well
    class CustomTrainer(type(trainer)):  # type: ignore[misc]
        def _training_step(self):  # type: ignore[no-untyped-def]
            if self._current_update_step > 1:
                return super()._training_step()
            stats = collector.collect(n_step=4, random=True)
            with algorithm.policy.within_training_step():
                return self._TrainingStepResult(stats, self._update_step(stats), False)

        def _collect_test_episodes(self) -> CollectStats:
            return test_collector.collect(n_episode=1)

    # the timing does not depend on the totals in the collectors, which the second run of the
    # same trainer keeps and the last run resets before each test
    for info_stats in (
        epoch_stats.info_stat,
        algorithm.run_training(params),
        trainer.run(reset_collectors=False),
        algorithm.run_training(replace(params, test_fn=reset_collector_stats)),
        CustomTrainer(algorithm, params).run(),
    ):
        timing = info_stats.timing
        # 4 steps of the training environments, and one test step before and after the epoch
        assert timing.total_time == collect_time + update_time + 0.5
        assert timing.train_time == collect_time + update_time
        assert timing.train_time_collect == collect_time
        assert timing.train_time_update == update_time
        assert timing.test_time == 0.5
        assert timing.update_speed == update_speed

    # without reset(), there is no test step before the epoch
    trainer = algorithm.create_trainer(params)
    reset_collector_stats()
    timing = trainer.execute_epoch().info_stat.timing
    assert timing.train_time == collect_time + update_time
    assert timing.train_time_collect == collect_time
    assert timing.test_time == 0.25
    assert timing.update_speed == update_speed
