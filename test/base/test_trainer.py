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
from tianshou.data import Collector, CollectStats, TimingStats, VectorReplayBuffer
from tianshou.env import DummyVectorEnv
from tianshou.trainer import OffPolicyTrainerParams, OnPolicyTrainerParams
from tianshou.utils.net.common import Net
from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic


# A coarse clock may not advance at all during training. The update speed is reported as 0 then.
@pytest.mark.parametrize("on_policy", [False, True])
@pytest.mark.parametrize("training_step_time, optimizer_step_time", [(0.25, 0.125), (0, 0)])
def test_training_collect_stats_and_timing(
    on_policy: bool,
    training_step_time: float,
    optimizer_step_time: float,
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
    # two collections of 4 steps each, with 2 environments stepping at once
    collect_time = 4 * training_step_time

    # one test step before and one after the epoch
    def expected(test_time: float = 0.5, optim_time: float = update_time) -> TimingStats:
        train_time = collect_time + optim_time
        return TimingStats(
            total_time=train_time + test_time,
            train_time=train_time,
            train_time_collect=collect_time,
            train_time_update=optim_time,
            test_time=test_time,
            update_speed=8 / train_time if train_time else 0,
        )

    trainer = algorithm.create_trainer(params)
    trainer.reset()
    epoch_stats = trainer.execute_epoch()

    assert len(collected) == 2
    assert epoch_stats.train_collect_stat is collected[-1]
    assert epoch_stats.info_stat.timing == expected()

    # the timing does not depend on the totals in the collectors
    def reset_collector_stats(*_: object) -> None:
        collector.reset_stat()
        test_collector.reset_stat()

    assert trainer.run(reset_collectors=False).timing == expected()
    params_with_reset = replace(params, test_fn=reset_collector_stats)
    assert algorithm.run_training(params_with_reset).timing == expected()

    # collections outside the default helpers count as well, even without a policy update
    class CustomTrainer(type(trainer)):  # type: ignore[misc]
        def _training_step(self):  # type: ignore[no-untyped-def]
            if self._current_update_step > 1:
                return super()._training_step()
            stats = collector.collect(n_step=4, random=True)
            collector.reset_buffer(keep_statistics=True)  # exclude random actions from PPO's batch
            return self._TrainingStepResult(stats, None, False)

        def _collect_test_episodes(self) -> CollectStats:
            return test_collector.collect(n_episode=1)

    assert CustomTrainer(algorithm, params).run().timing == expected(optim_time=update_time / 2)

    # without reset(), there is no test step before the epoch
    trainer = algorithm.create_trainer(params)
    reset_collector_stats()
    assert trainer.execute_epoch().info_stat.timing == expected(test_time=0.25)
