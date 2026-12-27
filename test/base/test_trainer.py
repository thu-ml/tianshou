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


@pytest.mark.parametrize("on_policy", [False, True])
def test_execute_epoch_returns_training_collect_stats(on_policy: bool) -> None:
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
    collector = Collector[CollectStats](algorithm, envs, VectorReplayBuffer(100, len(envs)))
    collected: list[CollectStats] = []
    collect = collector.collect

    def recording_collect(*args, **kwargs):  # type: ignore[no-untyped-def]
        stats = collect(*args, **kwargs)
        collected.append(stats)
        return stats

    collector.collect = recording_collect  # type: ignore[method-assign]
    params_cls = OnPolicyTrainerParams if on_policy else OffPolicyTrainerParams
    trainer = algorithm.create_trainer(
        params_cls(
            training_collector=collector,
            max_epochs=1,
            epoch_num_steps=8,
            collection_step_num_env_steps=4,
            batch_size=4,
            show_progress=False,
            verbose=False,
        )
    )
    trainer.reset()
    epoch_stats = trainer.execute_epoch()

    assert len(collected) == 2
    assert epoch_stats.train_collect_stat is collected[-1]


def test_info_stats_separate_collection_and_test_time() -> None:
    algorithm = DQN(
        policy=DiscreteQLearningPolicy(
            model=Net(state_shape=1, action_shape=2),
            action_space=gym.spaces.Discrete(2),
            eps_inference=1.0,
        ),
        optim=AdamOptimizerFactory(lr=1e-3),
    )

    def create_envs() -> DummyVectorEnv:
        return DummyVectorEnv([lambda: MoveToRightEnv(size=3, sleep=0.01) for _ in range(2)])

    training_collector = Collector[CollectStats](
        algorithm, create_envs(), VectorReplayBuffer(100, 2)
    )
    # random test actions, since the untrained greedy policy may never finish an episode
    test_collector = Collector[CollectStats](algorithm, create_envs(), exploration_noise=True)

    params = OffPolicyTrainerParams(
        training_collector=training_collector,
        test_collector=test_collector,
        max_epochs=2,
        epoch_num_steps=8,
        collection_step_num_env_steps=4,
        test_step_num_episodes=2,
        batch_size=4,
        show_progress=False,
        verbose=False,
    )
    timing = algorithm.run_training(params).timing

    # each environment step sleeps for 10 ms
    assert timing.train_time_collect >= 0.01 * training_collector.collect_step / 2
    assert timing.test_time >= 0.01 * test_collector.collect_step / 2
    assert timing.train_time == pytest.approx(timing.total_time - timing.test_time)
    assert timing.update_speed == pytest.approx(training_collector.collect_step / timing.train_time)

    # a run that does not reset the collectors only reports its own time
    first_test_time = test_collector.collect_time
    first_collect_time = training_collector.collect_time
    first_collect_step = training_collector.collect_step
    timing = algorithm.create_trainer(params).run(reset_collectors=False).timing

    assert timing.test_time == pytest.approx(test_collector.collect_time - first_test_time)
    assert timing.train_time_collect == pytest.approx(
        training_collector.collect_time - first_collect_time
    )
    assert timing.train_time == pytest.approx(timing.total_time - timing.test_time)
    assert timing.update_speed == pytest.approx(
        (training_collector.collect_step - first_collect_step) / timing.train_time
    )
