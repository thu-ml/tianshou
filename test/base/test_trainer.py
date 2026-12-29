from unittest.mock import patch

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
from tianshou.data.buffer.buffer_base import MalformedBufferError
from tianshou.env import DummyVectorEnv
from tianshou.trainer import OffPolicyTrainerParams, OnPolicyTrainerParams, Trainer
from tianshou.utils.net.common import Net
from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic


@pytest.fixture(params=[False, True], ids=["dqn", "ppo"])
def trainer(request: pytest.FixtureRequest) -> Trainer:
    on_policy = request.param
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
    request.addfinalizer(collector.close)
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
    return trainer


def test_execute_epoch_returns_training_collect_stats(trainer: Trainer) -> None:
    collector = trainer.params.training_collector
    collected: list[CollectStats] = []
    collect = collector.collect

    def recording_collect(*args, **kwargs):  # type: ignore[no-untyped-def]
        stats = collect(*args, **kwargs)
        collected.append(stats)
        return stats

    with patch.object(collector, "collect", recording_collect):
        epoch_stats = trainer.execute_epoch()

    assert len(collected) == 2
    assert epoch_stats.train_collect_stat is collected[-1]


def test_trainer_respects_collector_buffer_validation(trainer: Trainer) -> None:
    collector = trainer.params.training_collector
    buffer = collector.buffer
    collector.raise_on_nan_in_buffer = False
    with patch.object(buffer, "hasnull", wraps=buffer.hasnull) as hasnull:
        trainer.execute_epoch()
        hasnull.assert_not_called()

        collector.raise_on_nan_in_buffer = True
        trainer.execute_epoch()
        assert hasnull.call_count == 2  # One check per collection.

    # PPO clears the buffer on update. Collect a row to corrupt for both algorithms.
    collector.collect(n_step=2)
    buffer.rew[0] = float("nan")
    with pytest.raises(MalformedBufferError, match="NaN"):
        trainer.execute_epoch()
