from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import REDQ, SAC, TD3, TD3BC, DiscreteSAC
from tianshou.algorithm.algorithm_base import OfflineAlgorithm, OffPolicyAlgorithm
from tianshou.algorithm.modelfree.ddpg import ContinuousDeterministicPolicy
from tianshou.algorithm.modelfree.discrete_sac import DiscreteSACPolicy
from tianshou.algorithm.modelfree.redq import REDQPolicy
from tianshou.algorithm.modelfree.sac import SACPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, PrioritizedReplayBuffer
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import (
    ContinuousActorDeterministic,
    ContinuousActorProbabilistic,
)
from tianshou.utils.net.discrete import DiscreteActor
from tianshou.utils.torch_utils import policy_within_training_step

BOX = gym.spaces.Box(-1.0, 1.0, (1,))


class _ConstantCritic(torch.nn.Module):
    """Predicts the same value for every observation and action."""

    def __init__(self, value: float | list[list[list[float]]], num_outputs: int = 1) -> None:
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(value))
        self.num_outputs = num_outputs

    def forward(self, obs: np.ndarray, act: Any = 0.0, info: Any = None) -> torch.Tensor:
        # multiplying by the action keeps the actor losses differentiable
        return (
            self.value + 0.0 * torch.as_tensor(act).sum() + torch.zeros(len(obs), self.num_outputs)
        )


def _twin_critics(num_outputs: int = 1) -> dict[str, Any]:
    return {
        "critic": _ConstantCritic(4.0, num_outputs),
        "critic_optim": AdamOptimizerFactory(),
        "critic2": _ConstantCritic(0.0, num_outputs),
        "policy_optim": AdamOptimizerFactory(),
    }


def _sac() -> OffPolicyAlgorithm | OfflineAlgorithm:
    actor = ContinuousActorProbabilistic(preprocess_net=Net(state_shape=1), action_shape=1)
    return SAC(policy=SACPolicy(actor=actor, action_space=BOX), **_twin_critics())


def _discrete_sac() -> OffPolicyAlgorithm | OfflineAlgorithm:
    actor = DiscreteActor(preprocess_net=Net(state_shape=1), action_shape=2, softmax_output=False)
    policy = DiscreteSACPolicy(actor=actor, action_space=gym.spaces.Discrete(2))
    return DiscreteSAC(policy=policy, **_twin_critics(num_outputs=2))


def _td3(algorithm_class: type[TD3] | type[TD3BC]) -> OffPolicyAlgorithm | OfflineAlgorithm:
    actor = ContinuousActorDeterministic(preprocess_net=Net(state_shape=1), action_shape=1)
    policy = ContinuousDeterministicPolicy(actor=actor, action_space=BOX)
    return algorithm_class(policy=policy, **_twin_critics())


def _redq() -> OffPolicyAlgorithm | OfflineAlgorithm:
    actor = ContinuousActorProbabilistic(preprocess_net=Net(state_shape=1), action_shape=1)
    return REDQ(
        policy=REDQPolicy(actor=actor, action_space=BOX),
        policy_optim=AdamOptimizerFactory(),
        critic=_ConstantCritic([[[4.0]], [[0.0]]]),  # (ensemble, batch, 1)
        critic_optim=AdamOptimizerFactory(),
        ensemble_size=2,
    )


@pytest.mark.parametrize(
    ("make_algorithm", "act"),
    [
        pytest.param(_sac, [0.0], id="SAC"),
        pytest.param(_discrete_sac, 0, id="DiscreteSAC"),
        pytest.param(lambda: _td3(TD3), [0.0], id="TD3"),
        pytest.param(lambda: _td3(TD3BC), [0.0], id="TD3BC"),
        pytest.param(_redq, [0.0], id="REDQ"),
    ],
)
def test_priorities_average_absolute_critic_errors(
    make_algorithm: Callable[[], OffPolicyAlgorithm | OfflineAlgorithm], act: int | list[float]
) -> None:
    buffer = PrioritizedReplayBuffer(2, alpha=1.0, beta=1.0)
    # The critics predict 4 and 0. The terminal targets 1 and -2 give errors (3, -1) and (6, 2).
    for rew in (1.0, -2.0):
        buffer.add(
            Batch(obs=[0.0], obs_next=[0.0], act=act, rew=rew, terminated=True, truncated=False)
        )
    algorithm = make_algorithm()
    with policy_within_training_step(algorithm.policy):
        algorithm.update(buffer, sample_size=0)
    # Errors of opposite sign must not cancel.
    np.testing.assert_allclose(buffer.weight[np.arange(2)], [2.0, 4.0], rtol=1e-6)
