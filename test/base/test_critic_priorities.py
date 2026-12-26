from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import REDQ, SAC, TD3, TD3BC, DiscreteSAC
from tianshou.algorithm.algorithm_base import OffPolicyAlgorithm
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

    def __init__(self, value: torch.Tensor, num_outputs: int = 1) -> None:
        super().__init__()
        self.value = torch.nn.Parameter(value.clone())
        self.num_outputs = num_outputs

    def forward(self, obs: np.ndarray, act: Any = None, info: Any = None) -> torch.Tensor:
        return self.value + self.value.new_zeros(len(obs), self.num_outputs)


def _twin_critics(values: torch.Tensor, num_outputs: int = 1) -> dict[str, Any]:
    return {
        "critic": _ConstantCritic(values[0], num_outputs),
        "critic_optim": AdamOptimizerFactory(),
        "critic2": _ConstantCritic(values[1], num_outputs),
        "policy_optim": AdamOptimizerFactory(),
    }


def _sac(values: torch.Tensor) -> SAC:
    actor = ContinuousActorProbabilistic(preprocess_net=Net(state_shape=1), action_shape=1)
    return SAC(policy=SACPolicy(actor=actor, action_space=BOX), **_twin_critics(values))


def _discrete_sac(values: torch.Tensor) -> DiscreteSAC:
    actor = DiscreteActor(preprocess_net=Net(state_shape=1), action_shape=2, softmax_output=False)
    policy = DiscreteSACPolicy(actor=actor, action_space=gym.spaces.Discrete(2))
    return DiscreteSAC(policy=policy, **_twin_critics(values, num_outputs=2))


def _td3(values: torch.Tensor, cls: type[TD3] = TD3) -> TD3:
    actor = ContinuousActorDeterministic(preprocess_net=Net(state_shape=1), action_shape=1)
    policy = ContinuousDeterministicPolicy(actor=actor, action_space=BOX)
    return cls(policy=policy, **_twin_critics(values))


def _td3_bc(values: torch.Tensor) -> TD3:
    return _td3(values, TD3BC)


def _redq(values: torch.Tensor) -> REDQ:
    actor = ContinuousActorProbabilistic(preprocess_net=Net(state_shape=1), action_shape=1)
    return REDQ(
        policy=REDQPolicy(actor=actor, action_space=BOX),
        policy_optim=AdamOptimizerFactory(),
        critic=_ConstantCritic(values.reshape(2, 1, 1)),  # (ensemble, batch, 1)
        critic_optim=AdamOptimizerFactory(),
        ensemble_size=2,
    )


def _update(algorithm: OffPolicyAlgorithm, rewards: tuple[float, float]) -> PrioritizedReplayBuffer:
    """Update on two terminal transitions, whose targets are the rewards."""
    buffer = PrioritizedReplayBuffer(2, alpha=1.0, beta=1.0)
    act = 0 if isinstance(algorithm.policy.action_space, gym.spaces.Discrete) else [0.0]
    for rew in rewards:
        buffer.add(
            Batch(obs=[0.0], obs_next=[0.0], act=act, rew=rew, terminated=True, truncated=False)
        )
    with policy_within_training_step(algorithm.policy):
        algorithm.update(buffer, sample_size=0)
    return buffer


@pytest.mark.parametrize("make_algorithm", [_sac, _discrete_sac, _td3, _td3_bc, _redq])
def test_priorities_average_absolute_critic_errors(
    make_algorithm: Callable[[torch.Tensor], OffPolicyAlgorithm],
) -> None:
    # The critics predict 4 and 0. The targets 1 and -2 give errors (3, -1) and (6, 2).
    buffer = _update(make_algorithm(torch.tensor([4.0, 0.0])), rewards=(1.0, -2.0))
    # Errors of opposite sign must not cancel.
    np.testing.assert_allclose(buffer.weight[np.arange(2)], [2.0, 4.0], rtol=1e-6)


@pytest.mark.parametrize("make_algorithm", [_td3, _td3_bc])
def test_large_float16_errors_keep_the_buffer_sampleable(
    make_algorithm: Callable[[torch.Tensor], TD3], monkeypatch: pytest.MonkeyPatch
) -> None:
    algorithm = make_algorithm(torch.tensor([40000.0, -40000.0]))
    minimize = algorithm._minimize_critic_squared_loss

    def half_td(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        td, loss = minimize(*args)
        return td.half(), loss

    # The magnitudes fit into float16, but their sum does not.
    monkeypatch.setattr(algorithm, "_minimize_critic_squared_loss", half_td)
    buffer = _update(algorithm, rewards=(0.0, 0.0))
    np.testing.assert_allclose(buffer.weight[np.arange(2)], [40000.0, 40000.0])
    assert len(buffer.sample(2)[0]) == 2


def test_priorities_do_not_depend_on_the_order_of_the_critics() -> None:
    # Half of the smallest float16 number rounds to zero.
    td1, td2 = torch.tensor([[2**-24, 0.0], [0.0, -(2**-24)]], dtype=torch.float16)
    priorities = TD3._mean_absolute_error(td1, td2)
    assert priorities[0] == priorities[1]
