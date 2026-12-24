import math
from typing import Literal

import gymnasium as gym
import numpy as np
import pytest
import torch

from test.base.test_ddpg_targets import _InfoActor
from tianshou.algorithm import TD3, TD3BC
from tianshou.algorithm.modelfree.ddpg import ContinuousDeterministicPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch
from tianshou.utils.net.common import Net


@pytest.mark.parametrize("algorithm_class", [TD3, TD3BC])
@pytest.mark.parametrize(
    ("action_scaling", "action_bound_method", "low", "high"),
    [
        (True, "clip", [-1, -1], [1, 1]),
        (True, None, [-1, -1], [1, 1]),
        (True, "tanh", [-math.inf, -math.inf], [math.inf, math.inf]),
        (False, "clip", [-1, -0.75], [0.75, 1]),
        (False, None, [-1.25, -0.75], [0.75, 1.125]),
        (False, "tanh", [-math.inf, math.atanh(-0.75)], [math.atanh(0.75), math.inf]),
    ],
)
def test_smoothed_target_action_is_clipped_to_valid_raw_actions(
    algorithm_class: type[TD3],
    action_scaling: bool,
    action_bound_method: Literal["clip", "tanh"] | None,
    low: list[float],
    high: list[float],
) -> None:
    # more than one axis, different bounds per dimension, non-native byte order
    action_space = gym.spaces.Box(
        np.array([[-1.25], [-0.75]], dtype=">f4"),
        np.array([[0.75], [1.125]], dtype=">f4"),
        dtype=np.dtype(">f4"),  # type: ignore[arg-type]
    )
    algorithm = algorithm_class(
        policy=ContinuousDeterministicPolicy(
            actor=_InfoActor(preprocess_net=Net(state_shape=(1,)), action_shape=(2, 1)),
            action_space=action_space,
            action_scaling=action_scaling,
            action_bound_method=action_bound_method,
        ),
        policy_optim=AdamOptimizerFactory(lr=1e-3),
        critic=torch.nn.Linear(1, 1),
        critic_optim=AdamOptimizerFactory(lr=1e-3),
        policy_noise=0.5,
        noise_clip=0.4,
    )
    actions = torch.tensor([[0.75, 0.0], [-1.0, 1.0], [0.0, -0.75], [1.25, -1.25], [-1.25, 1.25]])
    batch = Batch(obs=torch.zeros(5, 1), info={"action": actions.clone()})

    torch.manual_seed(0)
    actual = algorithm._target_q_compute_action(batch).act

    # TD3 paper, Appendix D: clip(actor_target(s') + clip(noise, -c, c), low, high)
    torch.manual_seed(0)
    noise = (0.5 * torch.randn(actions.shape)).clamp(-0.4, 0.4)
    expected = (actions + noise).clamp(actions.new_tensor(low), actions.new_tensor(high))
    torch.testing.assert_close(actual, expected)
    # smoothing must not modify the tensor returned by the actor
    torch.testing.assert_close(batch.info.action, actions)


@pytest.mark.parametrize("algorithm_class", [TD3, TD3BC])
def test_target_action_is_finite_for_action_space_outside_of_tanh_range(
    algorithm_class: type[TD3],
) -> None:
    algorithm = algorithm_class(
        policy=ContinuousDeterministicPolicy(
            actor=_InfoActor(preprocess_net=Net(state_shape=(1,)), action_shape=(2,)),
            action_space=gym.spaces.Box(np.array([1.0, -3.0]), np.array([3.0, -1.0])),
            action_scaling=False,
            action_bound_method="tanh",
        ),
        policy_optim=AdamOptimizerFactory(lr=1e-3),
        critic=torch.nn.Linear(1, 1),
        critic_optim=AdamOptimizerFactory(lr=1e-3),
    )
    batch = Batch(obs=torch.zeros(1, 1), info={"action": torch.zeros(1, 2)})
    actual = algorithm._target_q_compute_action(batch).act
    assert torch.as_tensor(actual).isfinite().all()
