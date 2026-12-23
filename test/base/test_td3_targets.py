from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import TD3, TD3BC
from tianshou.algorithm.modelfree.ddpg import ContinuousDeterministicPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousActorDeterministic


@pytest.mark.parametrize("algorithm_class", [TD3, TD3BC])
@pytest.mark.parametrize(
    ("action_scaling", "action_bound_method"), [(True, "clip"), (False, None), (True, "tanh")]
)
def test_smoothed_target_action_is_clipped_to_valid_range(
    algorithm_class: type[TD3], action_scaling: bool, action_bound_method: Any
) -> None:
    # different, asymmetric bounds per dimension, in a space with more than one axis
    low = np.array([[-0.9], [-0.3]], dtype=np.float32)
    high = np.array([[0.5], [0.8]], dtype=np.float32)
    actor = ContinuousActorDeterministic(
        preprocess_net=Net(state_shape=(1,)), action_shape=(2, 1), max_action=1.0
    )
    with torch.no_grad():
        for param in actor.parameters():
            param.fill_(1.0 if param.ndim == 2 else 0.0)
    algorithm = algorithm_class(
        policy=ContinuousDeterministicPolicy(
            actor=actor,
            action_space=gym.spaces.Box(low, high),
            action_scaling=action_scaling,
            action_bound_method=action_bound_method,
        ),
        policy_optim=AdamOptimizerFactory(lr=1e-3),
        critic=torch.nn.Linear(1, 1),
        critic_optim=AdamOptimizerFactory(lr=1e-3),
    )
    obs = np.linspace(-2, 2, 256, dtype=np.float32).reshape(-1, 1)

    torch.manual_seed(0)
    with torch.no_grad():
        act = algorithm._target_q_compute_action(Batch(obs=obs, info={})).act

    # TD3 paper, Appendix D: clip(actor_target(s') + clip(noise, -c, c), low, high)
    torch.manual_seed(0)
    noise = (torch.randn(256, 2) * 0.2).clamp(-0.5, 0.5)
    unclipped = torch.tanh(torch.as_tensor(obs)) + noise
    if action_bound_method == "tanh":
        expected = unclipped  # the policy maps any raw action to a valid one
    elif action_scaling:
        expected = unclipped.clamp(-1.0, 1.0)
    else:
        expected = unclipped.clamp(torch.as_tensor(low).flatten(), torch.as_tensor(high).flatten())
    torch.testing.assert_close(act, expected)
