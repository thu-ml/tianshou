from typing import Any

import gymnasium as gym
import numpy as np
import torch

from tianshou.algorithm import DDPG
from tianshou.algorithm.modelfree.ddpg import ContinuousDeterministicPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, ReplayBuffer
from tianshou.data.types import TObs
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousActorDeterministic, ContinuousCritic


class _InfoActor(ContinuousActorDeterministic):
    def forward(self, obs: TObs, state: Any = None, info: Any = None) -> tuple[torch.Tensor, Any]:
        return torch.as_tensor(info["action"], dtype=torch.float32), state


def test_target_q_preserves_info_for_sampled_next_observations() -> None:
    actor = _InfoActor(preprocess_net=Net(state_shape=(1,)), action_shape=(1,))
    policy = ContinuousDeterministicPolicy(actor=actor, action_space=gym.spaces.Box(-1, 1, (1,)))
    critic = ContinuousCritic(preprocess_net=Net(state_shape=(1,), action_shape=(1,), concat=True))
    algorithm = DDPG(
        policy=policy,
        policy_optim=AdamOptimizerFactory(lr=1e-3),
        critic=critic,
        critic_optim=AdamOptimizerFactory(lr=1e-3),
    )
    buffer = ReplayBuffer(4)
    for obs, action in [(0.0, 0.25), (1.0, -0.5)]:
        buffer.add(
            Batch(
                obs=np.array([obs]),
                act=np.zeros(1),
                rew=0.0,
                terminated=False,
                truncated=False,
                obs_next=np.array([obs + 1]),
                info={"action": np.array([action])},
            ),
        )

    indices = np.array([1, 0])
    expected = algorithm.critic_old(buffer[indices].obs_next, torch.tensor([[-0.5], [0.25]]))
    torch.testing.assert_close(algorithm._target_q(buffer, indices), expected)
