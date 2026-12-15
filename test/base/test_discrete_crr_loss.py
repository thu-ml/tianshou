import math
from typing import Literal

import gymnasium as gym
import pytest
import torch

from tianshou.algorithm import DiscreteCRR
from tianshou.algorithm.imitation.discrete_crr import DiscreteCRRTrainingStats
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, ReplayBuffer
from tianshou.utils.net.common import MLP, Net
from tianshou.utils.torch_utils import policy_within_training_step


@pytest.mark.parametrize(
    ("mode", "w0", "w1"),
    [("binary", 1.0, 0.0), ("exp", math.exp(1), math.exp(-3)), ("all", 1.0, 1.0)],
)
def test_discrete_crr_weights_each_action(
    mode: Literal["binary", "exp", "all"], w0: float, w1: float
) -> None:
    # At the same state, pi = (3/4, 1/4) and Q = (4, 0), so the advantages are 1 and -3.
    actor = Net(state_shape=1, action_shape=2)
    critic = MLP(input_dim=1, output_dim=2)
    _, logits = actor.parameters()
    _, q = critic.parameters()
    with torch.no_grad():
        logits.copy_(torch.tensor([math.log(3), 0.0]))
        q.copy_(torch.tensor([4.0, 0.0]))
    policy = DiscreteActorPolicy(actor=actor, action_space=gym.spaces.Discrete(2))
    algorithm = DiscreteCRR(
        policy=policy,
        critic=critic,
        optim=AdamOptimizerFactory(lr=0.0),
        policy_improvement_mode=mode,
        min_q_weight=0.0,
    )
    buffer = ReplayBuffer(size=2)
    for act, rew in enumerate([4.0, 0.0]):
        buffer.add(
            Batch(obs=[0.0], act=act, rew=rew, obs_next=[0.0], terminated=True, truncated=False)
        )

    with policy_within_training_step(policy):
        stats = algorithm.update(buffer, sample_size=0)

    assert isinstance(stats, DiscreteCRRTrainingStats)
    assert stats.actor_loss == pytest.approx(-(w0 * math.log(0.75) + w1 * math.log(0.25)) / 2)
    # Each log probability contributes w * (pi - one_hot(action)) / 2 to the gradient.
    grad = (0.75 * w1 - 0.25 * w0) / 2
    torch.testing.assert_close(logits.grad, torch.tensor([grad, -grad]))
    # Q matches both terminal rewards. The policy weights must not train the critic.
    torch.testing.assert_close(q.grad, torch.zeros_like(q))
