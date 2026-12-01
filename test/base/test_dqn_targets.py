import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import DQN
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.optim import TorchOptimizerFactory
from tianshou.data import Batch, ReplayBuffer


class _TableQ(torch.nn.Module):
    """State-independent Q-values, one learnable parameter per action."""

    def __init__(self, q: list[float]) -> None:
        super().__init__()
        self.q = torch.nn.Parameter(torch.tensor(q, dtype=torch.float32))

    def forward(self, obs, state=None, info=None):  # type: ignore[no-untyped-def]
        return self.q.expand(len(obs), -1), state


def _make_dqn(q: list[float], **kwargs) -> DQN:  # type: ignore[no-untyped-def]
    policy = DiscreteQLearningPolicy(model=_TableQ(q), action_space=gym.spaces.Discrete(len(q)))
    return DQN(policy=policy, optim=TorchOptimizerFactory(torch.optim.SGD, lr=1.0), **kwargs)


@pytest.mark.parametrize("is_double", [True, False])
@pytest.mark.parametrize("target_update_freq", [0, 5])
def test_target_q_respects_next_action_mask(is_double: bool, target_update_freq: int) -> None:
    algo = _make_dqn([100.0, 1.0], is_double=is_double, target_update_freq=target_update_freq)
    buf = ReplayBuffer(4)
    buf.add(
        Batch(
            obs=Batch(obs=np.zeros(1), mask=np.array([True, True])),
            act=0,
            rew=0.0,
            terminated=False,
            truncated=False,
            obs_next=Batch(obs=np.zeros(1), mask=np.array([False, True])),
            info={},
        ),
    )
    # action 0 is infeasible in s', so the target must use Q(s', 1) = 1
    assert algo._target_q(buf, np.array([0])).item() == pytest.approx(1.0)


@pytest.mark.parametrize("huber_loss_delta", [None, 10.0])
def test_loss_applies_importance_weights(huber_loss_delta: float | None) -> None:
    algo = _make_dqn([0.0, 0.0], huber_loss_delta=huber_loss_delta)
    updated_q0 = []
    for weight in ([1.0, 1.0], [1.0, 0.0]):
        algo.policy.model.q.data.zero_()
        batch = Batch(
            obs=np.zeros((2, 1)),
            act=np.array([0, 0]),
            returns=np.array([1.0, 2.0]),
            weight=torch.tensor(weight),
            info=[{}, {}],
        )
        algo._update_with_batch(batch)  # type: ignore[arg-type]
        updated_q0.append(algo.policy.model.q[0].item())
    # Zero weight on the second sample removes its gradient contribution.
    # With delta large enough the Huber loss is quadratic, i.e. half the squared error.
    scale = 1.0 if huber_loss_delta is None else 0.5
    assert updated_q0 == pytest.approx([3.0 * scale, 1.0 * scale])
