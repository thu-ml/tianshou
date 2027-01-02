from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import DQN
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.modelfree.reinforce import SimpleLossTrainingStats
from tianshou.algorithm.optim import TorchOptimizerFactory
from tianshou.data import (
    Batch,
    PrioritizedVectorReplayBuffer,
    VectorReplayBuffer,
    to_torch_as,
)
from tianshou.data.types import PrioBatchProtocol, RolloutBatchProtocol
from tianshou.utils.torch_utils import policy_within_training_step


class _ActionValues(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(3))

    def forward(
        self, obs: np.ndarray, state: Any = None, info: Any = None
    ) -> tuple[torch.Tensor, Any]:
        return to_torch_as(obs, self.bias) + self.bias, state


def _make_dqn(algo_class: type[DQN] = DQN, **kwargs: Any) -> DQN:
    policy = DiscreteQLearningPolicy(model=_ActionValues(), action_space=gym.spaces.Discrete(3))
    return algo_class(policy=policy, optim=TorchOptimizerFactory(torch.optim.SGD, lr=1.0), **kwargs)


class _InPlacePriorityDQN(DQN):
    """Writes its TD errors into the tensor that held the sampled weights."""

    def _update_with_batch(self, batch: RolloutBatchProtocol) -> SimpleLossTrainingStats:
        storage = batch.weight
        stats = super()._update_with_batch(batch)
        batch.weight = storage.copy_(batch.weight.detach())
        return stats


@pytest.mark.parametrize(
    ("is_double", "target_update_freq", "expected"),
    [(False, 0, -0.5), (True, 0, -0.5), (False, 5, -1.0), (True, 5, -2.0)],
)
def test_target_q_respects_next_action_mask(
    is_double: bool, target_update_freq: int, expected: float
) -> None:
    algo = _make_dqn(is_double=is_double, target_update_freq=target_update_freq, gamma=1.0)
    # On the first row, the target prefers action 2 and the online model prefers action 1.
    with torch.no_grad():
        algo.policy.model.bias[1] = 1.5
    buffer = VectorReplayBuffer(total_size=4, buffer_num=4)
    buffer.add(
        Batch(
            obs=Batch(obs=np.zeros((4, 3)), mask=np.ones((4, 3), dtype=bool)),
            act=np.zeros(4, dtype=int),
            rew=[0.0, 0.0, 0.0, 1.0],
            terminated=[False, False, False, True],
            truncated=np.zeros(4, dtype=bool),
            obs_next=Batch(
                obs=[[1e8, -2, -1], [-np.inf, 1, 5], [0, 0, 4], [-np.inf] * 3],
                mask=[[False, True, True], [False, True, True], [True] * 3, [False] * 3],
            ),
        ),
    )
    batch, indices = buffer.sample(0)
    # Exercise float32 rounding separately from the rows containing -inf.
    assert algo._target_q(buffer, indices[:1]).item() == expected
    returns = algo._preprocess_batch(batch, buffer, indices).returns
    torch.testing.assert_close(returns.flatten(), torch.tensor([expected, 5.0, 4.0, 1.0]))


@pytest.mark.parametrize(
    ("huber_loss_delta", "expected_grad"),
    [(None, [-1.0, 1.0, 0.0]), (3.0, [-0.5, 0.25, 0.0])],
)
def test_loss_applies_importance_weights(
    huber_loss_delta: float | None, expected_grad: list[float]
) -> None:
    algo = _make_dqn(huber_loss_delta=huber_loss_delta)
    td_error = torch.tensor([1.5, -6.0, 9.0])
    batch = Batch(
        obs=np.ones((3, 3)),
        act=np.arange(3),
        returns=1.0 + td_error,
        weight=torch.tensor([1.0, 0.25, 0.0]),
        info={},
    )
    algo._update_with_batch(batch)
    torch.testing.assert_close(algo.policy.model.bias.grad, torch.tensor(expected_grad))
    torch.testing.assert_close(batch.weight, td_error)


def _prioritized_terminal_rows() -> PrioritizedVectorReplayBuffer:
    """One terminal row per worker: actions 0 and 1, rewards 2 and -3, priorities 1 and 4."""
    buffer = PrioritizedVectorReplayBuffer(
        total_size=2, buffer_num=2, alpha=1.0, beta=1.0, weight_norm=False, random_seed=42
    )
    buffer.add(
        Batch(
            obs=np.zeros((2, 3)),
            act=[0, 1],
            rew=[2.0, -3.0],
            terminated=[True, True],
            truncated=[False, False],
            obs_next=np.zeros((2, 3)),
        ),
        buffer_ids=[0, 1],
    )
    buffer.update_weight(np.arange(2), np.array([1.0, 4.0]))
    return buffer


@pytest.mark.parametrize(
    ("sample_size", "expected_grad", "expected_priorities"),
    [
        # A full-buffer update uses each row once with unit loss weight.
        (0, [-2.0, 3.0, 0.0], [2.0, 3.0]),
        (None, [-2.0, 3.0, 0.0], [2.0, 3.0]),
        # A sampled update keeps the importance weight; this seed draws row 1 twice.
        (2, [0.0, 1.5, 0.0], [1.0, 3.0]),
    ],
)
@pytest.mark.parametrize("algo_class", [DQN, _InPlacePriorityDQN])
def test_prioritized_full_buffer_update_uses_unit_loss_weights(
    sample_size: int | None,
    expected_grad: list[float],
    expected_priorities: list[float],
    algo_class: type[DQN],
) -> None:
    algo = _make_dqn(algo_class)
    buffer = _prioritized_terminal_rows()
    np.testing.assert_allclose(buffer.sample(0)[0].weight, [1.0, 0.25])
    with policy_within_training_step(algo.policy):
        algo.update(buffer, sample_size=sample_size)
    torch.testing.assert_close(algo.policy.model.bias.grad, torch.tensor(expected_grad))
    np.testing.assert_allclose(buffer.weight[np.arange(2)], expected_priorities, rtol=1e-5)


def test_full_buffer_update_accepts_bfloat16_tensor_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algo = _make_dqn()
    buffer = _prioritized_terminal_rows()
    sample = buffer.sample

    def bfloat16_sample(batch_size: int | None) -> tuple[PrioBatchProtocol, np.ndarray]:
        batch, indices = sample(batch_size)
        batch.weight = torch.as_tensor(batch.weight, dtype=torch.bfloat16)
        return batch, indices

    monkeypatch.setattr(buffer, "sample", bfloat16_sample)
    with policy_within_training_step(algo.policy):
        algo.update(buffer, sample_size=0)
    torch.testing.assert_close(algo.policy.model.bias.grad, torch.tensor([-2.0, 3.0, 0.0]))
