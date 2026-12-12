from typing import Any, cast

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import BDQN
from tianshou.algorithm.modelfree.bdqn import BDQNPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import (
    Batch,
    PrioritizedReplayBuffer,
    ReplayBuffer,
    VectorReplayBuffer,
    to_torch_as,
)
from tianshou.utils.net.common import BranchingNet
from tianshou.utils.torch_utils import policy_within_training_step


class _BranchingQ(torch.nn.Module):
    num_branches = 2
    action_per_branch = 2

    def __init__(self) -> None:
        super().__init__()
        self.offsets = torch.nn.Parameter(torch.tensor([[2.0, 0.0], [0.0, 6.0]]))

    def forward(
        self, obs: np.ndarray, state: Any = None, info: Any = None
    ) -> tuple[torch.Tensor, Any]:
        return to_torch_as(obs, self.offsets) + self.offsets, state


def _policy(model: _BranchingQ) -> BDQNPolicy:
    return BDQNPolicy(
        model=cast(BranchingNet, model), action_space=gym.spaces.MultiDiscrete([2, 2])
    )


@pytest.mark.parametrize(
    ("ignore_obs_next", "targets"),
    [
        (False, [4.0, 7.0, 1.0, 9.0]),
        (True, [4.0, 1.0, 1.0, 1.0]),
        (False, [4.0]),
    ],
)
def test_bdqn_targets(ignore_obs_next: bool, targets: list[float]) -> None:
    buffer = PrioritizedReplayBuffer(4, alpha=0.6, beta=0.4, ignore_obs_next=ignore_obs_next)
    # The greedy branch values average to obs_next + 4.
    for i, obs_next in enumerate([2, 8, 10, 12][: len(targets)]):
        buffer.add(
            Batch(
                obs=[[2 * i]],
                obs_next=[[obs_next]],
                act=[0, 1],
                rew=1.0,
                terminated=i == 2,
                truncated=i == 1,
            )
        )
    policy = _policy(_BranchingQ())
    algorithm = BDQN(policy=policy, optim=AdamOptimizerFactory(), gamma=0.5)
    batch, indices = buffer.sample(0)
    returns = algorithm._preprocess_batch(batch, buffer, indices).returns
    expected = torch.tensor(targets)[:, None, None].expand(-1, 2, 2)
    torch.testing.assert_close(returns, expected)

    # Write one priority per transition, even for a single multi-branch sample.
    with policy_within_training_step(policy):
        algorithm.update(buffer, sample_size=0)


@pytest.mark.parametrize(
    ("is_double", "target_update_freq", "expected"),
    [(False, 0, 3.0), (True, 0, 3.0), (False, 5, 1.0), (True, 5, -2.0)],
)
def test_bdqn_masked_targets(is_double: bool, target_update_freq: int, expected: float) -> None:
    model = _BranchingQ()
    algorithm = BDQN(
        policy=_policy(model),
        optim=AdamOptimizerFactory(),
        gamma=1.0,
        target_update_freq=target_update_freq,
        is_double=is_double,
    )
    # On the second branch the online values are [10, 6] and the target values are [0, 6].
    with torch.no_grad():
        model.offsets[1, 0] = 10.0
    buffer = VectorReplayBuffer(total_size=2, buffer_num=2)
    buffer.add(
        Batch(
            obs=Batch(obs=np.zeros((2, 2, 2)), mask=np.ones((2, 2, 2), dtype=bool)),
            act=[[0, 1], [0, 1]],
            rew=[0.0, 0.0],
            terminated=[False, False],
            truncated=[False, False],
            obs_next=Batch(
                obs=[[[100, -4], [0, 0]], [[-np.inf, -np.inf], [100, 2]]],
                mask=[[[False, True], [True, True]], [[False, False], [False, True]]],
            ),
        ),
    )
    batch, indices = buffer.sample(0)
    returns = algorithm._preprocess_batch(batch, buffer, indices).returns
    # The fully masked branch in the second row contributes zero alongside the legal 8.
    torch.testing.assert_close(returns[:, 0, 0], torch.tensor([expected, 4.0]))


def test_bdqn_masked_actions_and_update() -> None:
    model = _BranchingQ()
    policy = _policy(model)
    policy.set_eps_training(1.0)
    algorithm = BDQN(policy=policy, optim=AdamOptimizerFactory())
    batch = Batch(
        obs=Batch(
            obs=[[[100, 1], [1, -np.inf]], [[0, -np.inf], [100, -4]]],
            mask=[[[False, True], [True, False]], [[True, False], [False, True]]],
        ),
        info={},
        act=[[1, 0], [0, 1]],
        returns=torch.zeros(2, 2, 2),
    )
    np.testing.assert_array_equal(policy(batch).act, batch.act)
    with policy_within_training_step(policy):
        np.testing.assert_array_equal(policy.add_exploration_noise(1 - batch.act, batch), batch.act)
        algorithm._update_with_batch(batch)
    torch.testing.assert_close(model.offsets.grad, torch.tensor([[1.0, 0.5], [0.5, 1.0]]))
    torch.testing.assert_close(batch.weight, torch.tensor([2.0, 4.0]))


def test_bdqn_priorities_sum_absolute_branch_errors() -> None:
    buffer = PrioritizedReplayBuffer(2, alpha=1.0, beta=1.0)
    # Terminal transitions with target 4. The chosen branch values are (2, 6) and (3, 1),
    # so the branch TD errors are (2, -2) and (1, 3).
    for obs, act in [(0, [0, 1]), (1, [0, 0])]:
        buffer.add(
            Batch(
                obs=[[obs]],
                obs_next=[[obs]],
                act=act,
                rew=4.0,
                terminated=True,
                truncated=False,
            )
        )
    policy = _policy(_BranchingQ())
    algorithm = BDQN(policy=policy, optim=AdamOptimizerFactory(lr=0.0))
    with policy_within_training_step(policy):
        algorithm.update(buffer, sample_size=0)
    # Errors of opposite sign in different branches must not cancel.
    np.testing.assert_allclose([buffer.weight[0], buffer.weight[1]], [4.0, 4.0])


def test_bdqn_legal_action_at_mask_fill_value() -> None:
    policy = _policy(_BranchingQ())
    obs = Batch(
        obs=[[[100, torch.finfo(torch.float32).min], [100, -np.inf]]],
        mask=[[[0, 1], [0, 1]]],
    )
    np.testing.assert_array_equal(policy(Batch(obs=obs, info={})).act, [[1, 1]])


def _two_step_buffer(ignore_obs_next: bool) -> ReplayBuffer:
    buffer = ReplayBuffer(2, ignore_obs_next=ignore_obs_next)
    # Row 0 has a stored successor with greedy next Q 6; row 1 is terminal.
    for i, terminated in enumerate([False, True]):
        buffer.add(
            Batch(
                obs=[[2 * i]],
                obs_next=[[2]],
                act=[0, 1],
                rew=1.0,
                terminated=terminated,
                truncated=False,
            )
        )
    return buffer


def test_bdqn_targets_with_tensor_backed_buffer() -> None:
    buffer = _two_step_buffer(ignore_obs_next=False)
    batch = buffer[:]
    batch.to_torch_()
    buffer.set_batch(batch)
    policy = _policy(_BranchingQ())
    algorithm = BDQN(policy=policy, optim=AdamOptimizerFactory(), gamma=0.5)
    batch, indices = buffer.sample(0)
    returns = algorithm._preprocess_batch(batch, buffer, indices).returns
    torch.testing.assert_close(returns[:, 0, 0], torch.tensor([4.0, 1.0]))
    with policy_within_training_step(policy):
        algorithm.update(buffer, sample_size=0)


class _NoSuccessorBDQN(BDQN):
    @staticmethod
    def value_mask(buffer: ReplayBuffer, indices: np.ndarray) -> np.ndarray:
        return np.zeros(len(indices), dtype=bool)


@pytest.mark.parametrize("ignore_obs_next", [False, True])
def test_bdqn_targets_respect_value_mask_override(ignore_obs_next: bool) -> None:
    buffer = _two_step_buffer(ignore_obs_next)
    algorithm = _NoSuccessorBDQN(
        policy=_policy(_BranchingQ()), optim=AdamOptimizerFactory(), gamma=0.5
    )
    batch, indices = buffer.sample(0)
    returns = algorithm._preprocess_batch(batch, buffer, indices).returns
    # Without the override, row 0 would bootstrap to 1 + 0.5 * 6 = 4.
    torch.testing.assert_close(returns[:, 0, 0], torch.tensor([1.0, 1.0]))
