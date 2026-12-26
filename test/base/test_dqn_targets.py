from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import DQN
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.optim import TorchOptimizerFactory
from tianshou.data import Batch, VectorReplayBuffer, to_torch_as


class _ActionValues(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(3))

    def forward(
        self, obs: np.ndarray, state: Any = None, info: Any = None
    ) -> tuple[torch.Tensor, Any]:
        return to_torch_as(obs, self.bias) + self.bias, state


def _make_dqn(**kwargs: Any) -> DQN:
    policy = DiscreteQLearningPolicy(model=_ActionValues(), action_space=gym.spaces.Discrete(3))
    return DQN(policy=policy, optim=TorchOptimizerFactory(torch.optim.SGD, lr=1.0), **kwargs)


def test_resume_preserves_target_update_schedule(tmp_path: Path) -> None:
    def step(algo: DQN, reward: float) -> torch.Tensor:
        obs = np.zeros((1, 3))
        algo._update_with_batch(
            Batch(obs=obs, act=np.array([0]), returns=torch.tensor([reward]), info={})
        )
        assert algo.model_old is not None
        return algo.model_old(obs)[0]

    original = _make_dqn(target_update_freq=3)
    step(original, 1.0)
    # Nest the algorithm so the state dict keys have a prefix.
    path = tmp_path / "checkpoint.pt"
    torch.save(torch.nn.ModuleList([original]).state_dict(), path)
    resumed = _make_dqn(target_update_freq=3)
    torch.nn.ModuleList([resumed]).load_state_dict(torch.load(path, weights_only=True))

    # The next two updates keep the lagged weights. Only the third synchronizes.
    for reward in (3.0, 6.0, 10.0):
        torch.testing.assert_close(step(resumed, reward), step(original, reward))


def test_target_update_step_backward_compatibility() -> None:
    key = DQN._STATE_DICT_KEY_TARGET_UPDATE_STEP
    assert key not in _make_dqn().state_dict()
    legacy = _make_dqn(target_update_freq=3).state_dict()
    del legacy[key]
    restored = _make_dqn(target_update_freq=3)
    restored.load_state_dict(legacy, strict=True)
    assert restored._iter == 0
    # Loading weights alone into an active run shouldn't reset its schedule.
    restored._periodically_update_lagged_network_weights()
    restored.load_state_dict({}, strict=False)
    assert restored._iter == 1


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
