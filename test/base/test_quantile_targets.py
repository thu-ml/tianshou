from typing import Any, cast

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import FQF, IQN, QRDQN, DiscreteCQL
from tianshou.algorithm.modelfree.fqf import FQFPolicy
from tianshou.algorithm.modelfree.iqn import IQNPolicy
from tianshou.algorithm.modelfree.qrdqn import QRDQNPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, VectorReplayBuffer, to_torch_as
from tianshou.utils.net.discrete import FractionProposalNetwork, FullQuantileFunction


class _QuantileValues(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(3, 1))

    def forward(self, obs: np.ndarray, **kwargs: Any) -> tuple[Any, None]:
        values = to_torch_as(obs, self.bias) + self.bias
        if "sample_size" in kwargs:  # IQN
            taus = values.new_tensor([0.25, 0.75]).expand(len(values), -1)
            return (values, taus), None
        if "propose_model" in kwargs:  # FQF
            fractions = kwargs.get("fractions")
            if fractions is None:
                fractions = Batch(taus=values.new_tensor([0, 0.5, 1]).expand(len(values), -1))
            return (values, fractions, None), None
        return values, None


def _make_algo(cls: type[QRDQN], target_update_freq: int = 0) -> QRDQN:
    model = _QuantileValues()
    space: gym.spaces.Discrete = gym.spaces.Discrete(3)
    optim = AdamOptimizerFactory()
    if cls is FQF:
        return FQF(
            policy=FQFPolicy(
                model=cast(FullQuantileFunction, model),
                fraction_model=FractionProposalNetwork(2, 3),
                action_space=space,
            ),
            optim=optim,
            fraction_optim=optim,
            num_fractions=2,
            gamma=1.0,
            target_update_freq=target_update_freq,
        )
    policy = (
        IQNPolicy(
            model=model,
            action_space=space,
            sample_size=2,
            online_sample_size=2,
            target_sample_size=2,
        )
        if cls is IQN
        else QRDQNPolicy(model=model, action_space=space)
    )
    return cls(
        policy=policy,
        optim=optim,
        num_quantiles=2,
        gamma=1.0,
        target_update_freq=target_update_freq,
    )


@pytest.mark.parametrize("cls", [QRDQN, IQN, FQF, DiscreteCQL])
@pytest.mark.parametrize(("target_update_freq", "first"), [(0, [-1.5, 0.5]), (5, [-3.0, -1.0])])
def test_quantile_targets(cls: type[QRDQN], target_update_freq: int, first: list[float]) -> None:
    algo = _make_algo(cls, target_update_freq)
    # On row 0 the online network prefers action 1 while the target prefers action 2.
    with torch.no_grad():
        algo.policy.model.bias[1] = 1.5
    buffer = VectorReplayBuffer(total_size=4, buffer_num=4)
    buffer.add(
        Batch(
            obs=Batch(obs=np.zeros((4, 3, 2)), mask=np.ones((4, 3), dtype=bool)),
            act=np.zeros(4, dtype=int),
            rew=[0.0, 0.0, 2.0, 1.0],
            terminated=[False, False, False, True],
            truncated=np.zeros(4, dtype=bool),
            obs_next=Batch(
                obs=[
                    [[1e8, 1e8], [-3, -1], [-2, 0]],
                    [[-np.inf, -np.inf], [0, 2], [4, 6]],
                    [[10, 11], [20, 21], [30, 31]],
                    [[-np.inf, -np.inf]] * 3,
                ],
                mask=[[False, True, True], [False, True, True], [False] * 3, [False] * 3],
            ),
        ),
    )
    batch, indices = buffer.sample(0)
    returns = algo._preprocess_batch(batch, buffer, indices).returns
    torch.testing.assert_close(returns, torch.tensor([first, [4, 6], [2, 2], [1, 1]]))


@pytest.mark.parametrize("cls", [IQN, FQF])
def test_legal_action_at_mask_fill_value(cls: type[QRDQN]) -> None:
    # A float16 mean accumulates in float32, so the legal score stays finite.
    policy = _make_algo(cls).policy.half()
    minimum = torch.finfo(torch.float16).min
    obs = Batch(obs=[[[1, 2], [minimum, minimum], [3, 4]]], mask=[[False, True, False]])
    np.testing.assert_array_equal(policy(Batch(obs=obs, info={})).act, [1])
