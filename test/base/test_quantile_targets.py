from typing import Any, cast

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import FQF, IQN, QRDQN
from tianshou.algorithm.modelfree.fqf import FQFPolicy
from tianshou.algorithm.modelfree.iqn import IQNPolicy
from tianshou.algorithm.modelfree.qrdqn import QRDQNPolicy
from tianshou.algorithm.optim import TorchOptimizerFactory
from tianshou.data import Batch, VectorReplayBuffer, to_torch_as
from tianshou.utils.net.discrete import FractionProposalNetwork, FullQuantileFunction


class _QRDQNValues(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(3, 2))

    def forward(
        self, obs: np.ndarray, state: Any = None, info: Any = None
    ) -> tuple[torch.Tensor, Any]:
        values = to_torch_as(obs, self.bias).unsqueeze(-1).expand(-1, -1, 2) + self.bias
        return values, state


class _IQNValues(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(3, 1))

    def forward(
        self,
        obs: np.ndarray,
        sample_size: int = 2,
        state: Any = None,
        info: Any = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], Any]:
        values = to_torch_as(obs, self.bias).unsqueeze(-1).expand(-1, -1, sample_size) + self.bias
        taus = torch.linspace(0.25, 0.75, sample_size, device=values.device).repeat(len(values), 1)
        return (values, taus), state


class _FQFValues(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(3, 1))

    def forward(
        self,
        obs: np.ndarray,
        propose_model: FractionProposalNetwork,
        fractions: Batch | None = None,
        state: Any = None,
        info: Any = None,
    ) -> tuple[tuple[torch.Tensor, Batch, torch.Tensor], Any]:
        values = to_torch_as(obs, self.bias).unsqueeze(-1).expand(-1, -1, 2) + self.bias
        if fractions is None:
            taus = torch.tensor([[0.0, 0.5, 1.0]], device=values.device).expand(len(values), -1)
            tau_hats = torch.tensor([[0.25, 0.75]], device=values.device).expand(len(values), -1)
            entropies = torch.zeros(len(values), device=values.device)
            fractions = Batch(taus=taus, tau_hats=tau_hats, entropies=entropies)
        return (values, fractions, values), state


def _make_quantile_algo(algo_name: str, target_update_freq: int) -> QRDQN:
    optim = TorchOptimizerFactory(torch.optim.SGD, lr=1.0)
    action_space = gym.spaces.Discrete(3)
    if algo_name == "qrdqn":
        policy = QRDQNPolicy(model=_QRDQNValues(), action_space=action_space)
        return QRDQN(
            policy=policy,
            optim=optim,
            gamma=1.0,
            num_quantiles=2,
            target_update_freq=target_update_freq,
        )
    if algo_name == "iqn":
        iqn_policy = IQNPolicy(
            model=_IQNValues(),
            action_space=action_space,
            sample_size=2,
            online_sample_size=2,
            target_sample_size=2,
        )
        return IQN(
            policy=iqn_policy,
            optim=optim,
            gamma=1.0,
            num_quantiles=2,
            target_update_freq=target_update_freq,
        )
    fraction_model = FractionProposalNetwork(2, 3)
    fqf_policy = FQFPolicy(
        model=cast(FullQuantileFunction, _FQFValues()),
        fraction_model=fraction_model,
        action_space=action_space,
    )
    return FQF(
        policy=fqf_policy,
        optim=optim,
        fraction_optim=optim,
        gamma=1.0,
        num_fractions=2,
        target_update_freq=target_update_freq,
    )


@pytest.mark.parametrize("algo_name", ["qrdqn", "iqn", "fqf"])
@pytest.mark.parametrize(
    ("target_update_freq", "expected"),
    [(0, -0.5), (5, -2.0)],
)
def test_quantile_target_q_respects_next_action_mask(
    algo_name: str, target_update_freq: int, expected: float
) -> None:
    algo = _make_quantile_algo(algo_name, target_update_freq)
    # On row 0, the target model prefers action 2 (-1.0) while the online model prefers action 1 (-0.5).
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
                obs=[[1e8, -2, -1], [-np.inf, 1, 5], [10, 20, 30], [-np.inf] * 3],
                mask=[[False, True, True], [False, True, True], [False] * 3, [False] * 3],
            ),
        ),
    )
    batch, indices = buffer.sample(0)
    target_q = algo._target_q(buffer, indices)
    expected_q = torch.tensor([[expected], [5.0], [0.0], [0.0]]).expand(-1, 2)
    torch.testing.assert_close(target_q, expected_q)
    returns = algo._preprocess_batch(batch, buffer, indices).returns
    expected_returns = torch.tensor([[expected], [5.0], [0.0], [1.0]]).expand(-1, 2)
    torch.testing.assert_close(returns, expected_returns)
