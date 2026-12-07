"""Offline critic targets must bootstrap through truncation and stop only at termination."""

from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import BCQ, CQL, DiscreteCRR
from tianshou.algorithm.imitation.bcq import BCQPolicy
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy
from tianshou.algorithm.modelfree.sac import SACPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch
from tianshou.utils.net.continuous import VAE, Perturbation

GAMMA = 0.5
REW = 1.0
Q_VALUE = 2.0
# A zero learning rate keeps every network fixed during the update.
FROZEN = AdamOptimizerFactory(lr=0.0)

# (terminated, truncated) -> critic target with a constant Q of 2 everywhere
CASES = [
    pytest.param(False, False, REW + GAMMA * Q_VALUE, id="running"),
    pytest.param(False, True, REW + GAMMA * Q_VALUE, id="truncated"),
    pytest.param(True, False, REW, id="terminated"),
]


class _ConstantCritic(torch.nn.Module):
    """Q(s, a) = Q_VALUE for every state and action (continuous or discrete)."""

    def __init__(self, num_actions: int | None = None) -> None:
        super().__init__()
        self.q = torch.nn.Parameter(torch.tensor(Q_VALUE))
        self.num_actions = num_actions

    def forward(self, obs: Any, act: torch.Tensor | None = None) -> torch.Tensor:
        obs = torch.as_tensor(obs, dtype=torch.float32)
        width = 1 if self.num_actions is None else self.num_actions
        return self.q.expand(len(obs), width)


class _ZeroLogits(torch.nn.Module):
    def __init__(self, width: int, pair: bool = False) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(width))
        self.pair = pair

    def forward(self, obs: Any, state: Any = None, info: Any = None) -> tuple[Any, Any]:
        obs = torch.as_tensor(obs, dtype=torch.float32)
        out = self.bias.expand(*obs.shape[:-1], len(self.bias))
        if self.pair:  # Gaussian (loc, scale)
            return (out, out.exp()), state
        return out, state


def _batch(terminated: bool, truncated: bool, act: np.ndarray) -> Batch:
    return Batch(
        obs=np.zeros((1, 1), dtype=np.float32),
        act=act,
        rew=np.array([REW]),
        terminated=np.array([terminated]),
        truncated=np.array([truncated]),
        done=np.array([terminated or truncated]),
        obs_next=np.zeros((1, 1), dtype=np.float32),
    )


@pytest.mark.parametrize(("terminated", "truncated", "target"), CASES)
def test_bcq_target_bootstraps_through_truncation(
    terminated: bool, truncated: bool, target: float
) -> None:
    decoder = torch.nn.Linear(2, 1)
    vae = VAE(
        encoder=torch.nn.Linear(2, 4), decoder=decoder, hidden_dim=4, latent_dim=1, max_action=1.0
    )
    policy = BCQPolicy(
        actor_perturbation=Perturbation(preprocess_net=_ZeroLogits(1), max_action=1.0),
        critic=_ConstantCritic(),
        vae=vae,
        action_space=gym.spaces.Box(-1.0, 1.0, (1,)),
    )
    algorithm = BCQ(
        policy=policy,
        actor_perturbation_optim=FROZEN,
        critic_optim=FROZEN,
        vae_optim=FROZEN,
        gamma=GAMMA,
    )
    stats = algorithm._update_with_batch(
        _batch(terminated, truncated, np.zeros((1, 1), dtype=np.float32))
    )
    assert stats.critic1_loss == pytest.approx((Q_VALUE - target) ** 2)
    assert stats.critic2_loss == pytest.approx((Q_VALUE - target) ** 2)


@pytest.mark.parametrize(("terminated", "truncated", "target"), CASES)
def test_cql_target_bootstraps_through_truncation(
    terminated: bool, truncated: bool, target: float
) -> None:
    policy = SACPolicy(
        actor=_ZeroLogits(1, pair=True),
        action_space=gym.spaces.Box(-1.0, 1.0, (1,)),
    )
    algorithm = CQL(
        policy=policy,
        policy_optim=FROZEN,
        critic=_ConstantCritic(),
        critic_optim=FROZEN,
        alpha=0.0,
        cql_weight=0.0,  # leave only the TD part of the critic loss
        with_lagrange=False,
        calibrated=False,
        gamma=GAMMA,
    )
    stats = algorithm._update_with_batch(
        _batch(terminated, truncated, np.zeros((1, 1), dtype=np.float32))
    )
    assert stats.critic1_loss == pytest.approx((Q_VALUE - target) ** 2)
    assert stats.critic2_loss == pytest.approx((Q_VALUE - target) ** 2)


@pytest.mark.parametrize(("terminated", "truncated", "target"), CASES)
def test_discrete_crr_target_bootstraps_through_truncation(
    terminated: bool, truncated: bool, target: float
) -> None:
    policy = DiscreteActorPolicy(actor=_ZeroLogits(2), action_space=gym.spaces.Discrete(2))
    algorithm = DiscreteCRR(
        policy=policy,
        critic=_ConstantCritic(num_actions=2),
        optim=FROZEN,
        gamma=GAMMA,
    )
    stats = algorithm._update_with_batch(_batch(terminated, truncated, np.array([0])))
    # DiscreteCRR uses 0.5 * MSE for its critic.
    assert stats.critic_loss == pytest.approx(0.5 * (Q_VALUE - target) ** 2)
