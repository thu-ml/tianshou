from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import BCQ
from tianshou.algorithm.imitation.bcq import BCQPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch
from tianshou.utils.net.continuous import VAE, Perturbation


class _ConstantLogit(torch.nn.Module):
    """Perturbation head whose output ignores its input."""

    def __init__(self, logit: float) -> None:
        super().__init__()
        self.logit = torch.nn.Parameter(torch.tensor(logit))

    def forward(self, obs_act: torch.Tensor) -> tuple[torch.Tensor, Any]:
        return self.logit.expand(*obs_act.shape[:-1], 1), None


class _ActionSumCritic(torch.nn.Module):
    """Q(s, a) = sum(a), so the target only depends on the bootstrapped action."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.scale * act.sum(-1, keepdim=True)


def _zero_decoder() -> torch.nn.Linear:
    # The VAE always proposes action 0, whatever the latent sample.
    decoder = torch.nn.Linear(2, 1)
    torch.nn.init.zeros_(decoder.weight)
    torch.nn.init.zeros_(decoder.bias)
    return decoder


def _bcq(phi: float, gamma: float) -> BCQ:
    vae = VAE(
        encoder=torch.nn.Linear(2, 4),
        decoder=_zero_decoder(),
        hidden_dim=4,
        latent_dim=1,
        max_action=1.0,
    )
    policy = BCQPolicy(
        actor_perturbation=Perturbation(
            preprocess_net=_ConstantLogit(20.0), max_action=1.0, phi=phi
        ),
        critic=_ActionSumCritic(),
        vae=vae,
        action_space=gym.spaces.Box(-1.0, 1.0, (1,)),
    )
    # A zero learning rate keeps every network fixed during the update.
    frozen = AdamOptimizerFactory(lr=0.0)
    return BCQ(
        policy=policy,
        actor_perturbation_optim=frozen,
        critic_optim=frozen,
        vae_optim=frozen,
        gamma=gamma,
        num_sampled_action=3,
    )


def _batch(act: float, rew: float) -> Batch:
    return Batch(
        obs=np.zeros((1, 1), dtype=np.float32),
        act=np.full((1, 1), act, dtype=np.float32),
        rew=np.array([rew]),
        terminated=np.array([False]),
        truncated=np.array([False]),
        done=np.array([False]),
        obs_next=np.zeros((1, 1), dtype=np.float32),
    )


@pytest.mark.parametrize("phi", [0.5, 0.25])
def test_bcq_target_uses_perturbed_next_action(phi: float) -> None:
    gamma, rew = 0.9, 1.0
    algorithm = _bcq(phi=phi, gamma=gamma)
    # The VAE proposes 0 and the target perturbation adds phi * tanh(20) ~= phi,
    # so Q_target(s', a') = phi and the critic target is rew + gamma * phi.
    expected_target = rew + gamma * phi
    current_q = 0.5
    stats = algorithm._update_with_batch(_batch(act=current_q, rew=rew))
    assert stats.critic1_loss == pytest.approx((current_q - expected_target) ** 2, abs=1e-6)
    assert stats.critic2_loss == pytest.approx((current_q - expected_target) ** 2, abs=1e-6)


def test_bcq_target_uses_lagged_perturbation() -> None:
    gamma, rew, phi = 0.9, 1.0, 0.5
    algorithm = _bcq(phi=phi, gamma=gamma)
    # Move the online perturbation to -phi. The target network still adds +phi.
    with torch.no_grad():
        algorithm.policy.actor_perturbation.preprocess_net.logit.fill_(-20.0)
    expected_target = rew + gamma * phi
    current_q = 0.5
    stats = algorithm._update_with_batch(_batch(act=current_q, rew=rew))
    assert stats.critic1_loss == pytest.approx((current_q - expected_target) ** 2, abs=1e-6)
