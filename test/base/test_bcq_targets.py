from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import BCQ
from tianshou.algorithm.imitation.bcq import BCQPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch
from tianshou.utils.net.common import MLP
from tianshou.utils.net.continuous import VAE, Perturbation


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


def _state_sign_mlp() -> MLP:
    # A real MLP returning a plain tensor: logit = 20 * state, ignoring the action.
    mlp = MLP(input_dim=2, output_dim=1)
    linear = next(m for m in mlp.modules() if isinstance(m, torch.nn.Linear))
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[20.0, 0.0]]))
        linear.bias.zero_()
    return mlp


def test_bcq_target_uses_lagged_per_state_perturbation() -> None:
    gamma, phi = 0.9, 0.25
    vae = VAE(
        encoder=torch.nn.Linear(2, 4),
        decoder=_zero_decoder(),
        hidden_dim=4,
        latent_dim=1,
        max_action=1.0,
    )
    policy = BCQPolicy(
        actor_perturbation=Perturbation(preprocess_net=_state_sign_mlp(), max_action=1.0, phi=phi),
        critic=_ActionSumCritic(),
        vae=vae,
        action_space=gym.spaces.Box(-1.0, 1.0, (1,)),
    )
    # A zero learning rate keeps every network fixed during the update.
    frozen = AdamOptimizerFactory(lr=0.0)
    algorithm = BCQ(
        policy=policy,
        actor_perturbation_optim=frozen,
        critic_optim=frozen,
        vae_optim=frozen,
        gamma=gamma,
        num_sampled_action=3,
    )
    # Flip only the online perturbation; the lagged target copy keeps the original sign.
    with torch.no_grad():
        for param in algorithm.policy.actor_perturbation.parameters():
            param.neg_()

    # Next states +1 and -1 get target offsets +phi and -phi on the zero VAE proposals.
    rew = np.array([1.0, 2.0])
    batch = Batch(
        obs=np.zeros((2, 1), dtype=np.float32),
        act=np.full((2, 1), 0.5, dtype=np.float32),
        rew=rew,
        terminated=np.array([False, False]),
        truncated=np.array([False, False]),
        done=np.array([False, False]),
        obs_next=np.array([[1.0], [-1.0]], dtype=np.float32),
    )
    expected_target = rew + gamma * np.array([phi, -phi])
    expected_loss = float(np.mean((0.5 - expected_target) ** 2))
    # Skipping the perturbation gives 1.25, the online network 1.525625 and
    # broadcasting the first state's offset 1.750625.
    assert expected_loss == pytest.approx(1.075625)
    stats = algorithm._update_with_batch(batch)
    assert stats.critic1_loss == pytest.approx(expected_loss, abs=1e-6)
    assert stats.critic2_loss == pytest.approx(expected_loss, abs=1e-6)


class _TupleNet(torch.nn.Module):
    """Wraps a network to return (logits, state) like tianshou's Net."""

    def __init__(self, net: torch.nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, obs_act: torch.Tensor) -> tuple[torch.Tensor, Any]:
        return self.net(obs_act), None


@pytest.mark.parametrize("tuple_output", [False, True])
def test_perturbation_is_per_row(tuple_output: bool) -> None:
    mlp = _state_sign_mlp()
    net: torch.nn.Module = _TupleNet(mlp) if tuple_output else mlp
    perturbation = Perturbation(preprocess_net=net, max_action=1.0, phi=0.25)
    state = torch.tensor([[1.0], [-1.0], [1.0]])
    action = torch.zeros(3, 1)
    out = perturbation(state, action)
    expected = 0.25 * torch.tanh(torch.tensor([[20.0], [-20.0], [20.0]]))
    torch.testing.assert_close(out, expected)
