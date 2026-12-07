import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import BCQ
from tianshou.algorithm.imitation.bcq import BCQPolicy, BCQTrainingStats
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, ReplayBuffer
from tianshou.utils.net.common import MLP, Net
from tianshou.utils.net.continuous import VAE, Perturbation
from tianshou.utils.torch_utils import policy_within_training_step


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


def _state_sign_net(tuple_output: bool = False) -> torch.nn.Module:
    # logit = 20 * state, ignoring the action. Net returns (logits, state), MLP a plain tensor.
    net: torch.nn.Module = (
        Net(state_shape=2, action_shape=1) if tuple_output else MLP(input_dim=2, output_dim=1)
    )
    linear = next(m for m in net.modules() if isinstance(m, torch.nn.Linear))
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[20.0, 0.0]]))
        linear.bias.zero_()
    return net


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
        actor_perturbation=Perturbation(preprocess_net=_state_sign_net(), max_action=1.0, phi=phi),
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
    # Unequal rewards keep a swap of the two offsets visible in the mean loss.
    rew = np.array([1.0, 2.0])
    obs_next = np.array([[1.0], [-1.0]], dtype=np.float32)
    # Go through update() so that replay preprocessing runs as in training.
    buffer = ReplayBuffer(size=2)
    for i in range(2):
        buffer.add(
            Batch(
                obs=np.zeros(1, dtype=np.float32),
                act=np.full(1, 0.5, dtype=np.float32),
                rew=rew[i],
                terminated=False,
                truncated=False,
                obs_next=obs_next[i],
                info={},
            )
        )
    expected_target = rew + gamma * np.array([phi, -phi])
    expected_loss = float(np.mean((0.5 - expected_target) ** 2))
    with policy_within_training_step(algorithm.policy):
        stats = algorithm.update(buffer, sample_size=0)  # both rows, in order
    assert isinstance(stats, BCQTrainingStats)
    assert stats.critic1_loss == pytest.approx(expected_loss, abs=1e-6)
    assert stats.critic2_loss == pytest.approx(expected_loss, abs=1e-6)


@pytest.mark.parametrize("tuple_output", [False, True])
def test_perturbation_is_per_row(tuple_output: bool) -> None:
    perturbation = Perturbation(
        preprocess_net=_state_sign_net(tuple_output), max_action=1.0, phi=0.25
    )
    state = torch.tensor([[1.0], [-1.0], [1.0]])
    out = perturbation(state, torch.zeros(3, 1))
    torch.testing.assert_close(out, 0.25 * state)
