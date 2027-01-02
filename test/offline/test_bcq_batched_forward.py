from typing import cast

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm.imitation.bcq import BCQPolicy
from tianshou.data import Batch, to_torch
from tianshou.data.types import ObsBatchProtocol
from tianshou.utils.net.common import MLP, Net
from tianshou.utils.net.continuous import VAE, ContinuousCritic, Perturbation


def _make_bcq_policy(
    state_dim: int = 3,
    action_dim: int = 2,
    forward_sampled_times: int = 16,
) -> BCQPolicy:
    action_space = gym.spaces.Box(-2.0, 2.0, shape=(action_dim,))
    actor_perturbation = Perturbation(
        preprocess_net=MLP(
            input_dim=state_dim + action_dim,
            output_dim=action_dim,
            hidden_sizes=[16, 16],
        ),
        max_action=2.0,
    )
    critic = ContinuousCritic(
        preprocess_net=Net(
            state_shape=state_dim,
            action_shape=action_dim,
            hidden_sizes=[16],
            concat=True,
        ),
    )
    vae = VAE(
        encoder=MLP(input_dim=state_dim + action_dim, hidden_sizes=[16]),
        decoder=MLP(input_dim=state_dim + action_dim * 2, output_dim=action_dim, hidden_sizes=[16]),
        hidden_dim=16,
        latent_dim=action_dim * 2,
        max_action=2.0,
    )
    policy = BCQPolicy(
        actor_perturbation=actor_perturbation,
        critic=critic,
        vae=vae,
        action_space=action_space,
        forward_sampled_times=forward_sampled_times,
    )
    policy.eval()
    return policy


def _reference_per_sample_forward(policy: BCQPolicy, batch: ObsBatchProtocol) -> np.ndarray:
    device = next(policy.parameters()).device
    obs_group: torch.Tensor = to_torch(batch.obs, device=device)
    act_group = []
    for obs_orig in obs_group:
        obs = obs_orig.reshape(1, -1).repeat(policy.forward_sampled_times, 1)
        act = policy.actor_perturbation(obs, policy.vae.decode(obs))
        q1 = policy.critic(obs, act)
        max_indice = q1.argmax(0)
        act_group.append(act[max_indice].cpu().data.numpy().flatten())
    return np.array(act_group)


@pytest.mark.parametrize("batch_size", [0, 1, 3, 10])
def test_bcq_batched_forward_matches_per_sample_reference(batch_size: int) -> None:
    torch.manual_seed(0)
    policy = _make_bcq_policy(state_dim=3, action_dim=2, forward_sampled_times=16)

    # Make VAE.decode deterministic per observation row so batched and per-sample paths
    # receive identical latent draws and can be compared directly.
    orig_decode = policy.vae.decode

    def deterministic_decode(
        state: torch.Tensor, latent_z: torch.Tensor | None = None
    ) -> torch.Tensor:
        if latent_z is None:
            base = torch.sin(state[:, :1]).clamp(-0.5, 0.5)
            z = base.expand(*state.shape[:-1], policy.vae.latent_dim)
            return orig_decode(state, z)
        return orig_decode(state, latent_z)

    policy.vae.decode = deterministic_decode  # type: ignore[method-assign]

    obs = np.random.default_rng(batch_size).standard_normal((batch_size, 3)).astype(np.float32)
    batch = cast(ObsBatchProtocol, Batch(obs=obs))
    expected = _reference_per_sample_forward(policy, batch)
    actual = policy(batch).act

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_bcq_batched_forward_chunked_and_multidim_obs() -> None:
    torch.manual_seed(1)
    # Choose batch_size * forward_sampled_times > _FORWARD_MAX_CANDIDATE_ROWS to exercise chunking
    policy = _make_bcq_policy(state_dim=6, action_dim=3, forward_sampled_times=100)
    orig_decode = policy.vae.decode

    def deterministic_decode(
        state: torch.Tensor, latent_z: torch.Tensor | None = None
    ) -> torch.Tensor:
        if latent_z is None:
            base = torch.cos(state[:, :1]).clamp(-0.5, 0.5)
            z = base.expand(*state.shape[:-1], policy.vae.latent_dim)
            return orig_decode(state, z)
        return orig_decode(state, latent_z)

    policy.vae.decode = deterministic_decode  # type: ignore[method-assign]

    # Multi-dimensional observation (B, 2, 3) should be flattened identically to (1, -1)
    obs = np.random.default_rng(7).standard_normal((55, 2, 3)).astype(np.float32)
    batch = cast(ObsBatchProtocol, Batch(obs=obs))
    expected = _reference_per_sample_forward(policy, batch)
    actual = policy(batch).act

    assert actual.shape == (55, 3)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_bcq_batched_forward_stochastic_shapes_and_bounds() -> None:
    torch.manual_seed(2)
    policy = _make_bcq_policy(state_dim=4, action_dim=2, forward_sampled_times=20)
    for batch_size in (1, 7, 130):
        obs = np.random.default_rng(batch_size).standard_normal((batch_size, 4)).astype(np.float32)
        act = policy(cast(ObsBatchProtocol, Batch(obs=obs))).act
        assert isinstance(act, np.ndarray)
        assert act.shape == (batch_size, 2)
        assert np.all(act >= -2.0)
        assert np.all(act <= 2.0)
