"""Without `critic2`, the second critic is a copy of the first one and the user is warned about it."""

import warnings

import gymnasium as gym
import pytest
import torch

from tianshou.algorithm import BCQ, CQL, SAC, TD3, TD3BC, DiscreteSAC
from tianshou.algorithm.imitation.bcq import BCQPolicy
from tianshou.algorithm.modelfree.ddpg import ContinuousDeterministicPolicy
from tianshou.algorithm.modelfree.discrete_sac import DiscreteSACPolicy
from tianshou.algorithm.modelfree.sac import SACPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import (
    VAE,
    ContinuousActorDeterministic,
    ContinuousActorProbabilistic,
    ContinuousCritic,
    Perturbation,
)
from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic

OPTIM = AdamOptimizerFactory(lr=1e-3)
ACTION_SPACE = gym.spaces.Box(-1.0, 1.0, (1,))
OBS = torch.tensor([[0.3, -0.7], [1.0, 0.5]])
ACT = torch.tensor([[0.2], [-0.4]])
WARNING = "Using a copy of the first critic as critic2"


def _critic() -> ContinuousCritic:
    return ContinuousCritic(
        preprocess_net=Net(state_shape=2, action_shape=1, concat=True, hidden_sizes=[8]),
    )


def _build(
    algorithm: type, critic: torch.nn.Module, critic2: torch.nn.Module | None
) -> SAC | CQL | TD3 | TD3BC | BCQ | DiscreteSAC:
    if algorithm is BCQ:
        perturbation = Perturbation(preprocess_net=torch.nn.Linear(3, 1), max_action=1.0)
        vae = VAE(
            encoder=torch.nn.Linear(3, 4),
            decoder=torch.nn.Linear(3, 1),
            hidden_dim=4,
            latent_dim=1,
            max_action=1.0,
        )
        return BCQ(
            policy=BCQPolicy(
                actor_perturbation=perturbation, critic=critic, vae=vae, action_space=ACTION_SPACE
            ),
            actor_perturbation_optim=OPTIM,
            critic_optim=OPTIM,
            vae_optim=OPTIM,
            critic2=critic2,
        )
    policy: SACPolicy | ContinuousDeterministicPolicy | DiscreteSACPolicy
    if algorithm is DiscreteSAC:
        policy = DiscreteSACPolicy(
            actor=DiscreteActor(preprocess_net=Net(state_shape=2), action_shape=3),
            action_space=gym.spaces.Discrete(3),
        )
    elif algorithm in (SAC, CQL):
        policy = SACPolicy(
            actor=ContinuousActorProbabilistic(preprocess_net=Net(state_shape=2), action_shape=1),
            action_space=ACTION_SPACE,
        )
    else:
        policy = ContinuousDeterministicPolicy(
            actor=ContinuousActorDeterministic(preprocess_net=Net(state_shape=2), action_shape=1),
            action_space=ACTION_SPACE,
        )
    return algorithm(
        policy=policy, policy_optim=OPTIM, critic=critic, critic_optim=OPTIM, critic2=critic2
    )


def _make_critic(algorithm: type) -> torch.nn.Module:
    if algorithm is DiscreteSAC:
        return DiscreteCritic(preprocess_net=Net(state_shape=2), last_size=3)
    return _critic()


def _q(critic: torch.nn.Module) -> torch.Tensor:
    return critic(OBS) if isinstance(critic, DiscreteCritic) else critic(OBS, ACT)


@pytest.mark.parametrize("algorithm_type", [SAC, CQL, TD3, TD3BC, BCQ, DiscreteSAC])
def test_omitted_second_critic_is_copied_with_a_warning(algorithm_type: type) -> None:
    critic = _make_critic(algorithm_type)
    # Frozen parameters must keep their values and stay frozen in the copy.
    frozen = next(critic.parameters()).requires_grad_(False)
    with pytest.warns(UserWarning, match=WARNING):
        algorithm = _build(algorithm_type, critic, critic2=None)
    copied = next(algorithm.critic2.parameters())
    assert not copied.requires_grad
    torch.testing.assert_close(copied, frozen)
    # Updating the copy must leave the first critic alone.
    q2_before = _q(algorithm.critic2)
    algorithm.critic2_optim.step(q2_before.mean())
    torch.testing.assert_close(_q(critic), q2_before, rtol=0, atol=0)
    assert not torch.equal(_q(algorithm.critic2), q2_before)


@pytest.mark.parametrize("algorithm_type", [SAC, CQL, TD3, TD3BC, BCQ, DiscreteSAC])
def test_passed_second_critic_is_used_without_a_warning(algorithm_type: type) -> None:
    torch.manual_seed(43)
    critic, critic2 = _make_critic(algorithm_type), _make_critic(algorithm_type)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=WARNING)
        algorithm = _build(algorithm_type, critic, critic2)
    assert algorithm.critic2 is critic2
    # Compare the predictions: rescaled layers can differ in every weight and still agree.
    assert not torch.allclose(_q(algorithm.critic2), _q(critic))
    target2 = algorithm.critic2_target if isinstance(algorithm, BCQ) else algorithm.critic2_old
    torch.testing.assert_close(_q(target2), _q(critic2))
