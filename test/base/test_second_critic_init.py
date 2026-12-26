"""When no second critic is given, it must start from different parameters than the first one."""

from collections.abc import Callable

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


def _critic() -> ContinuousCritic:
    return ContinuousCritic(
        preprocess_net=Net(state_shape=2, action_shape=1, concat=True, hidden_sizes=[8]),
    )


def _sac() -> SAC:
    actor = ContinuousActorProbabilistic(preprocess_net=Net(state_shape=2), action_shape=1)
    return SAC(
        policy=SACPolicy(actor=actor, action_space=ACTION_SPACE),
        policy_optim=OPTIM,
        critic=_critic(),
        critic_optim=OPTIM,
    )


def _td3() -> TD3:
    actor = ContinuousActorDeterministic(preprocess_net=Net(state_shape=2), action_shape=1)
    return TD3(
        policy=ContinuousDeterministicPolicy(actor=actor, action_space=ACTION_SPACE),
        policy_optim=OPTIM,
        critic=_critic(),
        critic_optim=OPTIM,
    )


def _td3_bc() -> TD3BC:
    actor = ContinuousActorDeterministic(preprocess_net=Net(state_shape=2), action_shape=1)
    return TD3BC(
        policy=ContinuousDeterministicPolicy(actor=actor, action_space=ACTION_SPACE),
        policy_optim=OPTIM,
        critic=_critic(),
        critic_optim=OPTIM,
    )


def _cql() -> CQL:
    actor = ContinuousActorProbabilistic(preprocess_net=Net(state_shape=2), action_shape=1)
    return CQL(
        policy=SACPolicy(actor=actor, action_space=ACTION_SPACE),
        policy_optim=OPTIM,
        critic=_critic(),
        critic_optim=OPTIM,
    )


def _bcq() -> BCQ:
    policy = BCQPolicy(
        actor_perturbation=Perturbation(
            preprocess_net=Net(state_shape=2, action_shape=1), max_action=1.0
        ),
        critic=_critic(),
        vae=VAE(
            encoder=torch.nn.Linear(2, 4),
            decoder=torch.nn.Linear(2, 1),
            hidden_dim=4,
            latent_dim=1,
            max_action=1.0,
        ),
        action_space=ACTION_SPACE,
    )
    return BCQ(policy=policy, actor_perturbation_optim=OPTIM, critic_optim=OPTIM, vae_optim=OPTIM)


def _discrete_sac() -> DiscreteSAC:
    actor = DiscreteActor(preprocess_net=Net(state_shape=2), action_shape=3)
    critic = DiscreteCritic(preprocess_net=Net(state_shape=2), last_size=3)
    return DiscreteSAC(
        policy=DiscreteSACPolicy(actor=actor, action_space=gym.spaces.Discrete(3)),
        policy_optim=OPTIM,
        critic=critic,
        critic_optim=OPTIM,
    )


@pytest.mark.parametrize("factory", [_sac, _td3, _td3_bc, _cql, _bcq, _discrete_sac])
def test_default_second_critic_starts_from_different_parameters(
    factory: Callable[[], SAC | TD3 | TD3BC | CQL | BCQ | DiscreteSAC],
) -> None:
    algorithm = factory()
    critic = algorithm.policy.critic if isinstance(algorithm, BCQ) else algorithm.critic
    params1 = list(critic.parameters())
    params2 = list(algorithm.critic2.parameters())
    assert len(params1) == len(params2)
    weights1 = [p for p in params1 if p.ndim > 1]
    weights2 = [p for p in params2 if p.ndim > 1]
    assert weights1
    # Reset layers draw fresh weights. A deepcopy alone would give bitwise-equal tensors.
    assert not any(torch.equal(w1, w2) for w1, w2 in zip(weights1, weights2, strict=True))
    # The target critic of the second critic starts as a copy of the second critic.
    target2 = algorithm.critic2_target if isinstance(algorithm, BCQ) else algorithm.critic2_old
    for p, t in zip(algorithm.critic2.parameters(), target2.parameters(), strict=True):
        torch.testing.assert_close(p, t)
