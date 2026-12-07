"""Offline critic targets must bootstrap through truncation and stop only at termination.

The targets are checked through ``update()``, so that ``obs_next`` comes from the replay
buffer, both when it is stored and when the buffer is created with ``ignore_obs_next=True``.
"""

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import BCQ, CQL, DiscreteCRR
from tianshou.algorithm.algorithm_base import OfflineAlgorithm
from tianshou.algorithm.imitation.bcq import BCQPolicy
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy
from tianshou.algorithm.modelfree.sac import SACPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, ReplayBuffer
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import VAE, ContinuousActorProbabilistic, Perturbation
from tianshou.utils.torch_utils import policy_within_training_step

GAMMA = 0.5
REW = 1.0
# A zero learning rate keeps every network fixed during the update.
FROZEN = AdamOptimizerFactory(lr=0.0)

# Each transition is (obs, obs_next, terminated, truncated). With Q(s) = s the critic
# target is REW + GAMMA * obs_next when bootstrapping and REW otherwise.
# The last two entries are the expected targets with and without stored obs_next.
SCENARIOS = [
    # A time limit: bootstrap from the stored final observation. Without it, replay
    # returns the transition itself as its successor, and only the reward is left.
    pytest.param([(2.0, 6.0, False, True)], [4.0], [REW], id="truncated"),
    pytest.param([(2.0, 6.0, True, False)], [REW], [REW], id="terminated"),
    pytest.param(
        [(2.0, 6.0, False, False), (6.0, 3.0, True, False)], [4.0, REW], [4.0, REW], id="running"
    ),
    # The newest transition of an unfinished episode has no successor in replay either.
    pytest.param([(2.0, 6.0, False, False)], [4.0], [REW], id="unfinished"),
]


class _StateValueCritic(torch.nn.Module):
    """Q(s, a) = s for every action; ``num_actions`` columns for discrete critics."""

    def __init__(self, num_actions: int = 1) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.num_actions = num_actions

    def forward(self, obs: Any, act: torch.Tensor | None = None) -> torch.Tensor:
        obs = torch.as_tensor(obs, dtype=torch.float32)
        return (self.scale * obs[:, :1]).expand(len(obs), self.num_actions)


def _bcq() -> BCQ:
    vae = VAE(
        encoder=torch.nn.Linear(2, 4),
        decoder=torch.nn.Linear(2, 1),
        hidden_dim=4,
        latent_dim=1,
        max_action=1.0,
    )
    policy = BCQPolicy(
        actor_perturbation=Perturbation(
            preprocess_net=Net(state_shape=2, action_shape=1), max_action=1.0
        ),
        critic=_StateValueCritic(),
        vae=vae,
        action_space=gym.spaces.Box(-1.0, 1.0, (1,)),
    )
    return BCQ(
        policy=policy,
        actor_perturbation_optim=FROZEN,
        critic_optim=FROZEN,
        vae_optim=FROZEN,
        gamma=GAMMA,
    )


def _cql() -> CQL:
    policy = SACPolicy(
        actor=ContinuousActorProbabilistic(preprocess_net=Net(state_shape=1), action_shape=1),
        action_space=gym.spaces.Box(-1.0, 1.0, (1,)),
    )
    return CQL(
        policy=policy,
        policy_optim=FROZEN,
        critic=_StateValueCritic(),
        critic_optim=FROZEN,
        alpha=0.0,
        cql_weight=0.0,  # leave only the TD part of the critic loss
        with_lagrange=False,
        calibrated=False,
        gamma=GAMMA,
    )


def _discrete_crr() -> DiscreteCRR:
    # Both actions have the same value, so the actor's logits do not affect the target.
    policy = DiscreteActorPolicy(
        actor=Net(state_shape=1, action_shape=2), action_space=gym.spaces.Discrete(2)
    )
    return DiscreteCRR(
        policy=policy,
        critic=_StateValueCritic(num_actions=2),
        optim=FROZEN,
        gamma=GAMMA,
    )


# (algorithm factory, stored action, names of the critic losses, factor of the MSE)
ALGORITHMS = [
    pytest.param(
        _bcq, np.zeros(1, dtype=np.float32), ["critic1_loss", "critic2_loss"], 1.0, id="BCQ"
    ),
    pytest.param(
        _cql, np.zeros(1, dtype=np.float32), ["critic1_loss", "critic2_loss"], 1.0, id="CQL"
    ),
    # DiscreteCRR uses 0.5 * MSE for its critic.
    pytest.param(_discrete_crr, 0, ["critic_loss"], 0.5, id="DiscreteCRR"),
]


def _buffer(
    transitions: list[tuple[float, float, bool, bool]], act: Any, ignore_obs_next: bool
) -> ReplayBuffer:
    buffer = ReplayBuffer(size=len(transitions), ignore_obs_next=ignore_obs_next)
    for obs, obs_next, terminated, truncated in transitions:
        buffer.add(
            Batch(
                obs=np.array([obs], dtype=np.float32),
                act=act,
                rew=REW,
                terminated=terminated,
                truncated=truncated,
                obs_next=np.array([obs_next], dtype=np.float32),
                info={},
            )
        )
    return buffer


@pytest.mark.parametrize("ignore_obs_next", [False, True], ids=["obs_next", "ignore_obs_next"])
@pytest.mark.parametrize(("transitions", "stored_targets", "ignored_targets"), SCENARIOS)
@pytest.mark.parametrize(("make_algorithm", "act", "loss_names", "loss_factor"), ALGORITHMS)
def test_offline_critic_targets_through_update(
    make_algorithm: Callable[[], OfflineAlgorithm],
    act: Any,
    loss_names: list[str],
    loss_factor: float,
    transitions: list[tuple[float, float, bool, bool]],
    stored_targets: list[float],
    ignored_targets: list[float],
    ignore_obs_next: bool,
) -> None:
    algorithm = make_algorithm()
    buffer = _buffer(transitions, act, ignore_obs_next)
    targets = np.array(ignored_targets if ignore_obs_next else stored_targets)
    current_q = np.array([obs for obs, *_ in transitions])
    expected_loss = loss_factor * np.mean((current_q - targets) ** 2)

    with policy_within_training_step(algorithm.policy):
        stats = algorithm.update(buffer, sample_size=0)  # all transitions, in order

    for name in loss_names:
        assert getattr(stats, name) == pytest.approx(expected_loss)
