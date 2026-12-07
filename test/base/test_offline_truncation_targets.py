"""Offline critic targets must bootstrap through truncation and stop only at termination.

The targets are checked through ``update()``, so that ``obs_next`` comes from the replay
buffer, both when it is stored and when the buffer is created with ``ignore_obs_next=True``.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
import h5py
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
# target is REW + GAMMA * obs_next when bootstrapping and REW otherwise. A negative
# observation has the value -inf, which must not leak into a target that does not bootstrap.
# The last two entries are the expected targets with and without stored obs_next.
SCENARIOS = [
    # A time limit: bootstrap from the stored final observation. Without it, replay
    # returns the transition itself as its successor, and only the reward is left.
    pytest.param([(2.0, 6.0, False, True)], [4.0], [REW], id="truncated"),
    pytest.param([(2.0, 6.0, True, False)], [REW], [REW], id="terminated"),
    pytest.param([(2.0, -1.0, True, False)], [REW], [REW], id="terminated_inf_next_q"),
    pytest.param(
        [(2.0, 6.0, False, False), (6.0, 3.0, True, False)], [4.0, REW], [4.0, REW], id="running"
    ),
    # The newest transition of an unfinished episode has no successor in replay either.
    pytest.param([(2.0, 6.0, False, False)], [4.0], [REW], id="unfinished"),
]


class _StateValueCritic(torch.nn.Module):
    """Q(s, a) = s (-inf for s < 0) for every action; ``num_actions`` columns if discrete."""

    def __init__(self, num_actions: int = 1) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.num_actions = num_actions

    def forward(self, obs: Any, act: torch.Tensor | None = None) -> torch.Tensor:
        state = torch.as_tensor(obs, dtype=torch.float32)[:, :1]
        q = (self.scale * state).masked_fill(state < 0, float("-inf"))
        return q.expand(len(state), self.num_actions)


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
            )
        )
    return buffer


def _expected_loss(
    transitions: list[tuple[float, float, bool, bool]], targets: list[float], loss_factor: float
) -> float:
    current_q = np.array([obs for obs, *_ in transitions])
    return loss_factor * float(np.mean((current_q - np.array(targets)) ** 2))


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
    targets = ignored_targets if ignore_obs_next else stored_targets
    expected_loss = _expected_loss(transitions, targets, loss_factor)

    with policy_within_training_step(algorithm.policy):
        stats = algorithm.update(buffer, sample_size=0)  # all transitions, in order

    for name in loss_names:
        assert getattr(stats, name) == pytest.approx(expected_loss)


@pytest.mark.parametrize("flag_dtype", [np.uint8, np.float32])
@pytest.mark.parametrize(("transitions", "stored_targets", "ignored_targets"), SCENARIOS)
@pytest.mark.parametrize(("make_algorithm", "act", "loss_names", "loss_factor"), ALGORITHMS)
def test_offline_critic_targets_from_hdf5_data(
    make_algorithm: Callable[[], OfflineAlgorithm],
    act: Any,
    loss_names: list[str],
    loss_factor: float,
    transitions: list[tuple[float, float, bool, bool]],
    stored_targets: list[float],
    ignored_targets: list[float],
    flag_dtype: type,
    tmp_path: Path,
) -> None:
    """``ReplayBuffer.from_data`` keeps the numeric 0/1 dtype of the HDF5 flags."""
    algorithm = make_algorithm()
    obs, obs_next, terminated, truncated = (
        np.array(column) for column in zip(*transitions, strict=True)
    )
    n = len(transitions)
    columns = {
        "obs": obs.reshape(n, 1).astype(np.float32),
        "act": np.stack([act] * n),
        "rew": np.full(n, REW, dtype=np.float32),
        "terminated": terminated.astype(flag_dtype),
        "truncated": truncated.astype(flag_dtype),
        "done": (terminated | truncated).astype(flag_dtype),
        "obs_next": obs_next.reshape(n, 1).astype(np.float32),
    }
    with h5py.File(tmp_path / "data.hdf5", "w") as f:
        for key, value in columns.items():
            f.create_dataset(key, data=value)
        buffer = ReplayBuffer.from_data(**{key: f[key] for key in columns})

    with policy_within_training_step(algorithm.policy):
        stats = algorithm.update(buffer, sample_size=0)  # all transitions, in order

    expected_loss = _expected_loss(transitions, stored_targets, loss_factor)
    for name in loss_names:
        assert getattr(stats, name) == pytest.approx(expected_loss)
