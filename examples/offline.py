"""Train six offline policies on two fixed datasets, after closing the environments."""

from contextlib import closing
from functools import partial

import gymnasium as gym
import numpy as np
import torch

from examples.imitation import demonstrations
from examples.pendulum import critics
from tianshou.data import Collector, ReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.policy import (
    BasePolicy,
    BCQPolicy,
    CQLPolicy,
    DDPGPolicy,
    DiscreteBCQPolicy,
    DiscreteCQLPolicy,
    DiscreteCRRPolicy,
    TD3BCPolicy,
)
from tianshou.trainer import OfflineTrainer
from tianshou.utils.net import MLP


def train(data: ReplayBuffer, *policies: BasePolicy) -> None:
    for policy in policies:
        trainer = OfflineTrainer(policy, data, batch_size=32)
        print(type(policy).__name__, trainer.run(10))


if __name__ == "__main__":
    np.random.seed(7)
    torch.manual_seed(7)
    cartpole = demonstrations()
    pendulum = ReplayBuffer(1000)
    # An exploratory policy supplies normalized actions. Collector scales them for Pendulum.
    behavior = DDPGPolicy(MLP(3, 1), critics(1), exploration_noise=0.5)
    with closing(SubprocVectorEnv([partial(gym.make, "Pendulum-v1")], seed=7)) as env:
        Collector(behavior, env, pendulum).collect(n_episode=5)

    train(
        cartpole,
        DiscreteBCQPolicy(MLP(4, 2), MLP(4, 2)),
        DiscreteCQLPolicy(MLP(4, 2 * 32), num_quantiles=32, min_q_weight=1.0),
        DiscreteCRRPolicy(MLP(4, 2), [MLP(4, 2 * 21)], num_atoms=21, v_min=0, v_max=100),
    )
    train(
        pendulum,
        BCQPolicy(3, 1, phi=0.05, num_sampled_action=10),
        CQLPolicy(MLP(3, 2), critics(), cql_weight=1.0),
    )

    # TD3+BC Eq. (4). Keep these same per-coordinate statistics for evaluation.
    rows = pendulum.read(np.arange(len(pendulum)))
    mean, scale = rows.obs.mean(0), rows.obs.std(0) + 1e-3
    rows.obs, rows.obs_next = (rows.obs - mean) / scale, (rows.obs_next - mean) / scale
    normalized = ReplayBuffer(len(rows))
    normalized.add(rows, env_id=rows.info["env_id"])
    train(normalized, TD3BCPolicy(MLP(3, 1), critics(), alpha=2.5))
