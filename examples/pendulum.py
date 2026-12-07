"""Continuous control with one normalized action and three observation coordinates."""

from contextlib import closing
from functools import partial

import gymnasium as gym
import numpy as np
import torch

from tianshou.data import Collector, ReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.policy import DDPGPolicy, REDQPolicy, SACPolicy, TD3Policy
from tianshou.trainer import OffpolicyTrainer
from tianshou.utils.net import MLP


def critics(n: int = 2) -> list[MLP]:
    return [MLP(3, 1, cond=1) for _ in range(n)]


if __name__ == "__main__":
    np.random.seed(7)
    torch.manual_seed(7)
    # SAC and REDQ predict a mean and a log standard deviation for the action.
    redq = REDQPolicy(
        MLP(3, 2),
        critics(10),
        subset_size=2,
        actor_delay=20,
        estimation_step=1,
        alpha=0.2,
        target_entropy=-1.0,
        alpha_lr=3e-4,
    )
    with closing(SubprocVectorEnv([partial(gym.make, "Pendulum-v1")], seed=7)) as env:
        for policy, updates_per_step in [
            (DDPGPolicy(MLP(3, 1), critics(1)), 1),
            (TD3Policy(MLP(3, 1), critics()), 1),
            (SACPolicy(MLP(3, 2), critics(), target_entropy=-1.0), 1),
            (redq, 20),
        ]:
            collector = Collector(policy, env, ReplayBuffer(100_000))
            collector.collect(n_step=256, random=True)
            trainer = OffpolicyTrainer(
                collector, batch_size=256, step_per_collect=1, update_per_step=updates_per_step
            )
            print(type(policy).__name__, trainer.run(2))
