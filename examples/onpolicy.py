"""Train on complete CartPole episodes, including Monte Carlo returns for PG."""

from contextlib import closing
from functools import partial

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from examples.recurrent import Recurrent
from tianshou.data import Collector, ReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.policy import A2CPolicy, NPGPolicy, PGPolicy, PPOPolicy, TRPOPolicy
from tianshou.trainer import OnpolicyTrainer
from tianshou.utils.net import MLP

if __name__ == "__main__":
    np.random.seed(7)
    torch.manual_seed(7)
    ppo = PPOPolicy(
        MLP(4, 2),
        MLP(4, 1),
        eps_clip=0.1,
        dual_clip=3.0,
        value_clip=True,
        vf_coef=0.5,
        ent_coef=0.01,
        max_grad_norm=0.5,
        advantage_normalization=True,
        recompute_advantage=True,
        reward_normalization=True,
        repeat=4,
        batch_size=64,
    )
    # A single LSTM can feed both the action logits and the value estimate.
    shared = Recurrent(nn.LSTM(4, 64), nn.Linear(64, 2), nn.Linear(64, 1))
    policies = {
        "PG": PGPolicy(MLP(4, 2)),
        "A2C": A2CPolicy(MLP(4, 2), MLP(4, 1)),
        "PPO": ppo,
        "PPO with shared LSTM": PPOPolicy(shared),
        "NPG": NPGPolicy(MLP(4, 2), MLP(4, 1)),
        "TRPO": TRPOPolicy(MLP(4, 2), MLP(4, 1)),
    }
    # One worker finishes exactly three episodes per rollout, at most 500 steps each.
    with closing(SubprocVectorEnv([partial(gym.make, "CartPole-v1")], seed=7)) as env:
        for name, policy in policies.items():
            collector = Collector(policy, env, ReplayBuffer(3 * 500))
            trainer = OnpolicyTrainer(collector, episode_per_collect=3)
            print(name, trainer.run(2))
