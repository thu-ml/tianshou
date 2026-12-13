"""Swap discrete policies while keeping the CartPole interaction loop fixed."""

from contextlib import closing
from functools import partial

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from examples.modelbased import Dynamics, Planner, ShortRollout
from tianshou.data import Collector, ReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.policy import (
    C51Policy,
    DiscreteSACPolicy,
    DQNPolicy,
    FQFPolicy,
    IQNPolicy,
    QRDQNPolicy,
)
from tianshou.trainer import OffpolicyTrainer
from tianshou.utils.net import MLP, Dueling, NoisyLinear, QuantileHead

if __name__ == "__main__":
    np.random.seed(7)
    torch.manual_seed(7)
    dueling = MLP(4, 64, head=lambda: Dueling(64, 2))
    noisy = MLP(4, 64, (), head=lambda: nn.Sequential(nn.ReLU(), Dueling(64, 2, 51, NoisyLinear)))
    noisy[0] = NoisyLinear(4, 64)
    policies = {
        "Double DQN with dueling heads": DQNPolicy(dueling, is_double=True),
        "C51": C51Policy(MLP(4, 2 * 51), v_min=0, v_max=100, is_double=False),
        "Rainbow": C51Policy(noisy, v_min=0, v_max=100, eps=0, is_double=True, estimation_step=3),
        "QR-DQN": QRDQNPolicy(MLP(4, 2 * 16), num_quantiles=16, is_double=False),
        "IQN": IQNPolicy(QuantileHead(MLP(4, 64, head=nn.ReLU), 64, 2), is_double=False),
        "FQF": FQFPolicy(
            QuantileHead(MLP(4, 64, head=nn.ReLU), 64, 2, num_fractions=16), is_double=False
        ),
        "Discrete SAC": DiscreteSACPolicy(MLP(4, 2), [MLP(4, 2), MLP(4, 2)]),
        "Two-step planning": Planner(Dynamics(4, 2)),
        # Keep model-generated experience in a separate buffer.
        "Short rollouts": ShortRollout(DQNPolicy(MLP(4, 2)), Dynamics(4, 2), ReplayBuffer(1024)),
    }
    with closing(SubprocVectorEnv([partial(gym.make, "CartPole-v1")] * 4, seed=7)) as env:
        for name, policy in policies.items():
            collector = Collector(policy, env, ReplayBuffer(4096, alpha=0.6))
            env.action_space.seed(7)
            collector.collect(n_step=128, random=True)
            trainer = OffpolicyTrainer(
                collector, batch_size=32, step_per_collect=64, update_per_step=0.125
            )
            print(name, trainer.run(2))
