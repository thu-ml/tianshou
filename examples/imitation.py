"""Learn from a scripted CartPole expert using behavior cloning and GAIL."""

from contextlib import closing
from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from tianshou.data import Batch, Collector, ReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.policy import BasePolicy, GAILPolicy, ImitationPolicy, TRPOPolicy
from tianshou.trainer import OfflineTrainer, OnpolicyTrainer
from tianshou.utils.net import MLP


class CartPoleExpert(BasePolicy):
    def forward(self, batch: Batch | dict[str, Any], state: object = None) -> Batch:
        # Push in the direction the pole will lean a quarter second from now.
        angle, speed = batch["obs"][:, 2:].T
        return Batch(act=(angle + 0.25 * speed > 0).astype(np.int32), state=None)


def demonstrations() -> ReplayBuffer:
    data = ReplayBuffer(1000)
    with closing(SubprocVectorEnv([partial(gym.make, "CartPole-v1")], seed=7)) as env:
        Collector(CartPoleExpert(), env, data).collect(n_episode=2)
    return data


if __name__ == "__main__":
    np.random.seed(7)
    torch.manual_seed(7)
    expert = demonstrations()
    bc = ImitationPolicy(MLP(4, 2))
    pairs, _ = expert.sample(32)
    print("BC from pairs", bc.learn({"obs": pairs.obs, "act": pairs.act}))
    print("BC from replay", OfflineTrainer(bc, expert, batch_size=32).run(10))

    # GAIL compares fresh rollouts with the fixed expert data.
    trpo = TRPOPolicy(MLP(4, 2), MLP(4, 1))
    policy = GAILPolicy(trpo, expert, MLP(4, 1, cond=2), actions=2)
    with closing(SubprocVectorEnv([partial(gym.make, "CartPole-v1")] * 4, seed=17)) as env:
        collector = Collector(policy, env, ReplayBuffer(256))
        print("GAIL", OnpolicyTrainer(collector, step_per_collect=128).run(2))
