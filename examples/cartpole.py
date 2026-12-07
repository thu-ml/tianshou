"""Go from a manual DQN update to training and evaluation on CartPole."""

import argparse
from contextlib import closing
from functools import partial

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from examples.recurrent import Recurrent
from tianshou.data import Collector, ReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.policy import DQNPolicy
from tianshou.trainer import OffpolicyTrainer
from tianshou.utils.net import MLP


def train(model: nn.Module, rounds: int) -> None:
    cartpole = partial(gym.make, "CartPole-v1")
    policy = DQNPolicy(model, estimation_step=3)
    buffer = ReplayBuffer(size=4096, alpha=0.6)
    with closing(SubprocVectorEnv([cartpole] * 4, seed=7)) as env:
        collector = Collector(policy, env, buffer)
        collector.collect(n_step=128)
        print("Fresh sample", policy.update(32, buffer))

        # Slicing keeps batch.buffer_indices and batch.weight aligned with batch.obs.
        batch = buffer.sample(64, history_len=8)
        print("Selected rows", policy.learn(batch[:32], buffer=buffer))

        trainer = OffpolicyTrainer(
            collector, batch_size=32, step_per_collect=64, update_per_step=0.125
        )
        print(trainer.run(rounds))

    with closing(SubprocVectorEnv([cartpole] * 2, seed=42)) as test_env:
        policy.eval()
        result = Collector(policy, test_env).collect(n_episode=10, exact=True)
        print(
            f"Mean return over {result.n_collected_episodes} episodes = {np.mean(result.returns):.1f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["mlp", "gru", "lstm"], default="mlp")
    parser.add_argument("--rounds", type=int, default=100)
    args = parser.parse_args()
    np.random.seed(7)
    torch.manual_seed(7)
    if args.model == "mlp":
        train(MLP(4, 2), args.rounds)
    else:
        core = nn.GRU if args.model == "gru" else nn.LSTM
        train(Recurrent(core(4, 64), nn.Linear(64, 2)), args.rounds)
