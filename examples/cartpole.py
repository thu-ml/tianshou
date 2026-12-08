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


def train(model: nn.Module, rounds: int, seed: int) -> float:
    cartpole = partial(gym.make, "CartPole-v1")
    policy = DQNPolicy(
        model, discount_factor=0.999, estimation_step=10, eps=0.5, tau=0.01, clip_loss_grad=True
    )
    buffer = ReplayBuffer(size=4096, alpha=0.6)
    with closing(SubprocVectorEnv([cartpole] * 4, seed=seed)) as env:
        env.action_space.seed(seed)
        collector = Collector(policy, env, buffer)
        collector.collect(n_step=512, random=True)
        print("Fresh sample", policy.update(32, buffer))

        # Slicing keeps batch.buffer_indices and batch.weight aligned with batch.obs.
        batch = buffer.sample(64, history_len=8)
        print("Selected rows", policy.learn(batch[:32], buffer=buffer))

        trainer = OffpolicyTrainer(
            collector, batch_size=128, step_per_collect=320, update_per_step=0.25
        )
        print(trainer.run(rounds))

    with closing(SubprocVectorEnv([cartpole] * 4, seed=10_000 + seed)) as test_env:
        result = Collector(policy.eval(), test_env).collect(n_episode=100, exact=True)
    score = float(np.mean(result.returns))
    print(f"Seed {seed}, mean return over {result.n_collected_episodes} episodes = {score:.2f}")
    return score


def main(argv: list[str] | None = None) -> float:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["mlp", "gru", "lstm"], default="mlp")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.model == "mlp":
        model = MLP(4, 2)
    else:
        core = nn.GRU if args.model == "gru" else nn.LSTM
        model = Recurrent(core(4, 64), nn.Linear(64, 2))
    return train(model, args.rounds, seed=args.seed)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
