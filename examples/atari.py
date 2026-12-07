"""Train DQN on Pong with partial EnvPool batches and frame-efficient replay."""

import argparse
from contextlib import closing

import envpool
import numpy as np
import torch
from torch import Tensor, nn

from tianshou.data import Collector, ReplayBuffer
from tianshou.policy import DQNPolicy
from tianshou.trainer import OffpolicyTrainer
from tianshou.utils.net import Atari


class PongGRU(nn.Module):
    def __init__(self, actions: int, channels: int) -> None:
        super().__init__()
        self.encoder = Atari.encoder(channels)
        self.gru = nn.GRUCell(512, 256)
        self.head = nn.Linear(256, actions)

    def forward(self, obs: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        state = self.gru(self.encoder(obs), state)
        return self.head(state), state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gru", action="store_true")
    args = parser.parse_args()
    np.random.seed(7)
    torch.manual_seed(7)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pool = envpool.make("Pong-v5", env_type="gym", num_envs=4, batch_size=2, stack_num=4, seed=7)
    with closing(pool) as env:
        env.action_space.seed(7)
        net = PongGRU if args.gru else Atari
        model = net(env.action_space.n, env.observation_space.shape[0])
        policy = DQNPolicy(model, estimation_step=3).to(device)
        buffer = ReplayBuffer(size=4096, stack_num=env.config["stack_num"], alpha=0.6)
        collector = Collector(policy, env, buffer)
        collector.collect(n_step=128, random=True)
        trainer = OffpolicyTrainer(
            collector, batch_size=32, step_per_collect=128, update_per_step=1 / 16, history_len=8
        )
        print(device, trainer.run(2))
