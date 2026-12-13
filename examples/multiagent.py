"""Three players each choose a horizontal and a vertical move toward a target."""

import numpy as np
import torch

from tianshou.data import Batch, ReplayBuffer
from tianshou.policy import BranchingDQNPolicy, MultiAgentPolicyManager
from tianshou.utils.net import MLP


class BranchHead(torch.nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # BDQ rescales the gradient into the shared encoder by 1 / (2 branches + 1).
        return super().forward(input.detach() + (input - input.detach()) / 3)


def player() -> BranchingDQNPolicy:
    # One state value and two advantages per axis.
    net = MLP(2, 64, head=lambda: BranchHead(64, 1 + 2 * 2))
    return BranchingDQNPolicy(net, num_branches=2)


if __name__ == "__main__":
    np.random.seed(7)
    torch.manual_seed(7)
    shared = player()
    team = MultiAgentPolicyManager([shared, shared, player()])

    # Each game has one turn. The three players share the reward for reducing distance.
    games = 32
    offset = np.random.uniform(-2, 2, (games * 3, 2)).astype(np.float32)
    # Map stable player names to policy positions at the environment boundary.
    players = {"red": 0, "blue": 1, "green": 2}
    names = np.tile(["green", "red", "blue"], games)
    ids = np.array([players[name] for name in names])
    info = {"players": {"name": names, "id": ids, "env_id": np.repeat(np.arange(games), 3)}}
    action = team(Batch(obs=offset, info=info)).act
    remaining = offset - (2 * action - 1).astype(np.float32)
    gain = np.abs(offset).sum(1) - np.abs(remaining).sum(1)
    reward = gain.reshape(games, 3).mean(1)

    buffer = ReplayBuffer(len(ids), alpha=0.6)
    buffer.add(
        Batch(
            obs=offset,
            act=action,
            rew=np.repeat(reward, 3),
            obs_next=remaining,
            terminated=np.ones(len(ids), bool),
            info=info,
            info_next=info,
        )
    )
    # Red and blue contribute to a single update of their shared policy.
    print(team.update(None, buffer))
