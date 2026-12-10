"""Relabel a failed walk with HER and add an intrinsic curiosity reward."""

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from tianshou.data import Batch, ReplayBuffer
from tianshou.policy import DQNPolicy
from tianshou.utils.net import MLP, IntrinsicCuriosityModule


class GoalNet(torch.nn.Module):
    """For this walk, the observation already contains the achieved goal."""

    def __init__(self, net: torch.nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, obs: dict[str, torch.Tensor], *args: Any, **kwargs: Any) -> Any:
        x = torch.cat((obs["observation"], obs["desired_goal"]), -1)
        return self.net(x.float(), *args, **kwargs)


def reward(batch: Batch) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    obs = batch.obs_next
    reached = (obs["achieved_goal"] == obs["desired_goal"]).all(axis=-1)
    return reached.astype(np.float32), reached


if __name__ == "__main__":
    np.random.seed(7)
    torch.manual_seed(7)
    # The walker moves left or right for five steps and never reaches position four.
    x = np.array([0, 1, 2, 1, 2, 3], dtype=np.float32)[:, None]
    goal = np.full_like(x[:-1], 4)
    data = Batch(
        obs={"observation": x[:-1], "achieved_goal": x[:-1], "desired_goal": goal},
        act=(np.diff(x[:, 0]) > 0).astype(np.int32),
        obs_next={"observation": x[1:], "achieved_goal": x[1:], "desired_goal": goal},
        truncated=np.array([False, False, False, False, True]),
        stream=np.zeros(5, np.int32),  # Consecutive steps of one walker.
        info={},
        info_next={},
    )
    data.rew, data.terminated = reward(data)
    buffer = ReplayBuffer(size=5)
    buffer.add(data)

    # Accumulate up to three rewards, stopping early if the new goal is reached.
    model = GoalNet(MLP(2, 2))
    icm = IntrinsicCuriosityModule(GoalNet(torch.nn.Linear(2, 16)), 16, 2)
    policy = DQNPolicy(model, estimation_step=3, her=reward, icm=icm)
    batch, ids = buffer.sample()
    print(policy.learn(batch, buffer=buffer, indices=ids))
    print("Original rewards", buffer[:].rew)
