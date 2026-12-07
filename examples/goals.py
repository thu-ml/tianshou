"""Relabel a failed walk with HER and add an intrinsic curiosity reward."""

import numpy as np
import torch
from numpy.typing import NDArray

from tianshou.data import Batch, ReplayBuffer
from tianshou.policy import DQNPolicy
from tianshou.utils.net import MLP, IntrinsicCuriosityModule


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
        stream=np.zeros(5, np.int32),
        info={},
        info_next={},
    )
    data.rew, data.terminated = reward(data)
    buffer = ReplayBuffer(size=5)
    buffer.add(data)

    # Accumulate up to three rewards, stopping early if the new goal is reached.
    policy = DQNPolicy(MLP(2, 2), estimation_step=3, her=reward, icm=IntrinsicCuriosityModule(2, 2))
    print(policy.update(None, buffer))
    print("Original rewards", buffer.sample().rew)
