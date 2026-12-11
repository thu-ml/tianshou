from pathlib import Path

import numpy as np
import torch

from tianshou.data import Batch, ReplayBuffer
from tianshou.utils.net import MLP

DATA = Path(__file__).parent


def lake():
    """FrozenLake-v1, map SF/HG, no slips, limit 3, reset seed 7, action seed 2081."""
    obs, act, rew, nxt, term, trunc = np.loadtxt(DATA / "lake.csv", delimiter=",", dtype=int).T
    eye = np.eye(4, dtype=np.float32)
    return Batch(
        info={"env_id": np.zeros_like(act)},
        obs=eye[obs],
        obs_next=eye[nxt],
        act=act,
        rew=rew,
        terminated=term,
        truncated=trunc,
    )


def pendulum():
    """Pendulum-v1, limit 4, seed 17. Commands were twice the recorded actions."""
    x = np.loadtxt(DATA / "pendulum.csv", delimiter=",", dtype=np.float32)
    return Batch(
        info={"env_id": np.zeros(len(x), int)},
        obs=x[:, :3],
        obs_next=x[:, 5:8],
        act=x[:, 3:4],
        rew=x[:, 4],
        terminated=x[:, 8].astype(bool),
        truncated=x[:, 9].astype(bool),
    )


def transitions(act, rew, terminated):
    """Independent transitions at observation zero for hand-calculated updates."""
    obs = np.zeros((len(act), 1), np.float32)
    return Batch(obs=obs, obs_next=obs, act=act, rew=rew, terminated=terminated)


def replay(rows, **kwargs):
    buf = ReplayBuffer(len(rows), **kwargs)
    buf.add(rows, env_id=rows.get("info", {}).get("env_id"))
    return buf


def constant(*values, dim=1, cond=0):
    """A trainable linear model with known initial outputs."""
    model = MLP(dim, len(values), (), cond=cond)
    weight, bias = model.parameters()
    with torch.no_grad():
        weight.zero_()
        bias.copy_(torch.tensor(values))
    return model


class ActionSum(torch.nn.Module):
    """Score each action using the sum of actions up to this step."""

    def __init__(self, _obs_dim=1, output_dim=1, *, cond=1):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(cond, output_dim))

    def forward(self, obs, state=None, *, action):
        if state is not None:
            action = action + (state[:, None] if action.ndim == 3 else state)
        return action @ self.weight, action
