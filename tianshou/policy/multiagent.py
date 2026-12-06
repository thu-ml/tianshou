"""Route simultaneous players to independent or shared policies."""

from collections.abc import Iterator

import numpy as np
from torch import nn

from .._types import Array, Batch, Metrics
from ..data import ReplayBuffer
from ..data.buffer import put, take
from .base import BasePolicy


class MultiAgentPolicyManager(BasePolicy):
    def __init__(self, *policies: BasePolicy) -> None:
        super().__init__()
        unique = list(dict.fromkeys(policies))
        self.policies = nn.ModuleList(unique)
        self.route = np.array([unique.index(p) for p in policies])

    def groups(self, batch: Batch) -> Iterator[tuple[int, BasePolicy, Array]]:
        groups = self.route[batch["info"]["players"]["id"]]
        for key in np.unique(groups):
            rows = np.flatnonzero(groups == key)
            yield key, self.policies[key], rows

    def forward(self, batch: Batch) -> Batch:
        out = {}
        for _, policy, rows in self.groups(batch):
            put(
                out,
                rows,
                policy(take(batch, rows)),
                len(batch["info"]["players"]["id"]),
            )
        return out

    def update(self, batch: Batch, *, buffer: ReplayBuffer) -> Metrics:
        return {
            str(key): p.update(take(batch, rows), buffer=buffer)
            for key, p, rows in self.groups(batch)
            if any(param.requires_grad for param in p.parameters())
        }
