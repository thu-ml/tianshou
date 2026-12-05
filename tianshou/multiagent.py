"""Route simultaneous players to independent or shared policies."""

import numpy as np
from torch import nn

from .data import put, take
from .policy import Policy


class MultiAgentPolicy(Policy):
    def __init__(self, *by_player):
        super().__init__()
        unique = list(dict.fromkeys(by_player))
        self.members = nn.ModuleList(unique)
        self.route = np.array([unique.index(p) for p in by_player])

    def groups(self, b):
        groups = self.route[b["info"]["players"]["id"]]
        for key in np.unique(groups):
            rows = np.flatnonzero(groups == key)
            yield key, self.members[key], rows

    def forward(self, b):
        out = {}
        for _, policy, rows in self.groups(b):
            put(out, rows, policy(take(b, rows)), len(b["info"]["players"]["id"]))
        return out

    def update(self, b, *, replay):
        return {
            str(key): p.update(take(b, rows), replay=replay)
            for key, p, rows in self.groups(b)
            if any(param.requires_grad for param in p.parameters())
        }
