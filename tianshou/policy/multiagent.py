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
        n = len(batch["info"]["players"]["id"])
        columns: dict[str, Batch] = {}
        states: Batch = {}
        for key, policy, rows in self.groups(batch):
            label = str(key)
            part = take(batch, rows)
            if part.get("state") is not None:
                part["state"] = part["state"].get(label)
            result = policy(part)
            # Memory shapes belong to individual policies, even for the same action space.
            if "state_next" in result:
                group: Batch = {}
                put(group, rows, {label: result.pop("state_next")}, n, np.zeros)
                states.update(group)
            if "state" in result:
                result["state_" + label] = result.pop("state")
            for name, value in result.items():
                put(columns.setdefault(name, {}), rows, {"value": value}, n, np.zeros)
        out = {name: col["value"] for name, col in columns.items()}
        if states:
            out["state_next"] = states
        return out

    def update(self, batch: Batch, *, buffer: ReplayBuffer) -> Metrics:
        return {
            str(key): p.update(
                dict(take(batch, rows), state_field="state_" + str(key)), buffer=buffer
            )
            for key, p, rows in self.groups(batch)
            if any(param.requires_grad for param in p.parameters())
        }
