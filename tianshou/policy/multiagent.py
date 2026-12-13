"""Route simultaneous players to independent or shared policies."""

from collections.abc import Iterator, Sequence
from typing import Self

import numpy as np
from torch import Tensor, nn

from .._types import Array, Columns, Metrics, Tree
from ..data import Batch, ReplayBuffer
from ..data.batch import put, take
from .base import BasePolicy


class MultiAgentPolicyManager(BasePolicy):
    """Route simultaneous players to their policies by ``info["players"]["id"]``.

    Args:
        policies: One policy per player ID, starting at zero. Repeat a policy
            object to pool those players' rows in one update. To freeze an
            opponent, disable gradients for all its parameters and call
            ``manager.train()``.
    """

    def __init__(self, policies: Sequence[BasePolicy]) -> None:
        super().__init__()
        unique = list(dict.fromkeys(policies))
        self.policies = nn.ModuleList(unique)
        self.save_state = any(p.save_state for p in unique)
        self.route = np.array([unique.index(p) for p in policies])

    def train(self, mode: bool = True) -> Self:
        """Keep frozen opponents in evaluation mode when training resumes."""
        super().train(mode)
        if mode:
            for policy in self.policies:
                if not any(p.requires_grad for p in policy.parameters()):
                    policy.eval()
        return self

    def groups(self, batch: Batch | Columns) -> Iterator[tuple[int, BasePolicy, Array]]:
        """Yield the policy index, policy and batch rows for each participating policy."""
        groups = self.route[batch["info"]["players"]["id"]]
        for key in np.unique(groups):
            rows = np.flatnonzero(groups == key)
            yield key, self.policies[key], rows

    def forward(self, batch: Batch | Columns, state: Tree[Array | Tensor | None] = None) -> Batch:
        """Merge actions in input order while keeping each policy's memory separate."""
        n = len(batch["info"]["players"]["id"])
        columns: dict[str, Columns] = {}
        states: Columns = {}
        for key, policy, rows in self.groups(batch):
            label = str(key)
            memory = take(state.get(label), rows) if isinstance(state, dict) else None
            result = dict(policy(take(batch, rows), state=memory))
            # Each policy can have a different memory structure and width.
            new = result.pop("state", None)
            if new is not None:
                group: Columns = {}
                put(group, rows, {label: new}, n, np.zeros)
                states.update(group)
            for name, value in result.items():
                put(columns.setdefault(name, {}), rows, {"value": value}, n, np.zeros)
        return Batch({name: col["value"] for name, col in columns.items()}, state=states or None)

    def learn(self, batch: Batch | Columns, *, buffer: ReplayBuffer, indices: Array) -> Metrics:
        """Update each trainable policy on its own rows and return metrics by policy index."""
        indices = buffer._check_indices(indices, len(batch["act"]))
        metrics = {}
        for key, policy, rows in self.groups(batch):
            if any(param.requires_grad for param in policy.parameters()):
                part = take(batch, rows)
                if "state" in part:
                    part["state_key"] = str(key)
                    part["state"] = part["state"].get(str(key))
                metrics[str(key)] = policy.learn(part, buffer=buffer, indices=indices[rows])
        return metrics
