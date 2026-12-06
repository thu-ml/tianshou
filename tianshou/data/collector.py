"""Match EnvPool commands to observations, including partial and reordered batches."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch

from .._tree import tree_map_
from .._types import Array, Batch
from .buffer import ReplayBuffer, put, take

if TYPE_CHECKING:
    from ..policy import BasePolicy

    class _Env(Protocol):
        config: Batch
        action_space: Any

        def __len__(self) -> int: ...
        def async_reset(self) -> None: ...
        def recv(self) -> tuple[Any, Array, Array, Array, Batch]: ...
        def send(self, action: Any, env_id: Array, /) -> None: ...


def receive(env: _Env) -> tuple[Array, Batch, Batch]:
    obs, rew, term, trunc, info = env.recv()
    ids = info["env_id"]
    if len(np.unique(ids)) != len(ids) or (ids < 0).any() or (ids >= len(env)).any():
        raise ValueError("expected unique environment IDs in range")
    players = info.get("players", {"env_id": ids})
    pe = players["env_id"]
    width = env.config["max_num_players"]
    if width == 1 and np.array_equal(pe, ids):
        frame = {"obs": obs, "info": dict(info, players=players), "stream": ids}
        return ids, frame, {"rew": rew, "terminated": term, "truncated": trunc}
    agent = players["id"] if width > 1 else np.zeros_like(pe)
    slots = pe * width + agent
    if (
        len(np.unique(slots)) != len(slots)
        or (pe < 0).any()
        or (pe >= len(env)).any()
        or (agent < 0).any()
        or (agent >= width).any()
    ):
        raise ValueError("expected unique player rows and dense player ids")
    owner = np.full(len(env), -1, np.intp)
    owner[ids] = np.arange(len(ids))
    rows = owner[pe]
    if (rows < 0).any() or len(slots) != width * len(ids):
        raise ValueError("expected all simultaneous players for each returned environment")
    shared = take({k: v for k, v in info.items() if k != "players"}, rows)
    frame = {"obs": obs, "info": dict(shared, players=players), "stream": slots}
    feedback = {"rew": rew, "terminated": term[rows], "truncated": trunc[rows]}
    return ids, frame, feedback


def send(env: _Env, ids: Array, slots: Array, action: Array) -> None:
    width = env.config["max_num_players"]
    if width > 1:
        env.send({"players": {"env_id": slots // width, "action": action}}, ids)
    else:
        env.send(action, ids)


def check_budget(n_step: int | None, n_episode: int | None) -> None:
    budget = n_step if n_episode is None else n_episode
    if (n_step is not None and n_episode is not None) or type(budget) is not int or budget < 1:
        raise ValueError("supply one positive step or episode budget")


@dataclass
class CollectStats:
    n_collected_steps: int = 0
    returns: list[Array] = field(default_factory=list)
    lens: list[np.int64] = field(default_factory=list)

    @property
    def n_collected_episodes(self) -> int:
        return len(self.returns)


class Collector:
    """Run a policy across environments, optionally saving transitions to replay."""

    def __init__(self, policy: BasePolicy, env: _Env, buffer: ReplayBuffer | None = None) -> None:
        self.policy, self.env, self.buffer = policy, env, buffer
        n = len(env)
        space = getattr(env, "action_space", None)
        self.bounds = None
        if (
            hasattr(space, "low")
            and np.issubdtype(space.dtype, np.floating)
            and np.isfinite(space.low).all()
            and np.isfinite(space.high).all()
        ):
            self.bounds = (space.low, space.high)
        self.size = n * env.config["max_num_players"]
        self.ready = np.zeros(n, bool)
        self.layout = [None] * n if env.config["max_num_players"] > 1 else None
        self.active = np.zeros(self.size, bool)
        self.done = np.zeros(self.size, bool)
        self.frame: Batch = {}
        self.sent: Batch = {}
        self.state: Batch = {}
        self.returns = np.zeros(self.size)
        self.lengths = np.zeros(n, np.int64)
        env.async_reset()

    def _receive(self, stats: CollectStats, overwrite: bool) -> Array:
        ids, frame, feedback = receive(self.env)
        slots = frame["stream"]
        owner = frame["info"]["env_id"]
        live = self.active[slots]
        done = feedback["terminated"] | feedback["truncated"]
        pending = slots[live]
        if self.buffer is not None and pending.size:
            rows = take(self.frame | self.sent, pending)
            received = dict(feedback, obs_next=frame["obs"], info_next=frame["info"])
            rows.update(take(received, np.flatnonzero(live)))
            self.buffer.add(rows, overwrite=overwrite)
        self.returns[pending] += feedback["rew"][live]
        stepped = np.unique(owner[live])
        stats.n_collected_steps += len(stepped)
        self.lengths[stepped] += 1
        self.active[slots] = False
        self.done[slots] = done
        if self.state and done.any():
            tree_map_(lambda x: x.__setitem__(slots[done], 0), self.state)
        self.ready[ids] = True
        if self.layout is not None:
            for e in ids:
                self.layout[e] = slots[owner == e]
        for e in np.unique(owner[live & done]):
            group = [e] if self.layout is None else np.sort(self.layout[e])
            stats.returns.append(self.returns[group])
            stats.lens.append(self.lengths[e])
            self.returns[group] = self.lengths[e] = 0
        put(self.frame, slots, frame, self.size)
        return ids

    def _random_action(self, batch: Batch) -> Batch:
        info = batch["info"]
        valid = info["players"].get("action_mask", info.get("action_mask"))
        n = len(batch["stream"])
        if valid is not None:
            if not valid.any(-1).all():
                raise ValueError("no legal action at a decision")
            scores = np.where(valid, np.random.random(valid.shape), -np.inf)
            action = scores.argmax(-1).astype(np.int32)
        elif self.bounds is not None:
            shape = (n, *self.bounds[0].shape)
            action = np.random.uniform(-1, 1, shape).astype(np.float32)
        else:
            space = self.env.action_space
            action = np.stack([space.sample() for _ in range(n)])
            if np.issubdtype(action.dtype, np.integer):
                action = action.astype(np.int32, copy=False)
        return {"act": action}

    def _send(self, ids: Array, policy: Callable[[Batch], Batch]) -> None:
        slots = ids if self.layout is None else np.concatenate([self.layout[e] for e in ids])
        live = slots[~self.done[slots]]
        if len(live):
            result = dict(policy(take(self.frame | self.state, live)))
            if "state_next" in result:
                h = {"state": result.pop("state_next")}
                put(self.state, live, h, self.size, np.zeros)
            put(self.sent, live, result, self.size)
            self.active[live] = True
        action = take(self.sent["act"], slots)
        if self.bounds is not None:
            low, high = self.bounds
            action = np.clip(low + (action + 1) * (high - low) / 2, low, high)
        send(self.env, ids, slots, action)
        self.ready[ids] = False

    @torch.no_grad()
    def collect(
        self,
        n_step: int | None = None,
        n_episode: int | None = None,
        *,
        random: bool = False,
        drain: bool = False,
        overwrite: bool = True,
    ) -> CollectStats:
        """Collect at least the requested steps or episodes.

        Random warm-up finishes all outstanding actions before returning.
        Use drain=True and overwrite=False for an on-policy rollout.
        """
        check_budget(n_step, n_episode)
        policy = self._random_action if random else self.policy
        stats = CollectStats()
        if self.ready.any():
            self._send(np.flatnonzero(self.ready).astype(np.int32), policy)
        while True:
            ids = self._receive(stats, overwrite)
            if stats.n_collected_steps >= (n_step or np.inf) or stats.n_collected_episodes >= (
                n_episode or np.inf
            ):
                break
            self._send(ids, policy)
        if drain or random:
            # recv returns a full batch. Top up the last partial batch with
            # actions from this policy version before waiting for every ID.
            extra = (-len(self.env)) % len(ids)
            if extra:
                self._send(ids[:extra], policy)
            while not self.ready.all():
                self._receive(stats, overwrite)
        return stats
