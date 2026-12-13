"""Match EnvPool commands to observations, including partial and reordered batches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch

from .._tree import tree_map, tree_map_
from .._types import Array, Columns
from .batch import Batch, put, take
from .buffer import ReplayBuffer

if TYPE_CHECKING:
    from ..policy import BasePolicy

    class _Env(Protocol):
        @property
        def config(self) -> Columns: ...
        @property
        def action_space(self) -> Any: ...

        def __len__(self) -> int: ...
        def async_reset(self) -> None: ...
        def recv(self) -> tuple[Any, Array, Array, Array, Columns]: ...
        def send(self, action: Any, env_id: Array, /) -> None: ...


def receive(env: _Env) -> tuple[Array, Array, Columns, Columns]:
    """Align a received batch by environment and, for simultaneous players, by player ID."""
    obs, rew, term, trunc, info = env.recv()
    ids = info["env_id"]
    if len(np.unique(ids)) != len(ids) or (ids < 0).any() or (ids >= len(env)).any():
        raise ValueError("expected unique environment IDs in range")
    players = info.get("players", {"env_id": ids})
    pe = players["env_id"]
    width = env.config["max_num_players"]
    if width == 1 and np.array_equal(pe, ids):
        frame = {"obs": obs, "info": dict(info, players=players)}
        return ids, ids, frame, {"rew": rew, "terminated": term, "truncated": trunc}
    if width > 1 and "id" not in players:
        raise ValueError("provide stable info['players']['id'] for multi-player environments")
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
    frame = {"obs": obs, "info": dict(shared, players=players)}
    feedback = {"rew": rew, "terminated": term[rows], "truncated": trunc[rows]}
    return ids, slots, frame, feedback


def check_budget(n_step: int | None, n_episode: int | None) -> None:
    """Require exactly one positive step or episode count."""
    budget = n_step if n_episode is None else n_episode
    if (n_step is not None and n_episode is not None) or type(budget) is not int or budget < 1:
        raise ValueError("supply one positive step or episode budget")


@dataclass
class CollectStats:
    """Report the work done and the episodes scored in one collection call.

    Attributes:
        n_collected_steps: Completed environment steps, counting all players together.
        returns: One array per scored episode, with one return per player in ID order.
        lens: Length in environment steps of each scored episode.
    """

    n_collected_steps: int = 0
    returns: list[Array] = field(default_factory=list)
    lens: list[np.int64] = field(default_factory=list)

    @property
    def n_collected_episodes(self) -> int:
        """Number of scored episodes."""
        return len(self.returns)


class Collector:
    """Match actions to feedback across vector environments.

    Construction requests a reset and detaches unfinished replay trajectories
    for these environment IDs. Reuse the collector to continue partial episodes
    and preserve their memory.

    Args:
        policy: Policy called on the rows ready for a decision.
        env: An EnvPool environment or a backend such as ``SubprocVectorEnv``
            with ``async_reset``, ``recv`` and ``send``.
        buffer: Store completed transitions here if supplied. For a finite
            continuous action space, replay holds the normalized action and
            the environment receives the rescaled action.
    """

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
        self.frame: Columns = {}
        self.sent: Columns = {}
        self.state: Columns = {}
        self.returns = np.zeros(self.size)
        self.lengths = np.zeros(n, np.int64)
        self._quota_start = 0
        env.async_reset()
        if buffer is not None:
            buffer._reset_envs(n)

    def _receive(self, stats: CollectStats, overwrite: bool, remaining: Array | None) -> Array:
        ids, slots, frame, feedback = receive(self.env)
        owner = frame["info"]["env_id"]
        live = self.active[slots]
        done = np.logical_or(feedback["terminated"], feedback["truncated"])
        pending = slots[live]
        if self.buffer is not None and pending.size:
            rows = take(self.frame | self.sent, pending)
            received = dict(feedback, obs_next=frame["obs"], info_next=frame["info"])
            rows.update(take(received, np.flatnonzero(live)))
            self.buffer.add(rows, env_id=rows["info"]["env_id"], overwrite=overwrite)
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
            if remaining is None or remaining[e]:
                stats.returns.append(self.returns[group])
                stats.lens.append(self.lengths[e])
                if remaining is not None:
                    remaining[e] -= 1
            self.returns[group] = self.lengths[e] = 0
        put(self.frame, slots, frame, self.size)
        return ids

    def _random_action(self, batch: Columns) -> Columns:
        info = batch["info"]
        valid = info["players"].get("action_mask", info.get("action_mask"))
        n = len(info["env_id"])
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

    def _policy_action(self, frame: Columns, live: Array) -> Columns:
        state = take(self.state["state"], live) if self.state else None
        batch = Batch(frame)
        result = dict(self.policy(batch) if state is None else self.policy(batch, state=state))
        new = result.pop("state", None)
        if new is not None:
            if self.buffer is not None and self.policy.save_state:
                result["state"] = state if state is not None else tree_map(np.zeros_like, new)
            put(self.state, live, {"state": new}, self.size, np.zeros)
        return result

    def _send(self, ids: Array, random: bool) -> None:
        slots = ids if self.layout is None else np.concatenate([self.layout[e] for e in ids])
        live = slots[~self.done[slots]]
        if len(live):
            frame = take(self.frame, live)
            result = self._random_action(frame) if random else self._policy_action(frame, live)
            if self.buffer is None:
                result = {"act": result["act"]}
            put(self.sent, live, result, self.size)
            self.active[live] = True
        action = take(self.sent["act"], slots)
        if self.bounds is not None:
            low, high = self.bounds
            action = np.clip(low + (action + 1) * (high - low) / 2, low, high)
        if self.layout is not None:
            players = self.frame["info"]["players"]["env_id"][slots]
            action = {"players": {"env_id": players, "action": action}}
        self.env.send(action, ids)
        self.ready[ids] = False

    @torch.no_grad()
    def collect(
        self,
        n_step: int | None = None,
        n_episode: int | None = None,
        *,
        exact: bool = False,
        random: bool = False,
        drain: bool = False,
        overwrite: bool = True,
    ) -> CollectStats:
        """Collect until one budget is met. Supply either ``n_step`` or ``n_episode``.

        Args:
            n_step: Minimum number of completed environment steps.
            n_episode: Minimum number of completed episodes unless ``exact`` is set.
            exact: Score exactly ``n_episode`` episodes. Divide the quota across
                environments and rotate the remainder across calls.
            random: Sample legal actions for off-policy warm-up and drain before returning.
            drain: Wait for all outstanding actions. A partial batch may require
                sending more actions before the last receive.
            overwrite: Allow replay to evict older rows. Disable for on-policy rollouts.

        Returns:
            Actual step count and statistics for scored episodes. All completed
            steps count and go to attached replay, including those beyond a quota.
        """
        check_budget(n_step, n_episode)
        remaining = None
        if exact:
            if n_episode is None:
                raise ValueError("exact requires n_episode")
            n = len(self.env)
            per_env, extra = divmod(n_episode, n)
            remaining = per_env + ((np.arange(n) - self._quota_start) % n < extra)
            self._quota_start = (self._quota_start + extra) % n
        stats = CollectStats()
        if self.ready.any():
            ids = np.flatnonzero(self.ready).astype(self.frame["info"]["env_id"].dtype)
            self._send(ids, random)
        while True:
            ids = self._receive(stats, overwrite, remaining)
            if stats.n_collected_steps >= (n_step or np.inf) or stats.n_collected_episodes >= (
                n_episode or np.inf
            ):
                break
            self._send(ids, random)
        if drain or random:
            # recv returns a full batch. Top up the last partial batch with
            # actions from this policy version before waiting for every ID.
            extra = (-len(self.env)) % len(ids)
            if extra:
                self._send(ids[:extra], random)
            while not self.ready.all():
                self._receive(stats, overwrite, remaining)
        return stats
