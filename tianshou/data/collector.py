import logging
import time
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar, cast

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical, Distribution, Independent, Normal

from tianshou.algorithm import Algorithm
from tianshou.algorithm.algorithm_base import Policy, episode_mc_return_to_go
from tianshou.config import ENABLE_VALIDATION
from tianshou.data import (
    Batch,
    CachedReplayBuffer,
    ReplayBuffer,
    ReplayBufferManager,
    SequenceSummaryStats,
    VectorReplayBuffer,
    to_numpy,
)
from tianshou.data.batch import alloc_by_keys_diff, create_value
from tianshou.data.buffer.buffer_base import MalformedBufferError
from tianshou.data.stats import compute_dim_to_summary_stats
from tianshou.data.types import ObsBatchProtocol, RolloutBatchProtocol
from tianshou.env import BaseVectorEnv, DummyVectorEnv, VectorEnvWrapper
from tianshou.utils.determinism import TraceLogger
from tianshou.utils.print import DataclassPPrintMixin
from tianshou.utils.torch_utils import torch_train_mode

log = logging.getLogger(__name__)

DEFAULT_BUFFER_MAXSIZE = int(1e4)


def _base_dist(dist: Distribution) -> Distribution:
    return dist.base_dist if isinstance(dist, Independent) else dist


def get_stddev_from_dist(dist: Distribution) -> torch.Tensor:
    """Marginal standard deviations, treating categories as the values 0 through K-1."""
    dist = _base_dist(dist)
    if not isinstance(dist, Categorical):
        return dist.stddev
    p = dist.probs
    values = torch.arange(p.shape[-1], device=p.device, dtype=torch.float32)
    mean = (p * values).sum(dim=-1, keepdim=True)
    return (p * (values - mean).square()).sum(dim=-1, keepdim=True).sqrt()


@dataclass(kw_only=True)
class CollectStatsBase(DataclassPPrintMixin):
    """Counts of real transitions and completed episodes."""

    n_collected_episodes: int = 0
    n_collected_steps: int = 0


@dataclass(kw_only=True)
class CollectStats(CollectStatsBase):
    """Statistics for one collect call.

    Override the update methods to observe real transitions and completed
    episodes. Their arguments are borrowed and read-only. Counts, lengths and
    returns do not depend on callbacks calling their parent implementation.
    """

    collect_time: float = 0.0
    collect_speed: float = 0.0
    returns: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    returns_stat: SequenceSummaryStats | None = None
    lens: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    lens_stat: SequenceSummaryStats | None = None
    pred_dist_std_array: np.ndarray | None = None
    pred_dist_std_array_stat: dict[int, SequenceSummaryStats] | None = None

    def __post_init__(self) -> None:
        self._std: list[np.ndarray] = []
        self._lens: list[int] = []
        self._returns: list[float | np.ndarray] = []

    def update_at_step_batch(
        self, step_batch: RolloutBatchProtocol, dist: Distribution | None = None
    ) -> None:
        """Observe a step batch and its action distribution, if available."""
        if dist is not None:
            std = to_numpy(get_stddev_from_dist(dist))
            self._std.append(std.reshape(len(step_batch), -1).copy())

    def update_at_episode_done(self, episode_lens: np.ndarray, episode_returns: np.ndarray) -> None:
        """Observe all episodes completed in this reply, even when replay has wrapped."""

    def _record(
        self,
        step: RolloutBatchProtocol,
        dist: Distribution | None,
        lens: np.ndarray,
        returns: np.ndarray,
    ) -> None:
        self.n_collected_steps += len(step.rew)
        self.update_at_step_batch(step, dist)
        if len(lens):
            self.n_collected_episodes += len(lens)
            self._lens.extend(lens)
            self._returns.extend(returns)
            self.update_at_episode_done(lens, returns)

    def _finalize(self, duration: float) -> None:
        self.collect_time = duration
        self.collect_speed = self.n_collected_steps / duration if duration else 0.0
        if self._lens:
            self.lens = np.asarray(self._lens, dtype=int)
            self.returns = np.asarray(self._returns, dtype=float)
            self.lens_stat = SequenceSummaryStats.from_sequence(self.lens)
            self.returns_stat = SequenceSummaryStats.from_sequence(self.returns)
        if self._std:
            std = np.concatenate(self._std)
            self.pred_dist_std_array = std
            self.pred_dist_std_array_stat = compute_dim_to_summary_stats(std.T)
            self._std.clear()


TCollectStats = TypeVar("TCollectStats", bound=CollectStats)


@dataclass(frozen=True)
class StepHookInput:
    """Copies of the real action rows plus their borrowed, read-only distribution."""

    env_id: np.ndarray
    act: np.ndarray
    rew: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    dist: Distribution | None


StepHook = Callable[[StepHookInput], dict[str, np.ndarray] | None]
EpisodeRolloutHook = Callable[[RolloutBatchProtocol], dict[str, np.ndarray] | None]


class StepHookAddActionDistribution:
    """Save categorical probabilities or normal parameters under policy.step."""

    @staticmethod
    def parameters(dist: Distribution | None) -> dict[str, np.ndarray]:
        if dist is None:
            raise ValueError("Recording action distributions requires a policy distribution.")
        base = _base_dist(dist)
        if isinstance(base, Categorical):
            return {"probs": to_numpy(base.probs)}
        if isinstance(base, Normal):
            return {"loc": to_numpy(base.loc), "scale": to_numpy(base.scale)}
        raise TypeError(f"Unsupported action distribution: {type(base).__name__}")

    def __call__(self, step: StepHookInput) -> dict[str, np.ndarray]:
        return self.parameters(step.dist)


class EpisodeRolloutHookMCReturn:
    """Add the return to go and the full Monte Carlo return to every transition."""

    MC_RETURN_TO_GO_KEY = "mc_return_to_go"
    FULL_EPISODE_MC_RETURN_KEY = "full_episode_mc_return"

    def __init__(self, gamma: float = 0.99) -> None:
        if not 0 <= gamma <= 1:
            raise ValueError(f"Expected 0 <= gamma <= 1, got {gamma}.")
        self.gamma = gamma

    def __call__(self, episode_batch: RolloutBatchProtocol) -> dict[str, np.ndarray]:
        returns = episode_mc_return_to_go(episode_batch.rew, self.gamma)
        return {
            self.MC_RETURN_TO_GO_KEY: returns,
            self.FULL_EPISODE_MC_RETURN_KEY: np.full_like(returns, returns[0]),
        }


class EpisodeRolloutHookMerged:
    """Combine episode hooks with disjoint output fields."""

    def __init__(self, *hooks: EpisodeRolloutHook) -> None:
        self.hooks = hooks

    def __call__(self, episode_batch: RolloutBatchProtocol) -> dict[str, np.ndarray] | None:
        result: dict[str, np.ndarray] = {}
        for hook in self.hooks:
            fields = hook(episode_batch)
            if fields is not None:
                if duplicates := result.keys() & fields.keys():
                    raise KeyError(f"Duplicate episode hook fields: {duplicates}")
                result.update(fields)
        return result or None


@dataclass
class _Ready:
    """IDs to dispatch next, and just the FIRST/MID rows that need a policy decision."""

    ids: np.ndarray
    inputs: Batch
    # Resume these workers when an exact, smaller episode quota finishes.
    parked: "_Ready | None" = None


class Collector(Generic[TCollectStats]):
    """Collect transitions from a Gym environment or a next-step vector environment.

    The environment determines the scheduling mode. Async replies can cross
    collect calls. Synchronous collectors also support hooks on dedicated
    unstacked replay: return extra arrays for policy.step or policy.episode.
    """

    def __init__(
        self,
        policy: Policy | Algorithm,
        env: BaseVectorEnv | gym.Env,
        buffer: ReplayBuffer | None = None,
        exploration_noise: bool = False,
        on_episode_done_hook: EpisodeRolloutHook | None = None,
        on_step_hook: StepHook | None = None,
        raise_on_nan_in_buffer: bool = ENABLE_VALIDATION,
        collect_stats_class: type[TCollectStats] = CollectStats,  # type: ignore[assignment]
    ) -> None:
        self.policy = policy.policy if isinstance(policy, Algorithm) else policy
        self._source = env
        while isinstance(self._source, VectorEnvWrapper):
            self._source = self._source.venv
        if not isinstance(self._source, BaseVectorEnv):
            mode = getattr(self._source, "metadata", {}).get("autoreset_mode")
            if mode is not None and getattr(mode, "value", mode) != "NextStep":
                raise ValueError("Collector requires next-step autoreset.")
        if isinstance(env, gym.Env) and not hasattr(env, "__len__"):
            warnings.warn("Single environment detected, wrap to DummyVectorEnv.")
            single = env
            self.env: BaseVectorEnv = DummyVectorEnv([lambda: single])
            self._source = self.env
        else:
            self.env = cast(BaseVectorEnv, env)
        self.env_num = len(self.env)
        self.is_async = self.env.is_async
        space = self.env.action_space
        self.action_space = [space] * self.env_num if isinstance(space, gym.Space) else space
        self.exploration_noise = exploration_noise
        self.collect_stats_class = collect_stats_class
        self.raise_on_nan_in_buffer = raise_on_nan_in_buffer
        if buffer is None:
            buffer = VectorReplayBuffer(DEFAULT_BUFFER_MAXSIZE * self.env_num, self.env_num)
        self.buffer = buffer
        self._step_hook = on_step_hook
        self._episode_hook = on_episode_done_hook
        self._schemas: dict[str, dict[str, tuple[np.dtype, tuple[int, ...]]]] = {}
        self._validate_buffer()

        self._ready: _Ready | None = None
        self._pending: Batch | None = None
        self._mapped: np.ndarray | None = None
        self._write_incomplete = False
        self.reset_stat()

    def _validate_buffer(self) -> None:
        buf = self.buffer
        if isinstance(buf, CachedReplayBuffer):
            capacity = buf.cached_buffer_num
        elif isinstance(buf, ReplayBufferManager):
            capacity = buf.buffer_num
        else:
            capacity = 1
        if capacity < self.env_num:
            raise ValueError(
                f"Need one replay buffer per worker, got {capacity} for {self.env_num}."
            )
        if not buf.maxsize:
            raise ValueError("Replay capacity must be positive.")
        if self._step_hook is not None or self._episode_hook is not None:
            if self.is_async or buf.stack_num != 1:
                raise ValueError("Hooks require synchronous collection with stack_num=1.")
            if self._episode_hook is not None and isinstance(buf, CachedReplayBuffer):
                raise ValueError("Episode hooks require non-cached replay.")
        self._check_storage()

    def _check_storage(self) -> None:
        policy = getattr(self.buffer, "policy", ())
        if any(key in policy and not self._schemas.get(key) for key in ("step", "episode")):
            raise ValueError("Replay contains another collector's hook fields.")
        if not self._schemas and (self._step_hook or self._episode_hook) and len(self.buffer):
            raise ValueError("Hooks require a fresh, dedicated replay buffer.")

    @property
    def is_initialized(self) -> bool:
        """Whether the stream can continue without an explicit reset."""
        return self._ready is not None

    def shares_env(self, other: "Collector") -> bool:
        if isinstance(self._source, DummyVectorEnv) and isinstance(other._source, DummyVectorEnv):
            left = {id(e) for e in self._source.get_env_attr("unwrapped")}
            return any(id(e) in left for e in other._source.get_env_attr("unwrapped"))
        return self._source is other._source

    def close(self) -> None:
        self.env.close()
        self._ready = self._pending = self._mapped = None

    def reset_stat(self) -> None:
        """Clear collector totals without changing the stream or replay."""
        self.collect_step, self.collect_episode, self.collect_time = 0, 0, 0.0

    def reset_buffer(self, keep_statistics: bool = False) -> None:
        """Clear replay without restarting the workers."""
        self.buffer.reset(keep_statistics=keep_statistics)
        self._write_incomplete = False

    def reset_env(self, gym_reset_kwargs: dict[str, Any] | None = None) -> None:
        """Restart the stream, retaining completed replay and collector totals."""
        self.reset(reset_buffer=False, reset_stats=False, gym_reset_kwargs=gym_reset_kwargs)

    def reset(
        self,
        reset_buffer: bool = True,
        reset_stats: bool = True,
        gym_reset_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Restart all workers. Only an explicit replay reset discards unfinished data."""
        buffers: Iterable[ReplayBuffer] = (self.buffer,)
        if isinstance(self.buffer, ReplayBufferManager):
            buffers = self.buffer.buffers
        if not reset_buffer:
            if self._write_incomplete:
                raise ValueError("Incomplete replay write. Call reset() to discard it.")
            if any(len(buf) and buf.unfinished_index().size for buf in buffers):
                raise ValueError(
                    "Cannot reset with unfinished episodes. Continue or discard replay."
                )
        # Native async_reset enqueues work; unlike Tianshou it cannot cancel old replies.
        if (
            self._pending is not None
            and not isinstance(self._source, BaseVectorEnv)
            and (self._ready is None or len(self._ready.ids) < self.env_num)
        ):
            raise ValueError("Cannot restart with outstanding async replies. Use a fresh pool.")
        kwargs = gym_reset_kwargs or {}
        if "env_id" in kwargs or (kwargs and not isinstance(self._source, BaseVectorEnv)):
            raise ValueError("Reset options require a full reset of a Tianshou vector environment.")
        self._ready = None
        if self.is_async:
            self.env.async_reset(**kwargs)
            self._pending = Batch(real=np.zeros(self.env_num, dtype=bool), step=Batch())
            obs, _, terminated, truncated, info = self.env.recv()
            if np.any(terminated | truncated):
                raise ValueError("Expected only initial observations after async_reset().")
        else:
            obs, info = self.env.reset(**kwargs)
        ids, first = self._check_rows(info)
        if not first.all() or (not self.is_async and len(ids) != self.env_num):
            raise ValueError("Expected one initial row per environment on synchronous reset.")
        if reset_buffer:
            self.reset_buffer()
        else:
            # Empty on-policy buffers can still hold a running episode's totals.
            for buf in buffers:
                if not len(buf):
                    buf.reset()
        if reset_stats:
            self.reset_stat()
        self._mapped = None
        self._ready = _Ready(ids, Batch(obs=obs, info=info))

    def _check_rows(self, info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(info["env_id"])
        elapsed = np.asarray(info["elapsed_step"])
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "iu"
            or (ids < 0).any()
            or (ids >= self.env_num).any()
            or np.unique(ids).size != len(ids)
            or elapsed.shape != ids.shape
            or elapsed.dtype.kind not in "iu"
            or (elapsed < 0).any()
        ):
            raise ValueError("Expected unique worker IDs and a nonnegative elapsed_step per row.")
        return ids, elapsed == 0

    def validate_training_data(self) -> None:
        """Optional environment metadata is not a training target."""
        batch = self.buffer[:]
        batch.pop("info", None)
        if batch.hasnull():
            raise MalformedBufferError(
                f"Nulls in training data: {batch.isnull().apply_values_transform(np.sum)}"
            )

    def _act(self, inputs: Batch, random: bool) -> tuple[Batch, np.ndarray, Distribution | None]:
        """Only FIRST and MID observations enter the policy and the action sampler."""
        ids = inputs.info.env_id
        policy = Batch()
        dist = None
        if random:
            mapped = np.stack([self.action_space[i].sample() for i in ids])
            act = self.policy.map_action_inverse(mapped)
        else:
            obs = cast(ObsBatchProtocol, Batch(obs=inputs.obs, info=inputs.info))
            result = self.policy(obs, inputs.get("state"))
            act = to_numpy(result.act)
            if self.exploration_noise:
                act = self.policy.add_exploration_noise(act, obs)
            mapped = self.policy.map_action(act)
            policy = Batch(result.get("policy"))
            if reserved := {"step", "episode", "hidden_state"}.intersection(policy.keys()):
                raise ValueError(f"Reserved policy fields: {reserved}")
            if result.get("state") is not None:
                policy.hidden_state = result.state
            dist = result.get("dist")
            if isinstance(self._step_hook, StepHookAddActionDistribution):
                fields = self._step_hook.parameters(dist)
                policy.step = self._fields("step", fields, len(ids))

        if act.shape[:1] != ids.shape or mapped.shape[:1] != ids.shape:
            raise ValueError("The policy must return one action per observation.")
        TraceLogger.log(log, lambda: f"Action: {act}")
        return Batch(obs=inputs.obs, act=act, policy=policy), mapped, dist

    def _exchange(
        self, ready: _Ready, random: bool
    ) -> tuple[_Ready, Batch | None, Distribution | None]:
        acting = ready.inputs.info.env_id
        pending = self._pending
        step, dist = None, None
        if acting.size:
            step, mapped, dist = self._act(ready.inputs, random)
            if self._mapped is None:
                self._mapped = np.zeros((self.env_num, *mapped.shape[1:]), dtype=mapped.dtype)
            elif mapped.shape[1:] != self._mapped.shape[1:]:
                raise ValueError("The action shape cannot change during collection.")
            elif mapped.dtype != self._mapped.dtype:
                self._mapped = self._mapped.astype(mapped.dtype)
            self._mapped[acting] = mapped
            if pending is not None:
                alloc_by_keys_diff(pending.step, step, self.env_num, stack=False)
                pending.step[acting] = step
                pending.real[acting] = True
                dist = None  # Async replies need not belong to one policy call.

        # LAST slots reuse their previous mapped action. The environment ignores it.
        assert self._mapped is not None
        if acting.size or (pending is not None and pending.real.any()):
            self._ready = None  # Do not repeat an action after losing its reply.
        obs, rew, term, trunc, info = self.env.step(self._mapped[ready.ids], ready.ids)
        self._ready = None  # Even a reset-only reply consumed its request.
        ids, first = self._check_rows(info)
        last = term | trunc
        if (first & last).any():
            raise ValueError("An initial observation cannot also be terminal.")
        real = ~first
        if pending is None:
            if not np.array_equal(ids, ready.ids) or not np.array_equal(ids[real], acting):
                raise ValueError("Synchronous replies must match the submitted requests in order.")
        else:
            if not np.array_equal(real, pending.real[ids]):
                raise ValueError("Unexpected reset or action reply.")
            pending.real[ids] = False
            step = pending.step[ids[real]] if real.any() else None

        inputs = Batch(obs=obs, info=info)
        if step is not None:
            actual = inputs[real] if first.any() else inputs
            step.update(
                obs_next=actual.obs,
                info=actual.info,
                rew=rew[real],
                terminated=term[real],
                truncated=trunc[real],
                done=last[real],
            )
            # Only the recurrent state needs padding. Observations and info
            # already include FIRST rows in the right positions.
            if "hidden_state" in step.policy and (real & ~last).any():
                state = step.policy.hidden_state
                if first.any():
                    inputs.state = create_value(state, len(ids), stack=False)
                    inputs.state[np.flatnonzero(real).tolist()] = state
                else:
                    inputs.state = state
        if last.any():
            inputs = inputs[~last]
        return _Ready(ids, inputs), step, dist

    def _fields(
        self, kind: str, output: dict[str, np.ndarray] | None, n: int
    ) -> dict[str, np.ndarray]:
        """Replay targets must not disappear, broadcast or silently change dtype."""
        fields = {} if output is None else output
        if not isinstance(fields, dict):
            raise TypeError("A hook must return a dict of arrays or None.")
        for key, value in fields.items():
            if (
                not isinstance(key, str)
                or not isinstance(value, np.ndarray)
                or value.dtype.kind not in "biuf"
            ):
                raise TypeError(f"Expected a named numeric or boolean array for {kind}.{key}.")
            if value.shape[:1] != (n,) or (kind == "episode" and value.ndim != 1):
                raise ValueError(
                    f"Expected one value per transition for {kind}.{key}, got {value.shape}."
                )
        schema = {key: (value.dtype, value.shape[1:]) for key, value in fields.items()}
        if self._schemas.setdefault(kind, schema) != schema:
            raise ValueError(f"{kind} hook fields, shapes and dtypes must be fixed.")
        return fields

    def _annotate(self, env_id: int, start: int, end: int, length: int) -> None:
        assert self._episode_hook is not None
        left, right = self.buffer.subbuffer_edges[env_id : env_id + 2]
        if length > right - left:
            raise ValueError("A complete episode must fit in one replay subbuffer.")
        # Length disambiguates a full lap from an empty slice.
        indices = left + (start - left + np.arange(length)) % (right - left)
        if indices[-1] != end:
            raise ValueError("Episode no longer available in replay.")
        fields = self._fields("episode", self._episode_hook(self.buffer[indices]), length)
        if not fields:
            return
        policy = self.buffer.policy
        if "episode" not in policy:
            policy.episode = create_value(fields, self.buffer.maxsize, stack=False)
            if isinstance(self.buffer, ReplayBufferManager):
                self.buffer._set_batch_for_children()
        policy.episode[indices] = Batch(fields)

    def _store(self, step: Batch, dist: Distribution | None, stats: TCollectStats) -> None:
        ids = step.info.env_id
        if self._step_hook is not None and not isinstance(
            self._step_hook, StepHookAddActionDistribution
        ):
            snapshot = StepHookInput(
                ids.copy(),
                step.act.copy(),
                step.rew.copy(),
                step.terminated.copy(),
                step.truncated.copy(),
                dist,
            )
            fields = self._fields("step", self._step_hook(snapshot), len(ids))
            if fields:
                step.policy.step = fields

        data = cast(RolloutBatchProtocol, step)
        done = np.flatnonzero(step.done)
        self._write_incomplete = True
        indices, returns, lengths, starts = self.buffer.add(data, buffer_ids=ids)
        if self._episode_hook is not None:
            for i in done:
                self._annotate(ids[i], starts[i], indices[i], lengths[i])
        self._write_incomplete = False
        stats._record(data, dist, lengths[done], returns[done])

    def collect(
        self,
        n_step: int | None = None,
        n_episode: int | None = None,
        random: bool = False,
        render: float | None = None,
        reset_before_collect: bool = False,
        gym_reset_kwargs: dict[str, Any] | None = None,
    ) -> TCollectStats:
        """Collect real transitions, processing each received batch in full.

        Specify exactly one positive budget. Synchronous episode counts are
        exact; step counts and asynchronous episode counts are lower bounds.
        A reset-only reply counts as zero steps. Explicitly restarting here
        keeps completed replay. Reset options never affect automatic resets.
        """
        if (n_step is None) == (n_episode is None) or (n_step or n_episode or 0) <= 0:
            raise ValueError("Specify exactly one positive n_step or n_episode.")
        if self._episode_hook is not None and n_episode is None:
            raise ValueError("Episode hooks require n_episode collection.")
        if random and isinstance(self._step_hook, StepHookAddActionDistribution):
            raise ValueError("Cannot record a policy distribution for random actions.")
        if gym_reset_kwargs and not reset_before_collect:
            raise ValueError("gym_reset_kwargs require an explicit reset.")
        self._check_storage()
        if reset_before_collect:
            self.reset(reset_buffer=False, gym_reset_kwargs=gym_reset_kwargs)
        if self._ready is None:
            raise ValueError("Call reset() or pass reset_before_collect=True before collecting.")

        start = time.monotonic()
        stats = self.collect_stats_class()
        # Pending actions and replay can outlive many policy updates.
        with torch.no_grad(), torch_train_mode(self.policy, enabled=False):
            self._collect(self._ready, stats, n_step, n_episode, random, render)
        stats._finalize(time.monotonic() - start)
        self.collect_step += stats.n_collected_steps
        self.collect_episode += stats.n_collected_episodes
        self.collect_time += stats.collect_time
        if self.raise_on_nan_in_buffer:
            self.validate_training_data()
        return stats

    def _collect(
        self,
        ready: _Ready,
        stats: TCollectStats,
        n_step: int | None,
        n_episode: int | None,
        random: bool,
        render: float | None,
    ) -> None:
        quota = None if self.is_async else n_episode
        all_ids = ready.ids
        parked = ready.parked
        if parked is not None:
            # A previous call stopped before dispatch, partway through its quota.
            if quota != len(all_ids):
                raise ValueError(f"Resume with n_episode={len(all_ids)} or call reset().")
        elif quota is not None and quota < self.env_num:
            selected = all_ids[:quota]
            active = np.isin(ready.inputs.info.env_id, selected)
            parked = _Ready(all_ids, ready.inputs[~active])
            ready = _Ready(selected, ready.inputs[active])

        while True:
            ready, step, dist = self._exchange(ready, random)
            if step is not None:
                self._store(step, dist, stats)
                if render:
                    self.env.render()
                    time.sleep(render)

            if quota is not None:
                remaining = quota - stats.n_collected_episodes
                if remaining == 0:
                    # Every selected ID is at LAST. Only untouched workers
                    # have policy inputs to carry over into the next call.
                    self._ready = parked or _Ready(all_ids, ready.inputs)
                    return
                if remaining < len(ready.ids):
                    assert step is not None
                    retire = step.info.env_id[step.done][: len(ready.ids) - remaining]
                    ready = _Ready(ready.ids[~np.isin(ready.ids, retire)], ready.inputs)
                self._ready = _Ready(all_ids if parked is None else ready.ids, ready.inputs, parked)
            else:
                self._ready = ready
                if (n_step is not None and stats.n_collected_steps >= n_step) or (
                    n_episode is not None and stats.n_collected_episodes >= n_episode
                ):
                    return
