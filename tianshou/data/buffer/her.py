from collections.abc import Callable
from typing import Any, Union, cast

import numpy as np

from tianshou.data import Batch, ReplayBuffer
from tianshou.data.batch import IndexType
from tianshou.data.types import RolloutBatchProtocol

_SAVED_KEY = "achieved_goal_saved"
"""Key of the flags marking the rows of ``obs_next`` that hold a saved successor goal."""


def select_next_achieved_goal(
    buffer: ReplayBuffer,
    batch: RolloutBatchProtocol,
    batched: bool,
) -> np.ndarray | None:
    """Return the ``achieved_goal`` of ``obs_next`` that a HER buffer ignoring ``obs_next`` keeps.

    Call it before adding the batch, so that an invalid successor goal is rejected
    before anything is written. With ``save_only_last_obs=True`` only the last frame is
    kept, as for ``obs``.

    :param buffer: the buffer the batch will be added to.
    :param batch: the batch to add.
    :param batched: whether the batch has a leading dimension over environments.
    :return: the successor goals to store, or None if there are none to store.
    """
    if buffer._save_obs_next or "obs_next" not in batch.get_keys():
        return None
    obs, obs_next = batch.obs, batch.obs_next
    if not (
        isinstance(obs, Batch)
        and isinstance(obs_next, Batch)
        and "achieved_goal" in obs.get_keys()
        and "achieved_goal" in obs_next.get_keys()
    ):
        raise ValueError("HER buffers need obs and obs_next with an achieved_goal.")
    goal, next_goal = np.asarray(obs.achieved_goal), np.asarray(obs_next.achieved_goal)
    if buffer._save_only_last_obs:
        goal, next_goal = (goal[:, -1], next_goal[:, -1]) if batched else (goal[-1], next_goal[-1])
    if next_goal.shape != goal.shape:
        raise ValueError(
            f"The achieved_goal of obs_next has shape {next_goal.shape}, but the one of obs "
            f"has shape {goal.shape}.",
        )
    return next_goal


def store_next_achieved_goal(
    buffer: ReplayBuffer,
    next_goal: np.ndarray | None,
    insertion_indices: np.ndarray,
) -> bool:
    """Store the successor goals of transitions just added to a HER buffer ignoring ``obs_next``.

    At the end of an episode and at the newest transition, the next observation is the
    transition's own observation. The stored goal replaces it there, see
    :meth:`HERReplayBuffer._next_achieved_goal`. Each added row is flagged with whether
    it received a goal, so rows added without ``obs_next`` (including reused slots of
    the ring buffer) never use a stale or zero goal. Sampling doesn't return the stored
    goals: it still reads the next observation from the following transition.

    :param buffer: the buffer the batch was added to, which owns the data.
    :param next_goal: the result of :func:`select_next_achieved_goal` for the batch.
    :param insertion_indices: the indices the batch was added at.
    :return: whether storage was newly allocated in the buffer's data.
    """
    meta = buffer._meta
    has_obs_next = "obs_next" in meta.get_keys()
    if buffer._save_obs_next or (next_goal is None and not has_obs_next):
        return False
    allocated = False
    if not has_obs_next:
        assert isinstance(meta.obs, Batch)
        meta.obs_next = Batch(achieved_goal=np.zeros_like(meta.obs.achieved_goal))
        allocated = True
    obs_next = meta.obs_next
    assert isinstance(obs_next, Batch)
    if _SAVED_KEY not in obs_next.get_keys():
        # e.g. data from another buffer: none of its rows is known to hold a goal
        obs_next[_SAVED_KEY] = np.zeros(buffer.maxsize, dtype=bool)
        allocated = True
    obs_next[_SAVED_KEY][insertion_indices] = next_goal is not None
    if next_goal is not None:
        obs_next.achieved_goal[insertion_indices] = next_goal
    return allocated


class HERReplayBuffer(ReplayBuffer):
    """Implementation of Hindsight Experience Replay. arXiv:1707.01495.

    HERReplayBuffer is to be used with goal-based environment where the
    observation is a dictionary with keys ``observation``, ``achieved_goal`` and
    ``desired_goal``. Currently support only HER's future strategy, online sampling.

    :param size: the size of the replay buffer.
    :param compute_reward_fn: a function that takes 2 ``np.array`` arguments,
        ``acheived_goal`` and ``desired_goal``, and returns rewards as ``np.array``.
        The two arguments are of shape (batch_size, ...original_shape) and the returned
        rewards must be of shape (batch_size,).
    :param horizon: the maximum number of steps in an episode.
    :param future_k: the 'k' parameter introduced in the paper. In short, there
        will be at most k episodes that are re-written for every 1 unaltered episode
        during the sampling.

    .. seealso::

        Please refer to :class:`~tianshou.data.ReplayBuffer` for other APIs' usage.
    """

    def __init__(
        self,
        size: int,
        compute_reward_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        horizon: int,
        future_k: float = 8.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(size, **kwargs)
        self.horizon = horizon
        self.future_p = 1 - 1 / future_k
        self.compute_reward_fn = compute_reward_fn
        self._original_meta = Batch()
        self._altered_indices = np.array([])

    def _restore_original_data(self, batch: RolloutBatchProtocol, indices: np.ndarray) -> None:
        if self._altered_indices.size == 0:
            return
        _, batch_indices, cache_indices = np.intersect1d(
            indices, self._altered_indices, return_indices=True
        )
        cache_index = cast(IndexType, np.unravel_index(cache_indices, self._altered_indices.shape))
        self._assign_original_data(batch, batch_indices, cache_index)

    def _assign_original_data(
        self, batch: RolloutBatchProtocol, batch_indices: IndexType, cache_indices: IndexType
    ) -> None:
        batch.rew[batch_indices] = self._original_meta["rew"][cache_indices]
        keys = ("obs", "obs_next") if self._save_obs_next else ("obs",)
        for key in keys:
            batch[key]["desired_goal"][batch_indices] = self._original_meta[key]["desired_goal"][
                cache_indices
            ]

    def _restore_cache(self) -> None:
        """Write cached original goals and rewards back to `self._meta`.

        It's called everytime before 'writing', 'sampling' or 'saving' the buffer.
        """
        if not hasattr(self, "_altered_indices"):
            return

        if self._altered_indices.size == 0:
            return
        self._assign_original_data(self._meta, self._altered_indices, slice(None))
        # Clean
        self._original_meta = Batch()
        self._altered_indices = np.array([])

    def reset(self, keep_statistics: bool = False) -> None:
        self._restore_cache()
        return super().reset(keep_statistics)

    def save_hdf5(self, path: str, compression: str | None = None) -> None:
        self._restore_cache()
        return super().save_hdf5(path, compression)

    def set_batch(self, batch: RolloutBatchProtocol) -> None:
        self._restore_cache()
        return super().set_batch(batch)

    def update(self, buffer: Union["HERReplayBuffer", "ReplayBuffer"]) -> np.ndarray:
        """Move the data from the given buffer to the current buffer.

        With ``ignore_obs_next=True``, the goal achieved after the last transition of an
        episode is only known for rows added with ``obs_next`` to a HER buffer (see
        :func:`store_next_achieved_goal`). A buffer that doesn't keep these goals, such
        as a plain :class:`~tianshou.data.ReplayBuffer`, provides none, even if every
        transition had ``obs_next``. Episodes that end inside the imported data are then
        never relabeled. To relabel transitions known to be complete, :meth:`add` them
        with their ``obs_next`` instead.
        """
        self._restore_cache()
        return super().update(buffer)

    def add(
        self,
        batch: RolloutBatchProtocol,
        buffer_ids: np.ndarray | list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._restore_cache()
        next_goal = select_next_achieved_goal(self, batch, batched=buffer_ids is not None)
        result = super().add(batch, buffer_ids)
        store_next_achieved_goal(self, next_goal, result[0])
        return result

    def _update_state_pre_add(
        self, rew: float | np.ndarray, done: bool
    ) -> tuple[int, float, int, int]:
        self._restore_cache()
        return super()._update_state_pre_add(rew, done)

    def sample_indices(self, batch_size: int | None) -> np.ndarray:
        """Get a random sample of index with size = batch_size.

        Return all available indices in the buffer if batch_size is 0; return an \
        empty numpy array if batch_size < 0 or no available index can be sampled. \
        Additionally, some episodes of the sampled transitions will be re-written \
        according to HER.
        """
        self._restore_cache()
        indices = super().sample_indices(batch_size=batch_size)
        self.rewrite_transitions(indices.copy())
        return indices

    def rewrite_transitions(self, indices: np.ndarray) -> None:
        """Re-write the goal of some sampled transitions' episodes according to HER.

        Currently applies only HER's 'future' strategy. The new goals will be written \
        directly to the internal batch data temporarily and will be restored right \
        before the next sampling or when using some of the buffer's method (e.g. \
        `add`, `save_hdf5`, etc.). This is to make sure that n-step returns \
        calculation etc., performs correctly without additional alteration.
        """
        if indices.size == 0:
            return

        # Sort indices keeping chronological order
        indices[indices < self._insertion_idx] += self.maxsize
        indices = np.sort(indices)
        indices[indices >= self.maxsize] -= self.maxsize

        # Construct episode trajectories
        indices = [indices]
        for _ in range(self.horizon - 1):
            indices.append(self.next(indices[-1]))
        indices = np.stack(indices)

        # Calculate future timestep to use
        current = indices[0]
        terminal = indices[-1]
        episodes_len = (terminal - current + self.maxsize) % self.maxsize
        future_offset = np.random.uniform(size=len(indices[0])) * episodes_len
        future_offset = np.round(future_offset).astype(int)
        future_t = (current + future_offset) % self.maxsize

        # Compute indices
        #   open indices are used to find longest, unique trajectories among
        #   presented episodes
        unique_ep_open_indices = np.sort(np.unique(terminal, return_index=True)[1])
        unique_ep_indices = indices[:, unique_ep_open_indices]
        #   close indices are used to find max future_t among presented episodes
        unique_ep_close_indices = np.hstack([(unique_ep_open_indices - 1)[1:], len(terminal) - 1])
        #   episode indices that will be altered
        her_ep_indices = np.random.choice(
            len(unique_ep_open_indices),
            size=int(len(unique_ep_open_indices) * self.future_p),
            replace=False,
        )

        if her_ep_indices.size == 0:
            return

        # Rows of the selected episodes, including the rows stacked as earlier frames
        # of their first sampled row. Those precede it in the same episode and get the
        # same goal. Only these rows are cached and rewritten.
        ep_indices = unique_ep_indices[:, her_ep_indices]
        for _ in range(self.stack_num - 1):
            ep_indices = np.vstack([self.prev(ep_indices[0]), ep_indices])

        # The goals achieved after the episodes' transitions. An episode whose last
        # transition has no known successor keeps its original goal and rewards, as
        # there is no goal to relabel it with consistently.
        ep_next_achieved_goal, ep_next_known = self._next_achieved_goal(ep_indices)
        relabeled = ep_next_known.all(axis=0)
        if not relabeled.any():
            return
        ep_indices = ep_indices[:, relabeled]
        ep_next_achieved_goal = ep_next_achieved_goal[:, relabeled]
        # The new goals: the goals achieved after the episodes' future time steps
        future_indices = future_t[unique_ep_close_indices[her_ep_indices[relabeled]]]
        new_goal, _ = self._next_achieved_goal(future_indices)

        # Cache original meta
        self._altered_indices = ep_indices.copy()
        self._original_meta = cast(Batch, self._meta[self._altered_indices])

        # Copy original obs of the episodes. They are read from the storage, without
        # frame stacking, as they are written back there.
        # to satisfy mypy
        # TODO: add protocol covering these batches
        assert isinstance(self._meta.obs, Batch)
        ep_obs = self._meta.obs[ep_indices]

        # Re-assign goals and rewards via broadcast assignment
        ep_obs.desired_goal[:] = new_goal[None]
        ep_rew = self._compute_reward(ep_next_achieved_goal, ep_obs.desired_goal)

        # Sanity check
        assert ep_obs.desired_goal.shape[:2] == ep_indices.shape
        assert ep_obs.achieved_goal.shape[:2] == ep_indices.shape
        assert ep_rew.shape == ep_indices.shape

        # Re-write meta. The rewards are converted to the stored dtype on assignment.
        self._meta.obs[ep_indices] = ep_obs
        if self._save_obs_next:
            assert isinstance(self._meta.obs_next, Batch)
            ep_obs_next = self._meta.obs_next[ep_indices]
            ep_obs_next.desired_goal[:] = new_goal[None]
            self._meta.obs_next[ep_indices] = ep_obs_next
        self._meta.rew[ep_indices] = ep_rew

    def _next_achieved_goal(self, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the goals achieved by the next observations of the given transitions.

        With stored ``obs_next``, they are read from it. With ``ignore_obs_next=True``,
        the next observation is the following transition's, except at the end of an
        episode and at the newest transition. There the goal saved by
        :func:`store_next_achieved_goal` is used if the row received one; otherwise the
        successor is unknown.

        :return: the goals, and whether each of them is known. Unknown goals hold the
            transition's own achieved goal.
        """
        keys = self._meta.get_keys()
        if self._save_obs_next and "obs_next" in keys:
            assert isinstance(self._meta.obs_next, Batch)
            return self._meta.obs_next.achieved_goal[indices], np.ones(indices.shape, dtype=bool)
        assert isinstance(self._meta.obs, Batch)
        next_indices = self.next(indices)
        next_goal = self._meta.obs.achieved_goal[next_indices]
        known = next_indices != indices
        obs_next = self._meta.obs_next if "obs_next" in keys else None
        if isinstance(obs_next, Batch) and _SAVED_KEY in obs_next.get_keys():
            saved = ~known & obs_next[_SAVED_KEY][indices]
            next_goal[saved] = obs_next.achieved_goal[indices[saved]]
            known |= saved
        return next_goal, known

    def _compute_reward(
        self,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray,
        lead_dims: int = 2,
    ) -> np.ndarray:
        lead_shape = desired_goal.shape[:lead_dims]
        g = desired_goal.reshape(-1, *desired_goal.shape[lead_dims:])
        ag = achieved_goal.reshape(-1, *achieved_goal.shape[lead_dims:])
        rewards = self.compute_reward_fn(ag, g)
        return rewards.reshape(*lead_shape, *rewards.shape[1:])
