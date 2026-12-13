"""Run a full batch of Python environments with EnvPool's send/receive API."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ._types import Array, Columns

if TYPE_CHECKING:
    from gymnasium import Env


class SubprocVectorEnv:
    """Run single-player Python environments in separate processes.

    All workers reply together in creation order. After an episode ends,
    the next step of that worker returns a reset observation. Close the pool
    when finished, for example with ``contextlib.closing``.

    Args:
        env_fns: One zero-argument Gymnasium environment factory per worker.
        seed: Base seed or one seed per worker for ``async_reset``.
        **opts: Additional Gymnasium ``AsyncVectorEnv`` options such as
            ``context``. The adapter sets ``autoreset_mode``.
    """

    def __init__(
        self,
        env_fns: Sequence[Callable[[], Env[Any, Any]]],
        *,
        seed: int | list[int | None] | None = None,
        **opts: Any,
    ) -> None:
        from gymnasium.vector import AsyncVectorEnv, AutoresetMode

        self.env = AsyncVectorEnv(env_fns, autoreset_mode=AutoresetMode.NEXT_STEP, **opts)
        self.config = {"max_num_players": 1}
        self.action_space = self.env.single_action_space
        self.ids = np.arange(self.env.num_envs, dtype=np.int32)
        self.seed = seed

    def __len__(self) -> int:
        return len(self.ids)

    def async_reset(self) -> None:
        """Request a reset of every worker. Read the resulting observations with ``recv``."""
        self.env.reset_async(seed=self.seed)
        self.resetting = True

    def send(self, action: Array, env_id: Array) -> None:
        """Send one action per worker with all environment IDs in creation order."""
        if not np.array_equal(env_id, self.ids):
            raise ValueError("expected all environments in order")
        self.env.step_async(action)
        self.resetting = False

    def recv(self) -> tuple[Any, Array, Array, Array, Columns]:
        """Wait for ``(obs, rew, terminated, truncated, info)`` with ``info["env_id"]``."""
        if self.resetting:
            obs, info = self.env.reset_wait()
            rew = np.zeros(len(self), np.float32)
            term, trunc = np.zeros(len(self), bool), np.zeros(len(self), bool)
        else:
            obs, rew, term, trunc, info = self.env.step_wait()
            rew = rew.astype(np.float32, copy=False)
        return obs, rew, term, trunc, dict(info, env_id=self.ids)

    def close(self) -> None:
        """Close the worker processes."""
        self.env.close()
