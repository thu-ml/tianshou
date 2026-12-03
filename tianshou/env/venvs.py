from collections.abc import Callable, Sequence
from typing import Any, Literal

import gymnasium as gym
import numpy as np
import torch

from tianshou.data.batch import Batch
from tianshou.env.utils import ENV_TYPE, gym_new_venv_step_type
from tianshou.env.worker import (
    DummyEnvWorker,
    EnvWorker,
    RayEnvWorker,
    SubprocEnvWorker,
)

GYM_RESERVED_KEYS = [
    "metadata",
    "reward_range",
    "spec",
    "action_space",
    "observation_space",
]


def _stack_observations(observations: Sequence[Any]) -> np.ndarray:
    try:
        return np.stack(observations)
    except ValueError:
        # With unequal shapes, an object array would retain views into worker memory.
        result = np.empty(len(observations), dtype=object)
        for i, obs in enumerate(observations):
            result[i] = obs.copy() if isinstance(obs, np.ndarray) else obs
        return result


class BaseVectorEnv:
    """Base class for vectorized environments.

    Usage:
    ::

        env_num = 8
        envs = DummyVectorEnv([lambda: gym.make(task) for _ in range(env_num)])
        assert len(envs) == env_num

    It accepts a list of environment generators. In other words, an environment
    generator ``efn`` of a specific task means that ``efn()`` returns the
    environment of the given task, for example, ``gym.make(task)``.

    All of the VectorEnv must inherit :class:`~tianshou.env.BaseVectorEnv`.
    Here are some other usages:
    ::

        envs.seed(2)  # which is equal to the next line
        envs.seed([2, 3, 4, 5, 6, 7, 8, 9])  # set specific seed for each env
        obs, info = envs.reset()  # reset all environments
        obs, info = envs.reset([0, 5, 7])  # reset 3 specific environments
        obs, rew, terminated, truncated, info = envs.step([1] * 8)
        envs.render()  # render all environments
        envs.close()  # close all environments

    .. warning::

        If you use your own environment, please make sure the ``seed`` method
        is set up properly, e.g.,
        ::

            def seed(self, seed):
                np.random.seed(seed)

        Otherwise, the outputs of these envs may be the same with each other.

    :param env_fns: a list of callable envs, ``env_fns[i]()`` generates the i-th env.
    :param worker_fn: a callable worker, ``worker_fn(env_fns[i])`` generates a
        worker which contains the i-th env.
    :param wait_num: use in asynchronous simulation if the time cost of
        ``env.step`` varies with time and synchronously waiting for all
        environments to finish a step is time-wasting. In that case, we can
        return when ``wait_num`` environments finish a step and keep on
        simulation in these environments. If ``None``, asynchronous simulation
        is disabled; else, ``1 <= wait_num <= env_num``.
    :param timeout: use in asynchronous simulation same as above, in each
        vectorized step it only deal with those environments spending time
        within ``timeout`` seconds.
    """

    def __init__(
        self,
        env_fns: Sequence[Callable[[], ENV_TYPE]],
        worker_fn: Callable[[Callable[[], ENV_TYPE]], EnvWorker],
        wait_num: int | None = None,
        timeout: float | None = None,
    ) -> None:
        self._env_fns = env_fns
        # A VectorEnv contains a pool of EnvWorkers, which corresponds to
        # interact with the given envs (one worker <-> one env).
        self.workers = [worker_fn(fn) for fn in env_fns]
        self.worker_class = type(self.workers[0])
        assert issubclass(self.worker_class, EnvWorker)
        assert all(isinstance(w, self.worker_class) for w in self.workers)

        self.env_num = len(env_fns)
        self.wait_num = wait_num or len(env_fns)
        assert 1 <= self.wait_num <= len(env_fns), (
            f"wait_num should be in [1, {len(env_fns)}], but got {wait_num}"
        )
        self.timeout = timeout
        assert self.timeout is None or self.timeout > 0, (
            f"timeout is {timeout}, it should be positive if provided!"
        )
        self.is_async = self.wait_num != len(env_fns) or timeout is not None
        self._waiting: dict[EnvWorker, int] = {}
        # Zero means that the next request starts an episode, not an action.
        self._next_step = np.zeros(self.env_num, dtype=int)
        self.is_closed = False

    def _assert_is_not_closed(self) -> None:
        assert not self.is_closed, (
            f"Methods of {self.__class__.__name__} cannot be called after close."
        )

    def __len__(self) -> int:
        """Return len(self), which is the number of environments."""
        return self.env_num

    def __getattribute__(self, key: str) -> Any:
        """Switch the attribute getter depending on the key.

        Any class who inherits ``gym.Env`` will inherit some attributes, like
        ``action_space``. However, we would like the attribute lookup to go straight
        into the worker (in fact, this vector env's action_space is always None).
        """
        if key in GYM_RESERVED_KEYS:  # reserved keys in gym.Env
            return self.get_env_attr(key)
        return super().__getattribute__(key)

    def get_env_attr(
        self,
        key: str,
        id: int | list[int] | np.ndarray | None = None,
    ) -> list[Any]:
        """Get an attribute from the underlying environments.

        If id is an int, retrieve the attribute denoted by key from the environment
        underlying the worker at index id. The result is returned as a list with one
        element. Otherwise, retrieve the attribute for all workers at indices id and
        return a list that is ordered correspondingly to id.

        :param str key: The key of the desired attribute.
        :param id: Indice(s) of the desired worker(s). Default to None for all env_id.

        :return list: The list of environment attributes.
        """
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        self._assert_id(id)

        return [self.workers[j].get_env_attr(key) for j in id]

    def set_env_attr(
        self,
        key: str,
        value: Any,
        id: int | list[int] | np.ndarray | None = None,
    ) -> None:
        """Set an attribute in the underlying environments.

        If id is an int, set the attribute denoted by key from the environment
        underlying the worker at index id to value.
        Otherwise, set the attribute for all workers at indices id.

        :param str key: The key of the desired attribute.
        :param Any value: The new value of the attribute.
        :param id: Indice(s) of the desired worker(s). Default to None for all env_id.
        """
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        self._assert_id(id)
        for j in id:
            self.workers[j].set_env_attr(key, value)

    def _wrap_id(
        self,
        id: int | list[int] | np.ndarray | None = None,
    ) -> list[int] | np.ndarray:
        if id is None:
            return list(range(self.env_num))
        return [id] if np.isscalar(id) else id  # type: ignore

    def _assert_id(self, ids: list[int] | np.ndarray) -> None:
        if not len(ids) or len(set(ids)) != len(ids):
            raise ValueError("Expected distinct, non-empty environment IDs.")
        for i in ids:
            if not 0 <= i < self.env_num or self.workers[i] in self._waiting:
                raise ValueError(f"Environment {i} is not available for a new request.")

    def _start_reset(self, env_id: int | list[int] | np.ndarray | None, **kwargs: Any) -> None:
        if env_id is None:
            # A full restart is a barrier: no reply from the old run may survive.
            while self._waiting:
                worker, _ = self._waiting.popitem()
                worker.recv()
        ids = self._wrap_id(env_id)
        self._submit(ids, None, **kwargs)

    def reset(
        self,
        env_id: int | list[int] | np.ndarray | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the requested workers and wait for all of them, in request order."""
        self._assert_is_not_closed()
        self._start_reset(env_id, **kwargs)
        workers = [self.workers[i] for i in self._wrap_id(env_id)]
        obs, _, _, _, info = self._receive(workers)
        return obs, info

    def async_reset(self, **kwargs: Any) -> None:
        """Start fresh episodes for all workers. Retrieve the initial rows with recv()."""
        self._assert_is_not_closed()
        self._start_reset(None, **kwargs)

    def send(
        self,
        action: np.ndarray | torch.Tensor,
        env_id: int | list[int] | np.ndarray | None = None,
    ) -> None:
        """Submit one request per ID. The request after a terminal step ignores its action."""
        self._assert_is_not_closed()
        ids = self._wrap_id(env_id)
        if len(action) != len(ids):
            raise ValueError("Expected one action per environment ID.")
        self._submit(ids, action)

    def _submit(
        self,
        ids: list[int] | np.ndarray,
        action: np.ndarray | torch.Tensor | None,
        **kwargs: Any,
    ) -> None:
        self._assert_id(ids)
        if action is None:
            self._next_step[ids] = 0
        try:
            for row, i in enumerate(ids):
                worker = self.workers[i]
                act = action[row] if action is not None and self._next_step[i] else None
                worker.send(act, **kwargs)
                self._waiting[worker] = i
        except Exception:
            # Drain just this submission. Older async requests are still valid.
            for i in ids:
                worker = self.workers[i]
                if worker in self._waiting:
                    del self._waiting[worker]
                    worker.recv()
            raise

    def recv(self) -> gym_new_venv_step_type:
        """Receive the next batch, including any initial observations (elapsed_step == 0)."""
        self._assert_is_not_closed()
        if not self._waiting:
            raise RuntimeError("No pending requests. Call send() or async_reset() first.")
        workers = list(self._waiting)
        if not self.is_async:
            return self._receive(workers)
        ready: list[EnvWorker] = []
        while not ready:
            ready = self.worker_class.wait(workers, min(self.wait_num, len(workers)), self.timeout)
        return self._receive(ready)

    def _receive(self, workers: list[EnvWorker]) -> gym_new_venv_step_type:
        ids = np.array([self._waiting.pop(w) for w in workers])
        elapsed = self._next_step[ids]
        results = [w.recv() for w in workers]
        if (elapsed == 0).any():
            # Mixed batches can contain vector rewards and two-item reset replies.
            zero = np.zeros_like(next((r[1] for r in results if len(r) == 5), 0.0))
            for i, result in enumerate(results):
                if len(result) == 2:
                    results[i] = result[0], zero, np.array(False), np.array(False), result[1]
        obs, rew, terminated, truncated, infos = zip(*results, strict=True)
        if isinstance(obs[0], tuple):
            raise TypeError("Use arrays or dictionaries instead of tuple observations.")
        term, trunc = np.stack(terminated), np.stack(truncated)
        info: Batch = Batch.stack(infos)
        info.env_id = ids
        info.elapsed_step = elapsed
        result = _stack_observations(obs), np.stack(rew), term, trunc, info.to_dict()
        self._next_step[ids] = np.where(term | trunc, 0, elapsed + 1)
        return result

    def step(
        self,
        action: np.ndarray | torch.Tensor,
        env_id: int | list[int] | np.ndarray | None = None,
    ) -> gym_new_venv_step_type:
        """Send actions and receive a batch. Each row belongs to its info["env_id"].

        Like EnvPool, a request before the first step or after termination or
        truncation returns the initial observation, zero reward and false flags.
        In async mode replies may include workers submitted in earlier calls.
        """
        self.send(action, env_id)
        return self.recv()

    def seed(self, seed: int | list[int] | None = None) -> list[list[int] | None]:
        """Set the seed for all environments.

        Accept ``None``, an int (which will extend ``i`` to
        ``[i, i + 1, i + 2, ...]``) or a list.

        :return: The list of seeds used in this env's random number generators.
            The first value in the list should be the "main" seed, or the value
            which a reproducer pass to "seed".
        """
        self._assert_is_not_closed()
        seed_list: list[None] | list[int]
        if seed is None:
            seed_list = [seed] * self.env_num
        elif isinstance(seed, int):
            seed_list = [seed + i for i in range(self.env_num)]
        else:
            seed_list = seed
        return [w.seed(s) for w, s in zip(self.workers, seed_list, strict=True)]

    def render(self, **kwargs: Any) -> list[Any]:
        """Render all of the environments."""
        self._assert_is_not_closed()
        if self._waiting:
            raise RuntimeError(
                f"Environments {list(self._waiting.values())} are still stepping, cannot render them now.",
            )
        return [w.render(**kwargs) for w in self.workers]

    def close(self) -> None:
        """Close all of the environments.

        This function will be called only once (if not, it will be called during
        garbage collected). This way, ``close`` of all workers can be assured.
        """
        self._assert_is_not_closed()
        for w in self.workers:
            w.close()
        self.is_closed = True


class DummyVectorEnv(BaseVectorEnv):
    """Dummy vectorized environment wrapper, implemented in for-loop.

    This has the same interface as true vectorized environment, but the rollout does not happen in parallel.
    So, all workers just wait for each other and the environment is as efficient as using a single environment.
    This can be useful for testing or for demonstration purposes.

    A rare use-case would be using vector based interface, but parallelization is not desired
    (e.g. because of too much overhead). However, in such cases one should consider using a single environment.

    .. seealso::

        Please refer to :class:`~tianshou.env.BaseVectorEnv` for other APIs' usage.
    """

    def __init__(
        self,
        env_fns: Sequence[Callable[[], ENV_TYPE]],
        wait_num: int | None = None,
        timeout: float | None = None,
    ) -> None:
        super().__init__(env_fns, DummyEnvWorker, wait_num, timeout)


class SubprocVectorEnv(BaseVectorEnv):
    """Vectorized environment wrapper based on subprocess.

    .. seealso::

        Please refer to :class:`~tianshou.env.BaseVectorEnv` for other APIs' usage.

        Additional arguments are:

        :param share_memory: whether to share memory between the main process and the worker process. Allows for
            shared buffers to exchange observations
        :param context: the context to use for multiprocessing. Usually it's fine to use the default context, but
            `spawn` as well as `fork` can have non-obvious side effects, see for example
            https://github.com/google-deepmind/mujoco/issues/742, or
            https://github.com/Farama-Foundation/Gymnasium/issues/222.
            Consider using 'fork' when using macOS and additional parallelization, for example via joblib.
            Defaults to None, which will use the default system context.
    """

    def __init__(
        self,
        env_fns: Sequence[Callable[[], ENV_TYPE]],
        wait_num: int | None = None,
        timeout: float | None = None,
        share_memory: bool = False,
        context: Literal["fork", "spawn"] | None = None,
    ) -> None:
        def worker_fn(fn: Callable[[], gym.Env]) -> SubprocEnvWorker:
            return SubprocEnvWorker(fn, share_memory=share_memory, context=context)

        super().__init__(
            env_fns,
            worker_fn,
            wait_num,
            timeout,
        )


class ShmemVectorEnv(BaseVectorEnv):
    """Optimized SubprocVectorEnv with shared buffers to exchange observations.

    ShmemVectorEnv has exactly the same API as SubprocVectorEnv.

    .. seealso::

        Please refer to :class:`~tianshou.env.BaseVectorEnv` for other APIs' usage.
    """

    def __init__(
        self,
        env_fns: Sequence[Callable[[], ENV_TYPE]],
        wait_num: int | None = None,
        timeout: float | None = None,
    ) -> None:
        def worker_fn(fn: Callable[[], gym.Env]) -> SubprocEnvWorker:
            return SubprocEnvWorker(fn, share_memory=True)

        super().__init__(env_fns, worker_fn, wait_num, timeout)


class RayVectorEnv(BaseVectorEnv):
    """Vectorized environment wrapper based on ray.

    This is a choice to run distributed environments in a cluster.

    .. seealso::

        Please refer to :class:`~tianshou.env.BaseVectorEnv` for other APIs' usage.
    """

    def __init__(
        self,
        env_fns: Sequence[Callable[[], ENV_TYPE]],
        wait_num: int | None = None,
        timeout: float | None = None,
    ) -> None:
        try:
            import ray
        except ImportError as exception:
            raise ImportError(
                "Please install ray to support RayVectorEnv: pip install ray",
            ) from exception
        if not ray.is_initialized():
            ray.init()
        super().__init__(env_fns, lambda env_fn: RayEnvWorker(env_fn), wait_num, timeout)
