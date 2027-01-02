from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np

from tianshou.env.worker import EnvWorker


class DummyEnvWorker(EnvWorker):
    """Dummy worker used in sequential vector environments."""

    def __init__(self, env_fn: Callable[[], gym.Env]) -> None:
        self.env = env_fn()
        super().__init__(env_fn)

    def get_env_attr(self, key: str) -> Any:
        # Look the attribute up from the outermost wrapper inwards: wrappers do not forward private
        # attributes, and since gymnasium v1 they do not forward any.
        env = self.env
        while True:
            try:
                # Bypass __getattr__, through which gymnasium 0.28 wrappers, which do not have this
                # method, would return that of the wrapped environment.
                get_wrapper_attr = env.__getattribute__("get_wrapper_attr")
            except AttributeError:
                get_wrapper_attr = None
            try:
                return getattr(env, key) if get_wrapper_attr is None else get_wrapper_attr(key)
            except AttributeError:
                if not isinstance(env, gym.Wrapper):
                    break
                env = env.env
        # set_env_attr writes to the unwrapped environment, which need not be the innermost layer
        return getattr(self.env.unwrapped, key)

    def set_env_attr(self, key: str, value: Any) -> None:
        setattr(self.env.unwrapped, key, value)

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:
        if "seed" in kwargs:
            super().seed(kwargs["seed"])
        return self.env.reset(**kwargs)

    @staticmethod
    def wait(  # type: ignore
        workers: list["DummyEnvWorker"],
        wait_num: int,
        timeout: float | None = None,
    ) -> list["DummyEnvWorker"]:
        # Sequential EnvWorker objects are always ready
        return workers

    def send(self, action: np.ndarray | None, **kwargs: Any) -> None:
        if action is None:
            self.result = self.env.reset(**kwargs)
        else:
            self.result = self.env.step(action)  # type: ignore

    def seed(self, seed: int | None = None) -> list[int] | None:
        super().seed(seed)
        try:
            return self.env.seed(seed)  # type: ignore
        except (AttributeError, NotImplementedError):
            self.env.reset(seed=seed)
            return [seed]  # type: ignore

    def render(self, **kwargs: Any) -> Any:
        return self.env.render(**kwargs)

    def close_env(self) -> None:
        self.env.close()
