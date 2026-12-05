"""Run a full batch of Python environments with EnvPool's send/receive API."""

import numpy as np


class SubprocVectorEnv:
    def __init__(self, env_fns, *, seed=None, **opts):
        from gymnasium.vector import AsyncVectorEnv, AutoresetMode

        self.env = AsyncVectorEnv(
            env_fns, autoreset_mode=AutoresetMode.NEXT_STEP, **opts
        )
        self.config = {"max_num_players": 1}
        self.action_space = self.env.single_action_space
        self.ids = np.arange(self.env.num_envs, dtype=np.int32)
        self.seed = seed

    def __len__(self):
        return len(self.ids)

    def async_reset(self):
        self.env.reset_async(seed=self.seed)
        self.resetting = True

    def send(self, action, env_id):
        if not np.array_equal(env_id, self.ids):
            raise ValueError("expected all environments in order")
        self.env.step_async(action)
        self.resetting = False

    def recv(self):
        if self.resetting:
            obs, info = self.env.reset_wait()
            rew = np.zeros(len(self), np.float32)
            term, trunc = np.zeros(len(self), bool), np.zeros(len(self), bool)
        else:
            obs, rew, term, trunc, info = self.env.step_wait()
            rew = rew.astype(np.float32, copy=False)
        return obs, rew, term, trunc, dict(info, env_id=self.ids)

    def close(self):
        self.env.close()
