import sys
import time
from collections.abc import Callable
from copy import deepcopy
from typing import Any, Literal

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.spaces.discrete import Discrete

from test.base.env import MoveToRightEnv, NXEnv
from tianshou.data import Batch
from tianshou.env import (
    ContinuousToDiscrete,
    DummyVectorEnv,
    MultiDiscreteToDiscrete,
    RayVectorEnv,
    ShmemVectorEnv,
    SubprocVectorEnv,
    VectorEnvNormObs,
)
from tianshou.env.gym_wrappers import TruncatedAsTerminated
from tianshou.env.venvs import BaseVectorEnv
from tianshou.utils import RunningMeanStd

try:
    import envpool
except ImportError:
    envpool = None


def has_ray() -> bool:
    try:
        import ray  # noqa: F401

        return True
    except ImportError:
        return False


def recurse_comp(a: np.ndarray | list | tuple | dict, b: Any) -> np.bool_ | bool | None:
    try:
        if isinstance(a, np.ndarray):
            if a.dtype == object:
                return np.array([recurse_comp(m, n) for m, n in zip(a, b, strict=True)]).all()
            return np.allclose(a, b)
        if isinstance(a, list | tuple):
            return np.array([recurse_comp(m, n) for m, n in zip(a, b, strict=True)]).all()
        if isinstance(a, dict):
            return np.array([recurse_comp(a[k], b[k]) for k in a]).all()
    except Exception:
        return False


def test_async_env(size: int = 10000, num: int = 8, sleep: float = 0.1) -> None:
    # simplify the test case, just keep stepping
    env_fns = [
        lambda i=i: MoveToRightEnv(size=i, sleep=sleep, random_sleep=True)
        for i in range(size, size + num)
    ]
    test_cls = [SubprocVectorEnv, ShmemVectorEnv]
    if has_ray():
        test_cls += [RayVectorEnv]
    for cls in test_cls:
        v = cls(env_fns, wait_num=num // 2, timeout=1e-3)
        v.seed(None)
        v.reset()
        # for a random variable u ~ U[0, 1], let v = max{u1, u2, ..., un}
        # P(v <= x) = x^n (0 <= x <= 1), pdf of v is nx^{n-1}
        # expectation of v is n / (n + 1)
        # for a synchronous environment, the following actions should take
        # about 7 * sleep * num / (num + 1) seconds
        # for async simulation, the analysis is complicated, but the time cost
        # should be smaller
        action_list = [1] * num + [0] * (num * 2) + [1] * (num * 4)
        current_idx_start = 0
        act = action_list[:num]
        env_ids = list(range(num))
        o = []
        spent_time = time.time()
        while current_idx_start < len(action_list):
            (
                A,
                B,
                C,
                D,
                E,
            ) = v.step(action=act, env_id=env_ids)
            b = Batch({"obs": A, "rew": B, "terminate": C, "truncated": D, "info": E})
            env_ids = b.info.env_id
            o.append(b)
            current_idx_start += len(act)
            # len of action may be smaller than len(A) in the end
            act = action_list[current_idx_start : current_idx_start + len(A)]
            # truncate env_ids with the first terms
            # typically len(env_ids) == len(A) == len(action), except for the
            # last batch when actions are not enough
            env_ids = env_ids[: len(act)]
        spent_time = time.time() - spent_time
        Batch.cat(o)
        v.close()
        # assure 1/7 improvement
        if sys.platform == "linux" and cls != RayVectorEnv:
            # macOS/Windows cannot pass this check
            assert spent_time < 6.0 * sleep * num / (num + 1)


def test_async_check_id(
    size: int = 100,
    num: int = 4,
    sleep: float = 0.2,
    timeout: float = 0.7,
) -> None:
    env_fns = [
        lambda: MoveToRightEnv(size=size, sleep=sleep * 2),
        lambda: MoveToRightEnv(size=size, sleep=sleep * 3),
        lambda: MoveToRightEnv(size=size, sleep=sleep * 5),
        lambda: MoveToRightEnv(size=size, sleep=sleep * 7),
    ]
    test_cls = [SubprocVectorEnv, ShmemVectorEnv]
    if has_ray():
        test_cls += [RayVectorEnv]
    total_pass = 0
    for cls in test_cls:
        pass_check = 1
        v = cls(env_fns, wait_num=num - 1, timeout=timeout)
        t = time.time()
        v.reset()
        t = time.time() - t
        print(f"{cls} reset {t}")
        if t > sleep * 9:  # huge than maximum sleep time (7 sleep)
            pass_check = 0
        expect_result = [
            [0, 1],
            [0, 1, 2],
            [0, 1, 3],
            [0, 1, 2],
            [0, 1],
            [0, 2, 3],
            [0, 1],
        ]
        ids = np.arange(num)
        for res in expect_result:
            t = time.time()
            _, _, _, _, info = v.step([1] * len(ids), ids)
            t = time.time() - t
            ids = info["env_id"]
            print(ids, t)
            if not (
                len(ids) == len(res)
                and np.allclose(sorted(ids), res)
                and (t < timeout) == (len(res) == num - 1)
            ):
                pass_check = 0
                break
        total_pass += pass_check
    if sys.platform == "linux":  # Windows/macOS may not pass this check
        assert total_pass >= 2


def test_vecenv(size: int = 10, num: int = 8, sleep: float = 0.001) -> None:
    env_fns = [
        lambda i=i: MoveToRightEnv(size=i, sleep=sleep, recurse_state=True)
        for i in range(size, size + num)
    ]
    venv = [
        DummyVectorEnv(env_fns),
        SubprocVectorEnv(env_fns),
        ShmemVectorEnv(env_fns),
    ]
    if has_ray() and sys.platform == "linux":
        venv += [RayVectorEnv(env_fns)]
    for v in venv:
        v.seed(0)
    action_list = [1] * 5 + [0] * 10 + [1] * 20
    for a in action_list:
        o = []
        for v in venv:
            A, B, C, D, E = v.step(np.array([a] * num))
            if sum(C + D):
                A, _ = v.reset(np.where(C + D)[0])
            o.append([A, B, C, D, E])
        for index, infos in enumerate(zip(*o, strict=True)):
            if index == 4:  # do not check info here
                continue
            for info in infos:
                assert recurse_comp(infos[0], info)

    def assert_get(v: BaseVectorEnv, expected: list) -> None:
        assert v.get_env_attr("size") == expected
        assert v.get_env_attr("size", id=0) == [expected[0]]
        assert v.get_env_attr("size", id=[0, 1, 2]) == expected[:3]

    for v in venv:
        assert_get(v, list(range(size, size + num)))
        assert v.env_num == num
        assert v.action_space == [Discrete(2)] * num

        v.set_env_attr("size", 0)
        assert_get(v, [0] * num)

        v.set_env_attr("size", 1, 0)
        assert_get(v, [1] + [0] * (num - 1))

        v.set_env_attr("size", 2, [1, 2, 3])
        assert_get(v, [1] + [2] * 3 + [0] * (num - 4))

    for v in venv:
        v.close()


def test_attr_unwrapped() -> None:
    training_envs = DummyVectorEnv([lambda: gym.make("CartPole-v1")])
    training_envs.set_env_attr("test_attribute", 1337)
    assert training_envs.get_env_attr("test_attribute") == [1337]
    assert hasattr(training_envs.workers[0].env.unwrapped, "test_attribute")  # type: ignore


def test_env_obs_dtype() -> None:
    def create_env(i: int, t: str) -> Callable[[], NXEnv]:
        return lambda: NXEnv(i, t)

    for obs_type in ["array", "object"]:
        envs = SubprocVectorEnv([create_env(x, obs_type) for x in [5, 10, 15, 20]])
        obs, info = envs.reset()
        assert obs.dtype == object
        obs = envs.step(np.array([1, 1, 1, 1]))[0]
        assert obs.dtype == object


@pytest.mark.parametrize("observation_kind", ["dict", "nested", "array", "ragged"])
def test_shmem_observation_is_not_overwritten(observation_kind: str) -> None:
    retained: list[tuple[np.ndarray, list[Any]]] = []

    def check(observations: np.ndarray, positions: list[int]) -> None:
        for previous, snapshot in retained:
            np.testing.assert_equal(list(previous), snapshot)
        for obs, position in zip(observations, positions, strict=True):
            state = obs["index"] if isinstance(obs, dict) else obs
            assert state.flat[0] == position
        retained.append((observations, deepcopy(list(observations))))

    env_fns = [
        lambda i=i: MoveToRightEnv(
            size=10,
            dict_state=observation_kind == "dict",
            recurse_state=observation_kind == "nested",
            array_state=observation_kind == "ragged" and i == 1,
        )
        for i in range(2)
    ]
    envs = ShmemVectorEnv(env_fns)
    try:
        check(envs.reset(seed=0)[0], [0, 0])
        check(envs.step(np.array([1, 1]))[0], [1, 1])
        check(envs.step(np.array([1]), env_id=[1])[0], [2])
        check(envs.reset(env_id=[0], seed=1, options={"state": 4})[0], [4])
        check(envs.step(np.array([1, 1]))[0], [5, 3])
    finally:
        envs.close()


def test_env_reset_optional_kwargs(size: int = 10000, num: int = 8) -> None:
    env_fns = [lambda i=i: MoveToRightEnv(size=i) for i in range(size, size + num)]
    test_cls = [DummyVectorEnv, SubprocVectorEnv, ShmemVectorEnv]
    if has_ray():
        test_cls += [RayVectorEnv]
    for cls in test_cls:
        v = cls(env_fns, wait_num=num // 2, timeout=1e-3)
        _, info = v.reset(seed=1)
        np.testing.assert_array_equal(info["env_id"], np.arange(num))
        _, partial = v.reset([2, 0])
        np.testing.assert_array_equal(partial["env_id"], [2, 0])
        np.testing.assert_array_equal(partial["elapsed_step"], [0, 0])
        v.close()


def test_next_step_autoreset() -> None:
    short = MoveToRightEnv(1, ma_rew=2)
    env = DummyVectorEnv([lambda: short, lambda: MoveToRightEnv(2, ma_rew=2)])
    action = np.ones(2, dtype=int)
    try:
        env.async_reset()
        np.testing.assert_array_equal(env.recv()[-1]["elapsed_step"], [0, 0])
        elapsed = []
        for _ in range(4):
            obs, rew, terminated, truncated, info = env.step(action)
            elapsed.append(info["elapsed_step"])
            np.testing.assert_array_equal(obs[:, 0], info["elapsed_step"])
            np.testing.assert_array_equal(rew, np.repeat(terminated[:, None], 2, axis=1))
            assert not truncated.any()
        np.testing.assert_array_equal(elapsed, [[1, 1], [0, 2], [1, 0], [0, 1]])
        assert short.steps == 2
        env.send(action)
        env.reset()  # Discard both outstanding replies, including a terminal one.
        np.testing.assert_array_equal(env.step(action)[-1]["elapsed_step"], [1, 1])
    finally:
        env.close()


def test_worker_info_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    empty, rich = MoveToRightEnv(4), MoveToRightEnv(4)
    raw = {"event": {"score": 3, "won": True, "name": "goal"}}
    env = DummyVectorEnv([lambda: empty, lambda: rich])
    monkeypatch.setattr(empty, "reset", lambda: (0, {}))
    monkeypatch.setattr(rich, "reset", lambda: (0, raw))
    monkeypatch.setattr(empty, "step", lambda _: (1, 0, False, False, {}))
    monkeypatch.setattr(rich, "step", lambda _: (1, 0, False, False, raw))
    try:
        for info in [env.reset([1, 0])[-1], env.step(np.ones(2), [1, 0])[-1]]:
            np.testing.assert_array_equal(info["env_id"], [1, 0])
            np.testing.assert_array_equal(info["event"]["score"], [3, 0])
            np.testing.assert_array_equal(info["event"]["won"], [True, False])
            assert info["event"]["name"].tolist() == ["goal", None]
        assert set(raw) == {"event"}
        monkeypatch.setattr(empty, "reset", lambda: (0, None))
        with pytest.raises(ValueError):
            env.reset()
    finally:
        env.close()


def test_venv_wrapper_gym(num_envs: int = 4) -> None:
    env = VectorEnvNormObs(DummyVectorEnv([lambda: gym.make("CartPole-v1")] * num_envs))
    try:
        obs, info = env.reset()
        assert obs.shape[0] == num_envs
        np.testing.assert_array_equal(info["env_id"], np.arange(num_envs))
        env.async_reset()
        env.recv()
        env.step(np.ones(num_envs, dtype=int))
        assert env.obs_rms.count == 3 * num_envs
    finally:
        env.close()


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, [-10, 1, 10]),
        ({"clip_max": 3.0}, [-3, 1, 3]),
        ({"clip_max": 0.0}, [0, 0, 0]),
        ({"clip_max": None}, [-12, 1, 12]),
    ],
)
def test_venv_wrapper_norm_obs_clip_max(
    kwargs: dict[str, float | None], expected: list[float]
) -> None:
    raw = DummyVectorEnv([lambda: MoveToRightEnv(size=50)])
    env = VectorEnvNormObs(raw, update_obs_rms=False, **kwargs)
    # Set the mean to 24 and the standard deviation to 2.
    env.get_obs_rms().update(np.array([[22.0], [26.0]]))
    observations = [env.reset(options={"state": state})[0].item() for state in (0, 26, 48)]
    env.close()
    np.testing.assert_allclose(observations, expected)


def run_align_norm_obs(
    raw_env: DummyVectorEnv,
    train_env: VectorEnvNormObs,
    test_env: VectorEnvNormObs,
    action_list: list[np.ndarray],
) -> None:
    def rollout(env: BaseVectorEnv) -> list[np.ndarray]:
        obs, _ = env.reset()
        return [obs, *(env.step(action)[0] for action in action_list)]

    reference = rollout(raw_env)
    rms = RunningMeanStd()
    for obs, actual in zip(reference, rollout(train_env), strict=True):
        rms.update(obs)
        np.testing.assert_allclose(actual, rms.norm(obs))
    for obs, actual in zip(reference, rollout(test_env), strict=True):
        np.testing.assert_allclose(actual, rms.norm(obs))
    assert train_env.obs_rms.count == test_env.obs_rms.count == rms.count


def test_venv_norm_obs() -> None:
    sizes = np.array([5, 10, 15, 20])
    action = np.array([1, 1, 1, 1])
    total_step = 30
    action_list = [action] * total_step
    env_fns = [lambda i=x: MoveToRightEnv(size=i, array_state=True) for x in sizes]
    raw = DummyVectorEnv(env_fns)
    train_env = VectorEnvNormObs(DummyVectorEnv(env_fns))
    print(train_env.observation_space)
    test_env = VectorEnvNormObs(DummyVectorEnv(env_fns), update_obs_rms=False)
    test_env.set_obs_rms(train_env.get_obs_rms())
    run_align_norm_obs(raw, train_env, test_env, action_list)


def test_gym_wrappers() -> None:
    class DummyEnv(gym.Env):
        def __init__(self) -> None:
            self.action_space = gym.spaces.Box(low=-1.0, high=2.0, shape=(4,), dtype=np.float32)
            self.observation_space = gym.spaces.Discrete(2)

        def step(self, act: Any) -> tuple[Any, Literal[-1], Literal[False], Literal[True], dict]:
            return self.observation_space.sample(), -1, False, True, {}

    bsz = 10
    action_per_branch = [4, 6, 10, 7]
    env = DummyEnv()
    assert isinstance(env.action_space, gym.spaces.Box)
    original_act = env.action_space.high
    # convert continous to multidiscrete action space
    # with different action number per dimension
    env_m = ContinuousToDiscrete(env, action_per_branch)
    assert isinstance(env_m.action_space, gym.spaces.MultiDiscrete)
    # check conversion is working properly for one action
    np.testing.assert_allclose(env_m.action(env_m.action_space.nvec - 1), original_act)
    # check conversion is working properly for a batch of actions
    np.testing.assert_allclose(
        env_m.action(np.array([env_m.action_space.nvec - 1] * bsz)),
        np.array([original_act] * bsz),
    )
    # convert multidiscrete with different action number per
    # dimension to discrete action space
    env_d = MultiDiscreteToDiscrete(env_m)
    assert isinstance(env_d.action_space, gym.spaces.Discrete)
    # check conversion is working properly for one action
    np.testing.assert_allclose(
        env_d.action(np.array(env_d.action_space.n - 1)),
        env_m.action_space.nvec - 1,
    )
    # check conversion is working properly for a batch of actions
    np.testing.assert_allclose(
        env_d.action(np.array([env_d.action_space.n - 1] * bsz)),
        np.array([env_m.action_space.nvec - 1] * bsz),
    )
    # check truncate is True when terminated
    try:
        env_t = TruncatedAsTerminated(env)
    except OSError:
        env_t = None
    if env_t is not None:
        _, _, truncated, _, _ = env_t.step(env_t.action_space.sample())
        assert truncated


# TODO: old gym envs are no longer supported! Replace by Ant-v4 and fix assoticiated tests
@pytest.mark.skipif(envpool is None, reason="EnvPool doesn't support this platform")
def test_venv_wrapper_envpool() -> None:
    raw = envpool.make_gymnasium("Ant-v3", num_envs=4)
    train = VectorEnvNormObs(envpool.make_gymnasium("Ant-v3", num_envs=4))
    test = VectorEnvNormObs(envpool.make_gymnasium("Ant-v3", num_envs=4), update_obs_rms=False)
    test.set_obs_rms(train.get_obs_rms())
    actions = [np.array([raw.action_space.sample() for _ in range(4)]) for i in range(30)]
    run_align_norm_obs(raw, train, test, actions)


@pytest.mark.skipif(envpool is None, reason="EnvPool doesn't support this platform")
def test_venv_wrapper_envpool_gym_reset_return_info() -> None:
    num_envs = 4
    env = VectorEnvNormObs(
        envpool.make_gymnasium("Ant-v3", num_envs=num_envs, gym_reset_return_info=True),
    )
    obs, info = env.reset()
    assert obs.shape[0] == num_envs
    np.testing.assert_array_equal(info["env_id"], np.arange(num_envs))
    np.testing.assert_array_equal(info["elapsed_step"], np.zeros(num_envs))
