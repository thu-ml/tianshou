import os
import pickle
import tempfile
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import gymnasium as gym
import h5py
import numpy as np
import numpy.typing as npt
import pytest
import torch

from test.base.env import MoveToRightEnv, MyGoalEnv
from tianshou.algorithm import DQN
from tianshou.algorithm.algorithm_base import Algorithm
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import (
    Batch,
    CachedReplayBuffer,
    HERReplayBuffer,
    HERVectorReplayBuffer,
    PrioritizedReplayBuffer,
    PrioritizedVectorReplayBuffer,
    ReplayBuffer,
    ReplayBufferManager,
    SegmentTree,
    VectorReplayBuffer,
)
from tianshou.data.types import RolloutBatchProtocol
from tianshou.data.utils.converter import to_hdf5
from tianshou.utils.net.common import Net


def test_replaybuffer(size: int = 10, bufsize: int = 20) -> None:
    env = MoveToRightEnv(size)
    buf = ReplayBuffer(bufsize)
    buf.update(buf)
    assert str(buf) == buf.__class__.__name__ + "()"
    obs, _ = env.reset()
    action_list = [1] * 5 + [0] * 10 + [1] * 10
    for i, act in enumerate(action_list):
        obs_next, rew, terminated, truncated, info = env.step(act)
        buf.add(
            Batch(
                obs=obs,
                act=[act],
                rew=rew,
                terminated=terminated,
                truncated=truncated,
                obs_next=obs_next,
                info=info,
            ),
        )
        obs = obs_next
        assert len(buf) == min(bufsize, i + 1)
    assert buf.act.dtype == int
    assert buf.act.shape == (bufsize, 1)
    data, indices = buf.sample(bufsize * 2)
    assert isinstance(data, Batch)
    assert (indices < len(buf)).all()
    assert (data.obs < size).all()
    assert (data.done >= 0).all()
    assert (data.done <= 1).all()
    assert (data.terminated >= 0).all()
    assert (data.terminated <= 1).all()
    assert (data.truncated >= 0).all()
    assert (data.truncated <= 1).all()
    b = ReplayBuffer(size=10)
    # neg bsz should return empty index
    assert b.sample_indices(-1).tolist() == []
    ptr, ep_rew, ep_len, ep_idx = b.add(
        Batch(
            obs=1,
            act=1,
            rew=1,
            terminated=1,
            truncated=0,
            obs_next="str",
            info={"a": 3, "b": {"c": 5.0}},
        ),
    )
    assert b.obs[0] == 1
    assert b.done[0]
    assert b.terminated[0]
    assert not b.truncated[0]
    assert b.obs_next[0] == "str"
    assert np.all(b.obs[1:] == 0)
    assert np.all(b.obs_next[1:] == np.array(None))
    assert b.info.a[0] == 3
    assert b.info.a.dtype == int
    assert np.all(b.info.a[1:] == 0)
    assert b.info.b.c[0] == 5.0
    assert b.info.b.c.dtype == float
    assert np.all(b.info.b.c[1:] == 0.0)
    assert ptr.shape == (1,)
    assert ptr[0] == 0
    assert ep_rew.shape == (1,)
    assert ep_rew[0] == 1
    assert ep_len.shape == (1,)
    assert ep_len[0] == 1
    assert ep_idx.shape == (1,)
    assert ep_idx[0] == 0
    # test extra keys pop up, the buffer should handle it dynamically
    batch = cast(
        RolloutBatchProtocol,
        Batch(
            obs=2,
            act=2,
            rew=2,
            terminated=0,
            truncated=0,
            obs_next="str2",
            info={"a": 4, "d": {"e": -np.inf}},
        ),
    )
    b.add(batch)
    info_keys = ["a", "b", "d"]
    assert set(b.info.keys()) == set(info_keys)
    assert b.info.a[1] == 4
    assert b.info.b.c[1] == 0
    assert b.info.d.e[1] == -np.inf
    # test batch-style adding method, where len(batch) == 1
    batch.done = np.array([True])
    batch.terminated = np.array([False])
    batch.truncated = np.array([True])
    batch.info.e = np.zeros([1, 4])  # type: ignore
    batch: RolloutBatchProtocol = Batch.stack([batch])
    ptr, ep_rew, ep_len, ep_idx = b.add(batch, buffer_ids=[0])
    assert ptr.shape == (1,)
    assert ptr[0] == 2
    assert ep_rew.shape == (1,)
    assert ep_rew[0] == 4
    assert ep_len.shape == (1,)
    assert ep_len[0] == 2
    assert ep_idx.shape == (1,)
    assert ep_idx[0] == 1
    assert set(b.info.keys()) == {*info_keys, "e"}
    assert b.info.e.shape == (b.maxsize, 1, 4)
    with pytest.raises(IndexError):
        b[22]
    # test prev / next
    assert np.all(b.prev(np.array([0, 1, 2])) == [0, 1, 1])
    assert np.all(b.next(np.array([0, 1, 2])) == [0, 2, 2])
    batch.done = [0]
    b.add(batch, buffer_ids=[0])
    assert np.all(b.prev(np.array([0, 1, 2, 3])) == [0, 1, 1, 3])
    assert np.all(b.next(np.array([0, 1, 2, 3])) == [0, 2, 2, 3])


def test_ignore_obs_next(size: int = 10) -> None:
    # Issue 82
    buf = ReplayBuffer(size, ignore_obs_next=True)
    for i in range(size):
        buf.add(
            cast(
                RolloutBatchProtocol,
                Batch(
                    obs={
                        "mask1": np.array([i, 1, 1, 0, 0]),
                        "mask2": np.array([i + 4, 0, 1, 0, 0]),
                        "mask": i,
                    },
                    act={"act_id": i, "position_id": i + 3},
                    rew=i,
                    terminated=i % 3 == 0,
                    truncated=False,
                    info={"if": i},
                ),
            ),
        )
    indices = np.arange(len(buf))
    orig = np.arange(len(buf))
    data = buf[indices]
    data2 = buf[indices]
    assert isinstance(data, Batch)
    assert isinstance(data2, Batch)
    assert np.allclose(indices, orig)
    assert hasattr(data.obs_next, "mask") and hasattr(
        data2.obs_next,
        "mask",
    ), "Both `data.obs_next` and `data2.obs_next` must have attribute `mask`."
    assert np.allclose(data.obs_next.mask, data2.obs_next.mask)
    assert np.allclose(data.obs_next.mask, [0, 2, 3, 3, 5, 6, 6, 8, 9, 9])
    buf.stack_num = 4
    data = buf[indices]
    data2 = buf[indices]
    assert hasattr(data.obs_next, "mask") and hasattr(
        data2.obs_next,
        "mask",
    ), "Both `data.obs_next` and `data2.obs_next` must have attribute `mask`."
    assert np.allclose(data.obs_next.mask, data2.obs_next.mask)
    assert np.allclose(
        data.obs_next.mask,
        np.array(
            [
                [0, 0, 0, 0],
                [1, 1, 1, 2],
                [1, 1, 2, 3],
                [1, 1, 2, 3],
                [4, 4, 4, 5],
                [4, 4, 5, 6],
                [4, 4, 5, 6],
                [7, 7, 7, 8],
                [7, 7, 8, 9],
                [7, 7, 8, 9],
            ],
        ),
    )
    assert np.allclose(data["info"]["if"], data2["info"]["if"])
    assert np.allclose(
        data["info"]["if"],
        np.array(
            [
                [0, 0, 0, 0],
                [1, 1, 1, 1],
                [1, 1, 1, 2],
                [1, 1, 2, 3],
                [4, 4, 4, 4],
                [4, 4, 4, 5],
                [4, 4, 5, 6],
                [7, 7, 7, 7],
                [7, 7, 7, 8],
                [7, 7, 8, 9],
            ],
        ),
    )
    assert data.obs_next


def test_stack(size: int = 5, bufsize: int = 9, stack_num: int = 4, cached_num: int = 3) -> None:
    env = MoveToRightEnv(size)
    buf = ReplayBuffer(bufsize, stack_num=stack_num)
    buf2 = ReplayBuffer(bufsize, stack_num=stack_num, sample_avail=True)
    buf3 = ReplayBuffer(bufsize, stack_num=stack_num, save_only_last_obs=True)
    obs, info = env.reset(options={"state": 1})
    for _ in range(16):
        obs_next, rew, terminated, truncated, info = env.step(1)
        done = terminated or truncated
        buf.add(
            cast(
                RolloutBatchProtocol,
                Batch(
                    obs=obs,
                    act=1,
                    rew=rew,
                    terminated=terminated,
                    truncated=truncated,
                    info=info,
                ),
            ),
        )
        buf2.add(
            cast(
                RolloutBatchProtocol,
                Batch(
                    obs=obs,
                    act=1,
                    rew=rew,
                    terminated=terminated,
                    truncated=truncated,
                    info=info,
                ),
            ),
        )
        buf3.add(
            cast(
                RolloutBatchProtocol,
                Batch(
                    obs=[obs, obs, obs],
                    act=1,
                    rew=rew,
                    terminated=terminated,
                    truncated=truncated,
                    obs_next=[obs, obs],
                    info=info,
                ),
            ),
        )
        obs = obs_next
        if done:
            obs, info = env.reset(options={"state": 1})
    indices = np.arange(len(buf))
    assert np.allclose(
        buf.get(indices, "obs")[..., 0],
        [
            [1, 1, 1, 2],
            [1, 1, 2, 3],
            [1, 2, 3, 4],
            [1, 1, 1, 1],
            [1, 1, 1, 2],
            [1, 1, 2, 3],
            [1, 2, 3, 4],
            [4, 4, 4, 4],
            [1, 1, 1, 1],
        ],
    )
    assert np.allclose(buf.get(indices, "obs"), buf3.get(indices, "obs"))
    assert np.allclose(buf.get(indices, "obs"), buf3.get(indices, "obs_next"))
    _, indices = buf2.sample(0)
    assert indices.tolist() == [2, 6]
    _, indices = buf2.sample(1)
    assert indices[0] in [2, 6]
    batch, indices = buf2.sample(-1)  # neg bsz -> no data
    assert indices.tolist() == []
    assert len(batch) == 0
    with pytest.raises(IndexError):
        buf[bufsize * 2]


def test_prioritized_replaybuffer(size: int = 32, bufsize: int = 15) -> None:
    env = MoveToRightEnv(size)
    buf = PrioritizedReplayBuffer(bufsize, 0.5, 0.5)
    buf2 = PrioritizedVectorReplayBuffer(bufsize, buffer_num=3, alpha=0.5, beta=0.5)
    obs, _ = env.reset()
    action_list = [1] * 5 + [0] * 10 + [1] * 10
    for i, act in enumerate(action_list):
        obs_next, rew, terminated, truncated, info = env.step(act)
        batch = cast(
            RolloutBatchProtocol,
            Batch(
                obs=obs,
                act=act,
                rew=rew,
                terminated=terminated,
                truncated=truncated,
                obs_next=obs_next,
                info=info,
                policy=np.random.randn() - 0.5,
            ),
        )
        batch_stack: RolloutBatchProtocol = Batch.stack([batch, batch, batch])
        buf.add(Batch.stack([batch]), buffer_ids=[0])
        buf2.add(batch_stack, buffer_ids=[0, 1, 2])
        obs = obs_next
        data, indices = buf.sample(len(buf) // 2)
        if len(buf) // 2 == 0:
            assert len(data) == len(buf)
        else:
            assert len(data) == len(buf) // 2
        assert len(buf) == min(bufsize, i + 1)
        assert len(buf2) == min(bufsize, 3 * (i + 1))
    # check single buffer's data
    assert buf.info.key.shape == (buf.maxsize,)
    assert buf.rew.dtype == float
    assert buf.done.dtype == bool
    assert buf.terminated.dtype == bool
    assert buf.truncated.dtype == bool
    data, indices = buf.sample(len(buf) // 2)
    buf.update_weight(indices, -data.weight / 2)
    assert np.allclose(buf.weight[indices], np.abs(-data.weight / 2) ** buf._alpha)
    # check multi buffer's data
    assert np.allclose(buf2[np.arange(buf2.maxsize)].weight, 1)
    batch_sample, indices = buf2.sample(10)
    buf2.update_weight(indices, batch_sample.weight * 0)
    weight = buf2[np.arange(buf2.maxsize)].weight
    assert isinstance(weight, np.ndarray)
    mask = np.isin(np.arange(buf2.maxsize), indices)
    selected_weight = weight[mask]
    unselected_weight = weight[~mask]
    assert np.all(selected_weight == selected_weight[0])
    assert np.all(unselected_weight == unselected_weight[0])
    assert unselected_weight[0] < selected_weight[0]
    assert selected_weight[0] <= 1


def test_herreplaybuffer(size: int = 10, bufsize: int = 100, sample_sz: int = 4) -> None:
    env_size = size
    env = MyGoalEnv(env_size, array_state=True)

    def compute_reward_fn(ag: np.ndarray, g: np.ndarray) -> np.ndarray:
        return env.compute_reward_fn(ag, g, {})

    buf = HERReplayBuffer(bufsize, compute_reward_fn=compute_reward_fn, horizon=30, future_k=8)
    buf2 = HERVectorReplayBuffer(
        bufsize,
        buffer_num=3,
        compute_reward_fn=compute_reward_fn,
        horizon=30,
        future_k=8,
    )
    # Apply her on every episodes sampled (Hacky but necessary for deterministic test)
    buf.future_p = 1
    for buf2_buf in buf2.buffers:
        buf2_buf.future_p = 1

    obs, _ = env.reset()
    action_list = [1] * 5 + [0] * 10 + [1] * 10
    for i, act in enumerate(action_list):
        obs_next, rew, terminated, truncated, info = env.step(act)
        batch = cast(
            RolloutBatchProtocol,
            Batch(
                obs=obs,
                act=[act],
                rew=rew,
                terminated=terminated,
                truncated=truncated,
                obs_next=obs_next,
                info=info,
            ),
        )
        buf.add(batch)
        buf2.add(Batch.stack([batch, batch, batch]), buffer_ids=[0, 1, 2])
        obs = obs_next
        assert len(buf) == min(bufsize, i + 1)
        assert len(buf2) == min(bufsize, 3 * (i + 1))

    batch_sample, indices = buf.sample(sample_sz)

    # Check that goals are the same for the episode (only 1 ep in buffer)
    tmp_indices = indices.copy()
    for _ in range(2 * env_size):
        obs_in_buf = cast(Batch, buf[tmp_indices].obs)
        obs_next_buf = cast(Batch, buf[tmp_indices].obs_next)
        rew_in_buf = buf[tmp_indices].rew
        g = obs_in_buf.desired_goal.reshape(sample_sz, -1)[:, 0]
        ag_next = obs_next_buf.achieved_goal.reshape(sample_sz, -1)[:, 0]
        g_next = obs_next_buf.desired_goal.reshape(sample_sz, -1)[:, 0]
        assert np.all(g == g[0])
        assert np.all(g_next == g_next[0])
        assert np.all(rew_in_buf == (ag_next == g).astype(np.float32))
        tmp_indices = buf.next(tmp_indices)

    # Check that goals are correctly restored
    buf._restore_cache()
    tmp_indices = indices.copy()
    for _ in range(2 * env_size):
        obs_in_buf = cast(Batch, buf[tmp_indices].obs)
        obs_next_buf = cast(Batch, buf[tmp_indices].obs_next)
        g = obs_in_buf.desired_goal.reshape(sample_sz, -1)[:, 0]
        g_next = obs_next_buf.desired_goal.reshape(sample_sz, -1)[:, 0]
        assert np.all(g == env_size)
        assert np.all(g_next == g_next[0])
        assert np.all(g == g[0])
        tmp_indices = buf.next(tmp_indices)

    # Test vector buffer
    batch_sample, indices = buf2.sample(sample_sz)

    # Check that goals are the same for the episode (only 1 ep in buffer)
    tmp_indices = indices.copy()
    for _ in range(2 * env_size):
        obs_in_buf = cast(Batch, buf2[tmp_indices].obs)
        obs_next_buf = cast(Batch, buf2[tmp_indices].obs_next)
        rew_buf = buf2[tmp_indices].rew
        g = obs_in_buf.desired_goal.reshape(sample_sz, -1)[:, 0]
        ag_next = obs_next_buf.achieved_goal.reshape(sample_sz, -1)[:, 0]
        g_next = obs_next_buf.desired_goal.reshape(sample_sz, -1)[:, 0]
        assert np.all(g == g_next)
        assert np.all(rew_buf == (ag_next == g).astype(np.float32))
        tmp_indices = buf2.next(tmp_indices)

    # Check that goals are correctly restored
    buf2._restore_cache()
    tmp_indices = indices.copy()
    for _ in range(2 * env_size):
        obs_in_buf = cast(Batch, buf2[tmp_indices].obs)
        obs_next_buf = cast(Batch, buf2[tmp_indices].obs_next)
        g = obs_in_buf.desired_goal.reshape(sample_sz, -1)[:, 0]
        g_next = obs_next_buf.desired_goal.reshape(sample_sz, -1)[:, 0]
        assert np.all(g == env_size)
        assert np.all(g_next == g_next[0])
        assert np.all(g == g[0])
        tmp_indices = buf2.next(tmp_indices)

    # Test handling cycled indices
    env_size = size
    bufsize = 15
    env = MyGoalEnv(size=env_size, array_state=False)

    buf = HERReplayBuffer(bufsize, compute_reward_fn=compute_reward_fn, horizon=30, future_k=8)
    buf.future_p = 1
    for ep_len in [5, 10]:
        obs, _ = env.reset()
        for i in range(ep_len):
            act = 1
            obs_next, rew, terminated, truncated, info = env.step(act)
            batch = cast(
                RolloutBatchProtocol,
                Batch(
                    obs=obs,
                    act=[act],
                    rew=rew,
                    terminated=(i == ep_len - 1),
                    truncated=(i == ep_len - 1),
                    obs_next=obs_next,
                    info=info,
                ),
            )
            buf.add(batch)
            obs = obs_next
    batch_sample, indices = buf.sample(0)
    assert np.all(buf.obs.desired_goal[:5] == buf.obs.desired_goal[0])
    assert np.all(buf.obs.desired_goal[5:10] == buf.obs.desired_goal[5])
    assert np.all(buf.obs.desired_goal[5:] == buf.obs.desired_goal[14])  # (same ep)
    assert np.all(buf.obs.desired_goal[0] != buf.obs.desired_goal[5])  # (diff ep)

    # Another test case for cycled indices
    env_size = 99
    bufsize = 15
    env = MyGoalEnv(env_size, array_state=False)
    buf = HERReplayBuffer(bufsize, compute_reward_fn=compute_reward_fn, horizon=30, future_k=8)
    buf.future_p = 1
    for x, ep_len in enumerate([10, 20]):
        obs, _ = env.reset()
        for i in range(ep_len):
            act = 1
            obs_next, rew, terminated, truncated, info = env.step(act)
            batch = cast(
                RolloutBatchProtocol,
                Batch(
                    obs=obs,
                    act=[act],
                    rew=rew,
                    terminated=(i == ep_len - 1),
                    truncated=(i == ep_len - 1),
                    obs_next=obs_next,
                    info=info,
                ),
            )
            if x == 1 and obs["observation"] < 10:
                obs = obs_next
                continue
            buf.add(batch)
            obs = obs_next
    buf._restore_cache()
    sample_indices = np.array([10])  # Suppose the sampled indices is [10]
    buf.rewrite_transitions(sample_indices)
    assert int(buf.obs.desired_goal[10][0]) in [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]


def _her_goal_obs(position: float, frames: int = 0) -> dict[str, np.ndarray]:
    obs = {
        "observation": np.array([position]),
        "achieved_goal": np.array([position]),
        # the original goal is never reached, so all stored rewards are 0
        "desired_goal": np.array([100.0]),
    }
    if frames:
        obs = {key: np.stack([value] * frames) for key, value in obs.items()}
    return obs


def _her_match_reward(ag: np.ndarray, g: np.ndarray) -> np.ndarray:
    return (np.abs(ag - g).sum(axis=-1) < 0.5).astype(np.float32)


def _make_her_buffer(
    vectorized: bool,
    size: int,
    compute_reward_fn: Any = _her_match_reward,
    future_p: float | None = 1.0,
    **kwargs: Any,
) -> HERReplayBuffer | HERVectorReplayBuffer:
    """Create a HER buffer, or a vector one with two sub-buffers of the given size."""
    buf: HERReplayBuffer | HERVectorReplayBuffer
    if vectorized:
        buf = HERVectorReplayBuffer(
            2 * size,
            buffer_num=2,
            compute_reward_fn=compute_reward_fn,
            horizon=4,
            **kwargs,
        )
        sub_buffers = list(buf.buffers)
    else:
        buf = HERReplayBuffer(size, compute_reward_fn=compute_reward_fn, horizon=4, **kwargs)
        sub_buffers = [buf]
    if future_p is not None:
        for sub_buffer in sub_buffers:
            sub_buffer.future_p = future_p
    return buf


def _add_her_transition(
    buf: ReplayBuffer,
    obs: dict[str, np.ndarray],
    obs_next: dict[str, np.ndarray] | None,
    terminated: bool = False,
    rew: float = 0.0,
    truncated: bool = False,
    batched: bool = False,
) -> None:
    """Add a transition, to both sub-buffers of a vector buffer.

    With ``batched=True``, a single buffer gets it as a batch with ``buffer_ids=[0]``.
    """
    batch = Batch(obs=obs, act=0, rew=rew, terminated=terminated, truncated=truncated, info={})
    if obs_next is not None:
        batch.obs_next = obs_next
    if isinstance(buf, ReplayBufferManager):
        buf.add(Batch.stack([batch, batch]), buffer_ids=[0, 1])
    elif batched:
        buf.add(Batch.stack([batch]), buffer_ids=[0])
    else:
        buf.add(batch)


# 2**24 + 1 is not representable as float32, so a rounded reward would be noticed
_HER_STORED_REW = 16777217.0


def _filled_her_source(
    source_kind: str,
    *,
    wrapped: bool = False,
    rew: float = 0.0,
    **kwargs: Any,
) -> HERReplayBuffer | ReplayBufferManager:
    source: HERReplayBuffer | ReplayBufferManager = _make_her_buffer(
        source_kind != "single", 4, **kwargs
    )
    if source_kind == "manager":
        assert isinstance(source, HERVectorReplayBuffer)
        source = ReplayBufferManager(list(source.buffers))
    for position in range(6 if wrapped else 4):
        _add_her_transition(
            source,
            _her_goal_obs(position),
            _her_goal_obs(position + 1),
            terminated=position % 2 == 1,
            rew=rew,
        )
    return source


@pytest.mark.parametrize(
    ("source_kind", "ignore_obs_next"),
    [("single", False), ("single", True), ("vector", False), ("vector", True), ("manager", False)],
)
@pytest.mark.parametrize("destination_her", [False, True])
@pytest.mark.parametrize("previously_sampled", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("pickle_round_trip", [False, True])
def test_update_from_her_keeps_original_transitions(
    source_kind: str,
    destination_her: bool,
    ignore_obs_next: bool,
    previously_sampled: bool,
    wrapped: bool,
    pickle_round_trip: bool,
) -> None:
    """Copying a HER buffer must not persist its temporary training goals and rewards."""
    vectorized = source_kind != "single"
    source = _filled_her_source(
        source_kind,
        wrapped=wrapped,
        rew=_HER_STORED_REW,
        ignore_obs_next=ignore_obs_next,
        stack_num=2,
    )
    indices = np.array([2, 3, 0, 1] if wrapped else [0, 1, 2, 3])
    if vectorized:
        indices = np.concatenate([indices, indices + 4])
    original = source._meta[indices]
    if previously_sampled:
        sampled, sampled_indices = source.sample(0)
        assert np.any(sampled.rew != original.rew)
    if pickle_round_trip:
        source = pickle.loads(pickle.dumps(source))
    stored = deepcopy(source._meta)
    children = list(source.buffers) if vectorized else [source]
    cached = [(deepcopy(child._original_meta), child._altered_indices.copy()) for child in children]
    random_state = pickle.dumps(np.random.get_state())

    destination = (
        _make_her_buffer(False, 10, ignore_obs_next=ignore_obs_next)
        if destination_her
        else ReplayBuffer(10, ignore_obs_next=ignore_obs_next)
    )
    updated = destination.update(source)
    copied = destination._meta[updated]
    assert source._meta == stored
    assert pickle.dumps(np.random.get_state()) == random_state
    for child, (cached_meta, cached_indices) in zip(children, cached, strict=True):
        assert Batch(child._original_meta) == Batch(cached_meta)
        np.testing.assert_array_equal(child._altered_indices, cached_indices)
    if previously_sampled:
        np.testing.assert_array_equal(source[sampled_indices].rew, sampled.rew)
    assert len(updated) == len(source)
    assert source.stack_num == 2
    assert isinstance(copied.obs, Batch)
    assert isinstance(original.obs, Batch)
    for key in ("observation", "achieved_goal", "desired_goal"):
        np.testing.assert_array_equal(copied.obs[key], original.obs[key])
    np.testing.assert_array_equal(copied.rew, original.rew)
    np.testing.assert_array_equal(copied.done, original.done)
    if not ignore_obs_next:
        assert isinstance(copied.obs_next, Batch)
        assert isinstance(original.obs_next, Batch)
        np.testing.assert_array_equal(copied.obs_next.desired_goal, original.obs_next.desired_goal)

    sampled, _ = source.sample(0)
    assert np.any(sampled.rew != original.rew)
    np.testing.assert_array_equal(destination._meta[updated].rew, original.rew)


@pytest.mark.parametrize(
    "source_kind, serialization",
    [(kind, mode) for kind in ("single", "vector", "manager") for mode in ("none", "pickle")]
    + [("manager", "hdf5")],
)
def test_update_from_her_preserves_pending_returns(
    source_kind: str, serialization: str, tmp_path: Path
) -> None:
    """Copying storage must not change returns for an already sampled HER batch."""
    source = _filled_her_source(source_kind, future_p=None)
    sampled, indices = source.sample(0)
    expected = np.array(sampled.rew)
    expected[::2] += 0.9 * expected[1::2]
    assert expected.any()
    if serialization == "pickle":
        source = pickle.loads(pickle.dumps(source))
    elif serialization == "hdf5":
        path = str(tmp_path / "pending.hdf5")
        source.save_hdf5(path)
        source = type(source).load_hdf5(path)

    def target_q_fn(buffer: ReplayBuffer, target_indices: np.ndarray) -> torch.Tensor:
        return torch.zeros((len(target_indices), 1))

    destination = ReplayBuffer(len(source))
    updated = destination.update(source)
    np.testing.assert_array_equal(destination[updated].rew, 0)
    actual = Algorithm.compute_nstep_return(
        sampled, source, indices, target_q_fn, gamma=0.9, n_step=2
    ).returns
    np.testing.assert_allclose(actual.flatten().numpy(), expected)


@pytest.mark.parametrize("source_kind", ["vector", "manager"])
@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_update_from_her_load_warns_for_legacy_cache(
    source_kind: str, pending: bool, legacy: bool
) -> None:
    source = _filled_her_source(source_kind)
    assert isinstance(source, ReplayBufferManager)
    if pending:
        source.sample(0)
    if legacy:
        for child in source.buffers:
            child._original_meta = dict(child._original_meta.items())
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        restored = pickle.loads(pickle.dumps(source))
    assert len(recorded) == int(legacy and pending)
    if recorded:
        assert recorded[0].category is RuntimeWarning
        assert "legacy pending HER cache" in str(recorded[0].message)
        assert "Restore extra columns on retained rows" in str(recorded[0].message)
        assert "set_array_at_key" in str(recorded[0].message)
    np.testing.assert_array_equal(restored.rew, source.rew)


@pytest.mark.parametrize("pickle_round_trip", [False, True])
@pytest.mark.parametrize("capacities, second", [((3, 5, 2), 1), ((3, 2, 5), 2)])
def test_update_from_her_manager_with_unequal_lengths(
    pickle_round_trip: bool, capacities: tuple[int, ...], second: int
) -> None:
    """Map child caches to copied rows rather than to padded manager storage."""
    children: list[ReplayBuffer] = [_make_her_buffer(False, capacity) for capacity in capacities]
    source = ReplayBufferManager(children)
    rows = _filled_her_source("vector")._meta[np.arange(6)]
    rows.rew[:] = np.arange(10.0, 16.0)
    source.add(rows[:1], [0])
    source.add(rows[1:], [0, 0, 0, second, second])
    source.sample(0)
    if pickle_round_trip:
        source = pickle.loads(pickle.dumps(source))
    stored = deepcopy(source._meta)

    destination = ReplayBuffer(8)
    updated = destination.update(source)

    assert destination._meta[updated] == rows[1:]
    assert source._meta == stored


@pytest.mark.parametrize("vectorized", [False, True])
def test_update_from_her_preserves_frame_filter(vectorized: bool) -> None:
    """Keep raw single-buffer copies and the existing per-child frame filter."""
    source = _make_her_buffer(vectorized, 2, stack_num=3, sample_avail=True)
    _add_her_transition(source, _her_goal_obs(0), _her_goal_obs(1), terminated=True)
    assert source.sample_indices(0).size == 0
    original = source._meta[np.array([0, 2] if vectorized else [0])]

    destination = ReplayBuffer(4)
    updated = destination.update(source)

    assert len(updated) == (0 if vectorized else len(source))
    assert source.stack_num == 3
    if vectorized:
        assert len(destination) == 0
    else:
        assert destination._meta[updated] == original


@pytest.mark.parametrize("source_kind", ["single", "vector", "manager"])
@pytest.mark.parametrize("serialization", ["none", "pickle", "hdf5"])
@pytest.mark.parametrize("previously_sampled", [False, True])
def test_update_from_her_after_collection(
    source_kind: str, serialization: str, previously_sampled: bool, tmp_path: Path
) -> None:
    """Copies must retain hook fields and never resurrect a slot overwritten after loading."""
    source: HERReplayBuffer | ReplayBufferManager = _make_her_buffer(source_kind != "single", 1)
    if source_kind == "manager":
        assert isinstance(source, HERVectorReplayBuffer)
        source = ReplayBufferManager(list(source.buffers))
    _add_her_transition(source, _her_goal_obs(0), _her_goal_obs(1), terminated=True)
    if previously_sampled:
        source.sample(0)
    if serialization == "pickle":
        source = pickle.loads(pickle.dumps(source))
    elif serialization == "hdf5":
        path = str(tmp_path / "buffer.hdf5")
        source.save_hdf5(path)
        source = type(source).load_hdf5(path)

    _add_her_transition(source, _her_goal_obs(99), _her_goal_obs(100), terminated=True, rew=1.0)
    source.set_array_at_key(np.ones(source.maxsize), "mc_return_to_go")
    original = source[np.arange(source.maxsize)]

    for sample_first in (False, True):
        if sample_first:
            assert source.sample(0)[0] == original
        destination = ReplayBuffer(source.maxsize)
        assert destination[destination.update(source)] == original


def _her_string_reward(achieved_goal: np.ndarray, desired_goal: np.ndarray) -> np.ndarray:
    return (achieved_goal == desired_goal).all(axis=-1).astype(float)


@pytest.mark.parametrize("source_kind", ["single", "vector", "manager"])
@pytest.mark.parametrize("pickle_round_trip", [False, True])
def test_update_from_her_with_string_goals(source_kind: str, pickle_round_trip: bool) -> None:
    """Restoring object-valued goals must write to stored columns, not a detached Batch."""
    source: HERReplayBuffer | ReplayBufferManager = _make_her_buffer(
        source_kind != "single", 1, compute_reward_fn=_her_string_reward
    )
    if source_kind == "manager":
        assert isinstance(source, HERVectorReplayBuffer)
        source = ReplayBufferManager(list(source.buffers))
    observation = _her_goal_obs(0)
    observation["achieved_goal"] = np.array(["red"])
    observation["desired_goal"] = np.array(["blue"])
    _add_her_transition(source, observation, observation, terminated=True)
    indices = np.arange(source.maxsize)
    original = source._meta[indices]
    source.sample(0)
    np.testing.assert_array_equal(source.obs.desired_goal, "red")
    source.set_array_at_key(np.ones(source.maxsize), "mc_return_to_go")
    original.set_array_at_key(np.ones(source.maxsize), "mc_return_to_go")
    if pickle_round_trip:
        source = pickle.loads(pickle.dumps(source))
    stored = deepcopy(source._meta)

    destination = ReplayBuffer(source.maxsize)
    updated = destination.update(source)
    assert destination._meta[updated] == original
    assert source._meta == stored
    source.sample(0)
    np.testing.assert_array_equal(source.mc_return_to_go, 1)


@pytest.mark.parametrize("terminated", [False, True])
@pytest.mark.parametrize("capacity", [2, 8])
def test_update_from_vector_preserves_worker_boundary(terminated: bool, capacity: int) -> None:
    """Filtering each worker must not create cross-environment frames or n-step targets."""
    source = VectorReplayBuffer(8, 2, stack_num=2, sample_avail=True)
    rows = Batch(
        obs=[0, 1, 2, 10],
        obs_next=[1, 2, 3, 11],
        act=[0] * 4,
        rew=[0.0, 0.0, 1.0, 10.0],
        terminated=[False, False, terminated, True],
        truncated=[False] * 4,
    )
    source.add(rows[[0, 3]])
    for index in (1, 2):
        source.add(rows[[index]], buffer_ids=[0])
    destination = ReplayBuffer(capacity, stack_num=2, sample_avail=True)
    destination.update(source)
    batch, indices = destination.sample(0)
    np.testing.assert_array_equal(np.asarray(batch.obs), [[1, 2]])
    np.testing.assert_array_equal(destination.next(indices), indices)

    model = Net(state_shape=2, action_shape=2)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    policy = DiscreteQLearningPolicy(model=model, action_space=gym.spaces.Discrete(2))
    algorithm = DQN(policy=policy, optim=AdamOptimizerFactory(lr=0.001), n_step_return_horizon=2)
    with policy.within_training_step():
        stats = algorithm.update(destination, 1)
    assert stats.get_loss_stats_dict()["loss"] == pytest.approx(1.0)


@pytest.mark.parametrize("source_kind", ["single", "vector", "cached"])
@pytest.mark.parametrize("depth", [1, 14])
def test_update_avoids_recursive_batch_length(source_kind: str, depth: int) -> None:
    nested_info: Any = np.array([1])
    for _ in range(depth):
        nested_info = {"nested": nested_info}
    step = dict(obs=42, obs_next=43, act=1, rew=1.0, terminated=True, truncated=False)
    row = Batch([step], info=nested_info, policy={"hidden_state": [7]})
    expected = Batch(row, copy=True, done=[True])
    source: ReplayBuffer = ReplayBuffer(1)
    if source_kind == "vector":
        source = VectorReplayBuffer(2, 2)
        source.add(row, buffer_ids=[0])
    elif source_kind == "single":
        source.add(row[0])
    destination = ReplayBuffer(1)
    if source_kind == "cached":
        destination = CachedReplayBuffer(destination, 1, 1)
        destination.add(Batch(Batch.empty(row), truncated=[True]))
        assert destination.main_buffer[:].truncated.tolist() == [True]

    with patch.object(Batch, "__len__", return_value=1) as length:
        if source_kind == "cached":
            destination.add(row)
        else:
            destination.update(source)
    length.assert_not_called()
    copied, slots = destination.sample(0)
    assert slots.tolist() == [0]
    assert copied == expected


def test_update_from_vector_with_no_eligible_frames() -> None:
    """Two individually unstackable workers cannot supply a combined training sample."""
    source = VectorReplayBuffer(8, 2, stack_num=2, sample_avail=True)
    source.add(
        Batch(
            obs=[0, 10],
            act=[0, 0],
            rew=[0.0, 0.0],
            terminated=[False, False],
            truncated=[False] * 2,
        )
    )
    destination = ReplayBuffer(8, stack_num=2, sample_avail=True)
    assert destination.update(source).size == 0
    assert len(destination) == 0


def test_update_from_vector_preserves_append_boundary() -> None:
    """Appending an ineligible finished episode must not change an existing target."""
    destination = ReplayBuffer(8, stack_num=2, sample_avail=True)
    for position in (0, 1):
        destination.add(
            Batch(
                obs=position,
                obs_next=position + 1,
                act=0,
                rew=1.0,
                terminated=False,
                truncated=False,
            )
        )
    original = deepcopy(destination._meta)
    batch, indices = destination.sample(0)

    def target_q_fn(buffer: ReplayBuffer, target_indices: np.ndarray) -> torch.Tensor:
        return torch.zeros((len(target_indices), 1))

    expected = Algorithm.compute_nstep_return(
        batch, destination, indices, target_q_fn, gamma=0.9, n_step=2
    ).returns.clone()
    source = VectorReplayBuffer(4, 1, stack_num=2, sample_avail=True)
    source.add(
        Batch(obs=[10], obs_next=[11], act=[0], rew=[10.0], terminated=[True], truncated=[False])
    )
    destination.update(source)
    actual = Algorithm.compute_nstep_return(
        batch, destination, indices, target_q_fn, gamma=0.9, n_step=2
    ).returns
    torch.testing.assert_close(actual, expected)
    assert destination._meta == original


@pytest.mark.parametrize("pickle_round_trip", [False, True])
def test_update_from_her_filtered_child_offsets(pickle_round_trip: bool) -> None:
    """A filtered or empty child must not shift the following child's original rewards."""
    children: list[ReplayBuffer] = [
        _make_her_buffer(False, size, stack_num=2, sample_avail=True) for size in (4, 2, 5)
    ]
    source = ReplayBufferManager(children)
    rows = _filled_her_source("single")._meta[np.arange(4)]
    rows.terminated[:] = False
    rows.done[:] = False
    rows.rew[:] = np.arange(10.0, 14.0)
    source.add(rows[:2], buffer_ids=[0, 0])
    source.add(rows[2:], buffer_ids=[2, 2])
    source.sample(0)
    if pickle_round_trip:
        source = pickle.loads(pickle.dumps(source))
    stored = deepcopy(source._meta)
    destination = ReplayBuffer(8)
    updated = destination.update(source)
    assert destination._meta[updated] == rows[[1, 3]]
    assert source._meta == stored


@pytest.mark.parametrize("ignore_obs_next", [False, True])
@pytest.mark.parametrize("vectorized", [False, True])
@pytest.mark.parametrize("episode_end", ["terminated", "truncated", "unfinished"])
def test_herreplaybuffer_relabels_with_real_successor(
    ignore_obs_next: bool,
    vectorized: bool,
    episode_end: str,
) -> None:
    """Relabeled goals and rewards must use the successors given to `add`.

    The episode moves 0 -> 1 -> 2. Its last transition is a terminal row, a
    truncation or the newest transition, where `next(i) == i`.
    """
    buf = _make_her_buffer(vectorized, 4, ignore_obs_next=ignore_obs_next)
    successor_goals = np.array([[1.0], [2.0]])
    for t in range(2):
        last = t == 1
        _add_her_transition(
            buf,
            _her_goal_obs(t),
            _her_goal_obs(successor_goals[t, 0]),
            terminated=last and episode_end == "terminated",
            truncated=last and episode_end == "truncated",
        )

    # With future_p = 1, the episode is relabeled with the goal achieved after
    # its last transition, whose future offset can only be zero.
    sampled, _ = buf.sample(0)
    n_episodes = 2 if vectorized else 1
    expected_goal = np.tile(successor_goals[-1], (2 * n_episodes, 1))
    expected_rew = np.tile(_her_match_reward(successor_goals, successor_goals[-1]), n_episodes)
    assert isinstance(sampled.obs, Batch)
    assert np.array_equal(sampled.obs.desired_goal, expected_goal)
    assert np.array_equal(sampled.rew, expected_rew)


@pytest.mark.parametrize("vectorized", [False, True])
@pytest.mark.parametrize(
    ("size", "transitions", "expected_goal", "expected_rew"),
    [
        # (position, next position or None to omit obs_next, terminated)
        # obs_next omitted on an interior row: the following observation supplies it
        (2, [(10, None, False), (11, 11, True)], [11, 11], [1, 1]),
        # omitted on the last row: the successor is unknown, so the episode keeps its
        # original goal and rewards
        (2, [(10, 11, False), (11, None, True)], [100, 100], [_HER_STORED_REW] * 2),
        # the same, after a first episode filled both slots of the ring buffer
        (
            2,
            [(20, 21, False), (21, 22, True), (10, 11, False), (11, None, True)],
            [100, 100],
            [_HER_STORED_REW] * 2,
        ),
        # the same, with the first episode kept: only that one is relabeled
        (
            4,
            [(20, 21, False), (21, 22, True), (10, 11, False), (11, None, True)],
            [22, 22, 100, 100],
            [0, 1, _HER_STORED_REW, _HER_STORED_REW],
        ),
    ],
)
def test_herreplaybuffer_ignore_obs_next_partial_successors(
    vectorized: bool,
    size: int,
    transitions: list[tuple[int, int | None, bool]],
    expected_goal: list[float],
    expected_rew: list[float],
) -> None:
    """A saved successor goal is only used for the rows that received one.

    Rows that are not relabeled keep their stored reward exactly.
    """
    buf = _make_her_buffer(vectorized, size, ignore_obs_next=True)
    for pos, pos_next, terminated in transitions:
        obs_next = None if pos_next is None else _her_goal_obs(pos_next)
        _add_her_transition(buf, _her_goal_obs(pos), obs_next, terminated, _HER_STORED_REW)

    sampled, _ = buf.sample(0)
    n_episodes = 2 if vectorized else 1
    assert isinstance(sampled.obs, Batch)
    assert np.array_equal(sampled.obs.desired_goal.ravel(), expected_goal * n_episodes)
    assert np.array_equal(sampled.rew, expected_rew * n_episodes)


@pytest.mark.parametrize("ignore_obs_next", [False, True])
@pytest.mark.parametrize("save_only_last_obs", [False, True])
@pytest.mark.parametrize("vectorized", [False, True])
def test_herreplaybuffer_relabels_whole_stack(
    ignore_obs_next: bool,
    save_only_last_obs: bool,
    vectorized: bool,
) -> None:
    """Every stacked frame of a relabeled observation gets the new goal.

    Two episodes move 0 -> 1 -> 2. With `sample_avail=True` only their second
    transitions are sampled, whose first stacked frame is the episode's first row.
    """
    buf = _make_her_buffer(
        vectorized,
        4,
        ignore_obs_next=ignore_obs_next,
        stack_num=2,
        sample_avail=True,
        save_only_last_obs=save_only_last_obs,
    )
    frames = 2 if save_only_last_obs else 0
    for _ in range(2):
        for t in range(2):
            _add_her_transition(buf, _her_goal_obs(t, frames), _her_goal_obs(t + 1, frames), t == 1)
    original_goal = buf.obs.desired_goal.copy()

    sampled, indices = buf.sample(0)
    n_samples = 4 if vectorized else 2
    assert len(indices) == n_samples
    assert isinstance(sampled.obs, Batch)
    stacks = [sampled.obs.desired_goal]
    if not ignore_obs_next:
        assert isinstance(sampled.obs_next, Batch)
        stacks.append(sampled.obs_next.desired_goal)
    for stack in stacks:
        # both frames hold the goal achieved after the episode's last transition
        assert np.array_equal(stack.reshape(n_samples, 2), np.full((n_samples, 2), 2.0))
    assert np.array_equal(sampled.rew, [1.0] * n_samples)

    # the preceding frames are restored with the rest of the episode
    buf._restore_cache()
    assert np.array_equal(buf.obs.desired_goal, original_goal)


@pytest.mark.parametrize("ignore_obs_next", [False, True])
@pytest.mark.parametrize(
    ("vectorized", "batched_add"),
    [(False, False), (False, True), (True, True)],
)
def test_herreplaybuffer_save_only_last_obs(
    ignore_obs_next: bool,
    vectorized: bool,
    batched_add: bool,
) -> None:
    """HER relabels stacked observations stored as their last frame."""
    buf = _make_her_buffer(
        vectorized,
        4,
        ignore_obs_next=ignore_obs_next,
        stack_num=2,
        save_only_last_obs=True,
    )
    n_episodes = 2 if vectorized else 1
    for t in range(2):
        obs, obs_next = _her_goal_obs(t, frames=2), _her_goal_obs(t + 1, frames=2)
        _add_her_transition(buf, obs, obs_next, t == 1, batched=batched_add)
    assert len(buf) == 2 * n_episodes

    sampled, _ = buf.sample(0)
    assert isinstance(sampled.obs, Batch)
    # the goal achieved after the last transition, in the last stacked frame
    assert np.array_equal(sampled.obs.desired_goal[:, -1].ravel(), [2.0] * 2 * n_episodes)
    assert np.array_equal(sampled.rew, [0.0, 1.0] * n_episodes)


@pytest.mark.parametrize("vectorized", [False, True])
def test_herreplaybuffer_ignore_obs_next_rejects_bad_successor_before_adding(
    vectorized: bool,
) -> None:
    buf = _make_her_buffer(vectorized, 4, ignore_obs_next=True)
    bad_obs_next = _her_goal_obs(1)
    bad_obs_next["achieved_goal"] = np.array([1.0, 1.0])
    with pytest.raises(ValueError):
        _add_her_transition(buf, _her_goal_obs(0), bad_obs_next)
    assert len(buf) == 0


@pytest.mark.parametrize("ignore_obs_next", [False, True])
@pytest.mark.parametrize("vectorized", [False, True])
def test_herreplaybuffer_no_relabeled_episode(ignore_obs_next: bool, vectorized: bool) -> None:
    """When no episode is selected for relabeling, the rewards stay as they are."""

    def compute_reward_fn(ag: np.ndarray, g: np.ndarray) -> np.ndarray:
        pytest.fail("No episode was selected for relabeling")

    # one episode and the default future_k=8: int(1 * 0.875) selects none
    buf = _make_her_buffer(
        vectorized,
        4,
        compute_reward_fn=compute_reward_fn,
        future_p=None,
        ignore_obs_next=ignore_obs_next,
    )
    for t in range(2):
        _add_her_transition(buf, _her_goal_obs(t), _her_goal_obs(t + 1), t == 1, rew=t + 5.0)

    sampled, _ = buf.sample(0)
    n_episodes = 2 if vectorized else 1
    assert isinstance(sampled.obs, Batch)
    assert np.array_equal(sampled.obs.desired_goal.ravel(), [100.0] * 2 * n_episodes)
    assert np.array_equal(sampled.rew, [5.0, 6.0] * n_episodes)


def test_update() -> None:
    buf1 = ReplayBuffer(4, stack_num=2)
    buf2 = ReplayBuffer(4, stack_num=2)
    for i in range(5):
        buf1.add(
            cast(
                RolloutBatchProtocol,
                Batch(
                    obs=np.array([i]),
                    act=float(i),
                    rew=i * i,
                    terminated=i % 2 == 0,
                    truncated=False,
                    info={"incident": "found"},
                ),
            ),
        )
    assert len(buf1) > len(buf2)
    buf2.update(buf1)
    assert len(buf1) == len(buf2)
    assert (buf2.obs[0] == buf1.obs[1]).all()
    assert (buf2.obs[-1] == buf1.obs[0]).all()
    b = CachedReplayBuffer(ReplayBuffer(10), 4, 5)
    with pytest.raises(NotImplementedError):
        b.update(b)


def test_segtree() -> None:
    realop = np.sum
    # small test
    actual_len = 8
    tree = SegmentTree(actual_len)  # 1-15. 8-15 are leaf nodes
    assert len(tree) == actual_len
    assert np.all([tree[i] == 0.0 for i in range(actual_len)])
    with pytest.raises(IndexError):
        tree[actual_len]
    naive = np.zeros(actual_len)
    for _ in range(1000):
        # random choose a place to perform single update
        index: int | np.ndarray = np.random.randint(actual_len)
        value: float | np.ndarray = np.random.rand()
        naive[index] = value
        tree[index] = value
        for i in range(actual_len):
            for j in range(i + 1, actual_len):
                ref = realop(naive[i:j])
                out = tree.reduce(i, j)
                assert np.allclose(ref, out), (ref, out)
    assert np.allclose(tree.reduce(start=1), realop(naive[1:]))
    assert np.allclose(tree.reduce(end=-1), realop(naive[:-1]))
    # batch setitem
    for _ in range(1000):
        index = np.random.choice(actual_len, size=4)
        value = np.random.rand(4)
        naive[index] = value
        tree[index] = value
        assert np.allclose(realop(naive), tree.reduce())
        for _ in range(10):
            left = np.random.randint(actual_len)
            right = np.random.randint(left + 1, actual_len + 1)
            assert np.allclose(realop(naive[left:right]), tree.reduce(left, right))
    # large test
    actual_len = 16384
    tree = SegmentTree(actual_len)
    naive = np.zeros([actual_len])
    for _ in range(1000):
        index = np.random.choice(actual_len, size=64)
        value = np.random.rand(64)
        naive[index] = value
        tree[index] = value
        assert np.allclose(realop(naive), tree.reduce())
        for _ in range(10):
            left = np.random.randint(actual_len)
            right = np.random.randint(left + 1, actual_len + 1)
            assert np.allclose(realop(naive[left:right]), tree.reduce(left, right))

    # test prefix-sum-idx
    actual_len = 8
    tree = SegmentTree(actual_len)
    naive = np.random.rand(actual_len)
    tree[np.arange(actual_len)] = naive
    for _ in range(1000):
        scalar = np.random.rand() * naive.sum()
        index = tree.get_prefix_sum_idx(scalar)
        assert naive[:index].sum() <= scalar <= naive[: index + 1].sum()
    # corner case here
    naive = np.ones(actual_len, int)
    tree[np.arange(actual_len)] = naive
    for scalar in range(actual_len):
        index = tree.get_prefix_sum_idx(scalar * 1.0)
        assert naive[:index].sum() <= scalar <= naive[: index + 1].sum()
    tree = SegmentTree(10)
    tree[np.arange(3)] = np.array([0.1, 0, 0.1])
    assert tree.min_positive() == 0.1
    assert np.allclose(
        tree.get_prefix_sum_idx(np.array([0, 0.1, 0.1 + 1e-6, 0.2 - 1e-6])),
        [0, 0, 2, 2],
    )
    with pytest.raises(AssertionError):
        tree.get_prefix_sum_idx(0.2)
    tree[np.arange(3)] = np.array([1, 0, 2], dtype=np.float16)
    queries = np.array([1, 1.5], dtype=np.float16)
    np.testing.assert_array_equal(tree.get_prefix_sum_idx(queries), [0, 2])
    np.testing.assert_array_equal(tree.get_prefix_sum_idx(queries[:0]), [])
    # test large prefix-sum-idx
    actual_len = 16384
    tree = SegmentTree(actual_len)
    naive = np.random.rand(actual_len)
    tree[np.arange(actual_len)] = naive
    for _ in range(1000):
        scalar = np.random.rand() * naive.sum()
        index = tree.get_prefix_sum_idx(scalar)
        assert naive[:index].sum() <= scalar <= naive[: index + 1].sum()


def test_pickle() -> None:
    size = 100
    vbuf = ReplayBuffer(size, stack_num=2)
    pbuf = PrioritizedReplayBuffer(size, 0.6, 0.4)
    rew = np.array([1, 1])
    for i in range(4):
        vbuf.add(
            cast(
                RolloutBatchProtocol,
                Batch(
                    obs=Batch(index=np.array([i])),
                    act=0,
                    rew=rew,
                    terminated=0,
                    truncated=0,
                ),
            ),
        )
    for i in range(5):
        pbuf.add(
            cast(
                RolloutBatchProtocol,
                Batch(
                    obs=Batch(index=np.array([i])),
                    act=2,
                    rew=rew,
                    terminated=0,
                    truncated=0,
                    info=np.random.rand(),
                ),
            ),
        )
    pbuf.update_weight(np.array([0, 1]), np.array([0.25, 4.0]))
    # save & load
    _vbuf = pickle.loads(pickle.dumps(vbuf))
    _pbuf = pickle.loads(pickle.dumps(pbuf))
    assert len(_vbuf) == len(vbuf)
    assert np.allclose(_vbuf.act, vbuf.act)
    assert len(_pbuf) == len(pbuf)
    assert np.allclose(_pbuf.act, pbuf.act)
    # make sure the meta var is identical
    assert _vbuf.stack_num == vbuf.stack_num
    indices = np.arange(len(pbuf))
    np.testing.assert_allclose(_pbuf.weight[indices], pbuf.weight[indices])
    np.testing.assert_allclose(_pbuf.get_weight(indices), pbuf.get_weight(indices))


def test_hdf5() -> None:
    size = 100
    buffers = {
        "array": ReplayBuffer(size, stack_num=2),
        "prioritized": PrioritizedReplayBuffer(size, 0.6, 0.4),
    }
    buffer_types = {k: b.__class__ for k, b in buffers.items()}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info_t = torch.tensor([1.0]).to(device)
    for i in range(4):
        kwargs = {
            "obs": Batch(index=np.array([i])),
            "act": i,
            "rew": np.array([1, 2]),
            "terminated": i % 3 == 2,
            "truncated": False,
            "done": i % 3 == 2,
            "info": {"number": {"n": i, "t": info_t}, "extra": None},
        }
        buffers["array"].add(cast(RolloutBatchProtocol, Batch(kwargs)))
        buffers["prioritized"].add(cast(RolloutBatchProtocol, Batch(kwargs)))

    # save
    paths = {}
    for k, buf in buffers.items():
        f, path = tempfile.mkstemp(suffix=".hdf5")
        os.close(f)
        buf.save_hdf5(path)
        paths[k] = path

    # load replay buffer
    _buffers = {k: buffer_types[k].load_hdf5(paths[k]) for k in paths}

    # compare
    for k in buffers:
        assert len(_buffers[k]) == len(buffers[k])
        assert np.allclose(_buffers[k].act, buffers[k].act)
        assert _buffers[k].stack_num == buffers[k].stack_num
        assert _buffers[k].maxsize == buffers[k].maxsize
        assert np.all(_buffers[k]._indices == buffers[k]._indices)
    for k in ["array", "prioritized"]:
        assert _buffers[k]._insertion_idx == buffers[k]._insertion_idx
        assert isinstance(buffers[k].get(0, "info"), Batch)
        assert isinstance(_buffers[k].get(0, "info"), Batch)
    for k in ["array"]:
        assert np.all(buffers[k][:]["info"].number.n == _buffers[k][:]["info"].number.n)
        assert np.all(buffers[k][:]["info"]["extra"] == _buffers[k][:]["info"]["extra"])

    # raise exception when value cannot be pickled
    data = {"not_supported": lambda x: x * x}
    grp = h5py.Group
    with pytest.raises(NotImplementedError):
        to_hdf5(data, grp)  # type: ignore
    # ndarray with data type not supported by HDF5 that cannot be pickled
    data = {"not_supported": np.array(lambda x: x * x)}
    grp = h5py.Group
    with pytest.raises(RuntimeError):
        to_hdf5(data, grp)  # type: ignore


def test_replaybuffermanager() -> None:
    buf = VectorReplayBuffer(20, 4)
    batch = cast(
        RolloutBatchProtocol,
        Batch(
            obs=[1, 2, 3],
            act=[1, 2, 3],
            rew=[1, 2, 3],
            terminated=[0, 0, 1],
            truncated=[0, 0, 0],
        ),
    )
    ptr, ep_rew, ep_len, ep_idx = buf.add(batch, buffer_ids=[0, 1, 2])
    assert np.all(ep_len == [0, 0, 1])
    assert np.all(ep_rew == [0, 0, 3])
    assert np.all(ptr == [0, 5, 10])
    assert np.all(ep_idx == [0, 5, 10])
    with pytest.raises(NotImplementedError):
        # ReplayBufferManager cannot be updated
        buf.update(buf)
    # sample index / prev / next / unfinished_index
    indices = buf.sample_indices(11000)
    assert np.bincount(indices)[[0, 5, 10]].min() >= 3000  # uniform sample
    batch, indices = buf.sample(0)
    assert np.allclose(indices, [0, 5, 10])
    indices_prev = buf.prev(indices)
    assert np.allclose(indices_prev, indices), indices_prev
    indices_next = buf.next(indices)
    assert np.allclose(indices_next, indices), indices_next
    assert np.allclose(buf.unfinished_index(), [0, 5])
    buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(obs=[4], act=[4], rew=[4], terminated=[1], truncated=[0]),
        ),
        buffer_ids=[3],
    )
    assert np.allclose(buf.unfinished_index(), [0, 5])
    batch, indices = buf.sample(10)
    batch, indices = buf.sample(0)
    assert np.allclose(indices, [0, 5, 10, 15])
    indices_prev = buf.prev(indices)
    assert np.allclose(indices_prev, indices), indices_prev
    indices_next = buf.next(indices)
    assert np.allclose(indices_next, indices), indices_next
    data = np.array([0, 0, 0, 0])
    buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(obs=data, act=data, rew=data, terminated=data, truncated=data),
        ),
        buffer_ids=[0, 1, 2, 3],
    )
    buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(obs=data, act=data, rew=data, terminated=1 - data, truncated=data),
        ),
        buffer_ids=[0, 1, 2, 3],
    )
    assert len(buf) == 12
    buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(obs=data, act=data, rew=data, terminated=data, truncated=data),
        ),
        buffer_ids=[0, 1, 2, 3],
    )
    buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(obs=data, act=data, rew=data, terminated=[0, 1, 0, 1], truncated=data),
        ),
        buffer_ids=[0, 1, 2, 3],
    )
    assert len(buf) == 20
    indices = buf.sample_indices(120000)
    assert np.bincount(indices).min() >= 5000
    batch, indices = buf.sample(10)
    indices = buf.sample_indices(0)
    assert np.allclose(indices, np.arange(len(buf)))
    # check the actual data stored in buf._meta
    assert np.allclose(
        buf.done,
        [
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            1,
            0,
            1,
            1,
            0,
            1,
            0,
            0,
            1,
            0,
            1,
            0,
            1,
        ],
    )
    assert np.allclose(
        buf.prev(indices),
        [
            0,
            0,
            1,
            3,
            3,
            5,
            5,
            6,
            8,
            8,
            10,
            11,
            11,
            13,
            13,
            15,
            16,
            16,
            18,
            18,
        ],
    )
    assert np.allclose(
        buf.next(indices),
        [
            1,
            2,
            2,
            4,
            4,
            6,
            7,
            7,
            9,
            9,
            10,
            12,
            12,
            14,
            14,
            15,
            17,
            17,
            19,
            19,
        ],
    )
    assert np.allclose(buf.unfinished_index(), [4, 14])
    ptr, ep_rew, ep_len, ep_idx = buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(obs=[1], act=[1], rew=[1], terminated=[1], truncated=[0]),
        ),
        buffer_ids=[2],
    )
    assert np.all(ep_len == [3])
    assert np.all(ep_rew == [1])
    assert np.all(ptr == [10])
    assert np.all(ep_idx == [13])
    assert np.allclose(buf.unfinished_index(), [4])
    indices = np.array(sorted(buf.sample_indices(0)))
    assert np.allclose(indices, np.arange(len(buf)))
    assert np.allclose(
        buf.prev(indices),
        [
            0,
            0,
            1,
            3,
            3,
            5,
            5,
            6,
            8,
            8,
            14,
            11,
            11,
            13,
            13,
            15,
            16,
            16,
            18,
            18,
        ],
    )
    assert np.allclose(
        buf.next(indices),
        [
            1,
            2,
            2,
            4,
            4,
            6,
            7,
            7,
            9,
            9,
            10,
            12,
            12,
            14,
            10,
            15,
            17,
            17,
            19,
            19,
        ],
    )
    # corner case: list, int and -1
    assert buf.prev(-1) == buf.prev(np.array([buf.maxsize - 1]))[0]
    assert buf.next(-1) == buf.next(np.array([buf.maxsize - 1]))[0]
    batch = buf._meta
    batch.info = np.ones(buf.maxsize)
    buf.set_batch(batch)
    assert np.allclose(buf.buffers[-1].info, [1] * 5)
    assert buf.sample_indices(-1).tolist() == []
    assert np.array([ReplayBuffer(0, ignore_obs_next=True)]).dtype == object


def test_cachedbuffer() -> None:
    buf = CachedReplayBuffer(ReplayBuffer(10), 4, 5)
    assert buf.sample_indices(0).tolist() == []
    # check the normal function/usage/storage in CachedReplayBuffer
    ptr, ep_rew, ep_len, ep_idx = buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(obs=[1], act=[1], rew=[1], terminated=[0], truncated=[0]),
        ),
        buffer_ids=[1],
    )
    obs = np.zeros(buf.maxsize)
    obs[15] = 1
    indices = buf.sample_indices(0)
    assert np.allclose(indices, [15])
    assert np.allclose(buf.prev(indices), [15])
    assert np.allclose(buf.next(indices), [15])
    assert np.allclose(buf.obs, obs)
    assert np.all(ep_len == [0])
    assert np.all(ep_rew == [0.0])
    assert np.all(ptr == [15])
    assert np.all(ep_idx == [15])
    ptr, ep_rew, ep_len, ep_idx = buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(obs=[2], act=[2], rew=[2], terminated=[1], truncated=[0]),
        ),
        buffer_ids=[3],
    )
    obs[[0, 25]] = 2
    indices = buf.sample_indices(0)
    assert np.allclose(indices, [0, 15])
    assert np.allclose(buf.prev(indices), [0, 15])
    assert np.allclose(buf.next(indices), [0, 15])
    assert np.allclose(buf.obs, obs)
    assert np.all(ep_len == [1])
    assert np.all(ep_rew == [2.0])
    assert np.all(ptr == [0])
    assert np.all(ep_idx == [0])
    assert np.allclose(buf.unfinished_index(), [15])
    assert np.allclose(buf.sample_indices(0), [0, 15])
    ptr, ep_rew, ep_len, ep_idx = buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(obs=[3, 4], act=[3, 4], rew=[3, 4], terminated=[0, 1], truncated=[0, 0]),
        ),
        buffer_ids=[3, 1],  # TODO
    )
    assert np.all(ep_len == [0, 2])
    assert np.all(ep_rew == [0, 5.0])
    assert np.all(ptr == [25, 2])
    assert np.all(ep_idx == [25, 1])
    obs[[0, 1, 2, 15, 16, 25]] = [2, 1, 4, 1, 4, 3]
    assert np.allclose(buf.obs, obs)
    assert np.allclose(buf.unfinished_index(), [25])
    indices = buf.sample_indices(0)
    assert np.allclose(indices, [0, 1, 2, 25])
    assert np.allclose(buf.done[indices], [1, 0, 1, 0])
    assert np.allclose(buf.prev(indices), [0, 1, 1, 25])
    assert np.allclose(buf.next(indices), [0, 2, 2, 25])
    indices = buf.sample_indices(10000)
    assert np.bincount(indices)[[0, 1, 2, 25]].min() > 2000  # uniform sample
    # cached buffer with main_buffer size == 0 (no update)
    # used in test_collector
    buf = CachedReplayBuffer(ReplayBuffer(0, sample_avail=True), 4, 5)
    data = np.zeros(4)
    # TODO: this doesn't make any sense - why a matrix reward?!
    #  See error message in ReplayBuffer._update_state_pre_add
    rew = np.ones([4, 4])
    buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(
                obs=data,
                act=data,
                rew=rew,
                terminated=[0, 0, 1, 1],
                truncated=[0, 0, 0, 0],
            ),
        ),
    )
    buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(
                obs=data,
                act=data,
                rew=rew,
                terminated=[0, 0, 0, 0],
                truncated=[0, 0, 0, 0],
            ),
        ),
    )
    buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(
                obs=data,
                act=data,
                rew=rew,
                terminated=[1, 1, 1, 1],
                truncated=[0, 0, 0, 0],
            ),
        ),
    )
    buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(
                obs=data,
                act=data,
                rew=rew,
                terminated=[0, 0, 0, 0],
                truncated=[0, 0, 0, 0],
            ),
        ),
    )
    ptr, ep_rew, ep_len, ep_idx = buf.add(
        cast(
            RolloutBatchProtocol,
            Batch(
                obs=data,
                act=data,
                rew=rew,
                terminated=[0, 1, 0, 1],
                truncated=[0, 0, 0, 0],
            ),
        ),
    )
    assert np.all(ptr == [1, -1, 11, -1])
    assert np.all(ep_idx == [0, -1, 10, -1])
    assert np.all(ep_len == [0, 2, 0, 2])
    assert np.all(ep_rew == [data, data + 2, data, data + 2])
    assert np.allclose(
        buf.done,
        [
            0,
            0,
            1,
            0,
            0,
            0,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
        ],
    )
    indices = buf.sample_indices(0)
    assert np.allclose(indices, [0, 1, 10, 11])
    assert np.allclose(buf.prev(indices), [0, 0, 10, 10])
    assert np.allclose(buf.next(indices), [1, 1, 11, 11])


def test_multibuf_stack() -> None:
    size = 5
    bufsize = 9
    stack_num = 4
    cached_num = 3
    env = MoveToRightEnv(size)
    # test if CachedReplayBuffer can handle stack_num + ignore_obs_next
    buf4 = CachedReplayBuffer(
        ReplayBuffer(bufsize, stack_num=stack_num, ignore_obs_next=True),
        cached_num,
        size,
    )
    # test if CachedReplayBuffer can handle corner case:
    # buffer + stack_num + ignore_obs_next + sample_avail
    buf5 = CachedReplayBuffer(
        ReplayBuffer(bufsize, stack_num=stack_num, ignore_obs_next=True, sample_avail=True),
        cached_num,
        size,
    )
    obs, info = env.reset(options={"state": 1})
    obs = cast(np.ndarray, obs)
    for i in range(18):
        obs_next, rew, terminated, truncated, info = env.step(1)
        done = terminated or truncated
        obs_list = np.array([obs + size * i for i in range(cached_num)])
        act_list = [1] * cached_num
        rew_list = [rew] * cached_num
        terminated_list = [terminated] * cached_num
        truncated_list = [truncated] * cached_num
        obs_next_list = -obs_list
        info_list = [info] * cached_num
        batch = cast(
            RolloutBatchProtocol,
            Batch(
                obs=obs_list,
                act=act_list,
                rew=rew_list,
                terminated=terminated_list,
                truncated=truncated_list,
                obs_next=obs_next_list,
                info=info_list,
            ),
        )
        buf5.add(batch)
        buf4.add(batch)
        assert np.all(buf4.obs == buf5.obs)
        assert np.all(buf4.done == buf5.done)
        assert np.all(buf4.terminated == buf5.terminated)
        assert np.all(buf4.truncated == buf5.truncated)
        obs = obs_next
        if done:
            # obs is an array, but the env is malformed, so we can't properly type it
            obs, info = env.reset(options={"state": 1})  # type: ignore[assignment]
    # check the `add` order is correct
    assert np.allclose(
        buf4.obs.reshape(-1),
        [
            12,
            13,
            14,
            4,
            6,
            7,
            8,
            9,
            11,  # main_buffer
            1,
            2,
            3,
            4,
            0,  # cached_buffer[0]
            6,
            7,
            8,
            9,
            0,  # cached_buffer[1]
            11,
            12,
            13,
            14,
            0,  # cached_buffer[2]
        ],
    ), buf4.obs
    assert np.allclose(
        buf4.done,
        [
            0,
            0,
            1,
            1,
            0,
            0,
            0,
            1,
            0,  # main_buffer
            0,
            0,
            0,
            1,
            0,  # cached_buffer[0]
            0,
            0,
            0,
            1,
            0,  # cached_buffer[1]
            0,
            0,
            0,
            1,
            0,  # cached_buffer[2]
        ],
    ), buf4.done
    assert np.allclose(buf4.unfinished_index(), [10, 15, 20])
    indices = np.array(sorted(buf4.sample_indices(0)))
    assert np.allclose(indices, [*list(range(bufsize)), 9, 10, 14, 15, 19, 20])
    cur_obs = buf4[indices].obs
    assert isinstance(cur_obs, np.ndarray)
    assert np.allclose(
        cur_obs[..., 0],
        [
            [11, 11, 11, 12],
            [11, 11, 12, 13],
            [11, 12, 13, 14],
            [4, 4, 4, 4],
            [6, 6, 6, 6],
            [6, 6, 6, 7],
            [6, 6, 7, 8],
            [6, 7, 8, 9],
            [11, 11, 11, 11],
            [1, 1, 1, 1],
            [1, 1, 1, 2],
            [6, 6, 6, 6],
            [6, 6, 6, 7],
            [11, 11, 11, 11],
            [11, 11, 11, 12],
        ],
    )
    next_obs = buf4[indices].obs_next
    assert isinstance(next_obs, np.ndarray)
    assert np.allclose(
        next_obs[..., 0],
        [
            [11, 11, 12, 13],
            [11, 12, 13, 14],
            [11, 12, 13, 14],
            [4, 4, 4, 4],
            [6, 6, 6, 7],
            [6, 6, 7, 8],
            [6, 7, 8, 9],
            [6, 7, 8, 9],
            [11, 11, 11, 12],
            [1, 1, 1, 2],
            [1, 1, 1, 2],
            [6, 6, 6, 7],
            [6, 6, 6, 7],
            [11, 11, 11, 12],
            [11, 11, 11, 12],
        ],
    )
    indices = buf5.sample_indices(0)
    assert np.allclose(sorted(indices), [2, 7])
    assert np.all(np.isin(buf5.sample_indices(100), indices))
    # manually change the stack num
    buf5.stack_num = 2
    for buf in buf5.buffers:
        buf.stack_num = 2
    indices = buf5.sample_indices(0)
    assert np.allclose(sorted(indices), [0, 1, 2, 5, 6, 7, 10, 15, 20])
    batch_sample, _ = buf5.sample(0)
    # test Atari with CachedReplayBuffer, save_only_last_obs + ignore_obs_next
    buf6 = CachedReplayBuffer(
        ReplayBuffer(bufsize, stack_num=stack_num, save_only_last_obs=True, ignore_obs_next=True),
        cached_num,
        size,
    )
    obs = np.random.rand(size, 4, 84, 84)
    buf6.add(
        cast(
            RolloutBatchProtocol,
            Batch(
                obs=[obs[2], obs[0]],
                act=[1, 1],
                rew=[0, 0],
                terminated=[0, 1],
                truncated=[0, 0],
                obs_next=[obs[3], obs[1]],
            ),
        ),
        buffer_ids=[1, 2],
    )
    assert buf6.obs.shape == (buf6.maxsize, 84, 84)
    assert np.allclose(buf6.obs[0], obs[0, -1])
    assert np.allclose(buf6.obs[14], obs[2, -1])
    assert np.allclose(buf6.obs[19], obs[0, -1])
    assert buf6[0].obs.shape == (4, 84, 84)


def test_multibuf_hdf5() -> None:
    size = 100
    buffers = {
        "vector": VectorReplayBuffer(size * 4, 4),
        "cached": CachedReplayBuffer(ReplayBuffer(size), 4, size),
    }
    buffer_types = {k: b.__class__ for k, b in buffers.items()}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info_t = torch.tensor([1.0]).to(device)
    for i in range(4):
        kwargs = {
            "obs": Batch(index=np.array([i])),
            "act": i,
            "rew": np.array([1, 2]),
            "terminated": i % 3 == 2,
            "truncated": False,
            "done": i % 3 == 2,
            "info": {"number": {"n": i, "t": info_t}, "extra": None},
        }
        buffers["vector"].add(Batch.stack([kwargs, kwargs, kwargs]), buffer_ids=[0, 1, 2])
        buffers["cached"].add(Batch.stack([kwargs, kwargs, kwargs]), buffer_ids=[0, 1, 2])

    # save
    paths = {}
    for k, buf in buffers.items():
        f, path = tempfile.mkstemp(suffix=".hdf5")
        os.close(f)
        buf.save_hdf5(path)
        paths[k] = path

    # load replay buffer
    _buffers = {k: buffer_types[k].load_hdf5(paths[k]) for k in paths}

    # compare
    for k in buffers:
        assert len(_buffers[k]) == len(buffers[k])
        assert np.allclose(_buffers[k].act, buffers[k].act)
        assert _buffers[k].stack_num == buffers[k].stack_num
        assert _buffers[k].maxsize == buffers[k].maxsize
        assert np.all(_buffers[k]._indices == buffers[k]._indices)
    # check shallow copy in VectorReplayBuffer
    for k in ["vector", "cached"]:
        buffers[k].info.number.n[0] = -100
        assert buffers[k].buffers[0].info.number.n[0] == -100
    # check if still behave normally
    for k in ["vector", "cached"]:
        kwargs = {
            "obs": Batch(index=np.array([5])),
            "act": 5,
            "rew": np.array([2, 1]),
            "terminated": False,
            "truncated": False,
            "done": False,
            "info": {"number": {"n": i}, "Timelimit.truncate": True},
        }
        buffers[k].add(Batch.stack([kwargs, kwargs, kwargs, kwargs]))
        act = np.zeros(buffers[k].maxsize)
        if k == "vector":
            act[np.arange(5)] = np.array([0, 1, 2, 3, 5])
            act[np.arange(5) + size] = np.array([0, 1, 2, 3, 5])
            act[np.arange(5) + size * 2] = np.array([0, 1, 2, 3, 5])
            act[size * 3] = 5
        elif k == "cached":
            act[np.arange(9)] = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
            act[np.arange(3) + size] = np.array([3, 5, 2])
            act[np.arange(3) + size * 2] = np.array([3, 5, 2])
            act[np.arange(3) + size * 3] = np.array([3, 5, 2])
            act[size * 4] = 5
        assert np.allclose(buffers[k].act, act)
        info_keys = ["number", "extra", "Timelimit.truncate"]
        assert set(buffers[k].info.keys()) == set(info_keys)

    for path in paths.values():
        os.remove(path)


def test_from_data() -> None:
    obs_data: npt.NDArray[np.uint8] = np.ndarray((10, 3, 3), dtype="uint8")
    for i in range(10):
        obs_data[i] = i * np.ones((3, 3), dtype="uint8")
    obs_next_data = np.zeros_like(obs_data)
    obs_next_data[:-1] = obs_data[1:]
    f, path = tempfile.mkstemp(suffix=".hdf5")
    os.close(f)
    with h5py.File(path, "w") as f:
        obs = f.create_dataset("obs", data=obs_data)
        act = f.create_dataset("act", data=np.arange(10, dtype="int32"))
        rew = f.create_dataset("rew", data=np.arange(10, dtype="float32"))
        terminated = f.create_dataset("terminated", data=np.zeros(10, dtype="bool"))
        truncated = f.create_dataset("truncated", data=np.zeros(10, dtype="bool"))
        done = f.create_dataset("done", data=np.zeros(10, dtype="bool"))
        obs_next = f.create_dataset("obs_next", data=obs_next_data)
        buf = ReplayBuffer.from_data(obs, act, rew, terminated, truncated, done, obs_next)
    assert len(buf) == 10
    batch = buf[3]
    cur_obs = batch.obs
    assert isinstance(cur_obs, np.ndarray)
    assert np.array_equal(cur_obs, 3 * np.ones((3, 3), dtype="uint8"))
    assert batch.act == 3
    assert batch.rew == 3.0
    assert not batch.done
    next_obs = batch.obs_next
    assert isinstance(next_obs, np.ndarray)
    assert np.array_equal(next_obs, 4 * np.ones((3, 3), dtype="uint8"))
    os.remove(path)


def test_custom_key() -> None:
    batch = cast(
        RolloutBatchProtocol,
        Batch(
            obs_next=np.array(
                [
                    [
                        1.174,
                        -0.1151,
                        -0.609,
                        -0.5205,
                        -0.9316,
                        3.236,
                        -2.418,
                        0.386,
                        0.2227,
                        -0.5117,
                        2.293,
                    ],
                ],
            ),
            rew=np.array([4.28125]),
            act=np.array([[-0.3088, -0.4636, 0.4956]]),
            truncated=np.array([False]),
            obs=np.array(
                [
                    [
                        1.193,
                        -0.1203,
                        -0.6123,
                        -0.519,
                        -0.9434,
                        3.32,
                        -2.266,
                        0.9116,
                        0.623,
                        0.1259,
                        0.363,
                    ],
                ],
            ),
            terminated=np.array([False]),
            done=np.array([False]),
            returns=np.array([74.70343082]),
            info=Batch(),
            policy=Batch(),
        ),
    )
    buffer_size = len(batch.rew)
    buffer = ReplayBuffer(buffer_size)
    buffer.add(batch)
    sampled_batch, _ = buffer.sample(1)
    # Check if they have the same keys
    assert set(batch.get_keys()) == set(
        sampled_batch.get_keys(),
    ), f"Batches have different keys: {set(batch.get_keys())} and {set(sampled_batch.get_keys())}"
    # Compare the values for each key
    for key in batch.get_keys():
        if isinstance(batch.__dict__[key], np.ndarray) and isinstance(
            sampled_batch.__dict__[key],
            np.ndarray,
        ):
            assert np.allclose(
                batch.__dict__[key],
                sampled_batch.__dict__[key],
            ), f"Value mismatch for key: {key}"
        if isinstance(batch.__dict__[key], Batch) and isinstance(
            sampled_batch.__dict__[key],
            Batch,
        ):
            assert len(batch.__dict__[key].get_keys()) == 0
            assert len(sampled_batch.__dict__[key].get_keys()) == 0


def test_buffer_dropnull() -> None:
    size = 10
    buf = ReplayBuffer(size, ignore_obs_next=True)
    for i in range(4):
        buf.add(
            cast(
                RolloutBatchProtocol,
                Batch(
                    obs={
                        "mask1": i + 1,
                        "mask2": i + 4,
                        "mask": i,
                    },
                    act={"act_id": i, "position_id": i + 3},
                    rew=i,
                    terminated=i % 3 == 0,
                    truncated=False,
                    info={"if": i},
                ),
            ),
        )

    assert len(buf[:3]) == 3

    buf.set_array_at_key(np.array([1, 2, 3], float), "newkey", [0, 1, 2])
    assert np.array_equal(buf.newkey[:3], np.array([1, 2, 3], float))
    assert buf.hasnull()
    buf.dropnull()
    assert len(buf[:3]) == 3
    assert not buf.hasnull()


@pytest.fixture
def dummy_rollout_batch() -> RolloutBatchProtocol:
    return cast(
        RolloutBatchProtocol,
        Batch(
            obs=np.arange(2),
            obs_next=np.arange(2),
            act=np.arange(5),
            rew=1,
            terminated=False,
            truncated=False,
            done=False,
            info={},
        ),
    )


def test_get_replay_buffer_indices(dummy_rollout_batch: RolloutBatchProtocol) -> None:
    buffer = ReplayBuffer(5)
    for _ in range(5):
        buffer.add(dummy_rollout_batch)
    assert np.array_equal(buffer.get_buffer_indices(0, 3), [0, 1, 2])
    assert np.array_equal(buffer.get_buffer_indices(3, 2), [3, 4, 0, 1])
    assert np.array_equal(buffer.get_buffer_indices(0, 5), np.arange(5))


def test_get_vector_replay_buffer_indices(
    dummy_rollout_batch: RolloutBatchProtocol,
) -> None:
    stacked_batch = Batch.stack([dummy_rollout_batch, dummy_rollout_batch])
    buffer = VectorReplayBuffer(10, 2)
    for _ in range(5):
        buffer.add(stacked_batch)

    assert np.array_equal(buffer.get_buffer_indices(0, 3), [0, 1, 2])
    assert np.array_equal(buffer.get_buffer_indices(3, 2), [3, 4, 0, 1])

    assert np.array_equal(buffer.get_buffer_indices(6, 9), [6, 7, 8])
    assert np.array_equal(buffer.get_buffer_indices(8, 7), [8, 9, 5, 6])

    with pytest.raises(ValueError):
        buffer.get_buffer_indices(3, 6)
    with pytest.raises(ValueError):
        buffer.get_buffer_indices(6, 3)


def _prioritized_buffer(total_size: int, buffer_num: int, **kwargs: Any) -> PrioritizedReplayBuffer:
    if buffer_num == 1:
        return PrioritizedReplayBuffer(total_size, alpha=0.5, beta=0.5, **kwargs)
    return PrioritizedVectorReplayBuffer(total_size, buffer_num, alpha=0.5, beta=0.5, **kwargs)


@pytest.mark.parametrize("buffer_num", [1, 3])
@pytest.mark.parametrize("keep_statistics", [False, True])
def test_prioritized_reset_removes_old_samples(
    buffer_num: int,
    keep_statistics: bool,
) -> None:
    buffer = _prioritized_buffer(4 * buffer_num, buffer_num, random_seed=54)
    buffer_ids = np.arange(buffer_num)
    for step in range(4):
        batch = cast(
            RolloutBatchProtocol,
            Batch(obs=step, act=0, rew=1.0, terminated=False, truncated=False, obs_next=step + 1),
        )
        buffer.add(Batch.stack([batch] * buffer_num), buffer_ids=buffer_ids)
    # Move both priority extrema away from their initial value of 1.
    buffer.update_weight(np.arange(buffer.maxsize), np.linspace(0.25, 4.0, buffer.maxsize))

    buffer.reset(keep_statistics=keep_statistics)
    assert len(buffer) == 0
    batch = cast(
        RolloutBatchProtocol,
        Batch(obs=100, act=0, rew=5.0, terminated=True, truncated=False, obs_next=101),
    )
    # Refill only the middle child in the vector case.
    new_indices, episode_return, episode_length, _ = buffer.add(
        Batch.stack([batch]), buffer_ids=[buffer_num // 2]
    )
    assert len(buffer) == 1
    np.testing.assert_array_equal(episode_return, [9.0 if keep_statistics else 5.0])
    np.testing.assert_array_equal(episode_length, [5 if keep_statistics else 1])

    sampled, indices = buffer.sample(32)
    np.testing.assert_array_equal(indices, np.full(32, new_indices[0]))
    sampled_obs = sampled.obs
    assert isinstance(sampled_obs, np.ndarray)
    np.testing.assert_array_equal(sampled_obs, np.full(32, 100))
    np.testing.assert_array_equal(sampled.weight, np.ones(32))
    np.testing.assert_array_equal(buffer.get_weight(new_indices), np.ones(1))


@pytest.mark.parametrize("buffer_num", [1, 2])
@pytest.mark.parametrize(("weight_norm", "expected"), [(False, 0.5), (True, 1.0)])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_prioritized_weights(
    buffer_num: int,
    weight_norm: bool,
    expected: float,
    dummy_rollout_batch: RolloutBatchProtocol,
) -> None:
    def fresh() -> PrioritizedReplayBuffer:
        buf = _prioritized_buffer(2, buffer_num, weight_norm=weight_norm, random_seed=239)
        row = Batch.stack([dummy_rollout_batch])
        for buffer_id in (0, buffer_num - 1):
            buf.add(row, buffer_ids=[buffer_id])
        buf.update_weight(np.arange(2), np.array([0.25, 4.0]))
        return buf

    # Sample the higher priority alone so batch and buffer normalization differ.
    state = np.random.get_state()
    buffer = fresh()
    sampled, indices = buffer.sample(1)
    assert indices.item() == 1
    np.testing.assert_array_equal(fresh().sample_indices(3), [1, 0, 1])
    np.testing.assert_array_equal(buffer.sample_indices(2), [0, 1])
    np.testing.assert_equal(np.random.get_state(), state)
    assert sampled.weight.item() == pytest.approx(expected)
    assert buffer.get_weight(1) == pytest.approx(0.5)

    # Sample both priorities so batch normalization cannot hide a stale beta.
    buffer.set_beta(1.0)
    sampled, _ = buffer.sample(0)
    assert sampled.weight == pytest.approx([1.0, 0.25])

    # The minimum can rise both on a priority update and on a circular overwrite.
    buffer.update_weight(np.array([0]), np.array([4.0]))
    assert buffer.get_weight(1) == pytest.approx(1.0)
    buffer.update_weight(np.array([0]), np.array([0.0]))
    assert buffer.get_weight(1) < 0.5
    buffer.add(Batch.stack([dummy_rollout_batch]), buffer_ids=[0])
    assert buffer.get_weight(1) == pytest.approx(1.0)


@pytest.mark.parametrize(("buffer_num", "size"), [(1, 4), (2, 6)])
def test_prioritized_sample_avail(
    buffer_num: int,
    size: int,
    dummy_rollout_batch: RolloutBatchProtocol,
) -> None:
    buffer = _prioritized_buffer(
        size,
        buffer_num,
        stack_num=3,
        sample_avail=True,
        weight_norm=False,
        random_seed=1,
    )
    rows = Batch.stack([dummy_rollout_batch] * buffer_num)
    ids = np.arange(buffer_num)
    buffer.add(rows, buffer_ids=ids)
    assert buffer.sample_indices(0).size == 0
    with pytest.raises(ValueError):
        buffer.sample_indices(1)
    for _ in range(size // buffer_num - 1):
        buffer.add(rows, buffer_ids=ids)

    # Only these two rows have a full stack. Their sampling probabilities are 0.2 and 0.8.
    high = size - 1
    buffer.update_weight(np.array([2, high]), np.array([0.25, 4.0]))
    sampled, indices = buffer.sample(1)
    assert indices.item() == high
    assert sampled.weight.item() == pytest.approx(0.5)
    np.testing.assert_array_equal(buffer.sample_indices(2), [high, 2])

    # Overwriting row 0 leaves row 2 in storage but removes its oldest frame.
    buffer.add(rows[:1], buffer_ids=[0])
    assert buffer.get_weight(high) == pytest.approx(1.0)
    sampled, _ = buffer.sample(1)
    assert sampled.weight.item() == pytest.approx(1.0)


@pytest.mark.parametrize(
    "td_error",
    [np.array([128, -256], dtype=np.float16), torch.tensor([128, -256], dtype=torch.float16)],
    ids=["numpy", "torch"],
)
def test_prioritized_float16_weights(
    td_error: np.ndarray | torch.Tensor, dummy_rollout_batch: RolloutBatchProtocol
) -> None:
    buffer = PrioritizedVectorReplayBuffer(2, 2, alpha=2.0, beta=0.5)
    indices, *_ = buffer.add(Batch.stack([dummy_rollout_batch] * 2))
    # Squaring 256 in float16 would overflow and give the second transition zero weight.
    buffer.update_weight(indices, td_error)
    assert buffer.get_weight(1) == pytest.approx(0.5)


@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize(
    "missing",
    [("obs",), ("act",), ("rew",), ("terminated",), ("truncated",), ("terminated", "truncated")],
)
def test_add_missing_required_keys(vector: bool, missing: tuple[str, ...]) -> None:
    buffer = VectorReplayBuffer(2, 1) if vector else ReplayBuffer(2)
    batch = Batch(obs={"grid": [[1, 2]]}, act=[1], rew=[3], terminated=[False], truncated=[True])
    batch.done = [False]
    removed = {key: batch.pop(key) for key in missing}
    with pytest.raises(ValueError) as exc_info:
        buffer.add(batch, buffer_ids=[0])
    assert str(list(missing)) in str(exc_info.value)
    assert len(buffer) == 0

    batch.update(removed)
    batch.pop("done")
    indices, returns, lengths, _ = buffer.add(batch, buffer_ids=[0])
    assert (indices.item(), returns.item(), lengths.item()) == (0, 3, 1)
    stored = buffer[0]
    assert stored.done and "done" not in batch
    assert isinstance(stored.obs, Batch)
    np.testing.assert_array_equal(stored.obs.grid, [1, 2])


@pytest.mark.parametrize(
    "buffer_ids",
    [[1], [0, 0], np.array([1]), np.empty((1, 0), dtype=int), np.array(0)],
)
def test_add_rejects_invalid_buffer_ids(buffer_ids: list[int] | np.ndarray) -> None:
    buffer = ReplayBuffer(2)
    batch = Batch(obs=[1], act=[0], rew=[0.0], terminated=[False], truncated=[False], obs_next=[2])
    with pytest.raises(ValueError, match="single element with value 0"):
        buffer.add(batch, buffer_ids=buffer_ids)
    assert len(buffer) == 0

    ptr, *_ = buffer.add(batch, buffer_ids=[0])
    assert (ptr.item(), len(buffer)) == (0, 1)


def test_add_last_frame_requires_obs_next_only_when_stored() -> None:
    batch = Batch(obs=[[1, 2]], act=[0], rew=[0], terminated=[False], truncated=[False])
    with pytest.raises(ValueError, match="obs_next"):
        ReplayBuffer(2, save_only_last_obs=True).add(batch, buffer_ids=[0])
    buffer = ReplayBuffer(2, save_only_last_obs=True, ignore_obs_next=True)
    buffer.add(batch, buffer_ids=[0])
    assert buffer[0].obs == 2
