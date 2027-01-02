from typing import cast

import gymnasium as gym
import numpy as np
import pytest

from tianshou.algorithm.modelbased.psrl import (
    PSRL,
    PSRLModel,
    PSRLPolicy,
    _value_iteration_numba,
)
from tianshou.data import Batch
from tianshou.data.types import RolloutBatchProtocol


def _reference_value_iteration(
    trans_prob: np.ndarray,
    rew: np.ndarray,
    gamma: float,
    eps: float,
    value: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    q = rew + gamma * trans_prob.dot(value)
    new_value = q.max(axis=1)
    while not np.allclose(new_value, value, eps):
        value = new_value
        q = rew + gamma * trans_prob.dot(value)
        new_value = q.max(axis=1)
    return q, new_value


@pytest.mark.parametrize(("n_state", "n_action"), [(1, 1), (5, 2), (25, 4)])
def test_psrl_value_iteration_matches_reference(n_state: int, n_action: int) -> None:
    rng = np.random.default_rng(n_state * 100 + n_action)
    trans_prob = rng.random((n_state, n_action, n_state))
    trans_prob /= trans_prob.sum(axis=-1, keepdims=True)
    rew = rng.standard_normal((n_state, n_action))
    init_v = rng.standard_normal(n_state)
    init_v_copy = init_v.copy()

    q_ref, v_ref = _reference_value_iteration(trans_prob, rew, gamma=0.95, eps=0.01, value=init_v)
    q_fast, v_fast = _value_iteration_numba(trans_prob, rew, 0.95, 0.01, init_v)

    np.testing.assert_array_equal(init_v, init_v_copy)
    np.testing.assert_allclose(v_fast, v_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(q_fast, q_ref, rtol=1e-12, atol=1e-12)


def test_psrl_value_iteration_large_blas_path_matches_reference() -> None:
    rng = np.random.default_rng(999)
    n_state, n_action = 60, 4
    trans_prob = rng.random((n_state, n_action, n_state))
    trans_prob /= trans_prob.sum(axis=-1, keepdims=True)
    rew = rng.standard_normal((n_state, n_action))
    init_v = rng.standard_normal(n_state)
    init_v_copy = init_v.copy()

    q_ref, v_ref = _reference_value_iteration(trans_prob, rew, gamma=0.9, eps=0.05, value=init_v)
    np.random.seed(0)
    pol_fast, v_fast = PSRLModel.value_iteration(trans_prob, rew, gamma=0.9, eps=0.05, value=init_v)
    np.random.seed(0)
    noise = 0.05 * np.random.randn(*q_ref.shape)
    pol_ref = (q_ref + noise).argmax(axis=1)

    np.testing.assert_array_equal(init_v, init_v_copy)
    np.testing.assert_allclose(v_fast, v_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(pol_fast, pol_ref)


@pytest.mark.parametrize("add_done_loop", [False, True])
@pytest.mark.parametrize("rew_dtype", [np.float16, np.int8, np.float32, np.float64])
def test_psrl_update_with_batch_matches_per_transition_reference(
    add_done_loop: bool,
    rew_dtype: type,
) -> None:
    n_state, n_action, batch_size = 12, 4, 300
    rng = np.random.default_rng(42)
    obs = rng.integers(0, n_state, size=batch_size)
    act = rng.integers(0, n_action, size=batch_size)
    obs_next = rng.integers(0, n_state, size=batch_size)
    terminated = rng.random(batch_size) < 0.15
    truncated = rng.random(batch_size) < 0.1
    if rew_dtype is np.int8:
        rew = rng.integers(-100, 100, size=batch_size, dtype=np.int8)
    else:
        rew = (rng.standard_normal(batch_size) * 50.0).astype(rew_dtype)

    ref_policy = PSRLPolicy(
        trans_count_prior=np.ones((n_state, n_action, n_state)),
        rew_mean_prior=np.zeros((n_state, n_action)),
        rew_std_prior=np.ones((n_state, n_action)),
        action_space=gym.spaces.Discrete(n_action),
    )
    fast_policy = PSRLPolicy(
        trans_count_prior=np.ones((n_state, n_action, n_state)),
        rew_mean_prior=np.zeros((n_state, n_action)),
        rew_std_prior=np.ones((n_state, n_action)),
        action_space=gym.spaces.Discrete(n_action),
    )
    batch = cast(
        RolloutBatchProtocol,
        Batch(
            obs=obs,
            act=act,
            obs_next=obs_next,
            rew=rew,
            terminated=terminated,
            truncated=truncated,
            done=terminated | truncated,
        ),
    )

    # Reference per-transition accumulation
    tc_ref = np.zeros((n_state, n_action, n_state))
    rs_ref = np.zeros((n_state, n_action))
    rss_ref = np.zeros((n_state, n_action))
    rc_ref = np.zeros((n_state, n_action))
    for i in range(batch_size):
        o, a, on = obs[i], act[i], obs_next[i]
        tc_ref[o, a, on] += 1
        rs_ref[o, a] += rew[i]
        rss_ref[o, a] += np.square(rew[i], dtype=np.float64)
        rc_ref[o, a] += 1
        if add_done_loop and terminated[i]:
            tc_ref[on, :, on] += 1
            rc_ref[on, :] += 1
    ref_policy.model.observe(tc_ref, rs_ref, rss_ref, rc_ref)

    fast_alg = PSRL(policy=fast_policy, add_done_loop=add_done_loop)
    fast_alg._update_with_batch(batch, batch_size=None, repeat=1)

    np.testing.assert_array_equal(fast_policy.model.trans_count, ref_policy.model.trans_count)
    np.testing.assert_array_equal(fast_policy.model.rew_count, ref_policy.model.rew_count)
    np.testing.assert_allclose(
        fast_policy.model.rew_mean, ref_policy.model.rew_mean, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        fast_policy.model.rew_std, ref_policy.model.rew_std, rtol=1e-12, atol=1e-12
    )


def test_psrl_update_with_empty_batch() -> None:
    policy = PSRLPolicy(
        trans_count_prior=np.ones((3, 2, 3)),
        rew_mean_prior=np.zeros((3, 2)),
        rew_std_prior=np.ones((3, 2)),
        action_space=gym.spaces.Discrete(2),
    )
    alg = PSRL(policy=policy, add_done_loop=True)
    empty_batch = cast(
        RolloutBatchProtocol,
        Batch(
            obs=np.array([], dtype=int),
            act=np.array([], dtype=int),
            obs_next=np.array([], dtype=int),
            rew=np.array([], dtype=np.float64),
            terminated=np.array([], dtype=bool),
            truncated=np.array([], dtype=bool),
            done=np.array([], dtype=bool),
        ),
    )
    stats = alg._update_with_batch(empty_batch, batch_size=None, repeat=1)
    assert stats.psrl_rew_mean == 0.0
    assert stats.psrl_rew_std == 1.0
    np.testing.assert_array_equal(policy.model.trans_count, np.ones((3, 2, 3)))


def test_psrl_update_with_singleton_trailing_dims() -> None:
    policy = PSRLPolicy(
        trans_count_prior=np.ones((3, 2, 3)),
        rew_mean_prior=np.zeros((3, 2)),
        rew_std_prior=np.ones((3, 2)),
        action_space=gym.spaces.Discrete(2),
    )
    alg = PSRL(policy=policy, add_done_loop=True)
    batch = cast(
        RolloutBatchProtocol,
        Batch(
            obs=np.array([[0], [1]]),
            act=np.array([[1], [0]]),
            obs_next=np.array([[2], [1]]),
            rew=np.array([[1.0], [3.0]]),
            terminated=np.array([[True], [False]]),
            truncated=np.array([[False], [False]]),
            done=np.array([[True], [False]]),
        ),
    )
    alg._update_with_batch(batch, batch_size=None, repeat=1)
    assert policy.model.trans_count[0, 1, 2] == 2.0
    assert policy.model.trans_count[2, 0, 2] == 2.0
    assert policy.model.trans_count[2, 1, 2] == 2.0
    assert policy.model.trans_count[1, 0, 1] == 2.0
