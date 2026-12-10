from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from examples.offline.utils import (
    load_buffer_minari,
    load_training_buffer,
    map_actions_to_policy_range,
)
from tianshou.algorithm import Algorithm
from tianshou.algorithm.algorithm_base import Policy
from tianshou.algorithm.imitation.bcq import BCQPolicy
from tianshou.algorithm.imitation.imitation_base import ImitationPolicy
from tianshou.algorithm.modelfree.ddpg import ContinuousDeterministicPolicy
from tianshou.algorithm.modelfree.sac import SACPolicy
from tianshou.data import Batch, ReplayBuffer
from tianshou.utils.net.common import MLP, Net
from tianshou.utils.net.continuous import (
    VAE,
    ContinuousActorDeterministic,
    ContinuousActorProbabilistic,
    ContinuousCritic,
    Perturbation,
)


@dataclass
class _Episode:
    observations: Any
    actions: np.ndarray
    rewards: np.ndarray
    terminations: np.ndarray
    truncations: np.ndarray


class _Dataset:
    def __init__(self, episodes: list[_Episode], **spaces: gym.Space) -> None:
        self.episodes = episodes
        for name, space in spaces.items():
            setattr(self, name, space)

    def iterate_episodes(self) -> Iterator[_Episode]:
        return iter(self.episodes)


def _episode(obs: Any, num_steps: int, terminated: bool) -> _Episode:
    end = np.zeros(num_steps, dtype=bool)
    end[-1] = True
    return _Episode(
        observations=obs,
        actions=np.arange(num_steps, dtype=np.float32)[:, None],
        rewards=np.ones(num_steps),
        terminations=end if terminated else np.zeros(num_steps, dtype=bool),
        truncations=np.zeros(num_steps, dtype=bool) if terminated else end,
    )


def test_load_buffer_minari_keeps_episode_boundaries() -> None:
    # the first episode terminates after 3 steps, the second is truncated after 2 steps
    dataset = _Dataset(
        [
            _episode(np.array([[0.0], [1.0], [2.0], [3.0]]), 3, terminated=True),
            _episode(np.array([[10.0], [11.0], [12.0]]), 2, terminated=False),
        ],
    )

    buffer = load_buffer_minari(dataset)

    assert len(buffer) == 5
    np.testing.assert_array_equal(buffer.obs[:, 0], [0, 1, 2, 10, 11])
    np.testing.assert_array_equal(buffer.obs_next[:, 0], [1, 2, 3, 11, 12])
    np.testing.assert_array_equal(buffer.act[:, 0], [0, 1, 2, 0, 1])
    np.testing.assert_array_equal(buffer.terminated, [False, False, True, False, False])
    np.testing.assert_array_equal(buffer.truncated, [False, False, False, False, True])
    np.testing.assert_array_equal(buffer.done, [False, False, True, False, True])
    # the buffer navigates within an episode and stops at its last step
    np.testing.assert_array_equal(buffer.next(np.arange(5)), [1, 2, 2, 4, 4])
    np.testing.assert_array_equal(buffer.prev(np.arange(5)), [0, 0, 1, 3, 3])


def test_load_buffer_minari_dict_observations() -> None:
    dataset = _Dataset(
        [
            _episode(
                {
                    "observation": np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]),
                    "desired_goal": np.array([[5.0], [5.0], [5.0]]),
                },
                2,
                terminated=True,
            ),
            _episode(
                {
                    "observation": np.array([[3.0, 3.0], [4.0, 4.0]]),
                    "desired_goal": np.array([[6.0], [6.0]]),
                },
                1,
                terminated=False,
            ),
        ],
    )

    buffer = load_buffer_minari(dataset)

    assert len(buffer) == 3
    assert isinstance(buffer.obs, Batch)
    np.testing.assert_array_equal(buffer.obs.observation, [[0, 0], [1, 1], [3, 3]])
    np.testing.assert_array_equal(buffer.obs_next.observation, [[1, 1], [2, 2], [4, 4]])
    np.testing.assert_array_equal(buffer.obs.desired_goal[:, 0], [5, 5, 6])
    np.testing.assert_array_equal(buffer.obs_next.desired_goal[:, 0], [5, 5, 6])
    np.testing.assert_array_equal(buffer.sample_indices(0), np.arange(3))
    sampled_obs = buffer[[0, 2]].obs
    assert isinstance(sampled_obs, Batch)
    np.testing.assert_array_equal(sampled_obs.observation, [[0, 0], [3, 3]])


def test_load_buffer_minari_empty_dataset() -> None:
    with pytest.raises(ValueError, match="does not contain any episodes"):
        load_buffer_minari(_Dataset([]))


def test_load_buffer_minari_marks_an_unflagged_episode_end_as_truncated() -> None:
    first = _episode(np.array([[0.0], [1.0], [2.0]]), 2, terminated=False)
    first.truncations = np.zeros(2, dtype=bool)
    dataset = _Dataset([first, _episode(np.array([[10.0], [11.0]]), 1, terminated=True)])

    buffer = load_buffer_minari(dataset)

    np.testing.assert_array_equal(buffer.truncated, [False, True, False])
    np.testing.assert_array_equal(buffer.done, [False, True, True])
    np.testing.assert_array_equal(buffer.next(np.arange(3)), [1, 1, 2])
    np.testing.assert_array_equal(buffer.prev(np.arange(3)), [0, 0, 2])
    # the dataset itself is left as it was
    assert not first.truncations.any()


def test_load_buffer_minari_accepts_column_flags() -> None:
    # Minari can store the flags as (T, 1) columns, also mixed with (T,), and for one step
    first = _episode(np.array([[0.0], [1.0], [2.0]]), 2, terminated=False)
    first.truncations = first.truncations[:, None]
    second = _episode(np.array([[10.0], [11.0]]), 1, terminated=True)
    second.terminations = second.terminations[:, None]
    second.truncations = second.truncations[:, None]

    buffer = load_buffer_minari(_Dataset([first, second]))

    assert buffer.done.shape == buffer.terminated.shape == buffer.truncated.shape == (3,)
    np.testing.assert_array_equal(buffer.terminated, [False, False, True])
    np.testing.assert_array_equal(buffer.truncated, [False, True, False])
    np.testing.assert_array_equal(buffer.next(np.arange(3)), [1, 1, 2])
    np.testing.assert_array_equal(buffer.prev(np.arange(3)), [0, 0, 2])


@pytest.mark.parametrize(
    "terminations",
    [np.zeros((2, 2), dtype=bool), np.zeros(3, dtype=bool), np.zeros((2, 1, 1), dtype=bool)],
)
def test_load_buffer_minari_rejects_flags_that_are_not_one_per_step(
    terminations: np.ndarray,
) -> None:
    episode = _episode(np.zeros((3, 1)), 2, terminated=False)
    episode.terminations = terminations

    with pytest.raises(ValueError, match="one terminations flag per step"):
        load_buffer_minari(_Dataset([episode]))


@pytest.mark.parametrize(
    "spaces",
    [
        {"action_space": gym.spaces.Tuple((gym.spaces.Discrete(2), gym.spaces.Discrete(3)))},
        {
            "observation_space": gym.spaces.Dict(
                {"pos": gym.spaces.Tuple((gym.spaces.Discrete(2), gym.spaces.Discrete(3)))},
            ),
        },
    ],
)
def test_load_buffer_minari_rejects_tuple_spaces(spaces: dict[str, gym.Space]) -> None:
    dataset = _Dataset([_episode(np.zeros((2, 1)), 1, terminated=True)], **spaces)

    with pytest.raises(ValueError, match="Tuple space"):
        load_buffer_minari(dataset)


@pytest.mark.parametrize("nested", [False, True])
def test_load_buffer_minari_rejects_tuple_values(nested: bool) -> None:
    obs = (np.zeros((2, 1)), np.ones((2, 1)))
    dataset = _Dataset([_episode({"pos": obs} if nested else obs, 1, terminated=True)])

    with pytest.raises(ValueError, match="observation_space contains a Tuple space"):
        load_buffer_minari(dataset)


def _create_minari_dataset(
    minari: Any,
    dataset_id: str,
    episodes: list[tuple[list[float], Any, list[float], list[bool], list[bool]]],
    action_space: gym.Space,
) -> None:
    """Write episodes of (observations, actions, rewards, terminations, truncations) to HDF5."""
    from minari.data_collector.episode_buffer import EpisodeBuffer

    buffers = [
        EpisodeBuffer(
            id=i,
            observations=[np.array([o], dtype=np.float32) for o in obs],
            actions=act,
            rewards=rew,
            terminations=terminated,
            truncations=truncated,
        )
        for i, (obs, act, rew, terminated, truncated) in enumerate(episodes)
    ]
    minari.create_dataset_from_buffers(
        dataset_id=dataset_id,
        buffer=buffers,
        algorithm_name="fixed",
        observation_space=gym.spaces.Box(-100.0, 100.0, (1,), np.float32),
        action_space=action_space,
    )


_EPISODE_ACTIONS = [1.5, -0.5, 0.5, -2.0, 2.0]


def _create_episodes_dataset(minari: Any, flag_layout: tuple[str, str] = ("rows", "rows")) -> None:
    """Write ``fixed/episodes-v0``: an episode that ends with neither flag set, then one that
    terminates and one that is truncated, with actions in Box(-2, 2).

    ``flag_layout`` gives the shape the terminations and truncations are stored with: ``"rows"``
    for ``(T,)`` and ``"columns"`` for ``(T, 1)``.
    """

    def stored(flags: list[bool], layout: str) -> list[Any]:
        if layout == "rows":
            return list(flags)
        return [np.array([flag]) for flag in flags]

    act = [np.array([a], dtype=np.float32) for a in _EPISODE_ACTIONS]
    episodes = [
        ([0.0, 1.0, 2.0], act[:2], [1.0, 2.0], [False, False], [False, False]),
        ([10.0, 11.0], act[2:3], [100.0], [True], [False]),
        ([20.0, 21.0, 22.0], act[3:], [3.0, 4.0], [False, False], [False, True]),
    ]
    _create_minari_dataset(
        minari,
        "fixed/episodes-v0",
        [
            (obs, a, rew, stored(term, flag_layout[0]), stored(trunc, flag_layout[1]))
            for obs, a, rew, term, trunc in episodes
        ],
        gym.spaces.Box(-2.0, 2.0, (1,), np.float32),
    )


@pytest.mark.parametrize(
    "flag_layout",
    [("rows", "rows"), ("columns", "rows"), ("columns", "columns")],
)
def test_load_buffer_minari_from_dataset_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flag_layout: tuple[str, str],
) -> None:
    minari = pytest.importorskip("minari")
    monkeypatch.setenv("MINARI_DATASETS_PATH", str(tmp_path))
    _create_episodes_dataset(minari, flag_layout)

    buffer = load_buffer_minari("fixed/episodes-v0", download=False)

    assert len(buffer) == 5
    assert buffer.done.shape == buffer.terminated.shape == buffer.truncated.shape == (5,)
    np.testing.assert_array_equal(buffer.obs[:, 0], [0, 1, 10, 20, 21])
    np.testing.assert_array_equal(buffer.obs_next[:, 0], [1, 2, 11, 21, 22])
    np.testing.assert_array_equal(buffer.act[:, 0], _EPISODE_ACTIONS)
    np.testing.assert_array_equal(buffer.rew, [1, 2, 100, 3, 4])
    np.testing.assert_array_equal(buffer.terminated, [False, False, True, False, False])
    np.testing.assert_array_equal(buffer.truncated, [False, True, False, False, True])
    np.testing.assert_array_equal(buffer.next(np.arange(5)), [1, 1, 2, 4, 4])
    np.testing.assert_array_equal(buffer.prev(np.arange(5)), [0, 0, 2, 3, 3])
    # the two-step return from the reward 2 step stays in its episode (it was 52 before)
    indices = np.arange(5)
    returns = Algorithm.compute_nstep_return(
        batch=buffer[indices],
        buffer=buffer,
        indices=indices,
        target_q_fn=lambda _buffer, idx: torch.zeros(len(idx)),
        gamma=0.5,
        n_step=2,
    ).returns
    np.testing.assert_allclose(returns.flatten(), [2.0, 2.0, 100.0, 5.0, 4.0])


def test_load_training_buffer_converts_the_minari_actions_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    minari = pytest.importorskip("minari")
    monkeypatch.setenv("MINARI_DATASETS_PATH", str(tmp_path))
    _create_episodes_dataset(minari)
    policy = _policy_of_the_example("td3_bc", gym.spaces.Box(-2.0, 2.0, (1,), np.float32))

    # the D4RL task is not loaded when a Minari dataset is given
    buffer = load_training_buffer(policy, "not-a-d4rl-task", "fixed/episodes-v0")

    np.testing.assert_allclose(buffer.act[:, 0], [0.75, -0.25, 0.25, -1.0, 1.0])
    np.testing.assert_allclose(policy.map_action(buffer.act)[:, 0], _EPISODE_ACTIONS, rtol=1e-6)


def test_load_buffer_minari_rejects_a_stored_tuple_action_space(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    minari = pytest.importorskip("minari")
    monkeypatch.setenv("MINARI_DATASETS_PATH", str(tmp_path))
    component = gym.spaces.Box(-100.0, 100.0, (1,), np.float32)
    components = (
        [np.array([1.0], np.float32), np.array([2.0], np.float32)],
        [np.array([10.0], np.float32), np.array([20.0], np.float32)],
    )
    _create_minari_dataset(
        minari,
        "fixed/tuple-v0",
        [([0.0, 1.0, 2.0], components, [1.0, 2.0], [False, True], [False, False])],
        gym.spaces.Tuple((component, component)),
    )

    with pytest.raises(ValueError, match="action_space contains a Tuple space"):
        load_buffer_minari("fixed/tuple-v0", download=False)


def _policy_of_the_example(example: str, action_space: gym.spaces.Box) -> Policy:
    """The policy of the d4rl_<example> example, configured as there."""
    state_shape, action_shape = (3,), action_space.shape
    if example == "bcq":
        return BCQPolicy(
            actor_perturbation=Perturbation(
                preprocess_net=MLP(input_dim=4, output_dim=1),
                max_action=1.0,
            ),
            action_space=action_space,
            critic=ContinuousCritic(
                preprocess_net=Net(state_shape=state_shape, action_shape=action_shape, concat=True),
            ),
            vae=VAE(
                encoder=MLP(input_dim=4, hidden_sizes=[8]),
                decoder=MLP(input_dim=5, output_dim=1, hidden_sizes=[8]),
                hidden_dim=8,
                latent_dim=2,
                max_action=1.0,
            ),
            action_scaling=True,
        )
    if example == "cql":
        return SACPolicy(
            actor=ContinuousActorProbabilistic(
                preprocess_net=Net(state_shape=state_shape),
                action_shape=action_shape,
                unbounded=True,
            ),
            action_space=action_space,
        )
    if example == "il":
        return ImitationPolicy(
            actor=ContinuousActorDeterministic(
                preprocess_net=Net(state_shape=state_shape),
                action_shape=action_shape,
            ),
            action_space=action_space,
            action_scaling=True,
            action_bound_method="clip",
        )
    assert example == "td3_bc"
    return ContinuousDeterministicPolicy(
        actor=ContinuousActorDeterministic(
            preprocess_net=Net(state_shape=state_shape),
            action_shape=action_shape,
        ),
        action_space=action_space,
    )


def _buffer_with_actions(act: np.ndarray) -> ReplayBuffer:
    size = len(act)
    return ReplayBuffer.from_data(
        obs=np.zeros((size, 3)),
        act=act,
        rew=np.zeros(size),
        terminated=np.zeros(size, dtype=bool),
        truncated=np.zeros(size, dtype=bool),
        done=np.zeros(size, dtype=bool),
        obs_next=np.zeros((size, 3)),
    )


@pytest.mark.parametrize("example", ["bcq", "cql", "il", "td3_bc"])
def test_map_actions_to_policy_range_round_trip(example: str) -> None:
    space = gym.spaces.Box(-2.0, 2.0, (1,), np.float32)
    env_act = np.array([[1.5], [-0.5], [0.5], [-2.0], [2.0]])
    policy = _policy_of_the_example(example, space)

    buffer = map_actions_to_policy_range(_buffer_with_actions(env_act.copy()), policy)

    # the networks are trained on [-1, 1], and the policy sends the stored actions back unchanged
    np.testing.assert_allclose(buffer.act, env_act / 2)
    np.testing.assert_allclose(policy.map_action(buffer.act), env_act, rtol=1e-6)


def test_map_actions_to_policy_range_keeps_unit_actions() -> None:
    space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
    env_act = np.array([[0.5], [-1.0]])
    policy = _policy_of_the_example("td3_bc", space)

    buffer = map_actions_to_policy_range(_buffer_with_actions(env_act.copy()), policy)

    np.testing.assert_array_equal(buffer.act, env_act)


def test_map_actions_to_policy_range_needs_action_scaling() -> None:
    space = gym.spaces.Box(-2.0, 2.0, (1,), np.float32)
    policy = _policy_of_the_example("il", space)
    policy.action_scaling = False

    with pytest.raises(ValueError, match="action_scaling=True"):
        map_actions_to_policy_range(_buffer_with_actions(np.array([[1.5]])), policy)
