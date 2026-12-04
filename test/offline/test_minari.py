from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from examples.offline.utils import load_buffer_minari
from tianshou.data import Batch


@dataclass
class _Episode:
    observations: Any
    actions: np.ndarray
    rewards: np.ndarray
    terminations: np.ndarray
    truncations: np.ndarray


class _Dataset:
    def __init__(self, episodes: list[_Episode]) -> None:
        self.episodes = episodes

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


def test_load_buffer_minari_from_dataset_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    minari = pytest.importorskip("minari")
    monkeypatch.setenv("MINARI_DATASETS_PATH", str(tmp_path))

    env = minari.DataCollector(gym.make("CartPole-v1"))
    env.action_space.seed(0)
    transitions = []
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            act = env.action_space.sample()
            obs_next, rew, terminated, truncated, _ = env.step(act)
            transitions.append((obs, act, rew, terminated, truncated, obs_next))
            obs = obs_next
            done = terminated or truncated
    env.create_dataset(dataset_id="cartpole/random-v0", algorithm_name="random")
    env.close()

    buffer = load_buffer_minari("cartpole/random-v0", download=False)

    assert len(buffer) == len(transitions)
    obs, act, rew, terminated, truncated, obs_next = map(np.array, zip(*transitions, strict=True))
    np.testing.assert_allclose(buffer.obs, obs)
    np.testing.assert_array_equal(buffer.act, act)
    np.testing.assert_allclose(buffer.rew, rew)
    np.testing.assert_array_equal(buffer.terminated, terminated)
    np.testing.assert_array_equal(buffer.truncated, truncated)
    np.testing.assert_array_equal(buffer.done, terminated | truncated)
    np.testing.assert_allclose(buffer.obs_next, obs_next)
    assert buffer.done.sum() == 3
