from typing import TYPE_CHECKING, Any

import gymnasium as gym
import h5py
import numpy as np

from tianshou.data import Batch, ReplayBuffer
from tianshou.utils import RunningMeanStd

if TYPE_CHECKING:
    from minari import MinariDataset


def load_buffer_d4rl(expert_data_task: str) -> ReplayBuffer:
    import d4rl

    dataset = d4rl.qlearning_dataset(gym.make(expert_data_task))
    return ReplayBuffer.from_data(
        obs=dataset["observations"],
        act=dataset["actions"],
        rew=dataset["rewards"],
        done=dataset["terminals"],
        obs_next=dataset["next_observations"],
        terminated=dataset["terminals"],
        truncated=np.zeros(len(dataset["terminals"])),
    )


def load_buffer_minari(
    dataset: "str | MinariDataset",
    download: bool = True,
) -> ReplayBuffer:
    """Load a `Minari <https://minari.farama.org>`_ dataset into a replay buffer.

    Each step of an episode becomes one transition. The next observation of the last step is
    the final observation that Minari records for the episode, and ``terminated`` and
    ``truncated`` are taken from the dataset, so episode boundaries are preserved.
    Dict observation and action spaces are stored as nested batches.

    :param dataset: the id of the dataset (e.g. ``"mujoco/halfcheetah/expert-v0"``) or an
        already loaded :class:`minari.MinariDataset`.
    :param download: whether to download the dataset if ``dataset`` is an id that is not
        available locally.
    :return: a replay buffer that holds all transitions of the dataset.
    """
    if isinstance(dataset, str):
        import minari

        dataset = minari.load_dataset(dataset, download=download)

    obs, act, rew, terminated, truncated, obs_next = [], [], [], [], [], []
    for episode in dataset.iterate_episodes():
        obs.append(_slice_steps(episode.observations, slice(None, -1)))
        obs_next.append(_slice_steps(episode.observations, slice(1, None)))
        act.append(episode.actions)
        rew.append(episode.rewards)
        terminated.append(episode.terminations)
        truncated.append(episode.truncations)
    if not rew:
        raise ValueError("The Minari dataset does not contain any episodes.")

    terminated_arr = np.concatenate(terminated).astype(bool)
    truncated_arr = np.concatenate(truncated).astype(bool)
    return ReplayBuffer.from_data(
        obs=_concatenate_steps(obs),
        act=_concatenate_steps(act),
        rew=np.concatenate(rew),
        done=np.logical_or(terminated_arr, truncated_arr),
        obs_next=_concatenate_steps(obs_next),
        terminated=terminated_arr,
        truncated=truncated_arr,
    )


def _slice_steps(values: Any, index: slice) -> Any:
    if isinstance(values, dict):
        return {key: _slice_steps(value, index) for key, value in values.items()}
    return values[index]


def _concatenate_steps(chunks: list[Any]) -> Any:
    if isinstance(chunks[0], dict):
        return Batch(
            {key: _concatenate_steps([chunk[key] for chunk in chunks]) for key in chunks[0]},
        )
    return np.concatenate(chunks)


def load_buffer(buffer_path: str) -> ReplayBuffer:
    with h5py.File(buffer_path, "r") as dataset:
        return ReplayBuffer.from_data(
            obs=dataset["observations"],
            act=dataset["actions"],
            rew=dataset["rewards"],
            done=dataset["terminals"],
            obs_next=dataset["next_observations"],
            terminated=dataset["terminals"],
            truncated=np.zeros(len(dataset["terminals"])),
        )


def normalize_all_obs_in_replay_buffer(
    replay_buffer: ReplayBuffer,
) -> tuple[ReplayBuffer, RunningMeanStd]:
    # compute obs mean and var
    obs_rms = RunningMeanStd()
    obs_rms.update(replay_buffer.obs)
    _eps = np.finfo(np.float32).eps.item()
    # normalize obs
    replay_buffer._meta["obs"] = (replay_buffer.obs - obs_rms.mean) / np.sqrt(obs_rms.var + _eps)
    replay_buffer._meta["obs_next"] = (replay_buffer.obs_next - obs_rms.mean) / np.sqrt(
        obs_rms.var + _eps,
    )
    return replay_buffer, obs_rms
