from typing import TYPE_CHECKING, Any

import gymnasium as gym
import h5py
import numpy as np

from tianshou.algorithm.algorithm_base import Policy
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
    ``truncated`` are taken from the dataset, so episode boundaries are preserved. An episode
    whose last step has neither flag set (Minari can store such episodes) is marked as
    truncated there, so that the buffer never runs on into the next episode. The flags may be
    stored with shape ``(T,)`` or ``(T, 1)``; more than one flag per step raises a ``ValueError``.
    Dict observation and action spaces are stored as nested batches. Tuple spaces (also inside
    a Dict) are not supported and raise a ``ValueError``.

    The actions are stored as recorded, i.e. in the units of the environment; see
    :func:`map_actions_to_policy_range`.

    :param dataset: the id of the dataset (e.g. ``"mujoco/halfcheetah/expert-v0"``) or an
        already loaded :class:`minari.MinariDataset`.
    :param download: whether to download the dataset if ``dataset`` is an id that is not
        available locally.
    :return: a replay buffer that holds all transitions of the dataset.
    """
    if isinstance(dataset, str):
        import minari

        dataset = minari.load_dataset(dataset, download=download)

    for name in ("observation_space", "action_space"):
        space = getattr(dataset, name, None)
        if space is not None and _contains_tuple_space(space):
            raise ValueError(_tuple_error(name))

    obs, act, rew, terminated, truncated, obs_next = [], [], [], [], [], []
    for episode in dataset.iterate_episodes():
        _reject_tuples(episode.observations, "observation_space")
        _reject_tuples(episode.actions, "action_space")
        num_steps = len(episode.rewards)
        episode_terminated = _flags_per_step(episode.terminations, "terminations", num_steps)
        episode_truncated = _flags_per_step(episode.truncations, "truncations", num_steps)
        if len(episode_terminated) > 0 and not (episode_terminated[-1] or episode_truncated[-1]):
            # the episode ends without a flag: mark the boundary, its final obs_next is valid
            episode_truncated[-1] = True
        obs.append(_slice_steps(episode.observations, slice(None, -1)))
        obs_next.append(_slice_steps(episode.observations, slice(1, None)))
        act.append(episode.actions)
        rew.append(episode.rewards)
        terminated.append(episode_terminated)
        truncated.append(episode_truncated)
    if not rew:
        raise ValueError("The Minari dataset does not contain any episodes.")

    terminated_arr = np.concatenate(terminated)
    truncated_arr = np.concatenate(truncated)
    return ReplayBuffer.from_data(
        obs=_concatenate_steps(obs),
        act=_concatenate_steps(act),
        rew=np.concatenate(rew),
        done=np.logical_or(terminated_arr, truncated_arr),
        obs_next=_concatenate_steps(obs_next),
        terminated=terminated_arr,
        truncated=truncated_arr,
    )


def map_actions_to_policy_range(buffer: ReplayBuffer, policy: Policy) -> ReplayBuffer:
    """Convert the environment actions stored in a D4RL or Minari buffer to the policy's range.

    The offline examples train their networks on actions in [-1, 1], and ``policy.map_action``
    scales the network output to the environment's action space once, when acting. D4RL and
    Minari store the actions that were sent to the environment, so this applies the inverse
    mapping to them. Nothing changes for an action space that already is [-1, 1].

    :param buffer: the replay buffer whose ``act`` holds environment actions; it is changed in
        place.
    :param policy: the policy that will be trained on the buffer.
    :return: the same buffer.
    """
    space = policy.action_space
    if isinstance(space, gym.spaces.Box) and (np.any(space.low != -1) or np.any(space.high != 1)):
        if not policy.action_scaling:
            raise ValueError(
                "The action space is not [-1, 1], so the policy needs action_scaling=True "
                "to send the stored actions to the environment in the same units.",
            )
        buffer.set_array_at_key(policy.map_action_inverse(buffer.act), "act")
    return buffer


def load_training_buffer(
    policy: Policy,
    expert_data_task: str,
    minari_dataset: str | None = None,
) -> ReplayBuffer:
    """Load the training data of an offline example, with its actions in the policy's range.

    Loads the Minari dataset ``minari_dataset`` if one is given and the D4RL dataset
    ``expert_data_task`` otherwise. Both store environment actions, which are converted here,
    once, with :func:`map_actions_to_policy_range`. Use :func:`load_buffer_minari` or
    :func:`load_buffer_d4rl` directly for the actions in environment units.

    :param policy: the policy that will be trained on the buffer.
    :param expert_data_task: the D4RL dataset, used when ``minari_dataset`` is None.
    :param minari_dataset: the id of a Minari dataset to use instead of D4RL.
    :return: the replay buffer.
    """
    if minari_dataset is not None:
        buffer = load_buffer_minari(minari_dataset)
    else:
        buffer = load_buffer_d4rl(expert_data_task)
    return map_actions_to_policy_range(buffer, policy)


def _flags_per_step(flags: Any, name: str, num_steps: int) -> np.ndarray:
    """One boolean flag per step, from flags stored with shape ``(T,)`` or ``(T, 1)``.

    Minari can store ``terminations`` and ``truncations`` with different shapes (e.g. ``(T, 1)``
    and ``(T,)``); left as they are, combining them broadcasts to a ``(T, T)`` array.
    """
    stored_shape = np.shape(flags)
    flags = np.array(flags, dtype=bool)  # a copy, so the dataset itself is not changed
    if flags.ndim == 2 and flags.shape[1] == 1:
        flags = flags[:, 0]  # keeps the time axis, also for a one-step episode
    if flags.shape != (num_steps,):
        raise ValueError(
            f"Expected one {name} flag per step of the Minari episode, i.e. shape "
            f"({num_steps},) or ({num_steps}, 1), but got shape {stored_shape}.",
        )
    return flags


def _contains_tuple_space(space: gym.Space) -> bool:
    if isinstance(space, gym.spaces.Tuple):
        return True
    if isinstance(space, gym.spaces.Dict):
        return any(_contains_tuple_space(subspace) for subspace in space.spaces.values())
    return False


def _tuple_error(name: str) -> str:
    return (
        f"The Minari dataset's {name} contains a Tuple space, which load_buffer_minari does "
        "not support. Convert it to a Dict or flat Box space first."
    )


def _reject_tuples(values: Any, name: str) -> None:
    if isinstance(values, tuple | list):
        raise ValueError(_tuple_error(name))
    if isinstance(values, dict):
        for value in values.values():
            _reject_tuples(value, name)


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
