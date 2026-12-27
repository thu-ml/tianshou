from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import C51, RainbowDQN
from tianshou.algorithm.modelfree.c51 import C51Policy
from tianshou.algorithm.modelfree.reinforce import LossSequenceTrainingStats
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, ReplayBuffer
from tianshou.utils.torch_utils import policy_within_training_step


class _CategoricalTable(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        probabilities = torch.tensor(
            [
                [[0.3, 0.4, 0.3], [0.2, 0.6, 0.2]],
                [[0.1, 0.2, 0.7], [0.6, 0.3, 0.1]],
                [[0.2, 0.6, 0.2], [0.25, 0.25, 0.5]],
                [[0.6, 0.3, 0.1], [0.1, 0.3, 0.6]],
                [[0.2, 0.2, 0.6], [0.5, 0.3, 0.2]],
                [[0.5, 0.4, 0.1], [0.2, 0.3, 0.5]],
                [[0.1, 0.7, 0.2], [0.6, 0.2, 0.2]],
            ]
        )
        self.logits = torch.nn.Parameter(probabilities.log())

    def forward(
        self, obs: np.ndarray, state: Any = None, info: Any = None
    ) -> tuple[torch.Tensor, Any]:
        indices = torch.as_tensor(obs, dtype=torch.long).flatten()
        return self.logits[indices].softmax(-1), state


def _project_distribution(
    probabilities: np.ndarray, support: np.ndarray, reward: float, discount: float
) -> np.ndarray:
    """Deposit each Bellman atom into its two neighboring support points."""
    projected = np.zeros_like(support)
    for probability, atom in zip(probabilities, support, strict=True):
        position = np.clip(reward + discount * atom, support[0], support[-1])
        coordinate = (position - support[0]) / (support[1] - support[0])
        lower = int(np.floor(coordinate))
        upper = int(np.ceil(coordinate))
        if lower == upper:
            projected[lower] += probability
        else:
            projected[lower] += probability * (upper - coordinate)
            projected[upper] += probability * (coordinate - lower)
    return projected


def _make_algorithm(
    algorithm_class: type[C51],
    n_step: int,
    target_update_freq: int | None,
    v_min: float,
    v_max: float,
) -> tuple[C51, _CategoricalTable]:
    model = _CategoricalTable()
    policy = C51Policy(
        model=model, action_space=gym.spaces.Discrete(2), num_atoms=3, v_min=v_min, v_max=v_max
    )
    algorithm = algorithm_class(
        policy=policy,
        optim=AdamOptimizerFactory(lr=0),
        gamma=0.5,
        n_step_return_horizon=n_step,
        target_update_freq=target_update_freq,
    )
    if algorithm.model_old is not None:
        # The target network prefers the opposite action. Double Q must still select
        # the action using the online network, at the same n-step observation.
        with torch.no_grad():
            next(algorithm.model_old.parameters()).copy_(model.logits.flip(-1))
        algorithm._iter = 1  # keep the distinct target network for this update

    return algorithm, model


@pytest.mark.parametrize("algorithm_class", [C51, RainbowDQN])
@pytest.mark.parametrize("n_step", [1, 3])
@pytest.mark.parametrize("target_update_freq", [None, 0, 100])
@pytest.mark.parametrize("ending", ["continuing", "terminated", "truncated", "unfinished"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_categorical_nstep_target(
    algorithm_class: type[C51],
    n_step: int,
    target_update_freq: int | None,
    ending: str,
    wrapped: bool,
) -> None:
    algorithm, model = _make_algorithm(algorithm_class, n_step, target_update_freq, -1, 1)
    online = model.logits.detach().softmax(-1).numpy()
    target = online[..., ::-1] if target_update_freq else online
    states = [0, 1, 2, 3]
    next_states = [1, 2, 3, 4]
    rewards = [0.2, 0.4, -0.3, 0.1]
    if ending in ("terminated", "truncated"):
        states[2:] = [4, 5]
        next_states[2:] = [5, 6]
    if ending == "unfinished":
        states, next_states, rewards = states[:2], next_states[:2], rewards[:2]
    actions = np.arange(len(states)) % 2
    buffer = ReplayBuffer(len(states))
    if wrapped:
        for _ in range(2):
            buffer.add(
                Batch(obs=[6], act=0, rew=99.0, terminated=True, truncated=False, obs_next=[6])
            )
    for i, (state, next_state, reward) in enumerate(zip(states, next_states, rewards, strict=True)):
        buffer.add(
            Batch(
                obs=[state],
                act=actions[i],
                rew=reward,
                terminated=ending == "terminated" and i == 1,
                truncated=ending == "truncated" and i == 1,
                obs_next=[next_state],
            )
        )

    support = np.array([-1.0, 0.0, 1.0])
    expected = []
    for start in range(len(states)):
        reward_sum = 0.0
        discount = 1.0
        for end in range(start, min(start + n_step, len(states))):
            reward_sum += discount * rewards[end]
            discount *= 0.5
            if ending in ("terminated", "truncated") and end == 1:
                if ending == "terminated":
                    discount = 0.0
                break
        next_state = next_states[end]
        action = (online[next_state] @ support).argmax()
        expected.append(
            _project_distribution(target[next_state, action], support, reward_sum, discount)
        )

    batch, indices = buffer.sample(0)
    batch = algorithm._preprocess_batch(batch, buffer, indices)
    with torch.no_grad():
        actual = algorithm._target_dist(batch).numpy()
    assert isinstance(batch.obs, np.ndarray)
    np.testing.assert_array_equal(batch.obs, np.asarray(states)[:, None])
    # The actual public update must train the original state/action pairs against
    # those targets, including when the replay ring wraps or an episode ends early.
    log_probs = np.log(online[states, actions] + 1e-8)
    expected_loss = -(np.stack(expected) * log_probs).sum(axis=1).mean()
    with policy_within_training_step(algorithm.policy):
        stats = algorithm.update(buffer=buffer, sample_size=0)
    assert isinstance(stats, LossSequenceTrainingStats)
    assert stats.loss == pytest.approx(expected_loss, abs=1e-6)
    np.testing.assert_allclose(actual, expected, atol=1e-7)
    replayed_obs_next = buffer[indices].obs_next
    assert isinstance(replayed_obs_next, np.ndarray)
    np.testing.assert_array_equal(replayed_obs_next[:, 0], next_states)


@pytest.mark.parametrize("algorithm_class", [C51, RainbowDQN])
@pytest.mark.parametrize("target_update_freq", [0, 100])
@pytest.mark.parametrize("terminated", [False, True])
def test_categorical_target_without_legal_action(
    algorithm_class: type[C51], target_update_freq: int, terminated: bool
) -> None:
    algorithm, model = _make_algorithm(algorithm_class, 2, target_update_freq, 1, 3)
    buffer = ReplayBuffer(3)
    for state, reward, mask in [(0, 1.0, [1, 1]), (1, 1.5, [0, 0]), (3, 0.5, [0, 1])]:
        # The absorbing state has no table entry and must not be evaluated.
        next_state = len(model.logits) if state == 1 and terminated else state + 1
        buffer.add(
            Batch(
                obs=Batch(obs=[state], mask=[1, 1]),
                act=0,
                rew=reward,
                terminated=state == 1 and terminated,
                truncated=(state == 1 and not terminated) or state == 3,
                obs_next=Batch(obs=[next_state], mask=np.array(mask, dtype=object)),
            )
        )

    batch, indices = buffer.sample(0)
    batch = algorithm._preprocess_batch(batch, buffer, indices)
    with torch.no_grad():
        actual = algorithm._target_dist(batch).numpy()
    # Both starts in the first episode end at the empty mask. Project just 1.75 and 1.5
    # onto [1, 2, 3]. The other time limit still bootstraps from its sole legal action.
    legal = [0.35, 0.65, 0] if target_update_freq else [0.65, 0.35, 0]
    expected = np.array([[0.25, 0.75, 0], [0.5, 0.5, 0], legal])
    np.testing.assert_allclose(actual, expected, atol=1e-7)
    # No policy forward is needed when the whole batch ends at the empty mask.
    with torch.no_grad():
        np.testing.assert_allclose(
            algorithm._target_dist(batch[:2]).numpy(), expected[:2], atol=1e-7
        )
    log_probs = model.logits.detach().numpy()[[0, 1, 3], 0]
    with policy_within_training_step(algorithm.policy):
        stats = algorithm.update(buffer=buffer, sample_size=0)
    assert isinstance(stats, LossSequenceTrainingStats)
    assert stats.loss == pytest.approx(-(expected * log_probs).sum(axis=1).mean(), abs=1e-6)


class _CostModel(torch.nn.Module):
    def __init__(self, norm: torch.nn.Module) -> None:
        super().__init__()
        self.norm = norm

    def forward(
        self, obs: np.ndarray, state: Any = None, info: Any = None
    ) -> tuple[torch.Tensor, Any]:
        # Average cost of available moves is undefined for the terminal rows.
        cost, count = torch.as_tensor(obs, dtype=torch.float32).split(1, dim=1)
        x = self.norm(cost / count)
        logits = torch.cat([x, -x, torch.zeros_like(x)], dim=1)
        return logits.softmax(-1).unsqueeze(1).expand(-1, 2, -1), state


def _cost_buffer(size: int, legal: int) -> ReplayBuffer:
    buffer = ReplayBuffer(size)
    for i in range(size):
        terminal = i >= legal
        buffer.add(
            Batch(
                obs=Batch(obs=[1, 1], mask=[1, 0]),
                act=0,
                rew=1.0 if terminal else 0.0,
                terminated=terminal,
                truncated=not terminal,
                obs_next=Batch(obs=[0, 0] if terminal else [3 + i, 1], mask=[not terminal, False]),
            )
        )
    return buffer


@pytest.mark.parametrize("algorithm_class", [C51, RainbowDQN])
@pytest.mark.parametrize("target_update_freq, drop_gain", [(0, False), (100, False), (0, True)])
@pytest.mark.parametrize("track_running_stats", [True, False])
def test_fully_masked_successor_does_not_affect_batch_norm(
    algorithm_class: type[C51], target_update_freq: int, drop_gain: bool, track_running_stats: bool
) -> None:
    norm = torch.nn.BatchNorm1d(1, track_running_stats=track_running_stats)
    model = _CostModel(norm)
    if drop_gain:
        # Only BatchNorm should use its running statistics, not switch its children to eval.
        torch.nn.utils.parametrize.register_parametrization(norm, "weight", torch.nn.Dropout(p=1.0))
    policy = C51Policy(
        model=model, action_space=gym.spaces.Discrete(2), num_atoms=3, v_min=-1, v_max=1
    )
    algorithm = algorithm_class(
        policy=policy,
        optim=AdamOptimizerFactory(lr=0),
        gamma=1.0,
        target_update_freq=target_update_freq,
    )
    buffer = _cost_buffer(2, 1)
    # Zero reward and unit discount leave the legal row's distribution unchanged.
    # Duplicating it in training mode would normalize every cost to zero.
    algorithm.train()
    modes = [m.training for m in algorithm.modules()]
    buffers = {k: v.clone() for k, v in algorithm.named_buffers()}
    batch, indices = buffer.sample(0)
    with torch.no_grad():
        target = algorithm._target_dist(algorithm._preprocess_batch(batch, buffer, indices))
    x = 3 / (1 + norm.eps) ** 0.5 if track_running_stats and not drop_gain else 0.0
    torch.testing.assert_close(target[0], torch.tensor([x, -x, 0.0]).softmax(-1))
    torch.testing.assert_close(target[1], torch.tensor([0.0, 0.0, 1.0]))
    assert [m.training for m in algorithm.modules()] == modes
    torch.testing.assert_close(dict(algorithm.named_buffers()), buffers, rtol=0, atol=0)
    with policy_within_training_step(policy):
        stats = algorithm.update(buffer=buffer, sample_size=0)
    assert isinstance(stats, LossSequenceTrainingStats)
    # Both current states have the same cost, giving a uniform distribution.
    assert stats.loss == pytest.approx(np.log(3))
    if track_running_stats:
        assert norm.num_batches_tracked == 1
        assert norm.running_mean is not None and norm.running_mean.isfinite().all()


@pytest.mark.parametrize("track_running_stats", [True, False])
@pytest.mark.parametrize("legal", [1, 2, 3, 4])
@pytest.mark.parametrize("dim, output_device", [(0, 0), (-2, 0), (0, 1)])
def test_filtered_target_avoids_singleton_replicas(
    legal: int, track_running_stats: bool, dim: int, output_device: int
) -> None:
    class ShardedNorm(torch.nn.DataParallel):
        def __init__(self) -> None:
            # Run DataParallel.forward on CPU, replacing the device operations.
            torch.nn.Module.__init__(self)
            self.device_ids = [0, 1]
            self.output_device = output_device
            self.dim = dim
            self.src_device_obj = torch.device("cpu")
            self.module = torch.nn.BatchNorm1d(1, track_running_stats=track_running_stats)
            self.gathers: list[tuple[list[int], int]] = []

        def scatter(self, inputs: Any, kwargs: Any, device_ids: Any) -> Any:
            chunks = inputs[0].chunk(len(device_ids), dim=self.dim)
            return [(chunk,) for chunk in chunks], [kwargs] * len(chunks)

        def replicate(self, module: Any, device_ids: Any) -> list[Any]:
            return [module] * len(device_ids)

        def parallel_apply(self, replicas: Any, inputs: Any, kwargs: Any) -> list[Any]:
            return [replica(*args) for replica, args in zip(replicas, inputs, strict=True)]

        def gather(self, outputs: Any, output_device: Any) -> torch.Tensor:
            self.gathers.append(([len(x) for x in outputs], output_device))
            return torch.cat(outputs, dim=self.dim)

    norm = ShardedNorm()
    policy = C51Policy(model=_CostModel(norm), action_space=gym.spaces.Discrete(2), num_atoms=3)
    algorithm = RainbowDQN(policy=policy, optim=AdamOptimizerFactory(lr=0), target_update_freq=100)
    algorithm.train()
    with policy_within_training_step(policy):
        stats = algorithm.update(buffer=_cost_buffer(6, legal), sample_size=0)
    assert isinstance(stats, LossSequenceTrainingStats)
    assert stats.loss == pytest.approx(np.log(3))
    # Four legal successors can still split 2+2. Current states always split 3+3.
    target_split = [2, 2] if legal == 4 else [max(2, legal)]
    target_gather = (target_split, output_device)
    assert norm.gathers == [target_gather, ([3, 3], output_device)]
    assert isinstance(algorithm.model_old, _CostModel)
    old_norm = algorithm.model_old.norm
    assert isinstance(old_norm, ShardedNorm)
    assert old_norm.gathers == [target_gather]
    assert old_norm.device_ids == norm.device_ids == [0, 1]
    assert "scatter" not in vars(norm) and "scatter" not in vars(old_norm)


def test_categorical_target_ignores_box_feature_mask() -> None:
    algorithm, _ = _make_algorithm(C51, 1, 0, 1, 3)
    buffer = ReplayBuffer(1)
    buffer.add(Batch(obs=[0], act=0, rew=1.5, terminated=False, truncated=True, obs_next=[3]))
    replay = buffer[:]
    replay.obs_next = np.ma.array(replay.obs_next, mask=False)
    buffer.set_batch(replay)

    batch, indices = buffer.sample(0)
    assert np.ma.isMaskedArray(batch.obs_next)
    batch = algorithm._preprocess_batch(batch, buffer, indices)
    # State 3 prefers action 1. Its probabilities [0.1, 0.3, 0.6] land at [2, 2.5, 3].
    with torch.no_grad():
        np.testing.assert_allclose(
            algorithm._target_dist(batch).numpy(), [[0, 0.25, 0.75]], atol=1e-7
        )


@pytest.mark.parametrize("obs", [Batch(), Batch(obs=[1], get=[1])], ids=["empty", "get-field"])
def test_categorical_target_dict_observations(obs: Batch) -> None:
    class Bandit(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.logits = torch.nn.Parameter(torch.zeros(2, 3))

        def forward(
            self, obs: Any, state: Any = None, info: Any = None
        ) -> tuple[torch.Tensor, Any]:
            # A stateless bandit has no observation fields to count.
            return self.logits.softmax(-1).expand(len(info), -1, -1), state

    policy = C51Policy(model=Bandit(), action_space=gym.spaces.Discrete(2), num_atoms=3)
    algorithm = C51(policy=policy, optim=AdamOptimizerFactory(lr=0))
    buffer = ReplayBuffer(2)
    for i in range(2):
        buffer.add(
            Batch(
                obs=obs,
                act=0,
                rew=1.0,
                terminated=False,
                truncated=True,
                obs_next=obs,
                info={"id": i},
            )
        )
    with policy_within_training_step(policy):
        stats = algorithm.update(buffer=buffer, sample_size=0)
    assert isinstance(stats, LossSequenceTrainingStats)
    assert stats.loss == pytest.approx(np.log(3))


def test_categorical_target_support_is_independent() -> None:
    algorithm, _ = _make_algorithm(C51, 1, 0, 1, 3)
    support = algorithm._target_q(ReplayBuffer(2), np.arange(2))
    # A subclass may zero a row of the tensor returned by super()._target_q.
    support[0].zero_()
    torch.testing.assert_close(support[1], torch.tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(algorithm.policy.support, support[1])
