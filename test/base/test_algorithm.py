from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import gymnasium as gym
import h5py
import numpy as np
import pytest
import torch

from tianshou.algorithm import DQN, PPO, ICMOffPolicyWrapper, ICMOnPolicyWrapper
from tianshou.algorithm.algorithm_base import (
    OffPolicyAlgorithm,
    OffPolicyWrapperAlgorithm,
    OnPolicyAlgorithm,
    OnPolicyWrapperAlgorithm,
    TrainingStats,
)
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.multiagent.marl import (
    MultiAgentOffPolicyAlgorithm,
    MultiAgentOnPolicyAlgorithm,
)
from tianshou.algorithm.optim import AdamOptimizerFactory, LRSchedulerFactoryLinear
from tianshou.data import Batch, ReplayBuffer
from tianshou.data.types import RolloutBatchProtocol
from tianshou.utils.net.common import Net
from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic, IntrinsicCuriosityModule
from tianshou.utils.torch_utils import policy_within_training_step


def scheduled_adam() -> AdamOptimizerFactory:
    return AdamOptimizerFactory(lr=3e-4).with_lr_scheduler_factory(
        LRSchedulerFactoryLinear(max_epochs=3, epoch_num_steps=1, collection_step_num_env_steps=1)
    )


def make_ppo() -> PPO:
    net = Net(state_shape=1, hidden_sizes=[4])
    policy = ProbabilisticActorPolicy(
        actor=DiscreteActor(preprocess_net=net, action_shape=2),
        dist_fn=torch.distributions.Categorical,
        action_space=gym.spaces.Discrete(2),
        action_scaling=False,
    )
    return PPO(policy=policy, critic=DiscreteCritic(preprocess_net=net), optim=scheduled_adam())


def make_dqn() -> DQN:
    policy = DiscreteQLearningPolicy(
        model=Net(state_shape=1, action_shape=2), action_space=gym.spaces.Discrete(2)
    )
    return DQN(policy=policy, optim=scheduled_adam())


def create_replay_buffer() -> ReplayBuffer:
    buffer = ReplayBuffer(size=4)
    for i in range(4):
        buffer.add(
            Batch(obs=[i], obs_next=[i + 1], act=i % 2, rew=1.0, terminated=i == 3, truncated=False)
        )
    return buffer


class ScheduledOnPolicyWrapper(OnPolicyWrapperAlgorithm):
    def __init__(self, wrapped_algorithm: OnPolicyAlgorithm) -> None:
        super().__init__(wrapped_algorithm)
        self.model = torch.nn.Linear(1, 1)
        self.optim = self._create_optimizer(self.model, scheduled_adam())

    def _wrapper_update_with_batch(
        self,
        batch: RolloutBatchProtocol,
        batch_size: int | None,
        repeat: int,
        original_stats: TrainingStats,
    ) -> TrainingStats:
        self.optim.step(self.model(torch.ones(1, 1)).sum())
        return original_stats


class ScheduledOffPolicyWrapper(OffPolicyWrapperAlgorithm):
    def __init__(self, wrapped_algorithm: OffPolicyAlgorithm) -> None:
        super().__init__(wrapped_algorithm)
        self.model = torch.nn.Linear(1, 1)
        self.optim = self._create_optimizer(self.model, scheduled_adam())

    def _wrapper_update_with_batch(
        self, batch: RolloutBatchProtocol, original_stats: TrainingStats
    ) -> TrainingStats:
        self.optim.step(self.model(torch.ones(1, 1)).sum())
        return original_stats


@pytest.mark.parametrize("make_algorithm", [make_ppo, make_dqn])
def test_nested_wrappers_step_all_lr_schedulers_once(
    make_algorithm: Callable[[], PPO | DQN],
) -> None:
    base = make_algorithm()
    buffer = create_replay_buffer()
    outer: ScheduledOnPolicyWrapper | ScheduledOffPolicyWrapper
    with policy_within_training_step(base.policy):
        if isinstance(base, PPO):
            outer = ScheduledOnPolicyWrapper(ScheduledOnPolicyWrapper(base))
            outer.update(buffer, batch_size=2, repeat=1)
        else:
            outer = ScheduledOffPolicyWrapper(ScheduledOffPolicyWrapper(base))
            outer.update(buffer, sample_size=0)

    for owner in (base, outer.wrapped_algorithm, outer):
        assert owner.lr_schedulers[0].optimizer.param_groups[0]["lr"] == pytest.approx(2e-4)


def test_icm_without_scheduler_steps_ppo_lr_once_per_update() -> None:
    ppo = make_ppo()
    icm = ICMOnPolicyWrapper(
        wrapped_algorithm=ppo,
        model=IntrinsicCuriosityModule(
            feature_net=torch.nn.Identity(), feature_dim=1, action_dim=2
        ),
        optim=AdamOptimizerFactory(),
        lr_scale=1.0,
        reward_scale=0.1,
        forward_loss_weight=0.2,
    )
    optimizer = ppo.lr_schedulers[0].optimizer
    minibatch_lrs: list[float] = []
    optimizer.register_step_pre_hook(
        lambda opt, *_: minibatch_lrs.append(opt.param_groups[0]["lr"])
    )
    with policy_within_training_step(icm.policy):
        icm.update(create_replay_buffer(), batch_size=2, repeat=3)

    assert minibatch_lrs == pytest.approx([3e-4] * 6)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(2e-4)


@pytest.mark.parametrize("n_step", [1, 3])
def test_icm_off_policy_targets_include_intrinsic_rewards(n_step: int) -> None:
    torch.manual_seed(0)
    policy = DiscreteQLearningPolicy(
        model=Net(state_shape=2, action_shape=2, hidden_sizes=[4]),
        action_space=gym.spaces.Discrete(2),
    )
    dqn = DQN(policy=policy, optim=AdamOptimizerFactory(), gamma=0.9, n_step_return_horizon=n_step)
    icm = ICMOffPolicyWrapper(
        wrapped_algorithm=dqn,
        model=IntrinsicCuriosityModule(
            feature_net=torch.nn.Identity(), feature_dim=2, action_dim=2
        ),
        optim=AdamOptimizerFactory(),
        lr_scale=1.0,
        reward_scale=0.5,
        forward_loss_weight=0.2,
    )
    rng = np.random.default_rng(0)
    buffer = ReplayBuffer(size=8)
    # a finished episode of four steps, then an unfinished one
    for t in range(6):
        buffer.add(
            Batch(
                obs=rng.random(2),
                act=t % 2,
                rew=1.0,
                terminated=t == 3,
                truncated=False,
                obs_next=rng.random(2),
            )
        )
    stored_rew = buffer.rew.copy()

    # the targets of the wrapped algorithm when the buffer holds the rewards with curiosity bonus
    with torch.no_grad():
        mse_loss, _ = icm.model(buffer.obs, buffer.act, buffer.obs_next)
    expected_buffer = deepcopy(buffer)
    expected_buffer.rew[:] = stored_rew + 0.5 * mse_loss.numpy()
    batch, indices = buffer.sample(0)
    expected = dqn._preprocess_batch(deepcopy(batch), expected_buffer, indices).returns

    returns = icm._preprocess_batch(batch, buffer, indices).returns

    assert torch.allclose(returns, expected)
    np.testing.assert_array_equal(buffer.rew, stored_rew)


class FixedCuriosity(torch.nn.Module):
    """Curiosity model whose intrinsic reward is the first observation component."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def forward(
        self, s1: np.ndarray, act: np.ndarray, s2: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obs = torch.as_tensor(np.asarray(s1), dtype=torch.float32)
        return obs[:, 0] * self.scale, torch.zeros(len(obs), 2) * self.scale


@pytest.mark.parametrize("wrapped", [False, True], ids=["dqn", "wrapped-dqn"])
def test_icm_off_policy_targets_use_horizon_of_nested_algorithm(wrapped: bool) -> None:
    dqn = DQN(
        policy=DiscreteQLearningPolicy(
            model=Net(state_shape=2, action_shape=2), action_space=gym.spaces.Discrete(2)
        ),
        optim=AdamOptimizerFactory(),
        gamma=1.0,
        n_step_return_horizon=3,
    )
    icm = ICMOffPolicyWrapper(
        wrapped_algorithm=ScheduledOffPolicyWrapper(dqn) if wrapped else dqn,
        model=FixedCuriosity(),  # type: ignore[arg-type]
        optim=AdamOptimizerFactory(),
        lr_scale=1.0,
        reward_scale=1.0,
        forward_loss_weight=0.2,
    )
    buffer = ReplayBuffer(size=3)
    for t, bonus in enumerate([0.5, 2.0, 4.5]):
        buffer.add(
            Batch(
                obs=[bonus, 0.0],
                act=0,
                rew=0.0,
                terminated=t == 2,
                truncated=False,
                obs_next=[0.0, 0.0],
            )
        )
    # sample only the first transition, so its successors are not part of the batch
    indices = np.array([0])

    returns = icm._preprocess_batch(buffer[indices], buffer, indices).returns

    assert returns.flatten().tolist() == pytest.approx([7.0])
    np.testing.assert_array_equal(buffer.rew, np.zeros(3))


def test_icm_off_policy_targets_reuse_intrinsic_rewards_of_batch() -> None:
    torch.manual_seed(0)
    dqn = DQN(
        policy=DiscreteQLearningPolicy(
            model=Net(state_shape=2, action_shape=2), action_space=gym.spaces.Discrete(2)
        ),
        optim=AdamOptimizerFactory(),
    )
    feature_net = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Dropout(0.5))
    icm = ICMOffPolicyWrapper(
        wrapped_algorithm=dqn,
        model=IntrinsicCuriosityModule(feature_net=feature_net, feature_dim=8, action_dim=2),
        optim=AdamOptimizerFactory(),
        lr_scale=1.0,
        reward_scale=1.0,
        forward_loss_weight=0.2,
    )
    rng = np.random.default_rng(0)
    buffer = ReplayBuffer(size=16)
    for t in range(16):
        buffer.add(
            Batch(
                obs=rng.random(2),
                act=t % 2,
                rew=0.0,
                terminated=True,
                truncated=False,
                obs_next=rng.random(2),
            )
        )
    # the one-step targets of terminal transitions are their rewards, sampled twice
    indices = np.concatenate([np.arange(16), np.arange(16)])

    batch = icm._preprocess_batch(buffer[indices], buffer, indices)

    np.testing.assert_allclose(batch.returns.flatten().numpy(), batch.rew, rtol=1e-6)
    np.testing.assert_array_equal(batch.rew[:16], batch.rew[16:])
    np.testing.assert_array_equal(buffer.rew, np.zeros(16))


def test_icm_off_policy_evaluates_lone_successor_with_batch_norm() -> None:
    torch.manual_seed(0)
    dqn = DQN(
        policy=DiscreteQLearningPolicy(
            model=Net(state_shape=2, action_shape=2), action_space=gym.spaces.Discrete(2)
        ),
        optim=AdamOptimizerFactory(),
        n_step_return_horizon=2,
    )
    batch_norm = torch.nn.BatchNorm1d(1)
    icm = ICMOffPolicyWrapper(
        wrapped_algorithm=dqn,
        model=IntrinsicCuriosityModule(
            feature_net=torch.nn.Sequential(torch.nn.Linear(2, 1), batch_norm),
            feature_dim=1,
            action_dim=2,
        ),
        optim=AdamOptimizerFactory(),
        lr_scale=1.0,
        reward_scale=1.0,
        forward_loss_weight=0.2,
    )
    rng = np.random.default_rng(0)
    buffer = ReplayBuffer(size=3)
    for t in range(3):
        buffer.add(
            Batch(
                obs=rng.random(2),
                act=t % 2,
                rew=1.0,
                terminated=t == 2,
                truncated=False,
                obs_next=rng.random(2),
            )
        )
    # the two-step targets of [0, 1] need the reward of index 2, which is a single extra row
    indices = np.array([0, 1])

    with policy_within_training_step(icm.policy):
        batch = icm._preprocess_batch(buffer[indices], buffer, indices)

    assert batch.returns.shape == (2, 1)
    # the extra row neither changes the mode of the model nor updates its running statistics
    assert icm.model.training
    assert batch_norm.training
    # only the loss pass, which applies the feature net to obs and obs_next, updates the statistics
    num_batches_tracked = batch_norm.num_batches_tracked
    assert num_batches_tracked is not None
    assert num_batches_tracked.item() == 2
    np.testing.assert_array_equal(buffer.rew, np.ones(3))


@pytest.mark.parametrize(
    ("rew_dtype", "rew", "bonus", "expected"),
    [
        (np.int16, [1, 1, 1], [0.5, 0.5, 0.25], [1.5, 2.75]),
        (np.float16, [2048.0, 2048.0, 0.0], [0.5, 0.5, 0.0], [2048.5, 2048.5]),
        (np.float16, [65504.0, 65504.0, 0.0], [14499.0, 14499.0, 0.0], [80003.0, 80003.0]),
    ],
    ids=["int16", "float16-rounding", "float16-overflow"],
)
def test_icm_off_policy_targets_keep_intrinsic_rewards_in_floating_point(
    rew_dtype: type,
    rew: list[float],
    bonus: list[float],
    expected: list[float],
    tmp_path: Path,
) -> None:
    dqn = DQN(
        policy=DiscreteQLearningPolicy(
            model=Net(state_shape=2, action_shape=2), action_space=gym.spaces.Discrete(2)
        ),
        optim=AdamOptimizerFactory(),
        gamma=1.0,
        n_step_return_horizon=2,
    )
    icm = ICMOffPolicyWrapper(
        wrapped_algorithm=dqn,
        model=FixedCuriosity(),  # type: ignore[arg-type]
        optim=AdamOptimizerFactory(),
        lr_scale=1.0,
        reward_scale=1.0,
        forward_loss_weight=0.2,
    )
    columns: dict[str, np.ndarray] = {
        "obs": np.array([[b, 0.0] for b in bonus], dtype=np.float32),
        "act": np.zeros(3, dtype=np.int64),
        "rew": np.array(rew, dtype=rew_dtype),
        "terminated": np.array([True, False, True]),
        "truncated": np.array([False, False, False]),
        "done": np.array([True, False, True]),
        "obs_next": np.zeros((3, 2), dtype=np.float32),
    }
    with h5py.File(tmp_path / "data.hdf5", "w") as f:
        for key, value in columns.items():
            f.create_dataset(key, data=value)
        buffer = ReplayBuffer.from_data(**{key: f[key] for key in columns})
    # a terminal transition, then a two-step episode whose second transition is not sampled
    indices = np.array([0, 1])

    returns = icm._preprocess_batch(buffer[indices], buffer, indices).returns

    assert returns.flatten().tolist() == expected
    assert buffer.rew.dtype == rew_dtype
    np.testing.assert_array_equal(buffer.rew, columns["rew"])


def make_icm_dqn(model: torch.nn.Module) -> ICMOffPolicyWrapper:
    dqn = DQN(
        policy=DiscreteQLearningPolicy(
            model=Net(state_shape=2, action_shape=2), action_space=gym.spaces.Discrete(2)
        ),
        optim=AdamOptimizerFactory(),
        n_step_return_horizon=2,
    )
    return ICMOffPolicyWrapper(
        wrapped_algorithm=dqn,
        model=model,  # type: ignore[arg-type]
        optim=AdamOptimizerFactory(),
        lr_scale=1.0,
        reward_scale=1.0,
        forward_loss_weight=0.2,
    )


def create_multi_agent_buffer() -> ReplayBuffer:
    buffer = ReplayBuffer(size=4)
    for t in range(4):
        buffer.add(
            Batch(
                obs=Batch(agent_id="ab"[t % 2], obs=[t + 1.0, 0.0]),
                obs_next=Batch(agent_id="ba"[t % 2], obs=[t + 2.0, 0.0]),
                act=0,
                rew=[1.0, 2.0],
                terminated=t == 3,
                truncated=False,
            )
        )
    return buffer


def test_multi_agent_icm_off_policy_update_with_agent_ids() -> None:
    env = Mock(agents=["a", "b"], agent_idx={"a": 0, "b": 1})
    marl = MultiAgentOffPolicyAlgorithm(
        algorithms=[make_icm_dqn(FixedCuriosity()), make_icm_dqn(FixedCuriosity())], env=env
    )
    buffer = create_multi_agent_buffer()
    stored_rew = buffer.rew.copy()

    with policy_within_training_step(marl.policy):
        marl.update(buffer, sample_size=0)

    np.testing.assert_array_equal(buffer.rew, stored_rew)


def test_multi_agent_off_policy_restores_rewards_after_failed_update() -> None:
    class FailingCuriosity(FixedCuriosity):
        def forward(
            self, s1: np.ndarray, act: np.ndarray, s2: np.ndarray
        ) -> tuple[torch.Tensor, torch.Tensor]:
            raise RuntimeError("curiosity failed")

    env = Mock(agents=["a", "b"], agent_idx={"a": 0, "b": 1})
    marl = MultiAgentOffPolicyAlgorithm(
        algorithms=[make_icm_dqn(FixedCuriosity()), make_icm_dqn(FailingCuriosity())], env=env
    )
    buffer = create_multi_agent_buffer()
    stored_rew = buffer.rew.copy()

    with policy_within_training_step(marl.policy), pytest.raises(RuntimeError, match="curiosity"):
        marl.update(buffer, sample_size=0)

    np.testing.assert_array_equal(buffer.rew, stored_rew)


@pytest.mark.parametrize("on_policy", [True, False], ids=["ppo", "dqn"])
def test_multi_agent_steps_schedulers_once_per_updated_algorithm(on_policy: bool) -> None:
    env = Mock(agents=["a", "b", "c"], agent_idx={"a": 0, "b": 1, "c": 2})
    shared: ScheduledOnPolicyWrapper | ScheduledOffPolicyWrapper
    marl: MultiAgentOnPolicyAlgorithm | MultiAgentOffPolicyAlgorithm
    if on_policy:
        shared = ScheduledOnPolicyWrapper(make_ppo())
        marl = MultiAgentOnPolicyAlgorithm(algorithms=[shared, shared, make_ppo()], env=env)
    else:
        shared = ScheduledOffPolicyWrapper(make_dqn())
        marl = MultiAgentOffPolicyAlgorithm(algorithms=[shared, shared, make_dqn()], env=env)

    owners = (shared.wrapped_algorithm, shared, marl.get_algorithm("c"))
    for active_agents, shared_lr, other_lr in [
        (["a", "b"], 2e-4, 3e-4),
        (["c"], 2e-4, 2e-4),
        (["b", "c"], 1e-4, 1e-4),
    ]:
        buffer = ReplayBuffer(size=2 * len(active_agents))
        for i, agent_id in enumerate(active_agents * 2):
            obs = Batch(agent_id=agent_id, obs=[i])
            buffer.add(
                Batch(obs=obs, obs_next=obs, act=0, rew=[1.0] * 3, terminated=True, truncated=False)
            )
        with policy_within_training_step(marl.policy):
            if isinstance(marl, MultiAgentOnPolicyAlgorithm):
                marl.update(buffer, batch_size=2, repeat=2)
            else:
                marl.update(buffer, sample_size=0)

        lrs = [owner.lr_schedulers[0].optimizer.param_groups[0]["lr"] for owner in owners]
        assert lrs == pytest.approx([shared_lr, shared_lr, other_lr])
