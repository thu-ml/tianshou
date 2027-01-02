from argparse import Namespace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from torch import nn
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.distributions import Distribution, Independent, Normal

from test.determinism_test import AlgorithmDeterminismTest
from test.discrete.test_grpo import (
    make_one_step_buffer,
    numpy_action_hook,
    preprocess,
    run_training_loop,
)
from tianshou.algorithm import GRPO, GRPOTrainingStats
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory, OptimizerFactory, TorchOptimizerFactory
from tianshou.data import Batch, Collector, CollectStats, ReplayBuffer, VectorReplayBuffer
from tianshou.data.types import DistBatchProtocol, TObs
from tianshou.env import DummyVectorEnv
from tianshou.utils.net.common import ActionReprNet, Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic


def make_algorithm(
    independent: bool = True,
    actor: ActionReprNet | None = None,
    optim: OptimizerFactory | None = None,
) -> GRPO:
    def dist_fn(params: tuple[torch.Tensor, torch.Tensor]) -> Distribution:
        normal = Normal(*params)
        return Independent(normal, 1) if independent else normal

    if actor is None:
        actor = ContinuousActorProbabilistic(
            preprocess_net=Net(state_shape=3, hidden_sizes=[8]), action_shape=2, unbounded=True
        )
    policy = ProbabilisticActorPolicy(
        actor=actor,
        dist_fn=dist_fn,
        action_space=Box(-2.0, 2.0, (2,)),
        action_scaling=False,
        action_bound_method=None,
    )
    return GRPO(
        policy=policy,
        optim=optim or AdamOptimizerFactory(lr=0.01, eps=1e-5),
        gamma=1.0,
        normalize_advantage_by_std=False,
        eps_clip_high=0.28,
        kl_coef=0.05,
        max_batchsize=2,
    )


def make_buffer() -> ReplayBuffer:
    buffer = ReplayBuffer(size=4)
    for i in range(4):
        buffer.add(
            Batch(
                obs=[i, 0, 1],
                obs_next=[i + 1, 0, 1],
                act=[0.2 * i, -0.3],
                rew=float(i),
                terminated=False,
                truncated=i % 2 == 1,
            )
        )
    return buffer


@pytest.mark.parametrize("independent", [True, False])
def test_vector_actions(independent: bool) -> None:
    torch.manual_seed(7)
    algorithm = make_algorithm(independent)
    buffer = make_buffer()
    raw, indices = buffer.sample(0)
    batch = algorithm._preprocess_batch(raw, buffer, indices)
    dist = algorithm.policy(batch).dist
    normal = dist.base_dist if independent else dist
    assert normal.batch_shape == (4, 2)
    assert batch.logp_old.shape == batch.logp_ref.shape == (4,)
    expected = normal.log_prob(batch.act).sum(-1)
    torch.testing.assert_close(batch.logp_old, expected)
    torch.testing.assert_close(batch.logp_ref, expected)
    torch.testing.assert_close(algorithm._compute_entropy(dist), normal.entropy().sum(-1))
    torch.testing.assert_close(batch.adv, torch.tensor([-2.0, -2.0, 2.0, 2.0]))
    stats = algorithm._update_with_batch(batch, batch_size=None, repeat=3)
    assert stats.gradient_steps == 3
    assert stats.kl_loss.min == pytest.approx(0.0, abs=1e-7)
    assert stats.kl_loss.max > 0
    assert stats.loss.mean == pytest.approx(stats.clip_loss.mean + 0.05 * stats.kl_loss.mean)
    assert all(np.isfinite(value) for value in stats.get_loss_stats_dict().values())


def test_grpo_resume(tmp_path: Path) -> None:
    def update(algorithm: GRPO) -> None:
        np.random.seed(7)
        with algorithm.policy.within_training_step():
            algorithm.update(buffer, batch_size=2, repeat=2)

    buffer = make_buffer()
    original = make_algorithm()
    update(original)
    checkpoint = tmp_path / "grpo.pt"
    torch.save(original.state_dict(), checkpoint)
    resumed = make_algorithm()
    resumed.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    torch.testing.assert_close(resumed.state_dict(), original.state_dict(), rtol=0, atol=0)
    update(original)
    update(resumed)
    torch.testing.assert_close(resumed.state_dict(), original.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float16, torch.bfloat16])
def test_continuous_policy_update_dtype(dtype: torch.dtype) -> None:
    # Tianshou's MLP converts observations to float32. Use a dtype-aware affine actor
    # without CPU addmm/matmul (which older PyTorch builds omit for float16 on CPU)
    # to exercise the full policy and reference at the requested precision.
    class GaussianActor(ActionReprNet[None]):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((2, 3), 0.1, dtype=dtype))
            self.bias = torch.nn.Parameter(torch.zeros(2, dtype=dtype))

        def forward(
            self, obs: TObs, state: None = None, info: dict[str, Any] | None = None
        ) -> tuple[tuple[torch.Tensor, torch.Tensor], None]:
            x = torch.as_tensor(obs, dtype=self.weight.dtype)
            mean = (x.unsqueeze(1) * self.weight.unsqueeze(0)).sum(dim=-1) + self.bias
            return (mean, torch.ones_like(mean)), state

    torch.manual_seed(7)
    # Older PyTorch CPU builds lack the float16 addcdiv kernel used by Adam.
    algorithm = make_algorithm(
        actor=GaussianActor(), optim=TorchOptimizerFactory(torch.optim.SGD, lr=0.01)
    )
    buffer = make_buffer()
    raw, indices = buffer.sample(0)
    raw.act = np.asarray(raw.act, dtype=np.float32)
    batch = algorithm._preprocess_batch(raw, buffer, indices)
    assert batch.act.dtype == batch.logp_old.dtype == batch.logp_ref.dtype == dtype
    stats = algorithm._update_with_batch(batch, batch_size=None, repeat=2)
    assert stats.gradient_steps == 2 and np.isfinite(stats.loss.mean)
    for param in algorithm.policy.parameters():
        assert torch.isfinite(param).all()
        assert param.grad is not None and torch.isfinite(param.grad).all()


@pytest.mark.parametrize("numpy_actions", [False, True])
def test_float32_actions_with_bfloat16_parameter(numpy_actions: bool) -> None:
    s = 2.0**-12

    class MixedPrecisionActor(ActionReprNet[None]):
        def __init__(self) -> None:
            super().__init__()
            self.z = nn.Parameter(torch.zeros((), dtype=torch.bfloat16))

        def forward(
            self, obs: TObs, state: None = None, info: dict[str, Any] | None = None
        ) -> tuple[tuple[torch.Tensor, torch.Tensor], None]:
            mean = (0.75 + s * self.z.float()).expand(len(obs), 1)
            return (mean, torch.full_like(mean, s)), state

    actor = MixedPrecisionActor()
    policy = ProbabilisticActorPolicy(
        actor=actor,
        dist_fn=lambda params: Normal(*params),
        action_space=Box(-1.0, 1.0, (1,)),
        action_scaling=False,
        action_bound_method=None,
    )
    if numpy_actions:
        policy.register_forward_hook(numpy_action_hook)
    algorithm = GRPO(
        policy=policy,
        optim=AdamOptimizerFactory(lr=0.0),
        max_batchsize=1,
        gamma=1.0,
        normalize_advantage_by_std=True,
        eps=1e-8,
    )
    actions = [[0.75 + s], [0.75 - s]]
    buffer = make_one_step_buffer(actions, [1.0, -1.0])
    raw, indices = buffer.sample(0)
    batch = algorithm._preprocess_batch(raw, buffer, indices)
    torch.testing.assert_close(batch.act, torch.tensor(actions), rtol=0, atol=0)
    with policy.within_training_step():
        algorithm.update(buffer, batch_size=None, repeat=1)
    # Both actions would round to 0.75 in bfloat16, erasing the opposite scores (+1, -1).
    assert actor.z.grad is not None
    assert actor.z.grad.item() == pytest.approx(-1.0, abs=1e-6)


class ConstantGaussianActor(ActionReprNet[None]):
    def __init__(self, device: str = "cpu") -> None:
        super().__init__()
        self.mu = nn.Parameter(torch.full((), 12.0, device=device))

    def forward(
        self, obs: TObs, state: None = None, info: dict[str, Any] | None = None
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], None]:
        mean = self.mu.expand(len(obs), 1)
        return (mean, torch.full_like(mean, 0.01)), state


@pytest.mark.parametrize("numpy_actions", [True, False])
def test_replay_action_device(numpy_actions: bool) -> None:
    def dist_fn(params: tuple[torch.Tensor, torch.Tensor]) -> Normal:
        mean, std = params
        if not numpy_actions:
            # Tensor actions can be sampled on a different device from the actor.
            mean, std = mean.cpu(), std.cpu()
        return Normal(mean, std, validate_args=False)

    def return_numpy(module: nn.Module, inputs: tuple[Any, ...], result: DistBatchProtocol) -> None:
        # Fake tensors have no storage to convert with .numpy().
        result.act = np.zeros(result.act.shape, dtype=np.float64)

    buffer = make_one_step_buffer([[12.01], [11.99]], [1.0, -1.0])
    raw, indices = buffer.sample(0)
    raw.act = np.asarray(raw.act, dtype=np.float32)
    with FakeTensorMode(), torch.no_grad():
        policy = ProbabilisticActorPolicy(
            actor=ConstantGaussianActor(device="cuda:0"),
            dist_fn=dist_fn,
            action_space=Box(-1.0, 1.0, (1,)),
            action_bound_method="tanh",
        )
        if numpy_actions:
            policy.register_forward_hook(return_numpy)
        algorithm = GRPO(policy=policy, optim=AdamOptimizerFactory())
        batch = algorithm._preprocess_batch(raw, buffer, indices)
        expected_device = torch.device("cuda:0" if numpy_actions else "cpu")
        assert isinstance(batch.act, torch.Tensor)
        assert batch.act.device == batch.logp_old.device == expected_device
        assert batch.act.dtype == (torch.float64 if numpy_actions else torch.float32)

        # Fake CUDA on CPU cannot index with NumPy, backpropagate or read scalars.
        # Feed the full batch through the real log_prob and loss computations.
        with (
            patch.object(Batch, "split", return_value=iter([batch])),
            patch.object(algorithm.optim, "step") as step,
            patch.object(FakeTensor, "item", return_value=0.0),
        ):
            stats = algorithm._update_with_batch(batch, batch_size=None, repeat=1)
        assert stats.gradient_steps == 1
        step.assert_called_once()
        assert step.call_args.args[0].device == expected_device


@pytest.mark.parametrize("ent_coef", [0.0, 0.01])
def test_distribution_without_entropy(ent_coef: float) -> None:
    class NoEntropyNormal(Normal):
        def entropy(self) -> torch.Tensor:
            raise NotImplementedError

    policy = ProbabilisticActorPolicy(
        actor=ContinuousActorProbabilistic(
            preprocess_net=Net(state_shape=3, hidden_sizes=[8]), action_shape=2, unbounded=True
        ),
        dist_fn=lambda params: NoEntropyNormal(*params),
        action_space=Box(-1.0, 1.0, (2,)),
        action_scaling=False,
        action_bound_method=None,
    )
    algorithm = GRPO(policy=policy, optim=AdamOptimizerFactory(lr=0.0), ent_coef=ent_coef)
    with policy.within_training_step():
        if ent_coef > 0.0:
            with pytest.raises(NotImplementedError):
                algorithm.update(make_buffer(), batch_size=None, repeat=1)
            return
        stats = algorithm.update(make_buffer(), batch_size=None, repeat=1)
    assert isinstance(stats, GRPOTrainingStats)
    assert stats.ent_loss.mean == 0.0
    for param in policy.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()


def test_tanh_action_mapping_preserves_raw_actions() -> None:
    class OneStepEnv(gym.Env[np.ndarray, np.ndarray]):
        observation_space = Box(-1.0, 1.0, (1,))
        action_space = Box(-1.0, 1.0, (1,))

        def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
            received.append(action.copy())
            return np.zeros(1, dtype=np.float32), float(len(received)), True, False, {}

    torch.manual_seed(7)
    received: list[np.ndarray] = []
    actor = ConstantGaussianActor()
    policy = ProbabilisticActorPolicy(
        actor=actor,
        dist_fn=lambda params: Normal(*params),
        action_space=OneStepEnv.action_space,
        action_bound_method="tanh",
        action_scaling=True,
    )
    algorithm = GRPO(policy=policy, optim=AdamOptimizerFactory())
    buffer = VectorReplayBuffer(2, 1)
    collector = Collector[CollectStats](algorithm, DummyVectorEnv([OneStepEnv]), buffer)
    try:
        collected = collector.collect(n_episode=2, reset_before_collect=True)
    finally:
        collector.close()
    np.testing.assert_array_equal(received, np.ones((2, 1)))
    assert collected.pred_dist_std_array is not None
    np.testing.assert_allclose(collected.pred_dist_std_array, 0.01)
    np.testing.assert_allclose(buffer.act, 12.0, atol=0.1)
    batch = preprocess(algorithm, buffer)
    assert torch.isfinite(batch.logp_old).all()
    with policy.within_training_step():
        stats = algorithm.update(buffer, batch_size=None, repeat=1)
    assert isinstance(stats, GRPOTrainingStats)
    assert stats.gradient_steps == 1
    assert np.isfinite(stats.loss.mean)
    assert actor.mu.grad is not None and torch.isfinite(actor.mu.grad) and actor.mu.grad != 0


def make_pendulum(action_space: gym.Space) -> GRPO:
    net = Net(state_shape=(3,), hidden_sizes=[64, 64], activation=torch.nn.Tanh)
    actor = ContinuousActorProbabilistic(preprocess_net=net, action_shape=(1,), unbounded=True)
    for module in actor.modules():
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.orthogonal_(module.weight)
            torch.nn.init.zeros_(module.bias)

    policy = ProbabilisticActorPolicy(
        actor=actor,
        dist_fn=lambda params: Independent(Normal(*params), 1),
        action_space=action_space,
        deterministic_eval=True,
    )
    return GRPO(
        policy=policy,
        optim=AdamOptimizerFactory(lr=5e-3),
        advantage_mode="return_to_go",
        gamma=0.95,
        group_size=16,
        eps_clip=0.2,
        eps_clip_high=0.28,
        max_grad_norm=0.5,
        max_batchsize=4096,
    )


def get_args() -> Namespace:
    return Namespace(
        task="Pendulum-v1",
        device="cpu",
        epoch=35,
        epoch_num_steps=6400,
        num_training_envs=16,
        num_test_envs=20,
        batch_size=256,
        threshold=-250,
    )


def train(args: Namespace) -> tuple[GRPO, np.ndarray]:
    return run_training_loop(args, make_pendulum)


def test_grpo() -> None:
    args = get_args()
    _, returns = train(args)
    scores = returns.mean(axis=1)
    assert scores[0] < args.threshold <= scores[1:].max()
    assert scores[1:].max() - scores[0] >= 600


def test_grpo_determinism() -> None:
    AlgorithmDeterminismTest("continuous_grpo", train, get_args()).run()


def test_seeded_reproducibility() -> None:
    args = get_args()
    args.epoch, args.epoch_num_steps = 2, 1
    args.num_training_envs = args.num_test_envs = 2
    first, first_returns = train(args)
    second, second_returns = train(args)
    assert first_returns.shape == (3, 2)
    np.testing.assert_array_equal(first_returns, second_returns)
    torch.testing.assert_close(first.state_dict(), second.state_dict(), rtol=0, atol=0)
