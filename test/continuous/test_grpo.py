from argparse import Namespace
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from torch.distributions import Distribution, Independent, Normal

from test.determinism_test import AlgorithmDeterminismTest
from tianshou.algorithm import GRPO
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, Collector, CollectStats, ReplayBuffer, VectorReplayBuffer
from tianshou.data.types import TObs
from tianshou.env import DummyVectorEnv
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils.net.common import ActionReprNet, Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic


def make_algorithm(independent: bool = True, actor: ActionReprNet | None = None) -> GRPO:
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
        optim=AdamOptimizerFactory(lr=0.01, eps=1e-5),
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
    algorithm = make_algorithm(actor=GaussianActor())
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
    """Record every evaluation return, including the untrained baseline."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    training_envs = DummyVectorEnv([lambda: gym.make(args.task)] * args.num_training_envs)
    test_envs = DummyVectorEnv([lambda: gym.make(args.task)] * args.num_test_envs)
    returns: list[np.ndarray] = []

    def score(stats: CollectStats) -> float:
        returns.append(stats.returns.copy())
        return float(stats.returns.mean())

    try:
        np.random.seed(1)
        torch.manual_seed(1)
        training_envs.seed(1)
        test_envs.seed(101)
        algorithm = make_pendulum(training_envs.action_space[0])
        episodes = max(2, args.num_training_envs)
        buffer = VectorReplayBuffer(200 * episodes, len(training_envs))
        algorithm.run_training(
            OnPolicyTrainerParams(
                training_collector=Collector[CollectStats](algorithm, training_envs, buffer),
                test_collector=Collector[CollectStats](algorithm, test_envs),
                max_epochs=args.epoch,
                epoch_num_steps=args.epoch_num_steps,
                update_step_num_repetitions=4,
                test_step_num_episodes=args.num_test_envs,
                batch_size=args.batch_size,
                collection_step_num_episodes=episodes,
                collection_step_num_env_steps=None,
                compute_score_fn=score,
                stop_fn=lambda reward: reward >= args.threshold,
                verbose=False,
                show_progress=False,
            )
        )
        return algorithm, np.stack(returns)
    finally:
        training_envs.close()
        test_envs.close()
        torch.set_num_threads(threads)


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
