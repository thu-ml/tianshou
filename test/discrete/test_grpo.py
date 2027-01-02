import math
from argparse import Namespace
from collections.abc import Callable, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, cast

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium.spaces import Discrete
from torch import nn

from test.determinism_test import AlgorithmDeterminismTest
from tianshou.algorithm import GRPO, GRPOTrainingStats
from tianshou.algorithm.modelfree.grpo import (
    _eval_mode,
    compute_group_relative_advantages,
    compute_kl_divergence,
)
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory, LRSchedulerFactoryLinear
from tianshou.data import Batch, Collector, CollectStats, ReplayBuffer, VectorReplayBuffer
from tianshou.data.types import DistBatchProtocol, GRPOBatchProtocol, RolloutBatchProtocol, TObs
from tianshou.env import DummyVectorEnv
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils.net.common import ActionReprNet, Net
from tianshou.utils.torch_utils import torch_train_mode


class TwoActionActor(ActionReprNet[None]):
    def __init__(self) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(2))

    def forward(
        self, obs: TObs, state: None = None, info: dict[str, Any] | None = None
    ) -> tuple[torch.Tensor, None]:
        return self.logits.expand(len(obs), -1), state


def make_policy() -> DiscreteActorPolicy:
    return DiscreteActorPolicy(actor=Net(state_shape=1, action_shape=2), action_space=Discrete(2))


def make_algorithm(**kwargs: Any) -> GRPO:
    options: dict[str, Any] = dict(policy=make_policy(), optim=AdamOptimizerFactory(lr=0.01))
    options.update(kwargs)
    return GRPO(**options)


def make_buffer(lengths: tuple[int, ...] = (1, 3)) -> ReplayBuffer:
    buffer = ReplayBuffer(size=sum(lengths))
    for episode, length in enumerate(lengths):
        for i in range(length):
            buffer.add(
                Batch(
                    obs=[i],
                    obs_next=[i + 1],
                    act=episode % 2,
                    rew=float(i + 1),
                    terminated=i == length - 1,
                    truncated=False,
                )
            )
    return buffer


def make_one_step_buffer(
    actions: Sequence[int | list[float]], rewards: Sequence[float]
) -> ReplayBuffer:
    buffer = ReplayBuffer(size=len(actions))
    for action, reward in zip(actions, rewards, strict=True):
        buffer.add(
            Batch(obs=[0], obs_next=[1], act=action, rew=reward, terminated=True, truncated=False)
        )
    return buffer


def preprocess(algorithm: GRPO, buffer: ReplayBuffer) -> GRPOBatchProtocol:
    raw, indices = buffer.sample(0)
    return algorithm._preprocess_batch(raw, buffer, indices)


def numpy_action_hook(
    module: nn.Module, inputs: tuple[Any, ...], result: DistBatchProtocol
) -> None:
    assert isinstance(result.act, torch.Tensor)
    result.act = result.act.detach().cpu().numpy()


@pytest.mark.parametrize("normalize", [True, False])
def test_outcome_and_partial_groups(normalize: bool) -> None:
    # Three episodes in the first group, two in the second.
    adv, std, fraction = compute_group_relative_advantages(
        np.array([1, 8, 3, 5, 9, 2, 7, 8]),
        [(0, 2), (2, 3), (3, 5), (5, 7), (7, 8)],
        group_size=3,
        normalize_by_std=normalize,
        eps=0.1,
    )
    first = np.sqrt(8 / 3)
    expected = np.array([-2.0, -2.0, 0.0, 2.0, 2.0, -3.0, -3.0, 3.0])
    if normalize:
        expected[:5] /= first + 0.1
        expected[5:] /= 3.1
    assert adv.dtype == np.float64
    np.testing.assert_allclose(adv, expected)
    assert std == pytest.approx((first + 3) / 2)
    assert fraction == 0


@pytest.mark.parametrize("mode", ["outcome", "return_to_go"])
def test_exact_zeros_and_singleton(mode: Literal["outcome", "return_to_go"]) -> None:
    adv, std, fraction = compute_group_relative_advantages(
        np.array([0.3] * 3 + [1, 2, 3, 9, 8]),
        [(i, i + 1) for i in range(6)] + [(6, 8)],
        group_size=3,
        advantage_mode=mode,
    )
    np.testing.assert_array_equal(adv[[0, 1, 2, 6, 7]], 0.0)
    assert std == pytest.approx(np.sqrt(2 / 3) / 3)
    assert fraction == pytest.approx(2 / 3)


@pytest.mark.parametrize("returns", [np.array([]), np.ones(3)])
def test_empty_groups(returns: np.ndarray) -> None:
    adv, std, fraction = compute_group_relative_advantages(returns, [], group_size=2)
    np.testing.assert_array_equal(adv, np.zeros_like(returns))
    assert std == fraction == 0.0


@pytest.mark.parametrize("start,end", [(-1, 1), (1, 1), (2, 1), (1, 4)])
def test_invalid_episode_slice(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="episode slice"):
        compute_group_relative_advantages(np.ones(3), [(0, 1), (start, end)], group_size=2)


def test_slice_on_empty_rollout() -> None:
    with pytest.raises(ValueError, match="episode slice"):
        compute_group_relative_advantages(np.array([]), [(0, 1)], group_size=2)


@pytest.mark.parametrize("ids", [["b", "a", "b", "a"], [2, 1, 2, 1]])
@pytest.mark.parametrize("mode", ["outcome", "return_to_go"])
def test_interleaved_groups(ids: list[Any], mode: Literal["outcome", "return_to_go"]) -> None:
    adv, std, fraction = compute_group_relative_advantages(
        np.array([2, 5, 20, 8, 4]),
        [(0, 2), (2, 3), (3, 4), (4, 5)],
        group_ids=ids,
        group_size=8,
        normalize_by_std=False,
        advantage_mode=mode,
    )
    if mode == "outcome":
        np.testing.assert_array_equal(adv, [-3, -3, 8, 3, -8])
        assert std == 5.5
    else:
        np.testing.assert_array_equal(adv, [-3, 0, 8, 3, -8])
        assert std == pytest.approx((np.sqrt(6) + 8) / 2)
    assert fraction == 0


@pytest.mark.parametrize("gamma", [0.5, 1.0])
@pytest.mark.parametrize("mode", ["outcome", "return_to_go"])
def test_discounted_returns(gamma: float, mode: str) -> None:
    algorithm = make_algorithm(gamma=gamma, advantage_mode=mode)
    batch = preprocess(algorithm, make_buffer())
    assert isinstance(batch.act, torch.Tensor) and batch.act.dtype == torch.int64
    expected = np.array([1, 1 + 2 * gamma + 3 * gamma**2, 2 + 3 * gamma, 3])
    np.testing.assert_allclose(batch.returns, expected)
    adv = [-1, 1, 1, 1] if mode == "outcome" else (expected - expected.mean()) / expected.std()
    np.testing.assert_allclose(batch.adv, adv, atol=1e-6)


@pytest.mark.parametrize("numpy_actions", [False, True])
def test_discrete_action_dtype_across_chunks(numpy_actions: bool) -> None:
    algorithm = make_algorithm(max_batchsize=2)
    if numpy_actions:
        algorithm.policy.register_forward_hook(numpy_action_hook)
    buffer = make_buffer((1, 1, 1, 2))
    raw, indices = buffer.sample(0)
    raw.act = np.asarray(raw.act, dtype=np.int32)
    batch = algorithm._preprocess_batch(raw, buffer, indices)
    torch.testing.assert_close(batch.act, torch.tensor([0, 1, 0, 1, 1]))


def test_categorical_action_column() -> None:
    dist = torch.distributions.Categorical(logits=torch.tensor([[1.0, 2.0], [3.0, 1.0]]))
    actions = torch.tensor([0, 1])
    expected = dist.log_prob(actions)
    torch.testing.assert_close(GRPO._compute_log_prob(dist, actions[:, None]), expected)
    torch.testing.assert_close(GRPO._compute_entropy(dist), dist.entropy())


def test_group_id_priority_and_batch_fallback() -> None:
    algorithm = make_algorithm(group_id_key="task", gamma=1.0)
    buffer = make_buffer((1, 1, 2, 2))
    raw, indices = buffer.sample(0)
    raw.task = np.array([1, 1, 2, 2, 2, 2]).reshape(-1, 1)
    episodes = algorithm._extract_episode_slices(raw, buffer, indices)
    assert algorithm._extract_episode_group_ids(raw, episodes) == [1, 1, 2, 2]
    raw["info"] = Batch(task=["x", "y", "x", "x", "y", "y"])
    batch = algorithm._preprocess_batch(raw, buffer, indices)
    np.testing.assert_allclose(batch.adv, [-1, -1, 1, 1, 1, 1])


@pytest.mark.parametrize("in_info", [True, False])
def test_group_id_with_shadowed_get(in_info: bool) -> None:
    actor = TwoActionActor()
    algorithm = make_algorithm(
        policy=DiscreteActorPolicy(actor=actor, action_space=Discrete(2)),
        optim=AdamOptimizerFactory(lr=0.0),
        group_id_key="task",
        normalize_advantage_by_std=False,
    )
    buffer = ReplayBuffer(size=4)
    for task, action, reward in [("A", 0, 3.0), ("B", 0, 14.0), ("A", 1, 1.0), ("B", 1, 10.0)]:
        fields: dict[str, Any] = {"task": task, "get": 1 if task == "A" else 2}
        extra: dict[str, Any] = {"info": fields} if in_info else fields
        buffer.add(
            Batch(
                obs=[0],
                obs_next=[1],
                act=action,
                rew=reward,
                terminated=True,
                truncated=False,
                **extra,
            )
        )

    batch = preprocess(algorithm, buffer)
    torch.testing.assert_close(batch.adv, torch.tensor([1.0, 2.0, -1.0, -2.0]))
    with algorithm.policy.within_training_step():
        algorithm.update(buffer, batch_size=None, repeat=1)
    torch.testing.assert_close(actor.logits.grad, torch.tensor([-0.75, 0.75]))


@pytest.mark.parametrize(
    "ids,match",
    [
        (None, "Missing.*task"),
        ([1, 2], "length"),
        ([1] * 5, "length"),
        ([1, 2, 3, 2], "Inconsistent.*episode"),
    ],
)
def test_invalid_group_ids(ids: list[int] | None, match: str) -> None:
    algorithm = make_algorithm(group_id_key="task")
    buffer = make_buffer()
    batch, indices = buffer.sample(0)
    if ids is not None:
        batch.task = np.array(ids)
    with pytest.raises(ValueError, match=match):
        algorithm._preprocess_batch(batch, buffer, indices)


def test_vector_buffer_wraparound_and_unfinished_episodes() -> None:
    buffer = VectorReplayBuffer(8, 2)
    for step in range(6):
        buffer.add(
            Batch(
                obs=[[step], [step]],
                obs_next=[[step + 1], [step + 1]],
                act=[0, 1],
                rew=[1.0, 10.0],
                terminated=[step == 3, False],
                truncated=[False, step == 4],
            )
        )
    raw, indices = buffer.sample(0)
    np.testing.assert_array_equal(indices, [2, 3, 0, 1, 6, 7, 4, 5])
    np.testing.assert_array_equal(buffer.unfinished_index(), [1, 5])
    algorithm = make_algorithm(gamma=1.0)
    assert algorithm._extract_episode_slices(raw, buffer, indices) == [
        (0, 2),
        (2, 4),
        (4, 7),
        (7, 8),
    ]
    batch = algorithm._preprocess_batch(raw, buffer, indices)
    np.testing.assert_array_equal(batch.returns, [2, 1, 2, 1, 30, 20, 10, 10])
    # A subslice ending before the buffer's unfinished index still retains its tail.
    assert algorithm._extract_episode_slices(raw[:3], buffer, indices[:3]) == [(0, 2), (2, 3)]


@pytest.mark.parametrize("estimator", ["k1", "k2", "k3"])
def test_kl_estimates(estimator: Literal["k1", "k2", "k3"]) -> None:
    logp = torch.tensor([-2.0, -1.0, -0.5], requires_grad=True)
    ref = torch.full_like(logp, -1.0)
    actual = compute_kl_divergence(logp, ref, estimator)
    delta = ref - logp
    expected = {"k1": -delta, "k2": 0.5 * delta**2, "k3": delta.exp() - 1 - delta}
    torch.testing.assert_close(actual, expected[estimator])
    assert actual[1].item() == 0
    if estimator != "k1":
        assert (actual >= 0).all()
    if estimator == "k3":
        actual.sum().backward()
        assert logp.grad is not None
        torch.testing.assert_close(logp.grad, 1 - delta.exp())
        assert logp.grad[0] < 0 < logp.grad[2]


@pytest.mark.parametrize("estimator,magnitude", [("k3", 0.25), ("k2", math.log(3.0) / 4)])
@pytest.mark.parametrize("prob,sign", [(0.75, -1), (0.25, 1)])
def test_reference_kl_gradient(estimator: str, magnitude: float, prob: float, sign: int) -> None:
    actor = TwoActionActor()
    reference = TwoActionActor()
    with torch.no_grad():
        reference.logits.copy_(torch.tensor([prob, 1.0 - prob]).log())
    algorithm = make_algorithm(
        policy=DiscreteActorPolicy(actor=actor, action_space=Discrete(2)),
        ref_policy=DiscreteActorPolicy(actor=reference, action_space=Discrete(2)),
        optim=AdamOptimizerFactory(lr=0.0),
        kl_coef=1.0,
        kl_estimator=estimator,
    )
    # Equal rewards cancel the surrogate, leaving only the reference penalty.
    with algorithm.policy.within_training_step():
        algorithm.update(make_buffer((1, 1)), batch_size=None, repeat=1)
    assert actor.logits.grad is not None
    gradient = actor.logits.grad[0].item()
    if estimator == "k3":
        assert gradient == sign * magnitude
    else:
        assert gradient == pytest.approx(sign * magnitude)


def test_k1_is_only_for_monitoring() -> None:
    with pytest.raises(ValueError, match=r"kl_estimator.*k1"):
        make_algorithm(kl_coef=1.0, kl_estimator="k1")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("estimator", ["k1", "k2", "k3"])
def test_extreme_log_ratios(dtype: torch.dtype, estimator: Literal["k1", "k2", "k3"]) -> None:
    logp = torch.tensor([-1000.0, 0.0, 1000.0], dtype=dtype, requires_grad=True)
    ref = torch.zeros_like(logp, requires_grad=True)
    kl = compute_kl_divergence(logp, ref, estimator)
    assert kl.dtype == torch.float32 and torch.isfinite(kl).all()
    assert kl[1] == 0
    if estimator == "k3":
        clipped = torch.tensor([20.0, 0.0, -20.0])
        torch.testing.assert_close(kl, clipped.exp() - 1 - clipped)
    kl.sum().backward()
    for value in (logp, ref):
        assert value.grad is not None and torch.isfinite(value.grad).all()


def test_k3_near_zero_and_custom_bound() -> None:
    delta = torch.tensor([1e-4, -1e-4, 4.0, -4.0])
    actual = compute_kl_divergence(torch.zeros_like(delta), delta, log_ratio_clip=2.0)
    clamped = delta.double().clamp(-2, 2)
    torch.testing.assert_close(actual, (clamped.exp() - 1 - clamped).float(), atol=0, rtol=0.002)


@pytest.mark.parametrize(
    "name,value",
    [
        ("policy", None),
        ("optim", None),
        ("ref_policy", nn.Linear(1, 2)),
        ("group_size", 1),
        ("group_size", True),
        ("group_size", 2.5),
        ("eps_clip", 0.0),
        ("eps_clip", 1.0),
        ("eps_clip_high", -0.1),
        ("dual_clip", 1.0),
        ("dual_clip", float("nan")),
        ("kl_coef", -1.0),
        ("kl_estimator", "k4"),
        ("kl_log_ratio_clip", 0.0),
        ("ent_coef", -0.1),
        ("normalize_advantage_by_std", 1),
        ("advantage_mode", "step"),
        ("loss_aggregation", "token"),
        ("group_id_key", ""),
        ("group_id_key", 3),
        ("max_grad_norm", 0.0),
        ("max_batchsize", 0),
        ("max_batchsize", 1.5),
        ("gamma", -0.1),
        ("gamma", 1.1),
        ("eps", 0.0),
        ("eps", float("inf")),
    ],
)
def test_invalid_options(name: str, value: Any) -> None:
    with pytest.raises(ValueError, match=name):
        make_algorithm(**{name: value})


@pytest.mark.parametrize(
    "name,value", [("group_size", 1), ("group_ids", []), ("advantage_mode", "bad"), ("eps", -1.0)]
)
def test_invalid_group_options(name: str, value: Any) -> None:
    options: dict[str, Any] = {"group_size": 2, name: value}
    with pytest.raises(ValueError, match=name):
        compute_group_relative_advantages(np.ones(1), [(0, 1)], **options)


@pytest.mark.parametrize("name,value", [("estimator", "bad"), ("log_ratio_clip", 0.0)])
def test_invalid_kl_options(name: str, value: Any) -> None:
    zero = torch.zeros(1)
    with pytest.raises(ValueError, match=name):
        compute_kl_divergence(zero, zero, **{name: value})


@pytest.mark.parametrize(
    "high,dual,expected,fraction",
    [
        (None, None, (-1.2 + 4 + 0.8) / 3, 1.0),
        (0.28, None, (-1.25 + 4 + 0.8) / 3, 2 / 3),
        (0.28, 3.0, (-1.25 + 3 + 0.8) / 3, 2 / 3),
    ],
)
def test_surrogate(
    high: float | None, dual: float | None, expected: float, fraction: float
) -> None:
    algorithm = make_algorithm(eps_clip=0.2, eps_clip_high=high, dual_clip=dual)
    batch = preprocess(algorithm, make_buffer((1, 1, 1)))
    ratios = torch.tensor([1.25, 4.0, 0.5])
    batch.logp_old -= ratios.log()
    batch.adv = torch.tensor([1.0, -1.0, -1.0])
    stats = algorithm._update_with_batch(batch, None, 1)
    assert stats.clip_loss.mean == pytest.approx(expected, abs=1e-6)
    assert stats.clip_fraction.mean == pytest.approx(fraction)
    assert stats.approx_kl.mean == pytest.approx((ratios - 1 - ratios.log()).mean().item())


def test_extreme_ratio_with_zero_advantage() -> None:
    algorithm = make_algorithm()
    batch = preprocess(algorithm, make_buffer((1, 1)))
    batch.logp_old -= 200.0
    assert torch.count_nonzero(batch.adv) == 0
    # Summing this many clamped ratios before dividing would still overflow float32.
    stats = algorithm._update_with_batch(batch[np.arange(8192) % 2], None, 1)
    assert stats.loss.mean == 0.0
    assert stats.approx_kl.mean == pytest.approx(np.exp(80.0) - 1.0 - 200.0)
    for param in algorithm.policy.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert torch.count_nonzero(param.grad) == 0


@pytest.mark.parametrize(
    "aggregation,weights,expected",
    [
        ("transition", [1.0, 1.0, 1.0, 1.0], -0.5),
        ("episode", [2.0, 2 / 3, 2 / 3, 2 / 3], 0.0),
    ],
)
def test_loss_aggregation(aggregation: str, weights: list[float], expected: float) -> None:
    algorithm = make_algorithm(
        loss_aggregation=aggregation, kl_coef=0.4, kl_estimator="k2", ent_coef=0.1
    )
    batch = preprocess(algorithm, make_buffer())
    torch.testing.assert_close(batch.loss_weight, torch.tensor(weights))
    assert batch.loss_weight.mean().item() == pytest.approx(1.0)
    batch.logp_ref = batch.logp_old + torch.tensor([2.0, 0.0, 0.0, 0.0])
    entropy = algorithm.policy(batch).dist.entropy().mean().item()
    stats = algorithm._update_with_batch(batch, None, 1)
    assert stats.clip_loss.mean == pytest.approx(expected, abs=1e-6)
    assert stats.kl_loss.mean == pytest.approx(weights[0] / 2)
    assert stats.ent_loss.mean == pytest.approx(entropy)
    assert stats.loss.mean == pytest.approx(
        expected + 0.4 * weights[0] / 2 - 0.1 * entropy, abs=1e-6
    )


def test_episode_weights_survive_minibatch_splitting() -> None:
    # Keep the policy fixed to compare the averaged one-step losses to a full rollout.
    algorithm = make_algorithm(
        optim=AdamOptimizerFactory(lr=0.0),
        loss_aggregation="episode",
        kl_coef=0.1,
        kl_estimator="k2",
    )
    batch = preprocess(algorithm, make_buffer())
    batch.logp_ref[0] += 2.0
    stats = algorithm._update_with_batch(batch, batch_size=1, repeat=1)
    assert stats.gradient_steps == 4
    assert stats.clip_loss.mean == pytest.approx(0.0, abs=1e-6)
    assert stats.kl_loss.mean == pytest.approx(1.0)


@pytest.mark.parametrize("explicit", [True, False])
def test_frozen_reference(explicit: bool) -> None:
    torch.manual_seed(7)
    policy = DiscreteActorPolicy(
        actor=Net(
            state_shape=1,
            action_shape=2,
            hidden_sizes=[8],
            norm_layer=nn.BatchNorm1d,
            activation=nn.Dropout,
        ),
        action_space=Discrete(2),
    )
    source = deepcopy(policy) if explicit else policy
    if explicit:
        with torch.no_grad():
            list(source.parameters())[-1][0].add_(2.0)
    algorithm = make_algorithm(policy=policy, ref_policy=source if explicit else None, kl_coef=0.1)
    ref = algorithm.ref_policy
    assert ref is not None and ref.module is not source
    before = deepcopy(source.state_dict())
    assert all(p.requires_grad for p in source.parameters())
    assert all(not p.requires_grad for p in ref.parameters())
    algorithm.eval()
    batch = preprocess(algorithm, make_buffer())
    assert not batch.logp_old.requires_grad and not batch.logp_ref.requires_grad
    if explicit:
        assert not torch.allclose(batch.logp_ref, batch.logp_old)
    else:
        torch.testing.assert_close(batch.logp_ref, batch.logp_old)
    with torch_train_mode(algorithm):
        assert policy.training and all(not m.training for m in ref.module.modules())
        algorithm._update_with_batch(batch, None, 2)
    torch.testing.assert_close(ref.module.state_dict(), before)
    assert all(p.grad is None for p in ref.parameters())
    algorithm.sync_ref_policy()
    torch.testing.assert_close(ref.module.state_dict(), policy.state_dict())
    assert not ref.module.training and all(not p.requires_grad for p in ref.parameters())


def test_eval_mode_restores_shared_dropout() -> None:
    shared = nn.Dropout(0.5)
    parent_a, parent_b = nn.Sequential(shared), nn.Sequential(shared)
    root = nn.Sequential(parent_a, parent_b)
    shared.eval()
    with _eval_mode(root):
        assert all(not module.training for module in root.modules())
    assert root.training is True
    assert parent_a.training is True
    assert parent_b.training is True
    assert shared.training is False


def test_update_uses_eval_mode_with_gradients() -> None:
    class DropoutActor(ActionReprNet[None]):
        def __init__(self) -> None:
            super().__init__()
            self.z = nn.Parameter(torch.tensor(math.log(3.0)))
            self.dropout = nn.Dropout(p=1.0)

        def forward(
            self, obs: TObs, state: None = None, info: dict[str, Any] | None = None
        ) -> tuple[torch.Tensor, None]:
            logits = torch.stack((self.dropout(self.z), torch.zeros_like(self.z)))
            return logits.expand(len(obs), -1), state

    actor = DropoutActor()
    algorithm = make_algorithm(
        policy=DiscreteActorPolicy(actor=actor, action_space=Discrete(2)),
        optim=AdamOptimizerFactory(lr=0.0),
    )
    buffer = make_one_step_buffer([0, 1], [1.0, -1.0])
    with algorithm.policy.within_training_step():
        stats = algorithm.update(buffer, batch_size=None, repeat=1)
    assert isinstance(stats, GRPOTrainingStats)
    assert stats.clip_fraction.mean == 0.0
    assert stats.approx_kl.mean == 0.0
    assert actor.z.grad is not None and torch.isfinite(actor.z.grad)
    assert actor.z.grad.item() == pytest.approx(-0.5)
    assert actor.dropout.training


def test_preprocess_computes_logp_old_in_eval_mode_and_restores_submodules() -> None:
    torch.manual_seed(11)
    policy = DiscreteActorPolicy(
        actor=Net(
            state_shape=1,
            action_shape=2,
            hidden_sizes=[8],
            norm_layer=nn.BatchNorm1d,
            activation=nn.Dropout,
        ),
        action_space=Discrete(2),
    )
    bn_layers = [m for m in policy.modules() if isinstance(m, nn.BatchNorm1d)]
    dropout_layers = [m for m in policy.modules() if isinstance(m, nn.Dropout)]
    assert len(bn_layers) == 1 and len(dropout_layers) == 1
    bn, dropout = bn_layers[0], dropout_layers[0]
    with torch.no_grad():
        assert bn.running_mean is not None and bn.running_var is not None
        bn.running_mean.fill_(0.5)
        bn.running_var.fill_(2.0)

    algorithm = make_algorithm(policy=policy, kl_coef=0.1)
    buffer = make_buffer((2, 2))
    raw_ref, _ = buffer.sample(0)
    policy.eval()
    with torch.no_grad():
        expected_logp = algorithm._compute_log_prob(
            policy(raw_ref).dist, torch.as_tensor(raw_ref.act)
        )

    # Start in training mode (default after Collector.collect restores mode), and also
    # test mixed submodule modes to ensure per-submodule flags are restored faithfully.
    policy.train()
    assert bn.training and dropout.training
    bn_mean_before = bn.running_mean.clone()
    bn_var_before = bn.running_var.clone()
    assert bn.num_batches_tracked is not None
    bn_tracked_before = bn.num_batches_tracked.clone()

    batch = preprocess(algorithm, buffer)
    torch.testing.assert_close(batch.logp_old, expected_logp, rtol=0, atol=0)
    torch.testing.assert_close(batch.logp_ref, expected_logp, rtol=0, atol=0)
    torch.testing.assert_close(bn.running_mean, bn_mean_before, rtol=0, atol=0)
    torch.testing.assert_close(bn.running_var, bn_var_before, rtol=0, atol=0)
    torch.testing.assert_close(bn.num_batches_tracked, bn_tracked_before, rtol=0, atol=0)
    assert (policy.training, bn.training, dropout.training) == (True, True, True)

    # Mixed submodule modes: freeze BatchNorm in eval while keeping policy & Dropout in train.
    bn.eval()
    assert (policy.training, bn.training, dropout.training) == (True, False, True)
    batch_mixed = preprocess(algorithm, buffer)
    torch.testing.assert_close(batch_mixed.logp_old, expected_logp, rtol=0, atol=0)
    assert (policy.training, bn.training, dropout.training) == (True, False, True)

    # Full update() entry from train mode succeeds and leaves policy in train mode.
    bn.train()
    with algorithm.policy.within_training_step():
        stats = algorithm.update(buffer, batch_size=2, repeat=1)
    assert isinstance(stats, GRPOTrainingStats)
    assert stats.gradient_steps == 2
    torch.testing.assert_close(bn.num_batches_tracked, bn_tracked_before)
    assert (policy.training, bn.training, dropout.training) == (True, True, True)


def checkpoint_round_trip(algorithm: GRPO, checkpoint: Path, **kwargs: Any) -> GRPO:
    torch.save(algorithm.state_dict(), checkpoint)
    resumed = make_algorithm(**kwargs)
    resumed.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
    torch.testing.assert_close(resumed.state_dict(), algorithm.state_dict(), rtol=0, atol=0)
    return resumed


def test_checkpoint_without_reference(tmp_path: Path) -> None:
    algorithm = make_algorithm()
    assert algorithm.ref_policy is None
    assert "logp_ref" not in preprocess(algorithm, make_buffer()).get_keys()
    with pytest.raises(RuntimeError, match="no reference policy was configured"):
        algorithm.sync_ref_policy()
    resumed = checkpoint_round_trip(algorithm, tmp_path / "no_ref.pt")
    assert resumed.ref_policy is None


@pytest.mark.parametrize("explicit", [True, False])
def test_reference_checkpoint_and_sync(tmp_path: Path, explicit: bool) -> None:
    options: dict[str, Any] = {"ref_policy": make_policy()} if explicit else {"kl_coef": 0.1}
    algorithm = make_algorithm(**options)
    with torch.no_grad():
        next(algorithm.policy.parameters()).add_(1.0)

    resumed = checkpoint_round_trip(algorithm, tmp_path / "before_sync.pt", **options)
    ref = resumed.ref_policy
    assert ref is not None
    assert not torch.equal(next(ref.parameters()), next(resumed.policy.parameters()))
    resumed.sync_ref_policy()
    assert resumed.ref_policy is ref
    torch.testing.assert_close(ref.module.state_dict(), resumed.policy.state_dict())
    synced = checkpoint_round_trip(resumed, tmp_path / "after_sync.pt", **options)
    for reference in (ref, synced.ref_policy):
        assert reference is not None
        assert all(not m.training for m in reference.module.modules())
        assert all(not p.requires_grad for p in reference.parameters())


def test_explicit_reference_without_kl() -> None:
    source = make_policy()
    algorithm = make_algorithm(ref_policy=source)
    assert algorithm.ref_policy is not None
    torch.testing.assert_close(algorithm.ref_policy.module.state_dict(), source.state_dict())
    assert "logp_ref" not in preprocess(algorithm, make_buffer()).get_keys()
    algorithm.to(dtype=torch.float64)
    assert all(p.dtype == torch.float64 for p in algorithm.ref_policy.parameters())
    assert all(p.dtype == torch.float32 for p in source.parameters())


def test_gradient_clipping() -> None:
    algorithm = make_algorithm(max_grad_norm=1e-4)
    with algorithm.policy.within_training_step():
        stats = algorithm.update(make_buffer(), batch_size=None, repeat=1)
    assert isinstance(stats, GRPOTrainingStats)
    assert stats.gradient_steps == 1 and stats.zero_std_group_fraction == 0.0
    assert stats.mean_group_std == pytest.approx((2 * 0.99 + 3 * 0.99**2) / 2)
    grads = [p.grad.flatten() for p in algorithm.policy.parameters() if p.grad is not None]
    assert torch.cat(grads).norm().item() == pytest.approx(1e-4, rel=1e-4)


@pytest.mark.parametrize("length", [1, 3])
def test_single_episode_and_empty_update(length: int) -> None:
    algorithm = make_algorithm()
    before = deepcopy(algorithm.policy.state_dict())
    with algorithm.policy.within_training_step():
        stats = algorithm.update(make_buffer((length,)), batch_size=None, repeat=1)
    assert isinstance(stats, GRPOTrainingStats)
    assert stats.loss.mean == stats.mean_group_std == 0
    assert stats.zero_std_group_fraction == 1
    assert stats.gradient_steps == 1
    torch.testing.assert_close(before, algorithm.policy.state_dict())
    empty = algorithm._update_with_batch(cast(RolloutBatchProtocol, Batch()), None, 1)
    assert all(value == 0 for value in empty.get_loss_stats_dict().values())


def test_grpo_resume(tmp_path: Path) -> None:
    def scheduled() -> GRPO:
        optim = AdamOptimizerFactory().with_lr_scheduler_factory(
            LRSchedulerFactoryLinear(
                max_epochs=3, epoch_num_steps=1, collection_step_num_env_steps=1
            )
        )
        return make_algorithm(optim=optim, kl_coef=0.1)

    def update(algorithm: GRPO) -> None:
        np.random.seed(7)
        with algorithm.policy.within_training_step():
            algorithm.update(buffer, batch_size=2, repeat=2)

    buffer = make_buffer()
    original = scheduled()
    update(original)
    checkpoint = tmp_path / "grpo.pt"
    torch.save(original.state_dict(), checkpoint)
    resumed = scheduled()
    resumed.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    torch.testing.assert_close(resumed.state_dict(), original.state_dict(), rtol=0, atol=0)
    update(original)
    update(resumed)
    torch.testing.assert_close(resumed.state_dict(), original.state_dict(), rtol=0, atol=0)


def make_cartpole(action_space: gym.Space) -> GRPO:
    policy = DiscreteActorPolicy(
        actor=Net(state_shape=4, action_shape=2, hidden_sizes=[32, 32]),
        action_space=action_space,
        deterministic_eval=True,
    )
    return GRPO(
        policy=policy,
        optim=AdamOptimizerFactory(lr=0.005),
        gamma=1.0,
        group_size=16,
        max_batchsize=4096,
    )


def get_args() -> Namespace:
    return Namespace(
        task="CartPole-v1",
        device="cpu",
        epoch=12,
        epoch_num_steps=1000,
        num_training_envs=16,
        num_test_envs=16,
        batch_size=128,
        threshold=195,
    )


def run_training_loop(
    args: Namespace, make_algorithm: Callable[[gym.Space], GRPO]
) -> tuple[GRPO, np.ndarray]:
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
        algorithm = make_algorithm(training_envs.action_space[0])
        episodes = max(2, args.num_training_envs)
        max_steps = gym.spec(args.task).max_episode_steps
        assert max_steps is not None
        buffer = VectorReplayBuffer(max_steps * episodes, len(training_envs))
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


def train(args: Namespace) -> tuple[GRPO, np.ndarray]:
    return run_training_loop(args, make_cartpole)


def test_grpo() -> None:
    args = get_args()
    _, returns = train(args)
    scores = returns.mean(axis=1)
    assert scores[0] < args.threshold <= scores[1:].max()


def test_grpo_determinism() -> None:
    AlgorithmDeterminismTest("discrete_grpo", train, get_args()).run()


def test_seeded_reproducibility() -> None:
    args = get_args()
    args.epoch, args.epoch_num_steps = 2, 1
    args.num_training_envs = args.num_test_envs = 2
    first, first_returns = train(args)
    second, second_returns = train(args)
    assert first_returns.shape == (3, 2)
    np.testing.assert_array_equal(first_returns, second_returns)
    torch.testing.assert_close(first.state_dict(), second.state_dict(), rtol=0, atol=0)
