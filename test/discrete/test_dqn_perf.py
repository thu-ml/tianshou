from typing import Any, cast

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import BDQN, DQN
from tianshou.algorithm.modelfree.bdqn import BDQNPolicy
from tianshou.algorithm.modelfree.dqn import (
    DiscreteQLearningPolicy,
    SimpleLossTrainingStats,
    _fused_masked_argmax,
    _uses_default_discrete_q_forward,
)
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, PrioritizedReplayBuffer, ReplayBuffer, VectorReplayBuffer
from tianshou.utils.net.common import BranchingNet, Net
from tianshou.utils.torch_utils import policy_within_training_step


class _FixedQModel(torch.nn.Module):
    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.logits = torch.nn.Parameter(logits.clone())

    def forward(self, obs: Any, state: Any = None, info: Any = None) -> tuple[torch.Tensor, Any]:
        return self.logits, state


class _FixedBDQNModel(torch.nn.Module):
    num_branches = 3
    action_per_branch = 4

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.logits = torch.nn.Parameter(logits.clone())

    def forward(self, obs: Any, state: Any = None, info: Any = None) -> tuple[torch.Tensor, Any]:
        return self.logits, state


def _ref_masked_argmax(scores: torch.Tensor, mask: np.ndarray) -> np.ndarray:
    unavailable = torch.as_tensor(mask == 0, device=scores.device)
    minimum = torch.finfo(scores.dtype).min
    masked = scores.masked_fill(unavailable, minimum)
    legal = torch.as_tensor(mask != 0, device=scores.device)
    best = masked == masked.amax(dim=-1, keepdim=True)
    return torch.where(legal, best.int(), -1).argmax(dim=-1).numpy()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("ndim", [2, 3])
def test_fused_masked_argmax_edge_cases(dtype: torch.dtype, ndim: int) -> None:
    torch.manual_seed(0)
    shape: tuple[int, ...] = (16, 8) if ndim == 2 else (6, 3, 8)
    scores = torch.randn(*shape, dtype=dtype)
    mask = (np.random.rand(*shape) > 0.35).astype(bool)
    minimum = float(torch.finfo(dtype).min)

    def _idx(row: int) -> tuple[int, ...]:
        return (row,) if ndim == 2 else (row, 0)

    # Row 0: all masked (illegal scores include huge values and NaN)
    mask[_idx(0)] = False
    scores[_idx(0)] = torch.tensor(
        [1e6, float("nan"), float("inf"), minimum, -1e6, 42.0, 0.0, -5.0], dtype=dtype
    )
    # Row 1: legal action at exact finfo.min, illegal action at +1e6
    mask[_idx(1)] = np.array([False, True, False, True, False, False, False, False])
    scores[_idx(1)] = torch.tensor(
        [1e6, minimum, 1e6, minimum - 1.0, 1e6, 1e6, 1e6, 1e6], dtype=dtype
    )
    # Row 2: ties among legal actions (must pick first legal tie)
    mask[_idx(2)] = np.array([False, True, True, False, True, False, False, False])
    scores[_idx(2)] = torch.tensor([100.0, 5.0, 5.0, 99.0, 5.0, 100.0, 100.0, 100.0], dtype=dtype)
    # Row 3: legal NaN alongside finite legal actions (matches upstream: picks first legal)
    mask[_idx(3)] = np.array([False, True, True, False, True, False, False, False])
    scores[_idx(3)] = torch.tensor(
        [100.0, 1.0, float("nan"), 100.0, 5.0, 0.0, 0.0, 0.0], dtype=dtype
    )
    # Row 4: -0.0 and +0.0 tie
    mask[_idx(4)] = np.array([False, True, True, False, False, False, False, False])
    scores[_idx(4)] = torch.tensor([10.0, -0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0], dtype=dtype)

    act_t, has_action_t = _fused_masked_argmax(scores, mask)
    act_ref = _ref_masked_argmax(scores, mask)
    np.testing.assert_array_equal(act_t.numpy(), act_ref)
    np.testing.assert_array_equal(has_action_t.numpy(), mask.any(axis=-1))

    # Also test through DiscreteQLearningPolicy._greedy_action and uint8 / non-contiguous masks
    assert np.array_equal(
        DiscreteQLearningPolicy._greedy_action(scores, mask.astype(np.uint8)),
        act_ref,
    )
    assert np.array_equal(
        DiscreteQLearningPolicy._greedy_action(scores, cast(Any, torch.as_tensor(mask))),
        act_ref,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_greedy_action_low_precision_fallback(dtype: torch.dtype) -> None:
    torch.manual_seed(1)
    minimum = float(torch.finfo(dtype).min)
    scores = torch.randn(8, 6, dtype=dtype)
    mask = np.array(
        [
            [False, True, False, True, False, False],
            [False, False, False, False, False, False],
            [True, True, True, True, True, True],
            [False, True, False, False, False, False],
            [True, False, True, False, False, False],
            [False, False, True, True, False, False],
            [True, True, False, False, True, False],
            [False, False, False, False, True, True],
        ],
        dtype=bool,
    )
    scores[0] = torch.tensor([100.0, minimum, 100.0, -10.0, 100.0, 100.0], dtype=dtype)
    policy = DiscreteQLearningPolicy(
        model=_FixedQModel(scores),
        action_space=gym.spaces.Discrete(6),
    )
    with torch.no_grad():
        act_opt = policy._greedy_action(scores, mask)
    # Compare with exact upstream _greedy_action fallback formula
    legal = torch.as_tensor(mask != 0)
    best = scores == scores.amax(dim=-1, keepdim=True)
    act_ref = torch.where(legal, best.int(), -1).argmax(dim=-1).numpy()
    np.testing.assert_array_equal(act_opt, act_ref)


def test_sample_unmasked_actions_distribution_and_determinism() -> None:
    action_num = 17
    policy = DiscreteQLearningPolicy(
        model=_FixedQModel(torch.zeros(2, action_num)),
        action_space=gym.spaces.Discrete(action_num),
    )
    np.random.seed(123)
    a1 = policy._sample_unmasked_actions((256,))
    np.random.seed(123)
    a2 = policy._sample_unmasked_actions((256,))
    np.testing.assert_array_equal(a1, a2)
    assert a1.shape == (256,)
    assert a1.min() >= 0 and a1.max() < action_num
    # Confirm all bins are hit reasonably uniformly
    counts = np.bincount(a1, minlength=action_num)
    assert (counts > 0).all()


@pytest.mark.parametrize("huber_delta", [None, 1.0])
@pytest.mark.parametrize("use_per", [False, True])
def test_dqn_update_and_targets_equivalence(
    huber_delta: float | None,
    use_per: bool,
) -> None:
    def _run() -> tuple[float, np.ndarray, dict[str, torch.Tensor]]:
        torch.manual_seed(7)
        np.random.seed(7)
        model = Net(state_shape=4, action_shape=6, hidden_sizes=[32, 32])
        policy = DiscreteQLearningPolicy(
            model=model,
            action_space=gym.spaces.Discrete(6),
            eps_training=0.2,
        )
        algo = DQN(
            policy=policy,
            optim=AdamOptimizerFactory(lr=1e-3),
            gamma=0.95,
            n_step_return_horizon=1,
            target_update_freq=2,
            is_double=True,
            huber_loss_delta=huber_delta,
        )
        buf: ReplayBuffer
        if use_per:
            buf = PrioritizedReplayBuffer(32, alpha=0.6, beta=0.4)
        else:
            buf = ReplayBuffer(32)
        for _ in range(32):
            buf.add(
                Batch(
                    obs=np.random.randn(4).astype(np.float32),
                    act=int(np.random.randint(0, 6)),
                    rew=float(np.random.randn()),
                    terminated=bool(np.random.rand() < 0.2),
                    truncated=False,
                    obs_next=np.random.randn(4).astype(np.float32),
                )
            )
        with policy_within_training_step(policy):
            st = algo.update(buf, sample_size=16)
        assert isinstance(st, SimpleLossTrainingStats)
        prio = (
            np.asarray(buf.weight)[np.arange(len(buf))].copy()
            if isinstance(buf, PrioritizedReplayBuffer)
            else np.zeros(0, dtype=np.float32)
        )
        sd = {
            k: v.detach().clone()
            for k, v in algo.state_dict().items()
            if isinstance(v, torch.Tensor)
        }
        return st.loss, prio, sd

    loss1, prio1, sd1 = _run()
    loss2, prio2, sd2 = _run()
    assert np.isfinite(loss1) and loss1 == pytest.approx(loss2, rel=0.0, abs=0.0)
    np.testing.assert_allclose(prio1, prio2)
    for k in sd1:
        torch.testing.assert_close(sd1[k], sd2[k], rtol=0.0, atol=0.0)


def test_dqn_masked_targets_all_masked_and_subclass_dispatch() -> None:
    torch.manual_seed(2)
    q_online = torch.tensor([[10.0, 1.0, 2.0], [1.0, 2.0, 3.0]], requires_grad=True)
    model = _FixedQModel(q_online)
    policy = DiscreteQLearningPolicy(model=model, action_space=gym.spaces.Discrete(3))
    algo = DQN(policy=policy, optim=AdamOptimizerFactory(lr=1e-3), gamma=0.9, target_update_freq=0)

    # Masked observations: row 0 has legal actions {1, 2}, row 1 has NO legal actions and -inf logits
    buf = VectorReplayBuffer(total_size=2, buffer_num=2)
    buf.add(
        Batch(
            obs=Batch(obs=np.zeros((2, 3)), mask=np.ones((2, 3), dtype=bool)),
            act=[1, 0],
            rew=[1.0, 2.0],
            terminated=[False, False],
            truncated=[False, False],
            obs_next=Batch(
                obs=np.zeros((2, 3)),
                mask=np.array([[False, True, True], [False, False, False]]),
            ),
        )
    )
    batch, idx = buf.sample(0)
    returns = algo._preprocess_batch(batch, buf, idx).returns
    # Row 0: rew=1.0 + 0.9 * max(1.0, 2.0) = 2.8; Row 1: all masked -> 2.0
    torch.testing.assert_close(returns, torch.tensor([[2.8], [2.0]]))

    # Verify custom subclass overriding forward or compute_q_value is still called
    called: list[str] = []

    class _CustomPolicy(DiscreteQLearningPolicy[Any]):
        def forward(self, batch: Any, state: Any = None, model: Any = None) -> Any:
            called.append("forward")
            return super().forward(batch, state=state, model=model)

    cpol = _CustomPolicy(model=_FixedQModel(q_online.detach()), action_space=gym.spaces.Discrete(3))
    assert not _uses_default_discrete_q_forward(cpol)
    calgo = DQN(policy=cpol, optim=AdamOptimizerFactory(lr=1e-2), gamma=0.9)
    cbatch = Batch(
        obs=torch.zeros(2, 3),
        obs_next=torch.zeros(2, 3),
        act=np.array([0, 1]),
        rew=np.array([1.0, 1.0]),
        returns=np.array([1.0, 1.0]),
        terminated=np.array([True, True]),
        truncated=np.array([False, False]),
        info={},
    )
    with policy_within_training_step(cpol):
        calgo._update_with_batch(cbatch)
    assert "forward" in called

    # Instance-level monkeypatch also disables the fast path
    mpol = DiscreteQLearningPolicy(
        model=_FixedQModel(q_online.detach()), action_space=gym.spaces.Discrete(3)
    )
    assert _uses_default_discrete_q_forward(mpol)
    mpol.compute_q_value = lambda logits, mask: logits  # type: ignore[method-assign]
    assert not _uses_default_discrete_q_forward(mpol)


def test_bdqn_fast_update_and_expanded_returns() -> None:
    torch.manual_seed(3)
    q_3d = torch.randn(8, 3, 4, requires_grad=True)
    model = _FixedBDQNModel(q_3d)
    policy = BDQNPolicy(
        model=cast(BranchingNet, model),
        action_space=gym.spaces.MultiDiscrete([4, 4, 4]),
    )
    algo = BDQN(
        policy=policy,
        optim=AdamOptimizerFactory(lr=0.0),
        gamma=0.5,
        target_update_freq=0,
    )
    act = np.random.randint(0, 4, size=(8, 3))
    base_returns = torch.randn(8)
    expanded_returns = base_returns[:, None, None].expand(-1, 3, 4)
    assert expanded_returns.stride(-1) == 0

    # Compare expanded-returns fast path against general materialized 3D returns
    q_ref = q_3d.detach().clone().requires_grad_(True)
    act_t = torch.as_tensor(act, dtype=torch.long).unsqueeze(-1)
    q_sel = q_ref.gather(-1, act_t)
    td_err = (expanded_returns.gather(-1, act_t) - q_sel).squeeze(-1)
    td_err.pow(2).mean().backward()

    batch = Batch(
        obs=torch.zeros(8, 3, 4),
        obs_next=torch.zeros(8, 3, 4),
        act=act,
        returns=expanded_returns,
    )
    with policy_within_training_step(policy):
        stats = algo._update_with_batch(batch)
    assert isinstance(stats, SimpleLossTrainingStats)
    assert stats.loss == pytest.approx(td_err.pow(2).mean().item(), rel=1e-6, abs=1e-6)
    assert model.logits.grad is not None and q_ref.grad is not None
    torch.testing.assert_close(model.logits.grad, q_ref.grad, rtol=1e-6, atol=1e-6)

    # Also verify non-expanded 3D returns path (stride != 0) matches
    general_returns = torch.randn(8, 3, 4)
    batch2 = Batch(
        obs=torch.zeros(8, 3, 4),
        obs_next=torch.zeros(8, 3, 4),
        act=act,
        returns=general_returns,
    )
    with policy_within_training_step(policy):
        algo._update_with_batch(batch2)
    expected_prio = (
        (general_returns.gather(-1, act_t) - q_3d.detach().gather(-1, act_t))
        .squeeze(-1)
        .abs()
        .sum(-1)
    )
    torch.testing.assert_close(batch2.weight, expected_prio)
