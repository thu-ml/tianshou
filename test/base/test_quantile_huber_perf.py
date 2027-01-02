import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import FQF, IQN, QRDQN, DiscreteCQL
from tianshou.algorithm.modelfree.fqf import FQFPolicy, FQFTrainingStats
from tianshou.algorithm.modelfree.iqn import IQNPolicy
from tianshou.algorithm.modelfree.qrdqn import (
    QRDQNPolicy,
    _quantile_huber_loss_pt,
    quantile_huber_loss,
)
from tianshou.algorithm.modelfree.reinforce import SimpleLossTrainingStats
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, PrioritizedReplayBuffer, ReplayBuffer
from tianshou.utils.net.common import Net
from tianshou.utils.net.discrete import (
    FractionProposalNetwork,
    FullQuantileFunction,
    ImplicitQuantileNetwork,
)
from tianshou.utils.torch_utils import policy_within_training_step


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("weight_kind", ["scalar", "tensor_1d", "scalar_tensor"])
@pytest.mark.parametrize("requires_grad", [True, False])
def test_quantile_huber_elementwise_equivalence(
    dtype: torch.dtype,
    weight_kind: str,
    requires_grad: bool,
) -> None:
    torch.manual_seed(0)
    b_size, k_size = 16, 32
    target = torch.randn(b_size, 1, k_size, dtype=dtype)
    # Include exact 0.0, exact +-1.0, small (<1), and large (>1) residuals
    target[0, 0, 0] = 0.0
    target[0, 0, 1] = 1.0
    target[0, 0, 2] = -1.0
    curr_base = torch.randn(b_size, 1, k_size, dtype=dtype)
    curr_base[0, 0, 0] = 0.0
    curr_base[0, 0, 1] = 0.0
    curr_base[0, 0, 2] = 0.0
    taus = torch.linspace(0.5 / k_size, 1.0 - 0.5 / k_size, k_size, dtype=dtype).view(1, 1, k_size)

    weight: torch.Tensor | float
    if weight_kind == "scalar":
        weight = 1.0
    elif weight_kind == "tensor_1d":
        weight = torch.rand(b_size, dtype=dtype) + 0.5
    else:
        weight = torch.tensor(0.75, dtype=dtype)

    curr_ref = curr_base.clone().requires_grad_(requires_grad)
    curr_opt = curr_base.clone().requires_grad_(requires_grad)

    ref_loss, ref_prio = _quantile_huber_loss_pt(target, curr_ref, taus, weight)
    opt_loss, opt_prio = quantile_huber_loss(target, curr_opt, taus, weight)

    tol = 3e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
    torch.testing.assert_close(opt_loss, ref_loss, rtol=tol, atol=tol)
    torch.testing.assert_close(opt_prio, ref_prio, rtol=tol, atol=tol)
    assert opt_loss.dtype == ref_loss.dtype
    assert opt_prio.dtype == ref_prio.dtype

    # PyTorch CPU smooth_l1_loss backward is not implemented for float16
    if requires_grad and dtype != torch.float16:
        ref_loss.backward()
        opt_loss.backward()
        assert curr_opt.grad is not None
        assert curr_ref.grad is not None
        torch.testing.assert_close(curr_opt.grad, curr_ref.grad, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("weight_kind", ["scalar", "tensor"])
def test_quantile_huber_broadcast_equivalence(
    dtype: torch.dtype,
    weight_kind: str,
) -> None:
    torch.manual_seed(1)
    b_size, n_size, k_size = 8, 16, 12
    target = torch.randn(b_size, n_size, 1, dtype=dtype)
    curr_base = torch.randn(b_size, 1, k_size, dtype=dtype)
    taus = torch.linspace(0.5 / n_size, 1.0 - 0.5 / n_size, n_size, dtype=dtype).view(1, n_size, 1)
    weight: torch.Tensor | float = (
        (torch.rand(b_size, dtype=dtype) + 0.5) if weight_kind == "tensor" else 1.0
    )

    curr_ref = curr_base.clone().requires_grad_(True)
    curr_opt = curr_base.clone().requires_grad_(True)

    ref_loss, ref_prio = _quantile_huber_loss_pt(target, curr_ref, taus, weight)
    opt_loss, opt_prio = quantile_huber_loss(target, curr_opt, taus, weight)

    tol = 3e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
    torch.testing.assert_close(opt_loss, ref_loss, rtol=tol, atol=tol)
    torch.testing.assert_close(opt_prio, ref_prio, rtol=tol, atol=tol)

    # PyTorch CPU smooth_l1_loss backward is not implemented for float16
    if dtype != torch.float16:
        ref_loss.backward()
        opt_loss.backward()
        assert curr_opt.grad is not None
        assert curr_ref.grad is not None
        torch.testing.assert_close(curr_opt.grad, curr_ref.grad, rtol=tol, atol=tol)


def test_quantile_huber_fallbacks_and_nan() -> None:
    torch.manual_seed(2)
    target = torch.randn(4, 5, 1, requires_grad=True)
    curr = torch.randn(4, 1, 6, requires_grad=True)
    taus = torch.linspace(0.1, 0.9, 5).view(1, 5, 1)
    weight = (torch.rand(4) + 0.5).requires_grad_(True)

    # Fallback when both target and weight require grad
    curr_ref = curr.detach().clone().requires_grad_(True)
    ref_loss, ref_prio = _quantile_huber_loss_pt(target, curr_ref, taus, weight)
    opt_loss, opt_prio = quantile_huber_loss(target, curr, taus, weight)
    torch.testing.assert_close(opt_loss, ref_loss)
    torch.testing.assert_close(opt_prio, ref_prio)

    (ref_loss + weight.sum()).backward()
    (opt_loss + weight.sum()).backward()
    torch.testing.assert_close(curr.grad, curr_ref.grad)
    assert target.grad is not None
    assert weight.grad is not None

    # NaN propagation in fused kernel
    target_nan = torch.tensor([[[float("nan")], [1.0]]], dtype=torch.float32)
    curr_nan = torch.tensor([[[0.5, 0.5]]], dtype=torch.float32, requires_grad=True)
    taus_nan = torch.tensor([[[0.25], [0.75]]], dtype=torch.float32)
    nan_loss, nan_prio = quantile_huber_loss(target_nan, curr_nan, taus_nan, 1.0)
    assert torch.isnan(nan_loss)
    assert torch.isnan(nan_prio).all()
    nan_loss.backward()
    assert curr_nan.grad is not None
    assert torch.isnan(curr_nan.grad).all()


def _make_algo_and_buffer(algo_cls: type[QRDQN], use_per: bool) -> tuple[QRDQN, ReplayBuffer]:
    torch.manual_seed(10)
    space: gym.spaces.Discrete = gym.spaces.Discrete(4)
    optim = AdamOptimizerFactory(lr=1e-3)
    if algo_cls is QRDQN:
        model = Net(state_shape=6, action_shape=4, hidden_sizes=[16], num_atoms=16)
        policy = QRDQNPolicy(model=model, action_space=space)
        algo: QRDQN = QRDQN(policy=policy, optim=optim, num_quantiles=16, target_update_freq=5)
    elif algo_cls is IQN:
        model = ImplicitQuantileNetwork(
            preprocess_net=Net(state_shape=6, hidden_sizes=[16]),
            action_shape=4,
            num_cosines=8,
        )
        policy = IQNPolicy(
            model=model,
            action_space=space,
            sample_size=8,
            online_sample_size=8,
            target_sample_size=8,
        )
        algo = IQN(policy=policy, optim=optim, num_quantiles=16, target_update_freq=5)
    elif algo_cls is FQF:
        model = FullQuantileFunction(
            preprocess_net=Net(state_shape=6, hidden_sizes=[16]),
            action_shape=4,
            num_cosines=8,
        )
        fpn = FractionProposalNetwork(8, 16)
        policy = FQFPolicy(model=model, fraction_model=fpn, action_space=space)
        algo = FQF(
            policy=policy,
            optim=optim,
            fraction_optim=optim,
            num_fractions=8,
            target_update_freq=5,
        )
    else:
        model = Net(state_shape=6, action_shape=4, hidden_sizes=[16], num_atoms=16)
        policy = QRDQNPolicy(model=model, action_space=space)
        algo = DiscreteCQL(
            policy=policy,
            optim=optim,
            min_q_weight=1.0,
            num_quantiles=16,
            target_update_freq=5,
        )

    buf: ReplayBuffer = (
        PrioritizedReplayBuffer(size=64, alpha=0.6, beta=0.4) if use_per else ReplayBuffer(size=64)
    )
    for i in range(32):
        buf.add(
            Batch(
                obs=np.random.randn(6).astype(np.float32),
                obs_next=np.random.randn(6).astype(np.float32),
                act=i % 4,
                rew=float(np.random.randn()),
                terminated=(i % 8 == 7),
                truncated=False,
            ),
        )
    return algo, buf


@pytest.mark.parametrize("algo_cls", [QRDQN, IQN, FQF, DiscreteCQL])
@pytest.mark.parametrize("use_per", [False, True])
def test_end_to_end_quantile_algorithms_update(algo_cls: type[QRDQN], use_per: bool) -> None:
    algo, buf = _make_algo_and_buffer(algo_cls, use_per)
    with policy_within_training_step(algo.policy):
        for _ in range(3):
            stats = algo._update(8, buf, algo._update_with_batch)
            assert isinstance(stats, SimpleLossTrainingStats | FQFTrainingStats)
            assert np.isfinite(stats.loss)
