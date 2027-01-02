import warnings
from typing import Any, Generic, TypeVar

import numba
import numpy as np
import torch
import torch.nn.functional as F

from tianshou.algorithm.modelfree.dqn import (
    DiscreteQLearningPolicy,
    QLearningOffPolicyAlgorithm,
)
from tianshou.algorithm.modelfree.reinforce import SimpleLossTrainingStats
from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import Batch, ReplayBuffer
from tianshou.data.types import RolloutBatchProtocol, TObs

_ONES_F32 = np.ones(1, dtype=np.float32)
_ONES_F64 = np.ones(1, dtype=np.float64)
_EMPTY_F32 = np.empty((0, 0, 0), dtype=np.float32)
_EMPTY_F64 = np.empty((0, 0, 0), dtype=np.float64)


@numba.njit(fastmath=True)
def _quantile_huber_elem_f32(
    target: np.ndarray,
    curr: np.ndarray,
    taus: np.ndarray,
    weight: np.ndarray,
    huber_out: np.ndarray,
    prio_out: np.ndarray,
    grad_curr: np.ndarray,
) -> float:
    b_size = target.shape[0]
    k_size = target.shape[2]
    t_b = taus.shape[0]
    w_len = weight.shape[0]
    has_grad = grad_curr.size > 0
    inv_b = 1.0 / b_size
    total_loss = 0.0
    for b in range(b_size):
        w = float(weight[b if w_len > 1 else 0])
        t_row = target[b, 0]
        c_row = curr[b, 0]
        tau_row = taus[b if t_b > 1 else 0, 0]
        if has_grad:
            g_row = grad_curr[b, 0]
        acc_prio = 0.0
        acc_huber = 0.0
        for i in range(k_size):
            u = float(t_row[i]) - float(c_row[i])
            au = abs(u)
            small = 1.0 if au < 1.0 else 0.0
            h = small * (0.5 * u * u) + (1.0 - small) * (au - 0.5)
            acc_prio += h
            sgn = 1.0 if u >= 0.0 else -1.0
            dh = small * u + (1.0 - small) * sgn
            tau = float(tau_row[i])
            pos = 1.0 if u > 0.0 else 0.0
            w_tau = pos * tau + (1.0 - pos) * (1.0 - tau)
            acc_huber += h * w_tau
            if has_grad:
                g_row[i] = -(w * inv_b) * dh * w_tau
        huber_out[b] = acc_huber
        prio_out[b] = acc_prio
        total_loss += w * huber_out[b]
    return total_loss * inv_b


@numba.njit(fastmath=True)
def _quantile_huber_elem_f64(
    target: np.ndarray,
    curr: np.ndarray,
    taus: np.ndarray,
    weight: np.ndarray,
    huber_out: np.ndarray,
    prio_out: np.ndarray,
    grad_curr: np.ndarray,
) -> float:
    b_size = target.shape[0]
    k_size = target.shape[2]
    t_b = taus.shape[0]
    w_len = weight.shape[0]
    has_grad = grad_curr.size > 0
    inv_b = 1.0 / b_size
    total_loss = 0.0
    for b in range(b_size):
        w = weight[b if w_len > 1 else 0]
        t_row = target[b, 0]
        c_row = curr[b, 0]
        tau_row = taus[b if t_b > 1 else 0, 0]
        if has_grad:
            g_row = grad_curr[b, 0]
        acc_prio = 0.0
        acc_huber = 0.0
        for i in range(k_size):
            u = t_row[i] - c_row[i]
            au = abs(u)
            small = 1.0 if au < 1.0 else 0.0
            h = small * (0.5 * u * u) + (1.0 - small) * (au - 0.5)
            acc_prio += h
            sgn = 1.0 if u >= 0.0 else -1.0
            dh = small * u + (1.0 - small) * sgn
            tau = tau_row[i]
            pos = 1.0 if u > 0.0 else 0.0
            w_tau = pos * tau + (1.0 - pos) * (1.0 - tau)
            acc_huber += h * w_tau
            if has_grad:
                g_row[i] = -(w * inv_b) * dh * w_tau
        huber_out[b] = acc_huber
        prio_out[b] = acc_prio
        total_loss += w * huber_out[b]
    return total_loss * inv_b


@numba.njit(fastmath=True)
def _quantile_huber_bcast_f32(
    target: np.ndarray,
    curr: np.ndarray,
    taus: np.ndarray,
    weight: np.ndarray,
    huber_out: np.ndarray,
    prio_out: np.ndarray,
    grad_curr: np.ndarray,
) -> float:
    b_size = target.shape[0]
    n_size = target.shape[1]
    k_size = curr.shape[2]
    t_b = taus.shape[0]
    t_n = taus.shape[1]
    w_len = weight.shape[0]
    has_grad = grad_curr.size > 0
    inv_n = 1.0 / n_size
    inv_bn = 1.0 / (b_size * n_size)
    total_loss = 0.0
    g_acc = np.empty(k_size, dtype=np.float64)
    for b in range(b_size):
        w = float(weight[b if w_len > 1 else 0])
        c_row = curr[b, 0]
        if has_grad:
            g_row = grad_curr[b, 0]
            for i in range(k_size):
                g_acc[i] = 0.0
        acc_prio = 0.0
        acc_huber = 0.0
        for j in range(n_size):
            t = float(target[b, j, 0])
            tau = float(taus[b if t_b > 1 else 0, j if t_n > 1 else 0, 0])
            one_m_tau = 1.0 - tau
            for i in range(k_size):
                u = t - float(c_row[i])
                au = abs(u)
                small = 1.0 if au < 1.0 else 0.0
                h = small * (0.5 * u * u) + (1.0 - small) * (au - 0.5)
                acc_prio += h
                sgn = 1.0 if u >= 0.0 else -1.0
                dh = small * u + (1.0 - small) * sgn
                pos = 1.0 if u > 0.0 else 0.0
                w_tau = pos * tau + (1.0 - pos) * one_m_tau
                acc_huber += h * w_tau
                if has_grad:
                    g_acc[i] += dh * w_tau
        huber_out[b] = acc_huber * inv_n
        prio_out[b] = acc_prio * inv_n
        total_loss += w * huber_out[b]
        if has_grad:
            scale = -w * inv_bn
            for i in range(k_size):
                g_row[i] = g_acc[i] * scale
    return total_loss / b_size


@numba.njit(fastmath=True)
def _quantile_huber_bcast_f64(
    target: np.ndarray,
    curr: np.ndarray,
    taus: np.ndarray,
    weight: np.ndarray,
    huber_out: np.ndarray,
    prio_out: np.ndarray,
    grad_curr: np.ndarray,
) -> float:
    b_size = target.shape[0]
    n_size = target.shape[1]
    k_size = curr.shape[2]
    t_b = taus.shape[0]
    t_n = taus.shape[1]
    w_len = weight.shape[0]
    has_grad = grad_curr.size > 0
    inv_n = 1.0 / n_size
    inv_bn = 1.0 / (b_size * n_size)
    total_loss = 0.0
    g_acc = np.empty(k_size, dtype=np.float64)
    for b in range(b_size):
        w = weight[b if w_len > 1 else 0]
        c_row = curr[b, 0]
        if has_grad:
            g_row = grad_curr[b, 0]
            for i in range(k_size):
                g_acc[i] = 0.0
        acc_prio = 0.0
        acc_huber = 0.0
        for j in range(n_size):
            t = target[b, j, 0]
            tau = taus[b if t_b > 1 else 0, j if t_n > 1 else 0, 0]
            one_m_tau = 1.0 - tau
            for i in range(k_size):
                u = t - c_row[i]
                au = abs(u)
                small = 1.0 if au < 1.0 else 0.0
                h = small * (0.5 * u * u) + (1.0 - small) * (au - 0.5)
                acc_prio += h
                sgn = 1.0 if u >= 0.0 else -1.0
                dh = small * u + (1.0 - small) * sgn
                pos = 1.0 if u > 0.0 else 0.0
                w_tau = pos * tau + (1.0 - pos) * one_m_tau
                acc_huber += h * w_tau
                if has_grad:
                    g_acc[i] += dh * w_tau
        huber_out[b] = acc_huber * inv_n
        prio_out[b] = acc_prio * inv_n
        total_loss += w * huber_out[b]
        if has_grad:
            scale = -w * inv_bn
            for i in range(k_size):
                g_row[i] = g_acc[i] * scale
    return total_loss / b_size


def _quantile_huber_loss_pt(
    target_dist: torch.Tensor,
    curr_dist: torch.Tensor,
    taus: torch.Tensor,
    weight: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dist_diff = F.smooth_l1_loss(target_dist, curr_dist, reduction="none")
    huber_loss = (
        (dist_diff * (taus - (target_dist - curr_dist).detach().le(0.0).float()).abs())
        .sum(-1)
        .mean(1)
    )
    loss = (huber_loss * weight).mean()
    priorities = dist_diff.detach().abs().sum(-1).mean(1)
    return loss, priorities


class _QuantileHuberLossFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        target_dist: torch.Tensor,
        curr_dist: torch.Tensor,
        taus: torch.Tensor,
        weight: torch.Tensor | float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_dtype = curr_dist.dtype
        target_c = (
            target_dist if target_dist.dtype == orig_dtype else target_dist.to(dtype=orig_dtype)
        ).contiguous()
        curr_c = curr_dist.contiguous()
        taus_c = (taus if taus.dtype == orig_dtype else taus.to(dtype=orig_dtype)).contiguous()
        b_size = target_c.shape[0]

        compute_dtype = (
            orig_dtype if orig_dtype in (torch.float32, torch.float64) else torch.float32
        )
        if isinstance(weight, torch.Tensor):
            w_np = weight.detach().reshape(-1).contiguous()
            if w_np.dtype != compute_dtype:
                w_np = w_np.to(dtype=compute_dtype)
            w_arr = w_np.numpy()
        else:
            w_arr = _ONES_F32 if compute_dtype == torch.float32 else _ONES_F64

        is_elem = target_c.shape == curr_c.shape
        need_grad = curr_dist.requires_grad
        if orig_dtype != compute_dtype:
            target_np = target_c.to(dtype=compute_dtype).numpy()
            curr_np = curr_c.detach().to(dtype=compute_dtype).numpy()
            taus_np = taus_c.to(dtype=compute_dtype).numpy()
        else:
            target_np = target_c.numpy()
            curr_np = curr_c.detach().numpy()
            taus_np = taus_c.numpy()

        huber_out = torch.empty(b_size, dtype=compute_dtype)
        prio_out = torch.empty(b_size, dtype=compute_dtype)
        grad_curr = torch.empty(curr_c.shape, dtype=compute_dtype) if need_grad else None

        if compute_dtype == torch.float64:
            kernel = _quantile_huber_elem_f64 if is_elem else _quantile_huber_bcast_f64
            grad_np = grad_curr.numpy() if grad_curr is not None else _EMPTY_F64
        else:
            kernel = _quantile_huber_elem_f32 if is_elem else _quantile_huber_bcast_f32
            grad_np = grad_curr.numpy() if grad_curr is not None else _EMPTY_F32

        total_loss = float(
            kernel(target_np, curr_np, taus_np, w_arr, huber_out.numpy(), prio_out.numpy(), grad_np)
        )
        if not isinstance(weight, torch.Tensor):
            total_loss *= float(weight)
            huber_out.mul_(float(weight))

        loss_t = torch.tensor(total_loss, dtype=compute_dtype)
        if orig_dtype != compute_dtype:
            prio_out = prio_out.to(dtype=orig_dtype)
        if grad_curr is not None:
            ctx.save_for_backward(grad_curr)
        ctx.orig_dtype = orig_dtype
        ctx.mark_non_differentiable(huber_out, prio_out)
        return loss_t, huber_out, prio_out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:
        grad_loss = grad_outputs[0]
        if not hasattr(ctx, "saved_tensors") or len(ctx.saved_tensors) == 0:
            return None, None, None, None
        (grad_curr,) = ctx.saved_tensors
        if grad_loss.dtype != grad_curr.dtype:
            grad_loss = grad_loss.to(dtype=grad_curr.dtype)
        grad_out = grad_curr * grad_loss
        if ctx.orig_dtype not in (torch.float32, torch.float64):
            grad_out = grad_out.to(dtype=ctx.orig_dtype)
        return None, grad_out, None, None


def _can_use_fused_quantile_huber(
    target_dist: torch.Tensor,
    curr_dist: torch.Tensor,
    taus: torch.Tensor,
    weight: torch.Tensor | float,
) -> bool:
    if (
        target_dist.device.type != "cpu"
        or curr_dist.device.type != "cpu"
        or taus.device.type != "cpu"
        or (isinstance(weight, torch.Tensor) and weight.device.type != "cpu")
    ):
        return False
    if target_dist.requires_grad or (isinstance(weight, torch.Tensor) and weight.requires_grad):
        return False
    if target_dist.ndim != 3 or curr_dist.ndim != 3 or taus.ndim != 3:
        return False
    b_size = target_dist.shape[0]
    if b_size == 0 or curr_dist.shape[0] != b_size:
        return False
    if taus.shape[0] not in (1, b_size):
        return False
    if isinstance(weight, torch.Tensor):
        w_numel = weight.numel()
        if w_numel != 1 and not (weight.ndim == 1 and w_numel == b_size):
            return False
    if target_dist.shape == curr_dist.shape:
        k_size = curr_dist.shape[2]
        return (
            curr_dist.shape[1] == 1
            and k_size > 0
            and taus.shape[1] == 1
            and taus.shape[2] == k_size
        )
    n_size = target_dist.shape[1]
    k_size = curr_dist.shape[2]
    return (
        n_size > 0
        and k_size > 0
        and target_dist.shape[2] == 1
        and curr_dist.shape[1] == 1
        and taus.shape[1] == n_size
        and taus.shape[2] in (1, k_size)
    )


def quantile_huber_loss(
    target_dist: torch.Tensor,
    curr_dist: torch.Tensor,
    taus: torch.Tensor,
    weight: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the quantile Huber loss and per-sample priority without materializing `(B, N, K)` temporaries."""
    if not _can_use_fused_quantile_huber(target_dist, curr_dist, taus, weight):
        return _quantile_huber_loss_pt(target_dist, curr_dist, taus, weight)
    loss_t, _, priorities = _QuantileHuberLossFn.apply(target_dist, curr_dist, taus, weight)
    return loss_t, priorities


def _gather_action_quantiles(logits: torch.Tensor, act: Any) -> torch.Tensor:
    """Select quantiles for the taken actions: `(B, A, K) -> (B, 1, K)`."""
    act_idx = (
        torch.as_tensor(act, dtype=torch.long, device=logits.device)
        .view(-1, 1, 1)
        .expand(-1, 1, logits.shape[2])
    )
    return logits.gather(1, act_idx)


class QRDQNPolicy(DiscreteQLearningPolicy):
    def compute_q_value(self, logits: torch.Tensor, mask: np.ndarray | None) -> torch.Tensor:
        return super().compute_q_value(logits.mean(2), mask)


TQRDQNPolicy = TypeVar("TQRDQNPolicy", bound=QRDQNPolicy)


class QRDQN(
    QLearningOffPolicyAlgorithm[TQRDQNPolicy],
    Generic[TQRDQNPolicy],
):
    """Implementation of Quantile Regression Deep Q-Network. arXiv:1710.10044."""

    def __init__(
        self,
        *,
        policy: TQRDQNPolicy,
        optim: OptimizerFactory,
        gamma: float = 0.99,
        num_quantiles: int = 200,
        n_step_return_horizon: int = 1,
        target_update_freq: int | None = None,
    ) -> None:
        """
        :param policy: the policy
        :param optim: the optimizer factory for the policy's model.
        :param gamma: the discount factor in [0, 1] for future rewards.
            This determines how much future rewards are valued compared to immediate ones.
            Lower values (closer to 0) make the agent focus on immediate rewards, creating "myopic"
            behavior. Higher values (closer to 1) make the agent value long-term rewards more,
            potentially improving performance in tasks where delayed rewards are important but
            increasing training variance by incorporating more environmental stochasticity.
            Typically set between 0.9 and 0.99 for most reinforcement learning tasks
        :param num_quantiles: the number of quantiles used to represent the return distribution for each action.
            Determines the granularity of the approximated distribution function.
            Higher values provide a more fine-grained approximation of the true return distribution but
            increase computational and memory requirements.
            Lower values reduce computational cost but may not capture the distribution accurately enough.
            The original QRDQN paper used 200 quantiles for Atari environments.
            Must be greater than 1, as at least two quantiles are needed to represent a distribution.
        :param n_step_return_horizon: the number of future steps (> 0) to consider when computing temporal
            difference (TD) targets. Controls the balance between TD learning and Monte Carlo methods:
            higher values reduce bias (by relying less on potentially inaccurate value estimates)
            but increase variance (by incorporating more environmental stochasticity and reducing
            the averaging effect). A value of 1 corresponds to standard TD learning with immediate
            bootstrapping, while very large values approach Monte Carlo-like estimation that uses
            complete episode returns.
        :param target_update_freq: gradient steps between target network updates.
            ``None`` uses the default of 0, which disables the target network.
        """
        assert num_quantiles > 1, f"num_quantiles should be greater than 1 but got: {num_quantiles}"
        super().__init__(
            policy=policy,
            optim=optim,
            gamma=gamma,
            n_step_return_horizon=n_step_return_horizon,
            target_update_freq=target_update_freq,
        )
        self.num_quantiles = num_quantiles
        tau = torch.linspace(0, 1, self.num_quantiles + 1)
        self.tau_hat = torch.nn.Parameter(
            ((tau[:-1] + tau[1:]) / 2).view(1, -1, 1),
            requires_grad=False,
        )
        warnings.filterwarnings("ignore", message="Using a target size")

    @staticmethod
    def _select_target_quantiles(
        next_dist: torch.Tensor, act: np.ndarray, obs_next: TObs
    ) -> torch.Tensor:
        next_q = _gather_action_quantiles(next_dist, act).squeeze(1)
        mask = getattr(obs_next, "mask", None)
        if mask is not None:
            # An empty action set contributes zero, even if all raw quantiles are -inf.
            has_action = torch.as_tensor(mask.any(-1), dtype=torch.bool, device=next_q.device)
            next_q.masked_fill_(~has_action.unsqueeze(-1), 0.0)
        return next_q

    def _target_q(self, buffer: ReplayBuffer, indices: np.ndarray) -> torch.Tensor:
        obs_next_batch = Batch(
            obs=buffer[indices].obs_next,
            info=[None] * len(indices),
        )  # obs_next: s_{t+n}
        result = self.policy(obs_next_batch)
        next_dist = result.logits
        if self.use_target_network:
            next_dist = self.policy(obs_next_batch, model=self.model_old).logits
        return self._select_target_quantiles(next_dist, result.act, obs_next_batch.obs)

    def _update_with_batch(
        self,
        batch: RolloutBatchProtocol,
    ) -> SimpleLossTrainingStats:
        self._periodically_update_lagged_network_weights()
        weight = batch.pop("weight", 1.0)
        logits = self.policy(batch).logits
        curr_dist = _gather_action_quantiles(logits, batch.act)
        target_dist = batch.returns.unsqueeze(1)
        loss, priorities = quantile_huber_loss(target_dist, curr_dist, self.tau_hat, weight)
        # ref: https://github.com/ku2482/fqf-iqn-qrdqn.pytorch/
        # blob/master/fqf_iqn_qrdqn/agent/qrdqn_agent.py L130
        batch.weight = priorities  # prio-buffer
        self.optim.step(loss)

        return SimpleLossTrainingStats(loss=loss.item())
