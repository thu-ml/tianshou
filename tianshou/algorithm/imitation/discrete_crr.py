from dataclasses import dataclass
from typing import Any, Literal

import numba
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import ModuleList

from tianshou.algorithm.algorithm_base import (
    LaggedNetworkFullUpdateAlgorithmMixin,
    OfflineAlgorithm,
)
from tianshou.algorithm.modelfree.reinforce import (
    DiscountedReturnComputation,
    DiscreteActorPolicy,
    SimpleLossTrainingStats,
)
from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import ReplayBuffer, to_torch, to_torch_as
from tianshou.data.types import BatchWithReturnsProtocol, RolloutBatchProtocol
from tianshou.utils.lagged_network import EvalModeModuleWrapper
from tianshou.utils.net.discrete import DiscreteCritic

_CRR_MODE_BINARY = 0
_CRR_MODE_EXP = 1
_CRR_MODE_ALL = 2
_CRR_MODE_MAP: dict[str, int] = {
    "binary": _CRR_MODE_BINARY,
    "exp": _CRR_MODE_EXP,
    "all": _CRR_MODE_ALL,
}


@numba.njit(fastmath=True)
def _crr_weight(adv: float, mode: int, beta: float, ratio_ub: float) -> float:
    if mode == _CRR_MODE_BINARY:
        return 1.0 if adv > 0.0 else 0.0
    if mode == _CRR_MODE_EXP:
        val = np.exp(adv / beta)
        if val < 0.0:
            return 0.0
        if val > ratio_ub:
            return ratio_ub
        return float(val)
    return 1.0


@numba.njit(fastmath=True)
def _crr_fused_elem_f32(
    q_t: np.ndarray,
    act: np.ndarray,
    act_target: np.ndarray,
    target_q: np.ndarray,
    target_logits: np.ndarray,
    rew: np.ndarray,
    bootstrap: np.ndarray,
    gamma: float,
    mode: int,
    beta: float,
    ratio_ub: float,
    min_q_w: float,
    need_grad: bool,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    b_size, n_actions = q_t.shape
    inv_b = 1.0 / b_size
    inv_b_cql = min_q_w / b_size

    grad_q = (
        np.zeros((b_size, n_actions), dtype=np.float32)
        if need_grad
        else np.empty((0, 0), dtype=np.float32)
    )
    grad_at = (
        np.zeros((b_size, n_actions), dtype=np.float32)
        if need_grad
        else np.empty((0, 0), dtype=np.float32)
    )
    buf1 = np.empty(n_actions, dtype=np.float64)
    buf2 = np.empty(n_actions, dtype=np.float64)

    actor_loss = 0.0
    critic_loss = 0.0
    cql_loss = 0.0

    for b in range(b_size):
        act_b = act[b]
        qa_b = float(q_t[b, act_b])

        # 1. Critic target: 0.5 * MSE(qa_b, rew + gamma * E_pi_old[Q_old])
        if bootstrap[b]:
            m_t = float(target_logits[b, 0])
            for a in range(1, n_actions):
                v = float(target_logits[b, a])
                if v > m_t:
                    m_t = v
            s_t = 0.0
            for a in range(n_actions):
                e = np.exp(float(target_logits[b, a]) - m_t)
                buf1[a] = e
                s_t += e
            inv_st = 1.0 / s_t
            etq = 0.0
            for a in range(n_actions):
                etq += (buf1[a] * inv_st) * float(target_q[b, a])
            tgt = float(rew[b]) + gamma * etq
        else:
            tgt = float(rew[b])

        diff_c = qa_b - tgt
        critic_loss += diff_c * diff_c
        if need_grad:
            grad_q[b, act_b] = np.float32(diff_c * inv_b)

        # 2. Actor policy: softmax(act_target[b]), expected_policy_q, and NLL weighting
        m_a = float(act_target[b, 0])
        for a in range(1, n_actions):
            v = float(act_target[b, a])
            if v > m_a:
                m_a = v
        s_a = 0.0
        for a in range(n_actions):
            e = np.exp(float(act_target[b, a]) - m_a)
            buf1[a] = e
            s_a += e
        inv_sa = 1.0 / s_a
        epq = 0.0
        for a in range(n_actions):
            p = buf1[a] * inv_sa
            buf1[a] = p
            epq += p * float(q_t[b, a])
        nll_b = (m_a + np.log(s_a)) - float(act_target[b, act_b])
        c_b = _crr_weight(qa_b - epq, mode, beta, ratio_ub)
        actor_loss += nll_b * c_b

        # 3. CQL regularizer: logsumexp(q_t[b]) - qa_b
        m_q = float(q_t[b, 0])
        for a in range(1, n_actions):
            v = float(q_t[b, a])
            if v > m_q:
                m_q = v
        s_q = 0.0
        for a in range(n_actions):
            e = np.exp(float(q_t[b, a]) - m_q)
            buf2[a] = e
            s_q += e
        cql_loss += (m_q + np.log(s_q)) - qa_b

        if need_grad:
            scale_a = c_b * inv_b
            inv_sq = inv_b_cql / s_q
            for a in range(n_actions):
                grad_at[b, a] = np.float32(scale_a * (buf1[a] - (1.0 if a == act_b else 0.0)))
                gq_val = float(grad_q[b, a]) + (
                    buf2[a] * inv_sq - (inv_b_cql if a == act_b else 0.0)
                )
                grad_q[b, a] = np.float32(gq_val)

    return (
        actor_loss * inv_b,
        0.5 * critic_loss * inv_b,
        cql_loss * inv_b,
        grad_q,
        grad_at,
    )


@numba.njit(fastmath=True)
def _crr_fused_elem_f64(
    q_t: np.ndarray,
    act: np.ndarray,
    act_target: np.ndarray,
    target_q: np.ndarray,
    target_logits: np.ndarray,
    rew: np.ndarray,
    bootstrap: np.ndarray,
    gamma: float,
    mode: int,
    beta: float,
    ratio_ub: float,
    min_q_w: float,
    need_grad: bool,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    b_size, n_actions = q_t.shape
    inv_b = 1.0 / b_size
    inv_b_cql = min_q_w / b_size

    grad_q = (
        np.zeros((b_size, n_actions), dtype=np.float64)
        if need_grad
        else np.empty((0, 0), dtype=np.float64)
    )
    grad_at = (
        np.zeros((b_size, n_actions), dtype=np.float64)
        if need_grad
        else np.empty((0, 0), dtype=np.float64)
    )
    buf1 = np.empty(n_actions, dtype=np.float64)
    buf2 = np.empty(n_actions, dtype=np.float64)

    actor_loss = 0.0
    critic_loss = 0.0
    cql_loss = 0.0

    for b in range(b_size):
        act_b = act[b]
        qa_b = q_t[b, act_b]

        if bootstrap[b]:
            m_t = target_logits[b, 0]
            for a in range(1, n_actions):
                v = target_logits[b, a]
                if v > m_t:
                    m_t = v
            s_t = 0.0
            for a in range(n_actions):
                e = np.exp(target_logits[b, a] - m_t)
                buf1[a] = e
                s_t += e
            inv_st = 1.0 / s_t
            etq = 0.0
            for a in range(n_actions):
                etq += (buf1[a] * inv_st) * target_q[b, a]
            tgt = rew[b] + gamma * etq
        else:
            tgt = rew[b]

        diff_c = qa_b - tgt
        critic_loss += diff_c * diff_c
        if need_grad:
            grad_q[b, act_b] = diff_c * inv_b

        m_a = act_target[b, 0]
        for a in range(1, n_actions):
            v = act_target[b, a]
            if v > m_a:
                m_a = v
        s_a = 0.0
        for a in range(n_actions):
            e = np.exp(act_target[b, a] - m_a)
            buf1[a] = e
            s_a += e
        inv_sa = 1.0 / s_a
        epq = 0.0
        for a in range(n_actions):
            p = buf1[a] * inv_sa
            buf1[a] = p
            epq += p * float(q_t[b, a])
        nll_b = (m_a + np.log(s_a)) - act_target[b, act_b]
        c_b = _crr_weight(qa_b - epq, mode, beta, ratio_ub)
        actor_loss += nll_b * c_b

        m_q = q_t[b, 0]
        for a in range(1, n_actions):
            v = q_t[b, a]
            if v > m_q:
                m_q = v
        s_q = 0.0
        for a in range(n_actions):
            e = np.exp(q_t[b, a] - m_q)
            buf2[a] = e
            s_q += e
        cql_loss += (m_q + np.log(s_q)) - qa_b

        if need_grad:
            scale_a = c_b * inv_b
            inv_sq = inv_b_cql / s_q
            for a in range(n_actions):
                grad_at[b, a] = scale_a * (buf1[a] - (1.0 if a == act_b else 0.0))
                grad_q[b, a] += buf2[a] * inv_sq - (inv_b_cql if a == act_b else 0.0)

    return (
        actor_loss * inv_b,
        0.5 * critic_loss * inv_b,
        cql_loss * inv_b,
        grad_q,
        grad_at,
    )


def _can_use_fused_crr(
    q_t: torch.Tensor,
    act_target: torch.Tensor,
    target_q: torch.Tensor,
    target_logits: torch.Tensor,
) -> bool:
    return (
        q_t.device.type == "cpu"
        and act_target.device == q_t.device
        and target_q.device == q_t.device
        and target_logits.device == q_t.device
        and q_t.dtype in (torch.float32, torch.float64)
        and act_target.dtype == q_t.dtype
        and target_q.dtype == q_t.dtype
        and target_logits.dtype == q_t.dtype
        and q_t.ndim == 2
        and act_target.shape == q_t.shape
        and target_q.shape == q_t.shape
        and target_logits.shape == q_t.shape
        and q_t.shape[0] > 0
        and q_t.shape[1] > 0
    )


class _DiscreteCRRLossFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_t: torch.Tensor,
        act_target: torch.Tensor,
        act_np: np.ndarray,
        target_q: torch.Tensor,
        target_logits: torch.Tensor,
        rew_np: np.ndarray,
        bootstrap_np: np.ndarray,
        gamma: float,
        mode: int,
        beta: float,
        ratio_ub: float,
        min_q_w: float,
        stats_out: list[float],
    ) -> torch.Tensor:
        qt_c = q_t if q_t.is_contiguous() else q_t.contiguous()
        at_c = act_target if act_target.is_contiguous() else act_target.contiguous()
        tq_c = target_q if target_q.is_contiguous() else target_q.contiguous()
        ta_c = target_logits if target_logits.is_contiguous() else target_logits.contiguous()

        kernel = _crr_fused_elem_f32 if qt_c.dtype == torch.float32 else _crr_fused_elem_f64
        need_grad = qt_c.requires_grad or at_c.requires_grad
        actor_loss, critic_loss, cql_loss, grad_q_np, grad_at_np = kernel(
            qt_c.detach().numpy(),
            act_np,
            at_c.detach().numpy(),
            tq_c.detach().numpy(),
            ta_c.detach().numpy(),
            rew_np,
            bootstrap_np,
            gamma,
            mode,
            beta,
            ratio_ub,
            min_q_w,
            need_grad,
        )
        ctx.save_for_backward(torch.from_numpy(grad_q_np), torch.from_numpy(grad_at_np))
        ctx.q_req = qt_c.requires_grad
        ctx.a_req = at_c.requires_grad
        ctx.q_dtype = qt_c.dtype
        ctx.a_dtype = at_c.dtype
        stats_out[0] = actor_loss
        stats_out[1] = critic_loss
        stats_out[2] = cql_loss
        return torch.tensor(actor_loss + critic_loss + min_q_w * cql_loss, dtype=qt_c.dtype)

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[Any, ...]:
        grad_q, grad_at = ctx.saved_tensors
        scale = float(grad_out.item())
        grad_q_out: torch.Tensor | None = None
        grad_at_out: torch.Tensor | None = None
        if ctx.q_req:
            grad_q_out = grad_q if scale == 1.0 else (grad_q * scale).to(ctx.q_dtype)
        if ctx.a_req:
            grad_at_out = grad_at if scale == 1.0 else (grad_at * scale).to(ctx.a_dtype)
        return (
            grad_q_out,
            grad_at_out,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _as_bool_numpy(mask: Any) -> np.ndarray:
    if isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.flags.c_contiguous:
        return mask
    if isinstance(mask, torch.Tensor):
        t = mask if mask.dtype == torch.bool else mask.to(dtype=torch.bool)
        if not t.is_contiguous():
            t = t.contiguous()
        return t.cpu().numpy()
    return np.ascontiguousarray(mask, dtype=np.bool_)


def _discrete_crr_loss_pt(
    q_t: torch.Tensor,
    act_t: torch.Tensor,
    act_target: torch.Tensor,
    q_t_target: torch.Tensor,
    target_a_t: torch.Tensor,
    rew_t: torch.Tensor,
    bootstrap: torch.Tensor,
    gamma: float,
    mode: Literal["binary", "exp", "all"],
    beta: float,
    ratio_upper_bound: float,
    min_q_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    act_col = act_t.unsqueeze(1)
    qa_t = q_t.gather(1, act_col)
    # Critic loss
    expected_target_q = (q_t_target * F.softmax(target_a_t, dim=-1)).sum(-1, keepdim=True)
    # zero instead of multiplying, so that a non-finite value is dropped, too
    if not bootstrap.all():
        expected_target_q = expected_target_q.masked_fill(~bootstrap.unsqueeze(-1), 0.0)
    target = rew_t.unsqueeze(1) + gamma * expected_target_q
    critic_loss = 0.5 * F.mse_loss(qa_t, target)
    # Actor loss
    log_probs = F.log_softmax(act_target, dim=-1)
    expected_policy_q = (q_t * log_probs.exp()).sum(-1, keepdim=True)
    # CRR uses a fixed regression weight for each sampled action (eq. 2).
    with torch.no_grad():
        advantage = qa_t - expected_policy_q
    if mode == "binary":
        actor_loss = (-log_probs.gather(1, act_col) * (advantage > 0).to(q_t.dtype)).mean()
    elif mode == "exp":
        actor_loss_coef = (advantage / beta).exp().clamp(0, ratio_upper_bound)
        actor_loss = (-log_probs.gather(1, act_col) * actor_loss_coef).mean()
    else:
        actor_loss = (-log_probs.gather(1, act_col)).mean()
    # CQL loss/regularizer
    min_q_loss = (q_t.logsumexp(1, keepdim=True) - qa_t).mean()
    loss = actor_loss + critic_loss + min_q_weight * min_q_loss
    return loss, actor_loss, critic_loss, min_q_loss


@dataclass
class DiscreteCRRTrainingStats(SimpleLossTrainingStats):
    actor_loss: float
    critic_loss: float
    cql_loss: float


class DiscreteCRR(
    OfflineAlgorithm[DiscreteActorPolicy],
    LaggedNetworkFullUpdateAlgorithmMixin,
):
    r"""Implementation of discrete Critic Regularized Regression. arXiv:2006.15134."""

    def __init__(
        self,
        *,
        policy: DiscreteActorPolicy,
        critic: torch.nn.Module | DiscreteCritic,
        optim: OptimizerFactory,
        gamma: float = 0.99,
        policy_improvement_mode: Literal["exp", "binary", "all"] = "exp",
        ratio_upper_bound: float = 20.0,
        beta: float = 1.0,
        min_q_weight: float = 10.0,
        target_update_freq: int | None = None,
        return_standardization: bool = False,
    ) -> None:
        r"""
        :param policy: the policy
        :param critic: the action-value critic (i.e., Q function)
            network. (s -> Q(s, \*))
        :param optim: the optimizer factory for the policy's actor network and the critic networks.
        :param gamma: the discount factor in [0, 1] for future rewards.
            This determines how much future rewards are valued compared to immediate ones.
            Lower values (closer to 0) make the agent focus on immediate rewards, creating "myopic"
            behavior. Higher values (closer to 1) make the agent value long-term rewards more,
            potentially improving performance in tasks where delayed rewards are important but
            increasing training variance by incorporating more environmental stochasticity.
            Typically set between 0.9 and 0.99 for most reinforcement learning tasks
        :param str policy_improvement_mode: type of the weight function f. Possible
            values: "binary"/"exp"/"all".
        :param ratio_upper_bound: when policy_improvement_mode is "exp", the value
            of the exp function is upper-bounded by this parameter.
        :param beta: when policy_improvement_mode is "exp", this is the denominator
            of the exp function.
        :param min_q_weight: weight for CQL loss/regularizer. Default to 10.
        :param target_update_freq: gradient steps between target actor and critic updates.
            ``None`` uses the default of 0, which disables both target networks.
        :param return_standardization: whether to standardize episode returns
            by subtracting the running mean and dividing by the running standard deviation.
            Note that this is known to be detrimental to performance in many cases!
        """
        super().__init__(
            policy=policy,
        )
        LaggedNetworkFullUpdateAlgorithmMixin.__init__(self)
        self.discounted_return_computation = DiscountedReturnComputation(
            gamma=gamma,
            return_standardization=return_standardization,
        )
        self.critic = critic
        self.optim = self._create_optimizer(ModuleList([self.policy, self.critic]), optim)
        self._freq = 0 if target_update_freq is None else target_update_freq
        self._target = self._freq > 0
        self._iter = 0
        self.actor_old: torch.nn.Module | EvalModeModuleWrapper
        self.critic_old: torch.nn.Module | EvalModeModuleWrapper
        if self._target:
            self.actor_old = self._add_lagged_network(self.policy.actor)
            self.critic_old = self._add_lagged_network(self.critic)
        else:
            self.actor_old = self.policy.actor
            self.critic_old = self.critic
        self._policy_improvement_mode = policy_improvement_mode
        self._ratio_upper_bound = ratio_upper_bound
        self._beta = beta
        self._min_q_weight = min_q_weight

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> BatchWithReturnsProtocol:
        batch.bootstrap_mask = self.bootstrap_mask(buffer, indices)
        return self.discounted_return_computation.add_discounted_returns(
            batch,
            buffer,
            indices,
        )

    def _update_with_batch(  # type: ignore[override]
        self,
        batch: BatchWithReturnsProtocol,
    ) -> DiscreteCRRTrainingStats:
        if self._target and self._iter % self._freq == 0:
            self._update_lagged_network_weights()
        q_t = self.critic(batch.obs)
        act_t = to_torch(batch.act, dtype=torch.long, device=q_t.device)
        with torch.no_grad():
            target_a_t, _ = self.actor_old(batch.obs_next)
            q_t_target = self.critic_old(batch.obs_next)
        act_target, _ = self.policy.actor(batch.obs)
        rew_t = to_torch_as(batch.rew, q_t)

        mode = self._policy_improvement_mode
        gamma = self.discounted_return_computation.gamma
        if _can_use_fused_crr(q_t, act_target, q_t_target, target_a_t):
            act_np = (
                act_t.numpy()
                if act_t.is_contiguous()
                else np.ascontiguousarray(batch.act, dtype=np.int64)
            )
            rew_np = (
                rew_t.numpy()
                if rew_t.is_contiguous()
                else np.ascontiguousarray(rew_t.numpy(), dtype=rew_t.numpy().dtype)
            )
            bootstrap_np = _as_bool_numpy(batch.bootstrap_mask)
            stats_out = [0.0, 0.0, 0.0]
            loss = _DiscreteCRRLossFn.apply(
                q_t,
                act_target,
                act_np,
                q_t_target,
                target_a_t,
                rew_np,
                bootstrap_np,
                gamma,
                _CRR_MODE_MAP[mode],
                self._beta,
                self._ratio_upper_bound,
                self._min_q_weight,
                stats_out,
            )
            self.optim.step(loss)
            self._iter += 1
            actor_l, critic_l, cql_l = stats_out
            return DiscreteCRRTrainingStats(
                loss=loss.item(),
                actor_loss=actor_l,
                critic_loss=critic_l,
                cql_loss=cql_l,
            )

        bootstrap = torch.as_tensor(batch.bootstrap_mask, dtype=torch.bool, device=q_t.device)
        loss, actor_loss, critic_loss, min_q_loss = _discrete_crr_loss_pt(
            q_t,
            act_t,
            act_target,
            q_t_target,
            target_a_t,
            rew_t,
            bootstrap,
            gamma,
            mode,
            self._beta,
            self._ratio_upper_bound,
            self._min_q_weight,
        )
        self.optim.step(loss)
        self._iter += 1

        return DiscreteCRRTrainingStats(
            loss=loss.item(),
            actor_loss=actor_loss.item(),
            critic_loss=critic_loss.item(),
            cql_loss=min_q_loss.item(),
        )
