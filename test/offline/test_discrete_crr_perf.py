from typing import Literal

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from tianshou.algorithm.imitation.discrete_crr import (
    _CRR_MODE_MAP,
    DiscreteCRR,
    DiscreteCRRTrainingStats,
    _discrete_crr_loss_pt,
)
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, ReplayBuffer
from tianshou.utils.net.common import MLP
from tianshou.utils.net.discrete import DiscreteActor
from tianshou.utils.torch_utils import policy_within_training_step


def _reference_crr_loss(
    q_t: torch.Tensor,
    act_t: torch.Tensor,
    act_target: torch.Tensor,
    q_t_target: torch.Tensor,
    target_a_t: torch.Tensor,
    rew_t: torch.Tensor,
    bootstrap_mask: np.ndarray,
    gamma: float,
    mode: Literal["binary", "exp", "all"],
    beta: float,
    ratio_upper_bound: float,
    min_q_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    qa_t = q_t.gather(1, act_t.unsqueeze(1))
    with torch.no_grad():
        target_m = Categorical(logits=target_a_t)
        expected_target_q = (q_t_target * target_m.probs).sum(-1, keepdim=True)
        bootstrap = torch.as_tensor(bootstrap_mask, device=expected_target_q.device)
        expected_target_q[~bootstrap] = 0.0
        target = rew_t.unsqueeze(1) + gamma * expected_target_q
    critic_loss = 0.5 * F.mse_loss(qa_t, target)
    dist = Categorical(logits=act_target)
    expected_policy_q = (q_t * dist.probs).sum(-1, keepdim=True)
    advantage = (qa_t - expected_policy_q).detach()
    if mode == "binary":
        actor_loss_coef = (advantage > 0).float()
    elif mode == "exp":
        actor_loss_coef = (advantage / beta).exp().clamp(0, ratio_upper_bound)
    else:
        actor_loss_coef = 1.0
    actor_loss = (-dist.log_prob(act_t).unsqueeze(1) * actor_loss_coef).mean()
    min_q_loss = (q_t.logsumexp(1, keepdim=True) - qa_t).mean()
    loss = actor_loss + critic_loss + min_q_weight * min_q_loss
    return loss, actor_loss, critic_loss, min_q_loss


class _FixedActor(torch.nn.Module):
    def __init__(self, out: torch.Tensor) -> None:
        super().__init__()
        self.out = torch.nn.Parameter(out.clone(), requires_grad=True)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.out, None


class _FixedCritic(torch.nn.Module):
    def __init__(self, out: torch.Tensor) -> None:
        super().__init__()
        self.out = torch.nn.Parameter(out.clone(), requires_grad=True)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.out


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mode", ["binary", "exp", "all"])
@pytest.mark.parametrize("min_q_weight", [0.0, 10.0])
@pytest.mark.parametrize("req_grad", [(True, True), (True, False), (False, True), (False, False)])
def test_discrete_crr_fused_and_fallback_equivalence(
    dtype: torch.dtype,
    mode: Literal["binary", "exp", "all"],
    min_q_weight: float,
    req_grad: tuple[bool, bool],
) -> None:
    torch.manual_seed(0)
    batch_size, n_actions = 32, 12
    q_base = torch.randn(batch_size, n_actions, dtype=dtype)
    at_base = torch.randn(batch_size, n_actions, dtype=dtype)
    act = torch.randint(0, n_actions, (batch_size,))
    rew = torch.randn(batch_size, dtype=dtype)
    bootstrap_mask = np.ones(batch_size, dtype=bool)
    bootstrap_mask[::5] = False

    # Reference (upstream Categorical formulation; target_update_freq=0 uses online networks as targets)
    q_ref = q_base.clone().requires_grad_(req_grad[0])
    at_ref = at_base.clone().requires_grad_(req_grad[1])
    loss_ref, al_ref, cl_ref, cql_ref = _reference_crr_loss(
        q_ref,
        act,
        at_ref,
        q_base,
        at_base,
        rew,
        bootstrap_mask,
        0.99,
        mode,
        1.0,
        20.0,
        min_q_weight,
    )
    if req_grad[0] or req_grad[1]:
        loss_ref.backward()

    # Fused CPU kernel via full DiscreteCRR._update_with_batch
    policy = DiscreteActorPolicy(
        actor=_FixedActor(at_base),  # type: ignore[arg-type]
        action_space=gym.spaces.Discrete(n_actions),
    )
    critic = _FixedCritic(q_base)
    algo = DiscreteCRR(
        policy=policy,
        critic=critic,
        optim=AdamOptimizerFactory(lr=0.0),
        gamma=0.99,
        policy_improvement_mode=mode,
        ratio_upper_bound=20.0,
        beta=1.0,
        min_q_weight=min_q_weight,
        target_update_freq=0,
    )
    batch = Batch(
        obs=torch.zeros(batch_size, 6, dtype=dtype),
        obs_next=torch.zeros(batch_size, n_actions, dtype=dtype),
        act=act.numpy(),
        rew=rew.numpy(),
        bootstrap_mask=bootstrap_mask,
    )
    with policy_within_training_step(policy):
        stats = algo._update_with_batch(batch)

    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert stats.loss == pytest.approx(loss_ref.item(), rel=tol, abs=tol)
    assert stats.actor_loss == pytest.approx(al_ref.item(), rel=tol, abs=tol)
    assert stats.critic_loss == pytest.approx(cl_ref.item(), rel=tol, abs=tol)
    assert stats.cql_loss == pytest.approx(cql_ref.item(), rel=tol, abs=tol)
    if req_grad[0]:
        assert critic.out.grad is not None and q_ref.grad is not None
        torch.testing.assert_close(critic.out.grad, q_ref.grad, rtol=tol, atol=tol)
    if req_grad[1]:
        assert policy.actor.out.grad is not None and at_ref.grad is not None
        torch.testing.assert_close(policy.actor.out.grad, at_ref.grad, rtol=tol, atol=tol)

    # Fallback PyTorch path (_discrete_crr_loss_pt)
    q_pt = q_base.clone().requires_grad_(req_grad[0])
    at_pt = at_base.clone().requires_grad_(req_grad[1])
    loss_pt, al_pt, cl_pt, cql_pt = _discrete_crr_loss_pt(
        q_pt,
        act,
        at_pt,
        q_base,
        at_base,
        rew,
        torch.as_tensor(bootstrap_mask, dtype=torch.bool),
        0.99,
        mode,
        1.0,
        20.0,
        min_q_weight,
    )
    if req_grad[0] or req_grad[1]:
        loss_pt.backward()
    assert loss_pt.item() == pytest.approx(loss_ref.item(), rel=tol, abs=tol)
    assert al_pt.item() == pytest.approx(al_ref.item(), rel=tol, abs=tol)
    assert cl_pt.item() == pytest.approx(cl_ref.item(), rel=tol, abs=tol)
    assert cql_pt.item() == pytest.approx(cql_ref.item(), rel=tol, abs=tol)
    if req_grad[0]:
        assert q_pt.grad is not None and q_ref.grad is not None
        torch.testing.assert_close(q_pt.grad, q_ref.grad, rtol=tol, atol=tol)
    if req_grad[1]:
        assert at_pt.grad is not None and at_ref.grad is not None
        torch.testing.assert_close(at_pt.grad, at_ref.grad, rtol=tol, atol=tol)


def test_discrete_crr_nonfinite_nonbootstrap_and_extreme_logits() -> None:
    torch.manual_seed(1)
    batch_size, n_actions = 8, 5
    q_t = torch.randn(batch_size, n_actions, requires_grad=True)
    act_target = torch.randn(batch_size, n_actions, requires_grad=True)
    act_target_det = act_target.detach().clone()
    act_target_det[0] = torch.tensor([1000.0, -1000.0, 0.0, float("-inf"), 500.0])
    act_target = act_target_det.requires_grad_(True)

    target_q = torch.randn(batch_size, n_actions)
    target_q[1] = float("nan")  # terminal transition: NaN must be dropped
    target_q[2] = float("inf")  # terminal transition: +inf must be dropped
    act = torch.randint(0, n_actions, (batch_size,))
    rew = torch.randn(batch_size)
    bootstrap = np.array([True, False, False, True, True, False, True, True], dtype=bool)

    loss_ref, al_ref, cl_ref, cql_ref = _reference_crr_loss(
        q_t, act, act_target, q_t, act_target, rew, bootstrap, 0.99, "exp", 1.0, 20.0, 10.0
    )
    loss_ref.backward()

    actor = _FixedActor(act_target)
    critic = _FixedCritic(q_t)
    policy = DiscreteActorPolicy(actor=actor, action_space=gym.spaces.Discrete(n_actions))  # type: ignore[arg-type]
    algo = DiscreteCRR(
        policy=policy,
        critic=critic,
        optim=AdamOptimizerFactory(lr=0.0),
        gamma=0.99,
        policy_improvement_mode="exp",
    )
    batch = Batch(
        obs=torch.zeros(batch_size, 5),
        obs_next=torch.zeros(batch_size, n_actions),
        act=act.numpy(),
        rew=rew.numpy(),
        bootstrap_mask=bootstrap,
    )
    with policy_within_training_step(policy):
        stats = algo._update_with_batch(batch)

    assert stats.loss == pytest.approx(loss_ref.item(), rel=1e-5, abs=1e-5)
    assert stats.actor_loss == pytest.approx(al_ref.item(), rel=1e-5, abs=1e-5)
    assert stats.critic_loss == pytest.approx(cl_ref.item(), rel=1e-5, abs=1e-5)
    assert stats.cql_loss == pytest.approx(cql_ref.item(), rel=1e-5, abs=1e-5)
    assert actor.out.grad is not None and act_target.grad is not None
    assert critic.out.grad is not None and q_t.grad is not None
    torch.testing.assert_close(actor.out.grad, act_target.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(critic.out.grad, q_t.grad, rtol=1e-5, atol=1e-5)


class _SeqPreNet(torch.nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.seq = torch.nn.Sequential(
            torch.nn.Linear(in_dim, out_dim),
            torch.nn.ReLU(),
        ).to(dtype=dtype)
        self.output_dim = out_dim

    def get_output_dim(self) -> int:
        return self.output_dim

    def forward(
        self, obs: np.ndarray | torch.Tensor, state: object = None
    ) -> tuple[torch.Tensor, object]:
        x = (
            obs
            if isinstance(obs, torch.Tensor)
            else torch.as_tensor(obs, dtype=self.seq[0].weight.dtype)
        )
        return self.seq(x), state


class _SeqCritic(torch.nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.seq = torch.nn.Sequential(
            torch.nn.Linear(in_dim, out_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(out_dim, out_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(out_dim, out_dim),
        ).to(dtype=dtype)

    def forward(self, obs: np.ndarray | torch.Tensor) -> torch.Tensor:
        x = (
            obs
            if isinstance(obs, torch.Tensor)
            else torch.as_tensor(obs, dtype=self.seq[0].weight.dtype)
        )
        return self.seq(x)


class _LinearDiscreteActor(torch.nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, n_actions),
        ).to(dtype=dtype)

    def forward(self, obs: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, None]:
        x = (
            obs
            if isinstance(obs, torch.Tensor)
            else torch.as_tensor(obs, dtype=self.net[0].weight.dtype)
        )
        return self.net(x), None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_discrete_crr_multi_step_replay_buffer_equivalence(dtype: torch.dtype) -> None:
    np_dtype = np.float64 if dtype == torch.float64 else np.float32

    def _run(use_ref: bool) -> tuple[float, dict[str, torch.Tensor]]:
        torch.manual_seed(42)
        np.random.seed(42)
        actor = _LinearDiscreteActor(4, 5, dtype)
        critic = _SeqCritic(4, 5, dtype)
        policy = DiscreteActorPolicy(actor=actor, action_space=gym.spaces.Discrete(5))  # type: ignore[arg-type]
        algo = DiscreteCRR(
            policy=policy,
            critic=critic,
            optim=AdamOptimizerFactory(lr=1e-3),
            gamma=0.95,
            policy_improvement_mode="exp",
            target_update_freq=2,
        )
        buf = ReplayBuffer(size=32)
        for _ in range(32):
            buf.add(
                Batch(
                    obs=np.random.randn(4).astype(np_dtype),
                    act=int(np.random.randint(0, 5)),
                    rew=float(np.random.randn()),
                    terminated=bool(np.random.rand() < 0.25),
                    truncated=False,
                    obs_next=np.random.randn(4).astype(np_dtype),
                )
            )
        with policy_within_training_step(policy):
            last_loss = 0.0
            for _ in range(4):
                if use_ref:
                    if algo._target and algo._iter % algo._freq == 0:
                        algo._update_lagged_network_weights()
                    algo._iter += 1
                    batch, idx = buf.sample(16)
                    batch_ret = algo._preprocess_batch(batch, buf, idx)
                    obs_t = torch.as_tensor(batch_ret.obs, dtype=dtype)
                    obs_next_t = torch.as_tensor(batch_ret.obs_next, dtype=dtype)
                    q_t = algo.critic(obs_t)
                    act_t = torch.as_tensor(batch_ret.act, dtype=torch.long, device=q_t.device)
                    with torch.no_grad():
                        target_a_t, _ = algo.actor_old(obs_next_t)
                        q_t_target = algo.critic_old(obs_next_t)
                    act_target, _ = algo.policy.actor(obs_t)
                    rew_t = torch.as_tensor(batch_ret.rew, dtype=q_t.dtype)
                    loss, _, _, _ = _reference_crr_loss(
                        q_t,
                        act_t,
                        act_target,
                        q_t_target,
                        target_a_t,
                        rew_t,
                        np.asarray(batch_ret.bootstrap_mask),
                        0.95,
                        "exp",
                        1.0,
                        20.0,
                        10.0,
                    )
                    algo.optim.step(loss)
                    last_loss = loss.item()
                else:
                    stats = algo.update(buf, sample_size=16)
                    assert isinstance(stats, DiscreteCRRTrainingStats)
                    last_loss = stats.loss
        return last_loss, {
            k: v.detach().clone()
            for k, v in algo.state_dict().items()
            if isinstance(v, torch.Tensor)
        }

    loss_ref, sd_ref = _run(use_ref=True)
    loss_opt, sd_opt = _run(use_ref=False)
    tol = 1e-11 if dtype == torch.float64 else 1e-5
    assert loss_opt == pytest.approx(loss_ref, rel=tol, abs=tol)
    for key in sd_ref:
        torch.testing.assert_close(sd_opt[key], sd_ref[key], rtol=tol, atol=tol)


def test_discrete_crr_mode_map_and_bfloat16_fallback() -> None:
    assert set(_CRR_MODE_MAP) == {"binary", "exp", "all"}
    q_t = torch.randn(8, 4, dtype=torch.bfloat16)
    act_t = torch.randint(0, 4, (8,))
    at_t = torch.randn(8, 4, dtype=torch.bfloat16)
    tq = torch.randn(8, 4, dtype=torch.bfloat16)
    ta = torch.randn(8, 4, dtype=torch.bfloat16)
    rew = torch.randn(8, dtype=torch.bfloat16)
    bs = torch.tensor([True, False, True, True, False, True, True, True])
    loss, al, cl, cql = _discrete_crr_loss_pt(
        q_t, act_t, at_t, tq, ta, rew, bs, 0.99, "exp", 1.0, 20.0, 10.0
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(al)
    assert torch.isfinite(cl)
    assert torch.isfinite(cql)

    # Standard DiscreteActor + MLP critic pass cleanly through DiscreteCRR
    actor = DiscreteActor(
        preprocess_net=_SeqPreNet(4, 4, torch.float32),  # type: ignore[arg-type]
        action_shape=4,
        softmax_output=False,
    )
    policy = DiscreteActorPolicy(actor=actor, action_space=gym.spaces.Discrete(4))
    algo = DiscreteCRR(
        policy=policy,
        critic=MLP(input_dim=4, output_dim=4),
        optim=AdamOptimizerFactory(lr=1e-3),
    )
    batch = Batch(
        obs=torch.randn(8, 4),
        obs_next=torch.randn(8, 4),
        act=act_t,
        rew=rew.float(),
        bootstrap_mask=bs,
    )
    with policy_within_training_step(policy):
        stats = algo._update_with_batch(batch)
    assert np.isfinite(stats.loss)
