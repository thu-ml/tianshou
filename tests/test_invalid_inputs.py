"""Reject ambiguous targets, undefined losses and schedules before a rollout starts."""

import pytest
import torch

from tianshou import policy as p
from tianshou.utils.net import MLP, IntrinsicCuriosityModule, NoisyLinear, QuantileHead


@pytest.mark.parametrize(
    ("policy", "options"),
    [
        (p.DQNPolicy, {"tau": 0.1, "target_update_freq": 2}),
        (p.DQNPolicy, {"tau": 2}),
        (p.DQNPolicy, {"estimation_step": 0}),
        (p.DQNPolicy, {"discount_factor": 1.1}),
        (p.C51Policy, {"num_atoms": 1}),
        (p.C51Policy, {"num_atoms": 2, "v_min": 2, "v_max": 1}),
        # Only two representable values for four support points.
        (p.C51Policy, {"num_atoms": 4, "v_min": 1, "v_max": 1 + torch.finfo().eps}),
        (p.QRDQNPolicy, {"num_quantiles": 0}),
        (p.DiscreteCQLPolicy, {"num_quantiles": 2, "min_q_weight": -1}),
    ],
)
def test_invalid_q_targets(policy, options):
    pytest.raises(ValueError, policy, MLP(1, 4), **options)


def test_invalid_heads_and_ensemble():
    actor = MLP(1, 2)
    q = MLP(1, 1, cond=1)
    pytest.raises(ValueError, p.TD3Policy, MLP(1, 1), [q])
    pytest.raises(ValueError, p.REDQPolicy, actor, [q, q])
    pytest.raises(ValueError, p.FQFPolicy, QuantileHead(actor, 2, 2))
    pytest.raises(ValueError, QuantileHead, actor, 2, 2, num_fractions=0)
    pytest.raises(ValueError, NoisyLinear, 2, 2, noisy_std=float("nan"))
    pytest.raises(
        ValueError, IntrinsicCuriosityModule, torch.nn.Identity(), 2, 2, forward_loss_weight=1.5
    )


@pytest.mark.parametrize(
    ("policy", "options"),
    [
        (p.SACPolicy, {"alpha": -1}),
        (p.SACPolicy, {"alpha": 0, "target_entropy": -1}),
        (p.SACPolicy, {"target_entropy": float("nan")}),
        (p.REDQPolicy, {"subset_size": 3}),
        (p.REDQPolicy, {"actor_delay": 0}),
        (p.REDQPolicy, {"target_mode": "mn"}),
        (p.CQLPolicy, {"temperature": 0}),
        (p.CQLPolicy, {"num_repeat_actions": 0}),
        (p.CQLPolicy, {"lagrange_threshold": float("nan")}),
        (p.CQLPolicy, {"lagrange_threshold": 1, "alpha_min": 2, "alpha_max": 1}),
        (p.TD3Policy, {"exploration_noise": -1}),
        (p.TD3Policy, {"noise_clip": -1}),
        (p.TD3Policy, {"update_actor_freq": 0}),
        (p.TD3BCPolicy, {"alpha": -1}),
    ],
)
def test_invalid_actor_critic_updates(policy, options):
    actor = MLP(1, 1 if issubclass(policy, p.TD3Policy) else 2)
    pytest.raises(ValueError, policy, actor, [MLP(1, 1, cond=1) for _ in range(2)], **options)


def test_invalid_offline_action_constraints():
    pytest.raises(ValueError, p.BCQPolicy, 1, 1, num_sampled_action=0)
    pytest.raises(ValueError, p.BCQPolicy, 1, 1, lmbda=1.5)
    q, actor = MLP(1, 2), MLP(1, 2)
    pytest.raises(ValueError, p.DiscreteCRRPolicy, actor, [q], beta=0)
    pytest.raises(ValueError, p.DiscreteBCQPolicy, q, actor, unlikely_action_threshold=1.5)
    pytest.raises(ValueError, p.DiscreteBCQPolicy, q, actor, imitation_logits_penalty=-1)


@pytest.mark.parametrize(
    ("policy", "options"),
    [
        (p.PPOPolicy, {"gae_lambda": 1.1}),
        (p.PPOPolicy, {"vf_coef": -1}),
        (p.PPOPolicy, {"max_grad_norm": 0}),
        (p.PPOPolicy, {"batch_size": 0}),
        (p.PPOPolicy, {"repeat": 0}),
        (p.PPOPolicy, {"dual_clip": 1}),
        (p.NPGPolicy, {"damping": -1}),
        (p.NPGPolicy, {"cg_iters": 0}),
        (p.TRPOPolicy, {"backtrack_coeff": 1}),
        (p.TRPOPolicy, {"max_backtracks": -1}),
    ],
)
def test_invalid_policy_gradient_updates(policy, options):
    pytest.raises(ValueError, policy, MLP(1, 2), MLP(1, 1), **options)
