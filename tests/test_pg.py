from functools import partial

import numpy as np
import pytest
import torch

from tianshou.data import Batch
from tianshou.policy import GAILPolicy, NPGPolicy, PGPolicy, PPOPolicy, TRPOPolicy

from .helpers import constant, lake, pendulum, replay


def test_pg_uses_previous_return_moments():
    buf = replay(lake()[:2])
    p = PGPolicy(
        constant(0, 0, 0, 0, dim=4),
        discount_factor=0.5,
        reward_normalization=True,
        optim=partial(torch.optim.SGD, lr=0),
    )
    # Returns [0.5, 1] become [-1, 1] on the second pass at unchanged logits.
    assert p.update(None, buf)["policy"] == pytest.approx(0.75 * np.log(4))
    assert p.update(None, buf)["policy"] == pytest.approx(0)
    torch.testing.assert_close(
        p.actor.get_parameter("0.bias").grad, torch.tensor([0.0, -0.5, 0.5, 0.0])
    )


def test_ppo_clips_against_behavior_probabilities():
    buf = replay(lake())
    batch = buf[:]
    batch.logp = np.full(5, -np.log(4))
    batch.value_old = (2 * batch.obs[:, 1]).tolist()
    prob = torch.tensor([0.3125, 0.125, 0.375, 0.1875])
    actor, critic = constant(*prob.log().tolist(), dim=4), constant(0, dim=4)
    with torch.no_grad():
        critic.get_parameter("0.weight")[0, 1] = 2
    p = PPOPolicy(
        actor,
        critic,
        discount_factor=0.5,
        gae_lambda=1,
        repeat=1,
        vf_coef=0,
        ent_coef=0,
        advantage_normalization=False,
    )
    # Advantages [0.5,-1,0.25,-1.5,1]. Only row 3 has an unclipped gradient.
    gains = [0.6, -0.8, 0.3, -1.875, 1.2]
    assert p.learn(batch, buffer=buf)["policy"] == pytest.approx(-np.mean(gains), abs=1e-6)
    expected = 1.875 / 5 * (torch.tensor([1, 0, 0, 0]) - prob)
    torch.testing.assert_close(actor.get_parameter("0.bias").grad, expected)
    torch.testing.assert_close(critic.get_parameter("0.bias").grad, torch.zeros(1))


def test_ppo_gap_and_repeated_minibatches():
    buf = replay(Batch(pendulum(), rew=[1, 2, 4, 8]))
    p = PPOPolicy(
        constant(0, 0, dim=3),
        constant(0, dim=3),
        continuous=True,
        discount_factor=0.5,
        gae_lambda=1,
        batch_size=2,
        recompute_advantage=True,
        value_clip=True,
        dual_clip=2,
        reward_normalization=True,
        max_grad_norm=0.1,
    )
    # Normalized advantages [-1, 1], ratios [3, 3]. Gains floor at -2 and cap at 1.2.
    refs = {
        "adv": torch.tensor([2.0, 6.0]),
        "logp": torch.zeros(2),
        "value_old": torch.zeros(2),
        "returns": torch.ones(2),
    }
    assert p.loss(refs, torch.full((2,), np.log(3))).item() == pytest.approx(0.4)
    assert p.value_loss(refs, torch.ones(2)).item() == pytest.approx(0.8**2)
    with pytest.raises(ValueError):
        p.learn(buf.sample(3), buffer=buf)
    p.learn(buf[[0, 1, 3]], buffer=buf)
    # Initial raw returns [2, 2, 8], counted just once, including the last partial minibatch.
    assert (p.return_count, p.return_mean, p.return_var) == (3, 4, 8)
    assert torch.nn.utils.clip_grad_norm_(p.parameters(), float("inf")) <= 0.100001


def test_ppo_recomputes_before_each_epoch_and_keeps_last_row():
    rows = Batch(obs=[[0]] * 3, act=[0] * 3, rew=[1] * 3, obs_next=[[0]] * 3, terminated=[0] * 3)
    rows.update(value_old=np.zeros(3), logp=np.full(3, -np.log(2)))
    critic = constant(0)
    p = PPOPolicy(
        constant(0, 0),
        critic,
        discount_factor=0.5,
        vf_coef=0.5,
        batch_size=2,
        repeat=2,
        recompute_advantage=True,
        optim=partial(torch.optim.SGD, lr=0.5),
    )
    p.update(None, replay(rows))
    # Each step moves V halfway to the target. Epoch 1 ends at .75, so epoch 2 targets 1.375.
    assert critic.get_parameter("0.bias").item() == pytest.approx(1.21875)


def test_natural_gradient_and_trpo_backtracking():
    buf = replay(
        Batch(obs=[[0]] * 2, act=[0, 1], obs_next=[[0]] * 2, rew=[2, -2], terminated=[1, 1])
    )
    p = NPGPolicy(
        constant(0, 0),
        constant(0),
        actor_step_size=0.15,
        damping=0.25,
        cg_iters=2,
        advantage_normalization=True,
    )
    p.update(None, buf)
    # Gradient [.5,-.5] lies along the Fisher eigenvector with eigenvalue .5 before damping.
    torch.testing.assert_close(p.actor.get_parameter("0.bias"), torch.tensor([0.1, -0.1]))
    for tries in (0, 10):
        critic = constant(0)
        p = TRPOPolicy(constant(-5, 0), critic, max_kl=0.01, damping=1e-6, max_backtracks=tries)
        # Increasing the probability of the rare action violates the KL bound at full step.
        result = p.learn(buf[:1], buffer=buf)
        if tries:
            assert 0 < result["kl"] <= 0.01 and result["gain"] > 2
        else:
            assert p.actor.get_parameter("0.bias").tolist() == [-5, 0]
        assert critic.get_parameter("0.bias").item() > 0


@pytest.mark.parametrize("continuous", [False, True])
def test_gail_expert_and_policy_rewards(continuous):
    rows = pendulum() if continuous else lake()
    rows.act = rows.act.tolist()
    dim = rows.obs.shape[1]
    weights = [-2] if continuous else [0, 1, -1, 0]
    disc = constant(0, dim=dim, cond=len(weights))
    with torch.no_grad():
        disc.get_parameter("0.weight")[0, dim:] = torch.tensor(weights)
    buf, expert = replay(rows[:1]), replay(rows[1:2])
    actor = constant(*([0] * (2 if continuous else 4)), dim=dim)
    p = GAILPolicy(
        actor,
        constant(0, dim=dim),
        expert,
        disc,
        len(weights),
        continuous=continuous,
        repeat=1,
        ent_coef=0,
        vf_coef=0,
        optim=partial(torch.optim.SGD, lr=0),
    )
    metrics = p.update(None, buf)
    # Expert score is 1. At fixed discriminator weights the policy reward is softplus(score).
    reward = np.logaddexp(0, -0.5 if continuous else -1)
    assert metrics["discriminator"] == pytest.approx(np.logaddexp(0, -1) + reward)
    assert metrics["policy"] == pytest.approx(-reward)
    assert buf[0].rew == rows.rew[0]
