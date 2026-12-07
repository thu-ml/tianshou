from copy import deepcopy
from functools import partial

import numpy as np
import pytest
import torch

from tianshou.data import Batch
from tianshou.policy import (
    BCQPolicy,
    CQLPolicy,
    DDPGPolicy,
    DiscreteCRRPolicy,
    DiscreteSACPolicy,
    REDQPolicy,
    SACPolicy,
    TD3BCPolicy,
    TD3Policy,
)
from tianshou.utils.net import MLP

from .helpers import constant, pendulum, replay


def critic(value, slope=0):
    q = constant(value, dim=3, cond=1)
    with torch.no_grad():
        q.get_parameter("0.weight")[0, -1] = slope
    return q


def test_ddpg_target_and_action_gradient():
    rows = pendulum()
    actor = constant(np.arctanh(0.5), dim=3)
    q = critic(2, 1)
    p = DDPGPolicy(actor, [q], gamma=0.5, critic_optim=partial(torch.optim.SGD, lr=0))
    with torch.no_grad():
        actor.get_parameter("0.bias").zero_()
        q.get_parameter("0.weight")[0, -1] = 2
    assert (p(rows).act != 0).any()
    assert (p.eval()(rows).act == 0).all()
    # Target action .5 gives target Q = 2.5. Online Q = 2 + 2a.
    error = 2 + 2 * rows.act[:, 0] - (rows.rew + 0.5 * 2.5)
    assert p.update(None, replay(rows))["critic"] == pytest.approx((error**2).mean())
    torch.testing.assert_close(actor.get_parameter("0.bias").grad, torch.tensor([-2.0]))


def test_td3_noise_delay_and_bc():
    rows = pendulum()
    buf = replay(rows)
    p = TD3Policy(
        constant(np.arctanh(0.9), dim=3),
        [critic(2, 1), critic(7)],
        policy_noise=100,
        noise_clip=0.25,
        tau=1,
    )
    torch.manual_seed(7)
    values = p.target_q(torch.from_numpy(rows.obs), None)
    # Negative noise hits -.25. Positive noise saturates the action at 1.
    torch.testing.assert_close(values.unique(), torch.tensor([2.65, 3.0]))
    assert p.actor_old is not None
    delayed = (p.actor, p.actor_old, p.critics_old)
    before = deepcopy([m.state_dict() for m in delayed])
    p.update(None, buf)
    torch.testing.assert_close([m.state_dict() for m in delayed], before)
    p.update(None, buf)
    torch.testing.assert_close(p.critics_old.state_dict(), p.critics.state_dict())
    torch.testing.assert_close(p.actor_old.state_dict(), p.actor.state_dict())
    assert p.actor.get_parameter("0.bias").item() > np.arctanh(0.9)

    bc = TD3BCPolicy(
        constant(np.arctanh(0.5), dim=3),
        [critic(2), critic(7)],
        alpha=2,
        policy_noise=0,
        update_actor_freq=1,
    )
    # The final Pendulum action was zero, stored here as an integer.
    demo = replay(Batch(rows[-1:], act=[[0]]))
    assert bc.update(None, demo)["actor"] == pytest.approx(0.5**2 - 2)
    torch.testing.assert_close(bc.actor.get_parameter("0.bias").grad, torch.tensor([0.75]))


def test_sac_squashed_density():
    rows = pendulum()
    p = SACPolicy(constant(0, 0, dim=3), [critic(1), critic(2)])
    torch.manual_seed(3)
    action, logp, _ = p.draw(torch.from_numpy(rows.obs))
    a = action.detach().numpy().ravel()
    expected = -(np.arctanh(a) ** 2 + np.log(2 * np.pi)) / 2 - np.log1p(-(a**2))
    np.testing.assert_allclose(logp.detach(), expected, atol=1e-5)
    assert (p(rows).act != 0).any()
    assert (p.eval()(rows).act == 0).all()


def test_action_lists_match_float32_and_zero_cql_recovers_sac():
    rows = pendulum()

    def step(cls, actions, **opts):
        torch.manual_seed(7)
        buf = replay(Batch(rows, act=actions))
        p = cls(MLP(3, 2), [MLP(3, 1, cond=1) for _ in range(2)], **opts)
        metrics = p.update(None, buf)
        np.testing.assert_array_equal(buf[:].act, np.asarray(actions), strict=True)
        return metrics, [v.grad for v in p.parameters() if v.requires_grad]

    reference = step(SACPolicy, rows.act)
    torch.testing.assert_close(step(SACPolicy, rows.act.tolist()), reference)
    torch.testing.assert_close(step(CQLPolicy, rows.act.tolist(), cql_weight=0), reference)
    torch.testing.assert_close(step(CQLPolicy, rows.act.tolist()), step(CQLPolicy, rows.act))


@pytest.mark.parametrize("threshold", [0, 20])
def test_cql_multiplier_moves_toward_target_gap(threshold):
    torch.manual_seed(7)
    buf = replay(pendulum())
    p = CQLPolicy(constant(0, 0, dim=3), [critic(0), critic(0)], lagrange_threshold=threshold)
    first, second = [p.learn(buf[:], buffer=buf)["cql_alpha"] for _ in range(2)]
    assert second > first if threshold == 0 else second < first


@pytest.mark.parametrize(("mode", "possible"), [("min", {1, 3}), ("mean", {2, 4, 5})])
def test_redq_samples_distinct_targets_and_updates_all_critics(mode, possible):
    rows = pendulum()
    buf = replay(rows)
    p = REDQPolicy(
        constant(0, 0, dim=3),
        [critic(v) for v in (1, 3, 7)],
        alpha=0,
        target_mode=mode,
        actor_delay=2,
        tau=1,
    )
    x = torch.from_numpy(rows.obs)
    np.random.seed(7)
    assert {p.target_q(x, None)[0].item() for _ in range(32)} == possible
    assert p.actor_loss(x, torch.from_numpy(rows.act), None).item() == pytest.approx(-11 / 3)
    assert "actor" not in p.update(None, buf)
    assert all(
        q.get_parameter("0.bias").item() != v for q, v in zip(p.critics, (1, 3, 7), strict=True)
    )
    torch.testing.assert_close(p.critics_old.state_dict(), p.critics.state_dict())
    assert "actor" in p.update(None, buf)


def test_bcq_perturbs_and_ranks_decoded_candidates():
    rows = pendulum()
    p = BCQPolicy(3, 1, net=partial(MLP, hidden_sizes=()), latent_dim=1, latent_clip=0.1, phi=0.2)
    assert p.actor_old is not None
    p.decoder.requires_grad_(False)  # Keep the candidate range fixed during the VAE update.
    with torch.no_grad():
        for param in p.parameters():
            param.zero_()
        p.decoder.get_parameter("0.weight")[0, -1] = 1
        p.actor.get_parameter("0.bias").fill_(np.arctanh(0.5))
        p.actor_old.get_parameter("0.bias").fill_(np.arctanh(-0.75))
        p.critics[0].get_parameter("0.weight")[0, -1] = 1
        p.critics_old[0].get_parameter("0.weight")[0, -1] = 1
        p.critics_old[0].get_parameter("0.bias").fill_(2)
        p.critics_old[1].get_parameter("0.bias").fill_(6)
    torch.manual_seed(7)
    np.testing.assert_allclose(p(rows).act, np.tanh(0.1) + 0.2 * 0.5)
    # Online Q values are a and 0. Target critics score the target actor's perturbation.
    best = np.tanh(0.1) - 0.2 * 0.75
    target = rows.rew + 0.99 * (0.75 * (2 + best) + 0.25 * 6)
    loss = ((rows.act.ravel() - target) ** 2 + target**2).mean() / 2
    assert p.update(None, replay(rows))["critic"] == pytest.approx(loss)


@pytest.mark.parametrize("entropy", [0.1, 0.8])
def test_discrete_sac_legal_entropy_and_temperature(entropy):
    valid = {"action_mask": [[1, 1, 0]]}
    buf = replay(
        Batch(
            obs=[[0]], obs_next=[[0]], act=[1], rew=[1], terminated=[0], info=valid, info_next=valid
        )
    )
    p = DiscreteSACPolicy(
        constant(0, 0, 90),
        [constant(0, 2, 90), constant(0, 2, 90)],
        target_entropy=entropy,
        gamma=1,
    )
    assert p(buf[:]).act.item() in (0, 1)
    old = float(p.alpha)
    result = p.update(None, buf)
    assert result["critic"] == pytest.approx((old * np.log(2)) ** 2, abs=1e-6)
    assert (float(p.alpha) - old) * (entropy - np.log(2)) > 0
    grad = p.actor.get_parameter("0.bias").grad
    assert grad is not None and grad[2] == 0


@pytest.mark.parametrize(
    ("mode", "weight"), [("binary", 0.5), ("exp", (np.exp(-1) + 2) / 2), ("all", 1)]
)
def test_crr_weights_both_signs_of_advantage(mode, weight):
    p = DiscreteCRRPolicy(
        constant(0, 0), [constant(0, 2)], policy_improvement_mode=mode, ratio_upper_bound=2
    )
    mask = torch.ones(2, 2, dtype=torch.bool) if mode == "exp" else None
    torch.testing.assert_close(p.target_q(torch.zeros(2, 1), mask), torch.ones(2))
    loss = p.actor_loss(torch.zeros(2, 1), torch.tensor([0, 1]), mask)
    assert loss.item() == pytest.approx(weight * np.log(2))
