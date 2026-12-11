from functools import partial

import numpy as np
import pytest
import torch
from torch import nn

from examples.recurrent import Recurrent
from tianshou.policy import GAILPolicy, NPGPolicy, PGPolicy, PPOPolicy, TRPOPolicy
from tianshou.utils.net import MLP, IntrinsicCuriosityModule

from .helpers import ActionSum, constant, lake, pendulum, replay, transitions


def test_pg_uses_previous_return_moments():
    rows = lake()[:2]
    rows.act = rows.act[:, None]
    buf = replay(rows)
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


def test_pg_needs_remaining_rewards_before_any_update():
    buf = replay(lake())
    icm = IntrinsicCuriosityModule(nn.Identity(), 4, 4)
    p = PGPolicy(MLP(4, 4), icm=icm)
    for ids in (np.array([0]), np.array([2, 4])):
        with pytest.raises(ValueError, match="end of each episode"):
            p.learn(buf[ids], buffer=buf, indices=ids)
    assert not p.optim.state and not icm.optim.state


@pytest.mark.parametrize(
    ("options", "adv", "positive_error", "value_grad"),
    [
        ({}, (1, -1), 2, 1.0),
        ({"advantage_normalization": False}, (4, -2), 2, 1.0),
        ({"value_clip": True}, (1, -1), 3.8, 2.0),
    ],
)
def test_ppo_clips_against_behavior_probabilities(options, adv, positive_error, value_grad):
    rows = transitions(act=[0, 1, 2, 3], rew=[4, -2, -2, 4], terminated=[1] * 4)
    rows.logp = np.log([1 / 12, 1 / 2, 1 / 12, 1 / 3])
    rows.value_old = [0.0] * 4  # float64 behavior values, float32 critic
    actor, critic = constant(0, 0, 0, 0), constant(2)
    p = PPOPolicy(actor, critic, repeat=1, dual_clip=2, ent_coef=0, **options)
    # Ratios [3, .5, 3, .75]. Only the last action has an unclipped gradient.
    pos, neg = adv
    gain = np.mean([1.2 * pos, 0.8 * neg, 2 * neg, 0.75 * pos])
    # Value clipping changes the error on reward 4 from 4 - 2 to 4 - 0.2.
    mse = (positive_error**2 + 4**2) / 2
    assert p.update(None, replay(rows))["policy"] == pytest.approx(0.5 * mse - gain)
    grad = 0.75 * pos / 4 * (0.25 - torch.tensor([0, 0, 0, 1]))
    torch.testing.assert_close(actor.get_parameter("0.bias").grad, grad)
    torch.testing.assert_close(critic.get_parameter("0.bias").grad, torch.tensor([value_grad]))


def test_ppo_recomputes_gapped_rollout_and_keeps_last_minibatch():
    buf = replay(lake())
    critic = constant(2, dim=4)
    critic.get_parameter("0.weight").requires_grad_(False)
    p = PPOPolicy(
        constant(0, 0, 0, 0, dim=4).requires_grad_(False),
        critic,
        discount_factor=0.5,
        batch_size=2,
        repeat=2,
        recompute_advantage=True,
        reward_normalization=True,
        max_grad_norm=0.8,
        optim=partial(torch.optim.SGD, lr=0.5),
    )
    with pytest.raises(ValueError):
        p.update(3, buf)
    # Three nonconsecutive moves with zero reward. Each bootstraps at V / 2.
    ids = np.array([0, 2, 4])
    p.learn(buf[ids], buffer=buf, indices=ids)
    assert (p.return_count, p.return_mean, p.return_var) == (3, 1, 0)
    # Only the bias learns. Target 1 gives 2 → 1.6 (clipped) → 1.3.
    # The next target is .65. Both minibatches contribute, giving .975 → .8125.
    assert critic.get_parameter("0.bias").item() == pytest.approx(0.8125)


def test_ppo_shuffle_preserves_history_and_fits_icm_once():
    torch.manual_seed(7)
    np.random.seed(7)
    rows = lake()
    buf = replay(rows)
    buf.add(rows[:2], env_id=[0, 0])  # Episodes now occupy [2, 3, 4] and [0, 1].
    icm = IntrinsicCuriosityModule(nn.Identity(), 4, 4, reward_scale=4)
    for param in icm.predictor.parameters():
        nn.init.zeros_(param)
    p = PPOPolicy(
        Recurrent(nn.GRU(4, 4), nn.Linear(4, 4)),
        constant(0, dim=4),
        icm=icm,
        discount_factor=0.5,
        gae_lambda=1,
        batch_size=1,
        recompute_advantage=True,
        vf_coef=0,
        ent_coef=0,
        optim=partial(torch.optim.SGD, lr=0),
    )
    # One-hot next observations give a bonus of 1. Unchanged logits must give ratios of 1.
    metrics = p.update(None, buf, history_len=3)
    assert metrics["policy"] == pytest.approx(-np.mean([1.75, 1.5, 1, 2, 2]))
    assert icm.optim.state[icm.predictor[-1].get_parameter("bias")]["step"] == 1


@pytest.mark.parametrize("save_actor_state", [False, True])
def test_ppo_bootstraps_from_reconstructed_critic_memory(save_actor_state):
    torch.manual_seed(7)
    rows = lake()[2:]
    actor = Recurrent(nn.GRU(4, 4), nn.Linear(4, 4))
    core, head = nn.GRU(4, 4), nn.Linear(4, 1)
    p = PPOPolicy(
        actor,
        Recurrent(core, head),
        discount_factor=1,
        gae_lambda=1,
        reward_normalization=True,
        repeat=1,
    )
    with torch.no_grad():
        obs = torch.tensor(np.concatenate([rows.obs, rows.obs_next[-1:]]))[:, None]
        values = head(core(obs)[0]).flatten()
        h = actor.core(obs[:-1])[0]
        rows.value_old = values[:-1].numpy()
        rows.logp = actor.head(h[:, 0]).log_softmax(-1)[np.arange(3), rows.act].numpy()
        if save_actor_state:
            rows.state = (torch.cat([torch.zeros_like(h[:1]), h[:-1]]).numpy(), None)
    buf = replay(rows)
    with pytest.raises(ValueError, match="episode start"):
        p.update(None, buf, history_len=2)
    assert not p.optim.state
    p.update(None, buf, history_len=3)
    # All rewards are zero. Every target must equal the value at the time limit.
    torch.testing.assert_close(p.return_mean, values[-1])
    assert p.return_var.item() < 1e-12


def test_terminal_nan_does_not_spread_through_batchnorm():
    p = PPOPolicy(MLP(4, 4), MLP(4, 1, (), head=lambda: nn.BatchNorm1d(1)))
    buf = replay(lake())
    rows, ids = buf.sample()
    rows.obs_next[1] = np.nan
    assert np.isfinite(p.learn(rows, buffer=buf, indices=ids)["policy"])
    assert np.isnan(rows.obs_next[1]).all()


def test_saturated_ppo_keeps_the_sample_and_its_gradient():
    torch.manual_seed(7)
    rows = transitions([[1.0], [1.0]], [1, -1], [1, 1])
    p = PPOPolicy(
        constant(10, -5),
        constant(0),
        continuous=True,
        repeat=1,
        discount_factor=0,
        advantage_normalization=False,
    )
    out = p(rows)
    np.testing.assert_array_equal(out.act, rows.act)
    rows.logp, rows.value_old = out.logp, out.value_old
    with pytest.raises(ValueError, match="pre-tanh"):
        p.update(None, replay(rows))
    rows.act_raw = out.act_raw
    raw = rows.act_raw.ravel().astype(float)
    logp = 5 - np.log(2 * np.pi) / 2 - (raw - 10) ** 2 / (2 * np.exp(-10))
    np.testing.assert_allclose(rows.logp, logp + 2 * np.log(np.cosh(raw)), atol=1e-5)
    p.update(None, replay(rows))
    expected = -np.mean(rows.rew * (raw - 10) / np.exp(-10))
    grad = p.actor.get_parameter("0.bias").grad
    assert grad is not None and grad[0].item() == pytest.approx(expected, abs=1e-4)


def test_natural_gradient_and_trpo_backtracking():
    buf = replay(transitions(act=[0, 1], rew=[2, -2], terminated=[1, 1]))
    actor = constant(0, 0)
    actor.get_parameter("0.weight").requires_grad_(False)
    p = NPGPolicy(
        actor, constant(0), actor_step_size=0.15, damping=0.25, advantage_normalization=True
    )
    p.update(None, buf)
    # Gradient [.5,-.5] lies along the Fisher eigenvector with eigenvalue .5 before damping.
    torch.testing.assert_close(actor.get_parameter("0.bias"), torch.tensor([0.1, -0.1]))
    for tries in (0, 10):
        critic = constant(0)
        p = TRPOPolicy(constant(-5, 0), critic, max_kl=0.01, damping=1e-6, max_backtracks=tries)
        # Increasing the probability of the rare action violates the KL bound at full step.
        result = p.learn(buf[:1], buffer=buf, indices=np.array([0]))
        if tries:
            assert 0 < result["kl"] <= 0.01 and result["gain"] > 2
        else:
            assert p.actor.get_parameter("0.bias").tolist() == [-5, 0]
        assert critic.get_parameter("0.bias").item() > 0


def test_trpo_kl_holds_after_critic_update_and_mode_switch():
    torch.manual_seed(17)
    actor, critic = MLP(4, 4, (4,), head=nn.Dropout), MLP(4, 1, (4,))
    with pytest.raises(ValueError, match="share trainable"):
        TRPOPolicy(actor, critic, icm=IntrinsicCuriosityModule(actor[0], 4, 4))
    critic[0] = actor[0]
    with pytest.raises(ValueError, match="share trainable"):
        TRPOPolicy(actor, critic)
    actor[0].requires_grad_(False)
    p = TRPOPolicy(actor, critic).eval().train()
    buf = replay(lake())
    x = torch.from_numpy(buf[:].obs)
    old = torch.distributions.Categorical(logits=actor(x)[0].detach())
    result = p.update(None, buf)
    final = torch.distributions.Categorical(logits=actor(x)[0].detach())
    kl = torch.distributions.kl_divergence(old, final).mean().item()
    assert kl == pytest.approx(result["kl"], abs=1e-7) and 0 < kl <= 0.01


@pytest.mark.parametrize("continuous", [False, True])
def test_gail_expert_and_policy_rewards(continuous):
    rows = pendulum() if continuous else lake()
    rows.act = rows.act.tolist()
    dim = rows.obs.shape[1]
    weights = [-2] if continuous else [0, 1, -1, 0]
    disc = ActionSum(cond=len(weights))
    with torch.no_grad():
        disc.weight[:, 0] = torch.tensor(weights)
    buf, expert = replay(rows[:2]), replay(rows[1:2])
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
    batch, ids = buf.sample(history_len=2)
    metrics = p.learn(batch[[1]], buffer=buf, indices=ids[[1]])
    # Expert score is 1. Add the policy's preceding action score (-.5 or -1).
    reward = np.logaddexp(0, 0.5 if continuous else 0)
    assert metrics["discriminator"] == pytest.approx(np.logaddexp(0, -1) + reward)
    assert metrics["policy"] == pytest.approx(-reward)
    assert buf[1].rew == rows.rew[1]
