from copy import deepcopy
from functools import partial

import numpy as np
import pytest
import torch

from examples.recurrent import Recurrent
from tianshou import policy
from tianshou.data import Batch
from tianshou.utils.net import MLP
from tianshou.utils.net.common import with_action

from .helpers import ActionSum, constant, lake, pendulum, replay, transitions


def critic(value, slope=0):
    q = constant(value, dim=3, cond=1)
    with torch.no_grad():
        q.get_parameter("0.weight")[0, -1] = slope
    return q


def test_ddpg_target_and_action_gradient():
    rows = pendulum()
    actor = constant(np.arctanh(0.5), dim=3)
    q = critic(2, 1)
    p = policy.DDPGPolicy(actor, [q], gamma=0.5, critic_optim=partial(torch.optim.SGD, lr=0))
    with torch.no_grad():
        actor.get_parameter("0.bias").zero_()
        q.get_parameter("0.weight")[0, -1] = 2
    assert (p(rows).act != 0).any()
    assert (p.eval()(rows).act == 0).all()
    # Target action .5 gives target Q = 2.5. Online Q = 2 + 2a.
    error = 2 + 2 * rows.act[:, 0] - (rows.rew + 0.5 * 2.5)
    assert p.update(None, replay(rows))["critic"] == pytest.approx((error**2).mean())
    torch.testing.assert_close(actor.get_parameter("0.bias").grad, torch.tensor([-2.0]))


@pytest.mark.parametrize("terminal", [True, False])
def test_recurrent_critic_uses_executed_actions(terminal):
    rows = transitions([[-1.0], [1.0], [0.25]], [0, 0, 0], [0, terminal, 0])
    buf = replay(Batch(rows, info={"env_id": [0, 0, 0]}, truncated=[0, 0, 1]))
    actor = constant(np.arctanh(0.5))
    p = policy.DDPGPolicy(actor, [ActionSum()], gamma=0.5, estimation_step=2)
    batch, ids = buf.sample(history_len=2)
    stats = p.learn(batch[[1]], buffer=buf, indices=ids[[1]])
    # Q = -1 + 1. At the time limit, bootstrap with Q = -1 + 1 + .25 + .5.
    target = 0 if terminal else 0.5**2 * 0.75
    assert stats["critic"] == pytest.approx(target**2)
    assert stats["actor"] == pytest.approx(0.5)  # -(-1 + .5)
    torch.testing.assert_close(actor.get_parameter("0.bias").grad, torch.tensor([-0.75]))

    p = policy.DDPGPolicy(constant(0), [ActionSum()], gamma=1, estimation_step=2)
    # No history metadata means one trainable step. Still advance through +1 and +.25.
    result = p.learn(buf.read(ids[[1]]), buffer=buf, indices=ids[[1]])
    assert result["critic"] == pytest.approx(1 if terminal else 0.25**2)


@pytest.mark.parametrize(("noise", "targets"), [(0, [2.9]), (100, [2.65, 3.0])])
def test_td3_noise_and_delay(noise, targets):
    rows = pendulum()
    buf = replay(rows)
    actor = constant(np.arctanh(0.9), dim=3)
    critics = [critic(2, 1), critic(7)]
    p = policy.TD3Policy(actor, critics, policy_noise=noise, noise_clip=0.25, tau=1)
    p.eval().train()
    torch.manual_seed(7)
    values = p.target_q(torch.from_numpy(rows.obs), None)
    # Q = 2 + a. Large noise hits the noise limit (-.25) or the action limit (1).
    torch.testing.assert_close(values.unique(), torch.tensor(targets))
    assert p.actor_old is not None
    assert not any(m.training for m in (p.actor_old, *p.critics_old))
    delayed = (p.actor, p.actor_old, p.critics_old)
    before = deepcopy([m.state_dict() for m in delayed])
    p.update(None, buf)
    torch.testing.assert_close([m.state_dict() for m in delayed], before)
    p.update(None, buf)
    torch.testing.assert_close(p.critics_old.state_dict(), p.critics.state_dict())
    torch.testing.assert_close(p.actor_old.state_dict(), p.actor.state_dict())
    assert p.actor.get_parameter("0.bias").item() > np.arctanh(0.9)


@pytest.mark.parametrize("alpha", [2, 0])
def test_td3bc_integer_action(alpha):
    actor = constant(np.arctanh(0.5), dim=3)
    critics = [critic(1, 2), critic(7)]
    bc = policy.TD3BCPolicy(
        actor,
        critics,
        alpha=alpha,
        update_actor_freq=1,
        critic_optim=partial(torch.optim.SGD, lr=0),
    )
    # The final Pendulum action was zero, stored here as an integer.
    demo = replay(Batch(pendulum()[-1:], act=[[0]]))
    # Q(data)=1, Q(actor)=2, and da/d(raw)=.75.
    assert bc.update(None, demo)["actor"] == pytest.approx(0.5**2 - 2 * alpha)
    grad = torch.tensor([0.75 * (1 - 2 * alpha)])
    torch.testing.assert_close(actor.get_parameter("0.bias").grad, grad)


def test_sac_squashed_density():
    rows = pendulum()
    p = policy.SACPolicy(constant(0, 0, dim=3), [critic(1), critic(2)])
    torch.manual_seed(3)
    action, logp, _ = p.draw(torch.from_numpy(rows.obs))
    a = action.detach().numpy().ravel()
    expected = -(np.arctanh(a) ** 2 + np.log(2 * np.pi)) / 2 - np.log1p(-(a**2))
    np.testing.assert_allclose(logp.detach(), expected, atol=1e-5)
    assert (p(rows).act != 0).any()
    assert (p.eval()(rows).act == 0).all()

    bias = p.actor.get_parameter("0.bias")
    with torch.no_grad():
        bias.copy_(torch.tensor([10, -5]))
    action, logp, _ = p.draw(torch.from_numpy(rows.obs))
    # Even when tanh rounds to 1, d(log density)/d(mu) is 2 * tanh(raw).
    assert (action == 1).all()
    assert torch.autograd.grad(logp.mean(), bias)[0][0].item() == pytest.approx(2)


@pytest.mark.parametrize("target", [None, -1.0])
def test_sac_uses_custom_actor_loss_with_either_temperature(target):
    class Regularized(policy.SACPolicy):
        def actor_loss(self, q, logp):
            return super().actor_loss(q, logp) + self.actor.get_parameter("0.bias")[0].square() / 2

    def update(cls):
        torch.manual_seed(7)
        actor = constant(1, 0, dim=3)
        p = cls(
            actor,
            [critic(1), critic(2)],
            target_entropy=target,
            critic_optim=partial(torch.optim.SGD, lr=0),
        )
        rows = pendulum()
        torch.manual_seed(19)
        stats = p.update(None, replay(rows))
        if target is not None:
            # The target, actor and temperature draws are independent. The last uses the new actor.
            torch.manual_seed(19)
            z = torch.randn(3, len(rows), 1)[-1]
            mu, log_std = actor(torch.tensor(rows.obs))[0].detach().chunk(2, -1)
            raw = mu + log_std.exp() * z
            logp = 2 * raw.cosh().log() - (z.square() + np.log(2 * np.pi)) / 2 - log_std
            expected = -0.2 * (logp.mean() + target)
            torch.testing.assert_close(p.log_alpha.grad, expected)
        return stats, actor.get_parameter("0.bias").grad

    plain, grad = update(policy.SACPolicy)
    custom, other = update(Regularized)
    assert custom["actor"] - plain["actor"] == pytest.approx(0.5)
    torch.testing.assert_close(other - grad, torch.tensor([1.0, 0]))


def test_action_lists_match_float32_and_zero_cql_recovers_sac():
    rows = pendulum()

    def step(cls, actions, **opts):
        torch.manual_seed(7)
        buf = replay(Batch(rows, act=actions))
        p = cls(MLP(3, 2), [MLP(3, 1, cond=1) for _ in range(2)], **opts)
        metrics = p.update(None, buf)
        np.testing.assert_array_equal(buf[:].act, np.asarray(actions), strict=True)
        return metrics, [v.grad for v in p.parameters() if v.requires_grad]

    actions = rows.act.tolist()
    reference = step(policy.SACPolicy, rows.act)
    torch.testing.assert_close(step(policy.SACPolicy, actions), reference)
    torch.testing.assert_close(
        step(policy.CQLPolicy, actions, cql_weight=0, soft_backup=True), reference
    )
    torch.testing.assert_close(step(policy.CQLPolicy, actions), step(policy.CQLPolicy, rows.act))


@pytest.mark.parametrize(("n", "weight"), [(2, 1.0), (4, 0.5)])
def test_cql_integral_and_multiplier_gradient(n, weight):
    rows = pendulum()[:1]
    # Uniform candidates and tanh-normal candidates have different proposal densities.
    p = policy.CQLPolicy(
        constant(0, 0, dim=3),
        [critic(1, 1), critic(2)],
        temperature=2,
        lagrange_threshold=1,
        num_repeat_actions=n,
        gamma=1,
        target_entropy=-1,
    )
    torch.manual_seed(9)
    target = rows.rew.item() + 1 + np.tanh(torch.randn(1).item())
    u = torch.randn(n).numpy()
    density = np.exp(-(u**2) / 2) * np.cosh(u) ** 2 / np.sqrt(2 * np.pi)
    actions = np.r_[np.tanh(u), 2 * torch.rand(n).numpy() - 1]
    density = np.r_[density, np.full(n, 0.5)]
    # Q1 = 1+a, Q2 = 2. CQL Appendix F adds a gap to each half-squared TD error.
    gap1 = 2 * np.log(np.mean(np.exp(actions / 2) / density)) - rows.act.item()
    gap2 = 2 * np.log(np.mean(1 / density))
    td = ((1 + rows.act.item() - target) ** 2 + (2 - target) ** 2) / 2
    torch.manual_seed(9)
    result = p.update(None, replay(Batch(rows, weight=[weight])))
    assert result["critic"] == pytest.approx(weight * (td + gap1 + gap2 - 2))
    expected = weight * (1 - (gap1 + gap2) / 2)
    torch.testing.assert_close(p.cql_log_alpha.grad, torch.tensor(expected).float())


@pytest.mark.parametrize("cls", [policy.CQLPolicy, policy.REDQPolicy])
def test_log_temperature_uses_the_actor_draw(cls):
    p = cls(constant(0, 0, dim=3), [critic(1), critic(2)], target_entropy=-1, alpha_lr=0.1)
    rows = pendulum()
    u = torch.randn(len(rows), generator=torch.Generator().manual_seed(7))
    entropy = ((u.square() + np.log(2 * np.pi)) / 2 - 2 * u.cosh().log()).mean()
    torch.manual_seed(7)
    result = p.update_actor(torch.tensor(rows.obs), torch.tensor(rows.act), None)
    torch.testing.assert_close(p.log_alpha.grad, entropy + 1)
    alpha, q = (result["alpha"], 1) if cls is policy.CQLPolicy else (0.2, 1.5)
    assert result["actor"] == pytest.approx(-alpha * entropy.item() - q)


@pytest.mark.parametrize(("mode", "possible"), [("min", {1, 3}), ("mean", {2, 4, 5})])
def test_redq_samples_distinct_targets_and_updates_all_critics(mode, possible):
    rows = pendulum()
    buf = replay(rows)
    actor = constant(0, 0, dim=3)
    critics = [critic(v) for v in (1, 3, 7)]
    p = policy.REDQPolicy(actor, critics, alpha=0, target_mode=mode, actor_delay=2, tau=1)
    x = torch.from_numpy(rows.obs)
    np.random.seed(7)
    assert {p.target_q(x, None)[0].item() for _ in range(32)} == possible
    q, logp = p.policy_terms(p.critics, x, None, p.actor_mode)
    assert p.actor_loss(q, logp).item() == pytest.approx(-11 / 3)
    assert "actor" not in p.update(None, buf)
    # The targets cancel. Each critic gets the full MSE gradient, independent of ensemble size.
    grads = [q.get_parameter("0.bias").grad.item() for q in critics]
    np.testing.assert_allclose(np.diff(grads), [4, 8], atol=1e-5)
    torch.testing.assert_close(p.critics_old.state_dict(), p.critics.state_dict())
    assert "actor" in p.update(None, buf)


def test_bcq_perturbs_and_ranks_decoded_candidates():
    rows = pendulum()
    p = policy.BCQPolicy(
        3, 1, net=partial(MLP, hidden_sizes=()), latent_dim=2, latent_clip=0.1, phi=0.2
    )
    assert p.actor_old is not None
    p.decoder.requires_grad_(False)  # Keep the candidate range fixed during the VAE update.
    with torch.no_grad():
        for param in p.parameters():
            param.zero_()
        p.encoder.get_parameter("0.bias").copy_(torch.tensor([1, 1, -5, -5]))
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
    loss = ((rows.act.ravel() - target) ** 2 + target**2).mean()
    torch.manual_seed(7)
    result = p.update(None, replay(rows))
    assert result["critic"] == pytest.approx(loss)
    # Both posterior coordinates have mean 1 and clamped log std -4. Decode the last one.
    noise = torch.randn(len(rows), 2, generator=torch.Generator().manual_seed(7)).numpy()
    decoded = np.tanh(1 + np.exp(-4) * noise[:, -1])
    mse = ((decoded - rows.act.ravel()) ** 2).mean()
    assert result["vae"] == pytest.approx(mse + (8 + np.exp(-8)) / 4)


def test_bcq_replays_observations_for_decoder_and_actions_for_actor_and_critic():
    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core = torch.nn.GRUCell(3, 4)
            self.head = torch.nn.Sequential(torch.nn.Dropout(), torch.nn.Linear(4 + 2, 1))
            self.calls = 0

        def forward(self, obs, state=None, *, action=None):
            self.calls += 1
            h = self.core(obs, state)
            return (None if action is None else self.head(with_action(h, action))), h

    torch.manual_seed(7)
    decoder = Decoder()

    def net(dim, out, *, cond):
        return decoder if cond == 2 else ActionSum(dim, out, cond=cond)

    buf = replay(pendulum())
    p = policy.BCQPolicy(3, 1, net=net, latent_dim=2, forward_sampled_times=4, num_sampled_action=4)
    x = torch.from_numpy(buf[:3].obs)
    h = decoder.core(x[1:2], decoder.core(x[:1]))
    past = torch.tensor([[-0.25]])  # Recorded actions are .25 and -.5.
    torch.manual_seed(7)
    step = p(buf[[2]], state=(h, past, past))
    assert decoder.calls == 1
    expected = past.numpy() + step.act
    memory, actor, critic = step.state
    torch.testing.assert_close(torch.from_numpy(memory), decoder.core(x[2:], h))
    np.testing.assert_array_equal(actor, expected)
    np.testing.assert_array_equal(critic, expected)
    # Replaying the prefix must not draw extra dropout masks in the latent head.
    batch, ids = buf.sample(history_len=2)
    ret, _ = p.compute_nstep_return(batch[[1]], buf, ids[[1]])
    torch.manual_seed(7)
    torch.testing.assert_close(p.target_q(ret.obs_next, None), torch.from_numpy(expected[:, 0]))

    before = decoder.core.weight_hh.detach().clone()
    p.update(None, buf, history_len=2)
    assert not torch.equal(decoder.core.weight_hh, before)


@pytest.mark.parametrize("entropy", [0.1, 0.8])
def test_discrete_sac_legal_entropy_and_temperature(entropy):
    rows = transitions(act=[1], rew=[1], terminated=[0])
    rows.info = rows.info_next = {"action_mask": [[1, 1, 0, 1]]}
    actor = constant(0, 0, 90, -torch.inf)
    critics = [constant(0, 3, 90, 7), constant(1, 2, 90, 7)]
    p = policy.DiscreteSACPolicy(actor, critics, target_entropy=entropy, gamma=1)
    assert p(rows).act.item() in (0, 1)
    old = float(p.alpha)
    result = p.update(None, replay(rows))
    # Only the first two legal actions have positive mass, giving a mean Q of 1.
    target = 2 + old * np.log(2)
    assert result["critic"] == pytest.approx(((3 - target) ** 2 + (2 - target) ** 2) / 2)
    torch.testing.assert_close(
        p.log_alpha.grad, p.log_alpha.new_tensor(old * (np.log(2) - entropy))
    )
    grad = actor.get_parameter("0.bias").grad
    assert grad is not None and torch.isfinite(grad).all() and (grad[2:] == 0).all()


def test_multistep_sac_follows_decision_masks_until_termination_or_truncation():
    rows = lake()
    rows.info["action_mask"] = np.ones((5, 4), bool)
    rows.info["action_mask"][3:, 1::2] = False
    zero = constant(0, 0, 0, 0, dim=4)
    p = policy.DiscreteSACPolicy(
        zero, [deepcopy(zero), deepcopy(zero)], gamma=0.5, estimation_step=4
    )
    buf = replay(rows)
    # Two decisions to the goal, three to the time limit. Only the time limit bootstraps.
    ids = np.array([0, 2])
    total = np.array([0.5 * (1 + 0.2 * np.log(4)), 0.2 * (0.5 + 0.25) * np.log(2)])
    ret, _ = p.compute_nstep_return(buf[ids], buf, ids)
    np.testing.assert_allclose(ret.reward, total, atol=1e-7)
    total[1] += 0.125 * 0.2 * np.log(4)
    assert p.learn(buf[ids], buffer=buf, indices=ids)["critic"] == pytest.approx(np.mean(total**2))


def test_multistep_sac_entropy_of_bounded_actions():
    rows = pendulum()
    p = policy.SACPolicy(constant(10, -5, dim=3), [critic(1), critic(2)], estimation_step=2)
    buf = replay(rows)
    ids = np.array([0])
    torch.manual_seed(7)
    raw = 10 + torch.randn(1).item() * np.exp(-5)
    entropy = np.log(2 * np.pi * np.e) / 2 - 5 - 2 * np.log(np.cosh(raw))
    torch.manual_seed(7)
    ret, _ = p.compute_nstep_return(buf[ids], buf, ids)
    assert ret.reward.item() == pytest.approx(rows.rew[0] + 0.99 * (rows.rew[1] + 0.2 * entropy))


def test_sac_entropy_for_overlapping_recurrent_paths():
    torch.manual_seed(7)
    rows = lake()[2:]  # Three decisions, zero rewards, then a time limit.
    actor = Recurrent(torch.nn.GRU(4, 4), torch.nn.Linear(4, 4))
    critics = [MLP(4, 4) for _ in range(2)]
    p = policy.DiscreteSACPolicy(actor, critics, gamma=0.5, estimation_step=3)
    buf = replay(rows)
    batch, ids = buf.sample()
    ret, _ = p.compute_nstep_return(batch, buf, ids)
    # With history_len=1, each start sees a different prefix of the same final decision.
    for i in range(len(rows)):
        h, _ = actor.core(torch.tensor(rows.obs[i:, None]))
        prob = actor.head(h[1:, 0]).softmax(-1)
        entropy = -(prob * prob.log()).sum(-1)
        expected = 0.2 * (entropy * 0.5 ** torch.arange(1, len(h))).sum()
        torch.testing.assert_close(ret.reward[i], expected)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize(
    ("mode", "weight"), [("binary", 0.5), ("exp", (np.exp(-1) + 2) / 2), ("all", 1)]
)
def test_crr_weights_both_signs_of_advantage(mode, weight, masked):
    # Adding an illegal action must preserve the target and loss even if its Q is NaN.
    if masked:
        actor, q = constant(0, 0, 90), constant(0, 2, np.nan)
        mask = torch.tensor([[True, True, False]] * 2)
    else:
        actor, q = constant(0, 0), constant(0, 2)
        mask = None
    p = policy.DiscreteCRRPolicy(actor, [q], policy_improvement_mode=mode, ratio_upper_bound=2)
    obs = torch.zeros(2, 1)
    torch.testing.assert_close(p.target_q(obs, mask), torch.ones(2))
    loss = p.actor_loss(obs, torch.tensor([0, 1]), mask)
    assert loss.item() == pytest.approx(weight * np.log(2))


def test_crr_filters_before_critic_step_and_syncs_both_targets():
    actor = constant(0, 0, -torch.inf)
    p = policy.DiscreteCRRPolicy(
        actor,
        [constant(0, 2, -4)],
        policy_improvement_mode="binary",
        target_update_freq=2,
        optim=partial(torch.optim.SGD, lr=1),
        critic_optim=partial(torch.optim.SGD, lr=2),
    )
    # Fitting the critic first would make action 1 worse than 0. Action 2 has zero weight.
    buf = replay(transitions([1, 2], [-2, -4], [True, True]))
    assert p.update(None, buf)["actor"] == pytest.approx(np.log(2) / 2)
    x = torch.zeros(1, 1)
    assert p.target_q(x, None).item() == pytest.approx(1)
    p.update(None, buf)
    assert p.target_q(x, None).item() == pytest.approx(-2 / (1 + np.exp(-0.5)))


def test_crr_projects_the_target_policy_mixture():
    q = constant(np.log(3), 0, 0, np.log(3))
    p = policy.DiscreteCRRPolicy(
        constant(0, np.log(3)),
        [q],
        num_atoms=2,
        v_max=2,
        gamma=0.5,
        policy_improvement_mode="binary",
    )
    # Q(0)=.5, Q(1)=1.5. Policy (.25, .75) puts .625 total mass on the upper atom.
    assert p.target_q(torch.zeros(1, 1), None).item() == pytest.approx(1.25)
    stats = p.update(None, replay(transitions([1], [0], [False])))
    assert stats["actor"] == pytest.approx(-np.log(0.75))
    # Discounting splits the upper mass equally. The logit gradient is p - target.
    torch.testing.assert_close(
        q.get_parameter("0.bias").grad, torch.tensor([0, 0, -7 / 16, 7 / 16])
    )
