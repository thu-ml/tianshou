from copy import deepcopy
from functools import partial

import numpy as np
import pytest
import torch

from tianshou import policy
from tianshou.data import Batch
from tianshou.utils.net import MLP
from tianshou.utils.net.common import with_action

from .helpers import ActionSum, constant, pendulum, replay, transitions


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


def test_td3bc_integer_action():
    actor = constant(np.arctanh(0.5), dim=3)
    critics = [critic(1, 2), critic(7)]
    bc = policy.TD3BCPolicy(
        actor, critics, alpha=2, update_actor_freq=1, critic_optim=partial(torch.optim.SGD, lr=0)
    )
    # The final Pendulum action was zero, stored here as an integer.
    demo = replay(Batch(pendulum()[-1:], act=[[0]]))
    assert bc.update(None, demo)["actor"] == pytest.approx(0.5**2 - 2)
    # Q = 1 + 2a. Hold alpha / |Q| = 1 fixed when differentiating through tanh.
    torch.testing.assert_close(actor.get_parameter("0.bias").grad, torch.tensor([-0.75]))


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
        stats = p.update(None, replay(pendulum()))
        return stats, actor.get_parameter("0.bias").grad

    plain, grad = update(policy.SACPolicy)
    custom, other = update(Regularized)
    assert custom["actor"] - plain["actor"] == pytest.approx(0.5)
    torch.testing.assert_close(other - grad, torch.tensor([1.0, 0]))
    if target is not None:
        # With min Q fixed at 1, recover the log density used by the actor.
        logp = (plain["actor"] + 1) / 0.2
        assert custom["alpha_loss"] == pytest.approx(-np.log(0.2) * (logp + target))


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
    torch.testing.assert_close(step(policy.CQLPolicy, actions, cql_weight=0), reference)
    torch.testing.assert_close(step(policy.CQLPolicy, actions), step(policy.CQLPolicy, rows.act))


@pytest.mark.parametrize("threshold", [0, 20])
def test_cql_multiplier_moves_toward_target_gap(threshold):
    torch.manual_seed(7)
    buf = replay(pendulum())
    p = policy.CQLPolicy(
        constant(0, 0, dim=3), [critic(0), critic(0)], lagrange_threshold=threshold
    )
    batch, ids = buf.sample()
    first, second = [p.learn(batch, buffer=buf, indices=ids)["cql_alpha"] for _ in range(2)]
    assert second > first if threshold == 0 else second < first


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
    assert all(
        q.get_parameter("0.bias").item() != v for q, v in zip(p.critics, (1, 3, 7), strict=True)
    )
    torch.testing.assert_close(p.critics_old.state_dict(), p.critics.state_dict())
    assert "actor" in p.update(None, buf)


def test_bcq_perturbs_and_ranks_decoded_candidates():
    rows = pendulum()
    p = policy.BCQPolicy(
        3, 1, net=partial(MLP, hidden_sizes=()), latent_dim=1, latent_clip=0.1, phi=0.2
    )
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
    assert (float(p.alpha) - old) * (entropy - np.log(2)) > 0
    grad = actor.get_parameter("0.bias").grad
    assert grad is not None and torch.isfinite(grad).all() and (grad[2:] == 0).all()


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
