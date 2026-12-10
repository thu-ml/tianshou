import numpy as np
import pytest
import torch

from tianshou import policy
from tianshou.data import Batch
from tianshou.utils.net import MLP, QuantileHead

from .helpers import constant, lake, replay, transitions


@pytest.mark.convergence
@pytest.mark.parametrize("args", [[], ["--seed", "2"], ["--seed", "3"]])
def test_cartpole_example(args):
    import gymnasium as gym

    from examples.cartpole import main

    threshold = gym.spec("CartPole-v1").reward_threshold
    assert threshold is not None and main(args) >= threshold


@pytest.mark.parametrize(("double", "target"), [(True, 2), (False, 7)])
def test_double_selection_and_periodic_copy(double, target):
    buf = replay(transitions(act=[0], rew=[0], terminated=[0]))
    q = constant(2, 7)
    p = policy.DQNPolicy(q, discount_factor=1, target_update_freq=2, is_double=double)
    with torch.no_grad():
        q.get_parameter("0.bias").copy_(torch.tensor([8, 1]))
    assert p.update(None, buf)["loss"] == pytest.approx((8 - target) ** 2)
    assert p.model_old.get_parameter("0.bias").tolist() == [2, 7]
    p.update(None, buf)
    torch.testing.assert_close(p.model_old.state_dict(), q.state_dict())


def test_legal_actions_and_masked_huber_targets():
    rows = transitions(act=[0] * 3, rew=[1] * 3, terminated=[0, 1, 0])
    rows.update(stream=[0] * 3, truncated=[1] * 3)
    rows.info = {"action_mask": [[1, 1, 0]] * 3}
    rows.info_next = {"action_mask": [[0, 1, 0], [0, 0, 0], [0, 0, 0]]}
    buf = replay(rows)
    p = policy.DQNPolicy(constant(2, 8, 90), discount_factor=0.5, clip_loss_grad=True)
    p.set_eps(1)
    pytest.raises(ValueError, p.set_eps, -1)
    torch.manual_seed(7)
    assert set(p(buf.sample(64)[0]).act) == {0, 1}
    assert p.eval()(buf[:]).act.tolist() == [1, 1, 1]
    with pytest.raises(ValueError):
        p(Batch(obs=[[0]], info={"action_mask": [[0, 0, 0]]}))
    with pytest.raises(ValueError):
        p.learn(buf[[2]], buffer=buf, indices=np.array([2]))
    # Only a true terminal can have no next action. Targets 5 and 1 give losses 2.5 and 0.5.
    assert p.learn(buf[:2], buffer=buf, indices=np.arange(2))["loss"] == pytest.approx(1.5)


def test_branching_dqn():
    p = policy.BranchingDQNPolicy(constant(1, 0, 2, 0, 4), 2, discount_factor=0.5)
    rows = transitions(act=[[0, 1]], rew=[1], terminated=[0])
    rows.info = {"action_mask": [[[1, 0], [0, 1]]]}
    rows.info_next = {"action_mask": [[[0, 1], [1, 0]]]}
    assert p(rows).act.tolist() == [[0, 1]]
    # Current values 0 and 3, next values 2 and -1. Both targets are 1.25.
    assert p.update(None, replay(rows))["loss"] == pytest.approx((1.25**2 + 1.75**2) / 2)


def test_c51_projection_gradient():
    q = constant(0, 0, 0, dim=4)
    x = np.eye(4)
    rows = Batch(obs=x, obs_next=x, act=[0] * 4, rew=[1, 1.25, 3, 0.25], terminated=[1, 1, 1, 0])
    policy.C51Policy(q, 3, v_min=0, v_max=2, discount_factor=0.5).update(None, replay(rows))
    # Last row shifts a uniform distribution on [0, 1, 2] to [0.25, 0.75, 1.25].
    mass = torch.tensor([[0, 1, 0], [0, 0.75, 0.25], [0, 0, 1], [1 / 3, 7 / 12, 1 / 12]])
    torch.testing.assert_close(q.get_parameter("0.weight").grad, (1 / 3 - mass.T) / 4)


@pytest.mark.parametrize(
    ("cls", "options"),
    [
        (policy.QRDQNPolicy, {}),
        (policy.DiscreteCQLPolicy, {"min_q_weight": 0}),
        (policy.DiscreteCQLPolicy, {"min_q_weight": 1}),
    ],
)
def test_quantile_huber_and_discrete_cql(cls, options):
    rows = transitions(act=[0], rew=[1], terminated=[0])
    rows.info = {"action_mask": [[1, 1, 0]]}
    rows.info_next = {"action_mask": [[1, 0, 0]]}
    q = constant(0, 2, 3, 3, 90, 90)
    p = cls(q, 2, discount_factor=1, **options)
    weight = options.get("min_q_weight", 0)
    # Predictions [0,2], targets [1,3]. Sum over predictions, average over targets.
    expected = (0.25 * (0.5 + 2.5) + 0.25 * 0.5 + 0.75 * 0.5) / 2
    gap = weight * np.log1p(np.exp(2))
    assert p.update(None, replay(rows))["loss"] == pytest.approx(expected + gap)
    # Each legal action splits the conservative gradient over its two quantiles.
    shift = weight * 0.5 / (1 + np.exp(-2))
    grad = [-0.25 - shift] * 2 + [shift] * 2 + [0, 0]
    bias = q.get_parameter("0.bias")
    torch.testing.assert_close(bias.grad, bias.new_tensor(grad))


def test_learned_and_sampled_fractions():
    torch.manual_seed(7)
    rows = lake()
    net = QuantileHead(MLP(4, 8, head=torch.nn.ReLU), 8, 4, num_fractions=2)
    x = torch.from_numpy(rows.obs)
    h, _ = net.encoder(x)
    iqn = policy.IQNPolicy(net, 3)
    out, _ = iqn.distribution(net, x)
    torch.testing.assert_close(net(h, out["tau"].flip(1)), out["q"].flip(2))

    with torch.no_grad():
        net.proposal.weight.zero_()
        net.proposal.bias.copy_(torch.tensor([0.0, np.log(3)]))
    pytest.raises(TypeError, policy.FQFPolicy, net, num_fractions=3)
    fqf = policy.FQFPolicy(net)
    out, _ = fqf.distribution(net, x)
    # Widths 1/4 and 3/4 place the midpoints at 1/8 and 5/8.
    torch.testing.assert_close(out["tau"], torch.tensor([1 / 8, 5 / 8]).expand(len(x), 2))
    torch.testing.assert_close(out["mass"], torch.tensor([1 / 4, 3 / 4]).expand(len(x), 1, 2))
    # The first bin's width has logit derivatives ±3/16. Only the data action contributes.
    z = net(h, torch.tensor([1 / 8, 1 / 4, 5 / 8]).expand(len(x), -1))
    left, edge, right = z[np.arange(len(rows)), rows.act].T
    grad = (2 * edge - left - right) @ h * (3 / 16 / len(rows))
    assert grad.abs().sum() > 0
    fqf.update(None, replay(rows))
    torch.testing.assert_close(net.proposal.weight.grad, torch.stack([grad, -grad]))


@pytest.mark.parametrize(("threshold", "action", "penalty"), [(0, 1, 0), (0.5, 0, 0.25)])
def test_discrete_bcq_excludes_rare_and_illegal_actions(threshold, action, penalty):
    rows = transitions(act=[0], rew=[1], terminated=[1])
    rows.info = {"action_mask": [[1, 1, 0]]}
    q, imitation = constant(2, 8, 90), constant(0, -2, 10)
    p = policy.DiscreteBCQPolicy(
        q, imitation, unlikely_action_threshold=threshold, imitation_logits_penalty=penalty
    )
    assert p(rows).act.item() == action
    expected = np.log1p(np.exp(-2)) + 2 * penalty
    assert p.update(None, replay(rows))["loss/bc"] == pytest.approx(expected)
