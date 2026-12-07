from copy import deepcopy

import numpy as np
import pytest
import torch

from tianshou.data import Batch
from tianshou.policy import (
    BranchingDQNPolicy,
    C51Policy,
    DiscreteBCQPolicy,
    DiscreteCQLPolicy,
    DQNPolicy,
    FQFPolicy,
    IQNPolicy,
    QRDQNPolicy,
)
from tianshou.utils.net import MLP, QuantileHead

from .helpers import constant, lake, replay


@pytest.mark.parametrize(("double", "target"), [(True, 2), (False, 7)])
def test_double_selection_and_periodic_copy(double, target):
    buf = replay(Batch(obs=[[0]], act=[0], rew=[0], obs_next=[[0]], terminated=[0]))
    q = constant(2, 7)
    p = DQNPolicy(q, discount_factor=1, target_update_freq=2, is_double=double)
    with torch.no_grad():
        q.get_parameter("0.bias").copy_(torch.tensor([8, 1]))
    assert p.update(None, buf)["loss"] == pytest.approx((8 - target) ** 2)
    assert p.model_old.get_parameter("0.bias").tolist() == [2, 7]
    p.update(None, buf)
    torch.testing.assert_close(p.model_old.state_dict(), q.state_dict())


def test_legal_actions_and_masked_huber_targets():
    buf = replay(
        Batch(
            obs=[[0]] * 3,
            obs_next=[[0]] * 3,
            act=[0] * 3,
            rew=[1] * 3,
            stream=[0] * 3,
            terminated=[0, 1, 0],
            truncated=[1] * 3,
            info={"action_mask": [[1, 1, 0]] * 3},
            info_next={"action_mask": [[0, 1, 0], [0, 0, 0], [0, 0, 0]]},
        )
    )
    p = DQNPolicy(constant(2, 8, 90), discount_factor=0.5, clip_loss_grad=True)
    p.set_eps(1)
    torch.manual_seed(7)
    assert set(p(buf.sample(64)).act) == {0, 1}
    assert p.eval()(buf[:]).act.tolist() == [1, 1, 1]
    with pytest.raises(ValueError):
        p(Batch(obs=[[0]], info={"action_mask": [[0, 0, 0]]}))
    with pytest.raises(ValueError):
        p.learn(buf[[2]], buffer=buf)
    # Only a true terminal can have no next action. Targets 5 and 1 give losses 2.5 and 0.5.
    assert p.learn(buf[:2], buffer=buf)["loss"] == pytest.approx(1.5)


def test_branching_dqn():
    p = BranchingDQNPolicy(constant(1, 0, 2, 0, 4), 2, discount_factor=0.5)
    buf = replay(
        Batch(
            obs=[[0]],
            obs_next=[[0]],
            act=[[0, 1]],
            rew=[1],
            terminated=[0],
            info={"action_mask": [[[1, 0], [0, 1]]]},
            info_next={"action_mask": [[[0, 1], [1, 0]]]},
        )
    )
    assert p(buf[:]).act.tolist() == [[0, 1]]
    # Current values 0 and 3, next values 2 and -1. Both targets are 1.25.
    assert p.update(None, buf)["loss"] == pytest.approx((1.25**2 + 1.75**2) / 2)


def test_c51_projection_gradient():
    q = constant(0, 0, 0, dim=4)
    buf = replay(
        Batch(
            obs=np.eye(4),
            obs_next=np.eye(4),
            act=[0] * 4,
            rew=[1, 1.25, 3, 0.25],
            terminated=[1, 1, 1, 0],
        )
    )
    C51Policy(q, 3, v_min=0, v_max=2, discount_factor=0.5).update(None, buf)
    # Last row shifts a uniform distribution on [0, 1, 2] to [0.25, 0.75, 1.25].
    mass = torch.tensor([[0, 1, 0], [0, 0.75, 0.25], [0, 0, 1], [1 / 3, 7 / 12, 1 / 12]])
    torch.testing.assert_close(q.get_parameter("0.weight").grad, (1 / 3 - mass.T) / 4)


def test_quantile_huber_and_discrete_cql():
    buf = replay(
        Batch(
            obs=[[0]],
            act=[0],
            rew=[1],
            obs_next=[[0]],
            terminated=[0],
            info={"action_mask": [[1, 1, 0]]},
            info_next={"action_mask": [[1, 0, 0]]},
        )
    )
    q = constant(0, 2, 3, 3, 90, 90)
    qr = QRDQNPolicy(deepcopy(q), 2, discount_factor=1)
    # Predictions [0,2], targets [1,3]. Sum over predictions, average over targets.
    expected = (0.25 * (0.5 + 2.5) + 0.25 * 0.5 + 0.75 * 0.5) / 2
    assert qr.update(None, buf)["loss"] == pytest.approx(expected)
    for weight in (0, 1):
        p = DiscreteCQLPolicy(deepcopy(q), 2, discount_factor=1, min_q_weight=weight)
        gap = weight * np.log1p(np.exp(2))
        assert p.update(None, buf)["loss"] == pytest.approx(expected + gap)
        grad = p.model.get_parameter("0.bias").grad
        assert grad is not None
        if not weight:
            torch.testing.assert_close(grad, qr.model.get_parameter("0.bias").grad)
        np.testing.assert_array_equal(grad[-2:], [0, 0])


def test_learned_and_sampled_fractions():
    torch.manual_seed(7)
    rows = lake()
    net = QuantileHead(MLP(4, 8), 8, 4, num_fractions=2)
    x = torch.from_numpy(rows.obs)
    h, _ = net.encoder(x)
    iqn = IQNPolicy(net, 3)
    out, _ = iqn.distribution(net, x)
    torch.testing.assert_close(net(h, out["tau"].flip(1)), out["q"].flip(2))

    with torch.no_grad():
        net.proposal.weight.zero_()
        net.proposal.bias.copy_(torch.tensor([0.0, np.log(3)]))
    fqf = FQFPolicy(net)
    out, _ = fqf.distribution(net, x)
    # Widths 1/4 and 3/4 place the midpoints at 1/8 and 5/8.
    torch.testing.assert_close(out["tau"], torch.tensor([1 / 8, 5 / 8]).expand(len(x), 2))
    torch.testing.assert_close(out["mass"], torch.tensor([1 / 4, 3 / 4]).expand(len(x), 1, 2))
    # A proposal may only receive the fraction loss for the data action.
    loss = out["loss"][np.arange(len(rows)), rows.act].mean()
    (grad,) = torch.autograd.grad(loss, net.proposal.weight)
    fqf.update(None, replay(rows))
    torch.testing.assert_close(net.proposal.weight.grad, grad)
    assert grad.abs().sum() > 0


@pytest.mark.parametrize(("threshold", "action", "penalty"), [(0, 1, 0), (0.5, 0, 0.25)])
def test_discrete_bcq_excludes_rare_and_illegal_actions(threshold, action, penalty):
    buf = replay(
        Batch(
            obs=[[0]],
            act=[0],
            rew=[1],
            obs_next=[[0]],
            terminated=[1],
            info={"action_mask": [[1, 1, 0]]},
        )
    )
    p = DiscreteBCQPolicy(
        constant(2, 8, 90),
        constant(0, -2, 10),
        unlikely_action_threshold=threshold,
        imitation_logits_penalty=penalty,
    )
    assert p(buf[:]).act.item() == action
    assert p.update(None, buf)["loss/bc"] == pytest.approx(np.log1p(np.exp(-2)) + 2 * penalty)
