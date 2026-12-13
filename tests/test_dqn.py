import numpy as np
import pytest
import torch

from examples.multiagent import BranchHead
from tianshou import policy
from tianshou.data import Batch
from tianshou.utils.net import MLP, NoisyLinear, QuantileHead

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
    rows.truncated = [1] * 3
    rows.info = {"env_id": [0] * 3, "action_mask": [[1, 1, 0]] * 3}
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
    batch = buf[:2]
    batch.rew[:] = 99  # One-step targets still read the stored rewards.
    assert p.learn(batch, buffer=buf, indices=np.arange(2))["loss"] == pytest.approx(1.5)


@pytest.mark.parametrize("double", [False, True])
def test_branching_dqn(double):
    net, head = constant(0), BranchHead(1, 5)
    with torch.no_grad():
        head.weight.zero_()[0, 0] = 1
        head.bias.copy_(torch.tensor([1, 0, 2, 0, 4]))
    net.append(head)
    p = policy.BranchingDQNPolicy(net, 2, discount_factor=0.5, is_double=double)
    rows = transitions(act=[[0, 1]], rew=[1], terminated=[0])
    rows.info = {"action_mask": [[[1, 0], [0, 1]]]}
    rows.info_next = {"action_mask": [[[0, 1], [1, 0]]]}
    assert p(rows).act.tolist() == [[0, 1]]
    # Current values 0 and 3, next values 2 and -1. Both targets are 1.25.
    buf = replay(rows, alpha=1)
    assert p.update(None, buf)["loss"] == pytest.approx((1.25**2 + 1.75**2) / 2)
    assert buf.priorities.total[1] == pytest.approx(1.25 + 1.75 + 1e-6)
    # dL/dV = -1.25 + 1.75. Only the gradient entering the shared encoder is scaled.
    assert head.bias.grad is not None and head.bias.grad[0].item() == pytest.approx(0.5)
    assert net[0].bias.grad.item() == pytest.approx(0.5 / 3)


def test_illegal_advantage_cannot_change_branch_choice():
    p = policy.BranchingDQNPolicy(constant(0, 0, 1, 2e9, 2, 0, 0), 2).eval()
    rows = Batch(obs=[[0]], info={"action_mask": [[[1, 1, 0], [1, 1, 0]]]})
    assert p(rows).act.tolist() == [[1, 0]]


def test_c51_projection_gradient():
    q = constant(0, 0, 0, dim=4)
    x = np.eye(4)
    rows = Batch(obs=x, obs_next=x, act=[0] * 4, rew=[1, 1.25, 3, 0.25], terminated=[1, 1, 1, 0])
    policy.C51Policy(q, 3, v_min=0, v_max=2, discount_factor=0.5).update(None, replay(rows))
    # Last row shifts a uniform distribution on [0, 1, 2] to [0.25, 0.75, 1.25].
    mass = torch.tensor([[0, 1, 0], [0, 0.75, 0.25], [0, 0, 1], [1 / 3, 7 / 12, 1 / 12]])
    torch.testing.assert_close(q.get_parameter("0.weight").grad, (1 / 3 - mass.T) / 4)


def test_c51_rounding_at_an_atom():
    p = policy.C51Policy(constant(0, 0, 0, 0), 4, v_min=1e6, v_max=1e6 + 1)
    p.update(None, replay(transitions([0], [p.support[1].item()], [True])))
    torch.testing.assert_close(
        p.model.get_parameter("0.bias").grad, torch.tensor([0.25, -0.75, 0.25, 0.25])
    )


def test_rainbow_matching_distributions_get_equal_priority():
    q = constant(0, 0)
    with torch.no_grad():
        q[0].weight[0, 0] = np.log(99)
    rows = transitions([0, 0], [0, 0], [False, False])
    rows.obs = rows.obs_next = [[0.0], [1.0]]
    buf = replay(rows, alpha=1, beta=1)
    p = policy.C51Policy(q, 2, discount_factor=1, estimation_step=3)
    # Targets (.5, .5) and (.99, .01) both match. Their entropies differ.
    p.update(None, buf)
    np.testing.assert_allclose(buf.sample(64)[0].weight, 1, atol=1e-5)


def test_noisy_c51_selects_and_values_the_same_draw():
    rows = lake()[:1]
    torch.manual_seed(7)
    net = MLP(4, 4, (), head=lambda: NoisyLinear(4, 8, noisy_std=1))
    p = policy.C51Policy(net, 2, discount_factor=1, is_double=False)
    for param in net.parameters():
        torch.nn.init.zeros_(param)
    torch.manual_seed(3)
    probs = p.model_old(torch.tensor(rows.obs_next))[0].reshape(4, 2).softmax(-1)
    torch.manual_seed(3)
    p.update(None, replay(rows))
    # Reward zero, γ = 1. Uniform prediction minus its gradient gives the target mass.
    grad = net[-1].get_parameter("bias").grad
    assert grad is not None
    mass = 0.5 - grad.reshape(4, 2)[rows.act[0]]
    torch.testing.assert_close(mass @ p.support, (probs @ p.support).max())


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
    buf = replay(rows, alpha=1)
    batch, ids = buf.sample()
    batch.weight = [0.5]
    assert p.learn(batch, buffer=buf, indices=ids)["loss"] == pytest.approx(expected / 2 + gap)
    assert buf.priorities.total[1] == pytest.approx(expected + 1e-6)
    # Each legal action splits the conservative gradient over its two quantiles.
    shift = weight * 0.5 / (1 + np.exp(-2))
    grad = [-0.125 - shift] * 2 + [shift] * 2 + [0, 0]
    bias = q.get_parameter("0.bias")
    torch.testing.assert_close(bias.grad, bias.new_tensor(grad))


def test_cql_penalty_is_invariant_to_a_shared_offset():
    p = policy.DiscreteCQLPolicy(constant(1e8, 1e8), num_quantiles=1, min_q_weight=1)
    rows = transitions([[1]], [1e8], [1])
    assert p.update(None, replay(rows))["loss"] == pytest.approx(np.log(2))
    torch.testing.assert_close(p.model.get_parameter("0.bias").grad, torch.tensor([0.5, -0.5]))


def test_cosine_features_modulate_state_features():
    head = QuantileHead(constant(2), 1, 1, num_cosines=2)
    for layer in (head.embedding[0], head.head):
        torch.nn.init.ones_(layer.get_parameter("weight"))
        torch.nn.init.zeros_(layer.get_parameter("bias"))
    h, _ = head.encoder(torch.zeros(1, 1))
    # Eq. (4) gives 2 (1 + cos(πt)) at t = 0, 1/2, 1.
    torch.testing.assert_close(head(h, torch.tensor([[0, 0.5, 1]])), torch.tensor([[[4.0, 2, 0]]]))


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
    with pytest.raises(TypeError):
        policy.FQFPolicy(net, num_fractions=3)  # ty: ignore[unknown-argument]
    fqf = policy.FQFPolicy(net, fraction_optim=lambda params: torch.optim.SGD(params, lr=0.1))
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
    torch.testing.assert_close(net.proposal.weight, -0.1 * torch.stack([grad, -grad]))


@pytest.mark.parametrize("fqf", [True, False])
def test_quantile_fractions_for_bellman_targets(fqf):
    class LinearQuantile(QuantileHead):
        def forward(self, h, tau):
            return self.head(tau[..., None]).transpose(1, 2)

    q = LinearQuantile(constant(0), 1, 1, num_fractions=2)
    with torch.no_grad():
        q.encoder.get_parameter("0.weight").fill_(1)
        q.head.weight.fill_(1)
        q.head.bias.zero_()
        q.proposal.weight[0, 0] = 2 * np.log(3)
        q.proposal.bias[0] = -np.log(3)
    rows = transitions([0], [0], [False])
    rows.obs_next = [[1.0]]
    if fqf:
        p = policy.FQFPolicy(q, discount_factor=0.9)
        # Q(t)=t. The next state's own midpoints (3/8, 7/8) would reverse this gradient.
        tau = target = [1 / 8, 5 / 8]
    else:
        p = policy.IQNPolicy(q, 2, discount_factor=0.9, is_double=False)
        # Independent fractions for predictions, action selection and regression targets.
        tau, _, target = torch.rand(3, 2, generator=torch.Generator().manual_seed(7)).tolist()
    torch.manual_seed(7)
    result = p.update(None, replay(rows))
    pairs = [(abs(t - (s * 0.9 < t)), t - s * 0.9) for s in target for t in tau]
    assert result["loss"] == pytest.approx(sum(w * e**2 for w, e in pairs) / 4)
    grad = sum(w * e for w, e in pairs) / 2
    torch.testing.assert_close(q.head.bias.grad, torch.tensor([grad]))


@pytest.mark.parametrize(("threshold", "action", "penalty"), [(0, 1, 0), (0.5, 0, 0.25), (1, 0, 0)])
def test_discrete_bcq_excludes_rare_and_illegal_actions(threshold, action, penalty):
    rows = transitions(act=[1], rew=[2], terminated=[0])
    rows.info = rows.info_next = {"action_mask": [[1, 1, 0]]}
    q, imitation = constant(2, 8, 90), constant(0, -np.log(2), 10)
    p = policy.DiscreteBCQPolicy(
        q,
        imitation,
        discount_factor=1,
        unlikely_action_threshold=threshold,
        imitation_logits_penalty=penalty,
    )
    assert p(rows).act.item() == action
    # At .5 the threshold is strict. Fitting the imitator first would admit action 1.
    loss = p.update(None, replay(rows))
    assert loss["loss/q"] == pytest.approx(1.5 if action else 3.5)
    assert loss["loss/bc"] == pytest.approx(np.log(3) + penalty * np.log(2) ** 2 / 2)


def test_discrete_bcq_copies_shared_encoder_after_both_updates():
    torch.manual_seed(7)
    q, behavior = MLP(4, 4, (4,)), MLP(4, 4, (4,))
    behavior[0] = q[0]
    p = policy.DiscreteBCQPolicy(q, behavior, target_update_freq=1)
    p.update(None, replay(lake()))
    torch.testing.assert_close(p.model_old.state_dict(), q.state_dict(), atol=0, rtol=0)
