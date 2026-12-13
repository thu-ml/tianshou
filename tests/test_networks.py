from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn.functional import cross_entropy

from examples.recurrent import Recurrent
from tianshou.policy import C51Policy, DQNPolicy, ImitationPolicy
from tianshou.utils.net import MLP, Atari, Dueling, NoisyLinear

from .helpers import lake, replay


@pytest.mark.parametrize("core", [nn.GRU, nn.LSTM])
@pytest.mark.parametrize(("window", "start"), [(None, 4), (4, 2)])
def test_recurrent_gradient_stops_at_window_or_episode_boundary(core, window, start):
    torch.manual_seed(7)
    model = Recurrent(core(4, 4), nn.Linear(4, 4))
    rows = lake()
    # Row 4 has only two preceding inputs in this episode, even with a window of 4.
    sequence = torch.from_numpy(rows.obs[start:, None])
    outputs, _ = model.core(sequence)
    loss = cross_entropy(model.head(outputs[-1]), torch.from_numpy(rows.act[-1:]))
    expected = torch.autograd.grad(loss, tuple(model.parameters()))
    buf = replay(rows)
    p = ImitationPolicy(model)
    batch, ids = buf.sample(history_len=window)
    if window is not None:
        with pytest.raises(ValueError):
            p.learn(batch[[4]])
    p.learn(batch[[4]], buffer=buf, indices=ids[[4]])
    torch.testing.assert_close(tuple(v.grad for v in model.parameters()), expected)


def test_stateless_history_preserves_dropout_and_running_stats():
    class Model(nn.Sequential):
        def forward(self, input, state=None):
            return super().forward(input.to(next(self.parameters()))), None

    torch.manual_seed(7)
    p = DQNPolicy(Model(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Dropout()), target_update_freq=2)
    ref = deepcopy(p)
    buf = replay(lake())
    target = deepcopy(p.model_old.state_dict())
    ref.eval()(buf[:])  # Only the reference model has acted before learning.
    ref.train()
    obs = torch.from_numpy(buf[:].obs)
    for policy, window in ((ref, 1), (p, 4)):
        torch.testing.assert_close(policy.model_old(obs)[0], policy.model_old(obs)[0])
        torch.manual_seed(7)
        policy.update(None, buf, history_len=window)
        torch.testing.assert_close(policy.model_old.state_dict(), target)
    torch.testing.assert_close(p.state_dict(), ref.state_dict())

    p.double()
    torch.testing.assert_close(p.optim.state_dict(), ref.optim.state_dict(), check_dtype=False)
    p.update(None, buf)  # Adam must be able to use the accumulated moments in the new dtype.
    torch.testing.assert_close(p.model_old.state_dict(), p.model.state_dict())


def test_atari_pixel_scale_and_noisy_dueling():
    torch.manual_seed(7)
    pixels = torch.randint(256, (2, 4, 84, 84), dtype=torch.uint8)
    net = Atari(3)
    scores, _ = net(pixels)
    torch.testing.assert_close(scores, net(pixels.float() / 255)[0])
    head = Dueling(3, 2, num_atoms=3, layer=NoisyLinear)
    p = C51Policy(MLP(3, 3, (), head=lambda: head), num_atoms=3)
    target = p.model_old
    assert not torch.equal(target(scores)[0], target(scores)[0])
    p.eval()
    torch.testing.assert_close(target(scores)[0], target(scores)[0])
    q = head(scores).reshape(2, 2, 3)
    torch.testing.assert_close(q.mean(1), head.value(scores))
    adv = head.advantage(scores).reshape_as(q)
    torch.testing.assert_close(q[:, 0] - q[:, 1], adv[:, 0] - adv[:, 1])
    p.train()
    assert not torch.equal(target(scores)[0], target(scores)[0])


def test_factorized_noise_shares_output_noise_with_bias():
    layer = NoisyLinear(4, 2)
    x = torch.eye(4)
    mean = layer.eval()(x)
    rng = torch.Generator().manual_seed(7)
    z = torch.randn(6, generator=rng)
    u, v = (z.sign() * z.abs().sqrt()).split([4, 2])
    torch.manual_seed(7)
    torch.testing.assert_close(layer.train()(x) - mean, (u[:, None] + 1) * v / 4)
