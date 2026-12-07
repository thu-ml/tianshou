from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn.functional import cross_entropy

from examples.recurrent import Recurrent
from tianshou.policy import DQNPolicy, ImitationPolicy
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
    batch = buf.sample(history_len=window)[[4]]
    if window is not None:
        with pytest.raises(ValueError):
            p.learn(batch)
    p.learn(batch, buffer=buf)
    torch.testing.assert_close(tuple(v.grad for v in model.parameters()), expected)


def test_stateless_history_preserves_dropout_and_running_stats():
    class NormalizedMLP(MLP):
        def __init__(self):
            super().__init__(4, 4, head=lambda: nn.Sequential(nn.BatchNorm1d(4), nn.Dropout()))

    p = DQNPolicy(NormalizedMLP())
    ref = deepcopy(p)
    buf = replay(lake())
    # Only the reference model has acted before learning from replay.
    ref.eval()(buf[:])
    ref.train()
    for policy, window in ((ref, 1), (p, 4)):
        torch.manual_seed(7)
        policy.update(None, buf, history_len=window)
        if policy is p:
            policy.double().float()  # preserve Adam moments through a dtype round trip
        policy.update(None, buf, history_len=window)
    torch.testing.assert_close(p.state_dict(), ref.state_dict())


def test_atari_pixel_scale_and_noisy_dueling():
    torch.manual_seed(7)
    pixels = torch.randint(256, (2, 4, 84, 84), dtype=torch.uint8)
    net = Atari(3)
    scores, _ = net(pixels)
    torch.testing.assert_close(scores, net(pixels.float() / 255)[0])
    head = Dueling(3, 2, num_atoms=3, layer=NoisyLinear)
    assert not torch.equal(head(scores), head(scores))
    head.eval()
    q = head(scores).reshape(2, 2, 3)
    torch.testing.assert_close(q.mean(1), head.value(scores))
    with torch.no_grad():
        head.advantage.get_parameter("bias").add_(3)
    torch.testing.assert_close(head(scores), q.flatten(1))
