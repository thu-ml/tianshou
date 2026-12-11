from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from examples.modelbased import Dynamics, Planner
from examples.recurrent import Recurrent
from tianshou.data import Batch
from tianshou.policy import A2CPolicy, DQNPolicy, ImitationPolicy, MultiAgentPolicyManager
from tianshou.trainer import OfflineTrainer

from .helpers import constant, lake, pendulum, replay, transitions


def test_offline_bc_matches_manual_updates_on_pairs():
    data = pendulum()
    buf = replay(Batch(obs=data.obs, act=data.act.tolist()))
    p = ImitationPolicy(constant(0, dim=3), continuous=True)
    ref = deepcopy(p)
    np.random.seed(7)
    result = OfflineTrainer(p, buf, batch_size=3).run(2)
    assert (result.updates, result.samples, result.steps) == (2, 6, 0)
    np.random.seed(7)
    for _ in range(2):
        sample, _ = buf.sample(3)
        ref.learn(Batch(obs=sample.obs, act=sample.act.astype(np.float32)))
    torch.testing.assert_close(p.state_dict(), ref.state_dict())
    np.testing.assert_array_equal(buf[:].act, data.act)
    with pytest.raises(ValueError, match="shape"):
        p.learn(Batch(data, act=data.act.ravel()))
    with pytest.raises(ValueError):
        p.learn(buf[:0])
    with pytest.raises(ValueError):
        OfflineTrainer(p, buf, batch_size=0)


def test_shared_recurrent_policy_matches_independent_update():
    torch.manual_seed(7)
    shared = A2CPolicy(Recurrent(nn.GRU(4, 5), nn.Linear(5, 4), nn.Linear(5, 1))).eval()
    ref = deepcopy(shared)
    opponent = ImitationPolicy(constant(0, 0, 0, 1, dim=4)).requires_grad_(False)
    team = MultiAgentPolicyManager([shared, opponent, shared])
    data = lake()
    first = data[[0, 2, 3]]
    first.info = {"players": {"id": [2, 1, 0]}}
    # Each player takes the next step from its own trajectory in a different arrival order.
    rows = data[[4, 1, 3]]
    rows.info = dict(rows.info, players={"id": [0, 2, 1]})
    rows.state = team(first)[[2, 0, 1]].state
    out = team(rows, state=rows.state)
    direct = rows[:2]
    direct.state = ref(first[[2, 0]]).state
    expected = ref(direct, state=direct.state)
    np.testing.assert_array_equal(out.act, [*expected.act, 3])
    np.testing.assert_allclose(out.state["0"][:2], expected.state, atol=1e-6)
    result = team.update(None, replay(rows), history_len=3)
    torch.testing.assert_close(result, {"0": ref.update(None, replay(direct), history_len=3)})
    torch.testing.assert_close(shared.state_dict(), ref.state_dict())


def test_per_feedback_uses_unweighted_error_and_skips_frozen_player():
    p = DQNPolicy(constant(0), target_update_freq=0)
    q = constant(0, 1)
    q.append(nn.BatchNorm1d(2))
    frozen = DQNPolicy(q, eps=1).requires_grad_(False).eval()
    before = deepcopy(frozen.state_dict())
    team = MultiAgentPolicyManager([p, frozen, p])
    team.eval().train()
    assert p.model.training  # With no separate target, the online network must still train.
    rows = transitions(act=[0] * 3, rew=[2, 8, 3], terminated=[1] * 3)
    rows.info = {"players": {"id": [2, 1, 0]}}
    assert team(rows).act.tolist() == [0, 1, 0]
    buf = replay(rows, alpha=1, beta=1)
    batch, ids = buf.sample()
    take = [2, 1, 0, 2]
    sample = batch[take]
    sample.weight = np.array([0.5, 1, 0.25, 0.5], np.float32)
    loss = (0.5 * 9 + 0.25 * 4 + 0.5 * 9) / 3
    assert team.learn(sample, buffer=buf, indices=ids[take]) == {"0": {"loss": pytest.approx(loss)}}
    torch.testing.assert_close(frozen.state_dict(), before)
    draws, ids = buf.sample(64)
    expected = np.array([1 / 2, 1, 1 / 3])[ids]
    np.testing.assert_allclose(draws.weight, expected, rtol=1e-5)


def test_dynamics_fits_integer_rewards():
    rows = lake()
    model = Dynamics(4, 4)
    for p in model.parameters():
        nn.init.zeros_(p)
    Planner(model).update(None, replay(rows))
    # FrozenLake rewards one of the five steps. The reward head initially predicts zero.
    grad = model.net[-1].get_parameter("bias").grad
    assert grad is not None and grad[-2].item() == pytest.approx(-2 / 5)
