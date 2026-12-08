from functools import partial

import numpy as np
import pytest
import torch
from torch import nn

from examples.goals import GoalNet
from examples.recurrent import Recurrent
from tianshou.policy import DQNPolicy, gae
from tianshou.utils.net import IntrinsicCuriosityModule

from .helpers import constant, lake, replay


@pytest.mark.parametrize("dtype", [bool, np.uint8, np.int64])
def test_nstep_and_gae_at_goal_and_time_limit(dtype):
    rows = lake()
    rows.terminated = rows.terminated.astype(dtype)
    buf = replay(rows)
    q = constant(0, 0, 0, 0, dim=4)
    weight, bias = q.parameters()
    with torch.no_grad():
        weight[3, 1] = 8
        weight[3, 3] = 16
    p = DQNPolicy(q, discount_factor=0.5, estimation_step=3, optim=partial(torch.optim.SGD, lr=0.5))
    # No bootstrap at the goal. The time limit ends at state 1, worth 8.
    targets = np.array([0.5, 1, 1, 2, 4])
    residual = (-2 / len(rows) * targets)[:, None] * np.eye(4)[rows.act]
    assert p.update(None, buf)["loss"] == pytest.approx((targets**2).mean())
    np.testing.assert_allclose(weight.grad, residual.T @ rows.obs, rtol=1e-6)
    np.testing.assert_allclose(bias.detach(), -0.5 * residual.sum(0), rtol=1e-6)

    # TD residuals [4, -7] and [4, -8, 4] decay by 1/8 within each episode.
    v = torch.tensor([0.0, 8.0, 0.0, float("nan")])
    adv = gae(buf[:], v[rows.obs.argmax(1)], v[rows.obs_next.argmax(1)], 0.5, 0.25)
    torch.testing.assert_close(adv, torch.tensor([3.125, -7.0, 3.0625, -7.5, 4.0]))


def test_her_stops_intrinsic_rewards_without_changing_samples():
    rows = lake()
    rows.terminated = rows.terminated.astype(bool)
    # All futures of an episode reach the same subgoal. Every new target ends after one step.
    goal = np.array([[1], [1], [2], [2], [2]])
    for key in ("obs", "obs_next"):
        rows[key] = {"observation": rows[key], "desired_goal": goal * 0, "achieved_goal": goal}
    buf = replay(rows)
    batch = buf.sample(history_len=3)

    def reward(path):
        hit = (path.obs_next["achieved_goal"] == path.obs["desired_goal"]).all(-1)
        return hit.astype(float), hit.astype(np.int64)

    encoder = nn.Linear(5, 1)
    icm = IntrinsicCuriosityModule(GoalNet(encoder), 1, 4, reward_scale=0.25)
    model = Recurrent(nn.GRU(5, 4), nn.Linear(4, 4))
    with torch.no_grad():
        for param in (*icm.parameters(), *model.head.parameters()):
            param.zero_()
        encoder.weight[0, -1] = 2
    pytest.raises(ValueError, DQNPolicy, model, her=reward, her_ratio=1.5)
    p = DQNPolicy(GoalNet(model), her=reward, her_ratio=1, icm=icm, estimation_step=3)
    # Bonus = 0.25 * (2 * new goal)^2. Q starts at zero and the reward is 1.
    assert p.learn(batch, buffer=buf)["loss"] == pytest.approx((2 * 2**2 + 3 * 5**2) / 5)
    for data in (batch, buf[:]):
        np.testing.assert_array_equal(data.rew, rows.rew)
        assert not data.obs["desired_goal"].any() and not data.obs_next["desired_goal"].any()
