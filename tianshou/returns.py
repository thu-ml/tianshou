"""Policy-side n-step targets, goal relabelling and intrinsic rewards."""

import numpy as np
import torch
from optree import tree_leaves
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam

from .data import take
from .net import _mlp, vector
from .policy import Policy, features, mask, optimize


def bootstrap(reward, discount, value):
    """An undefined value at a terminal state must not enter the target."""
    return torch.where(discount == 0, reward, reward + discount * value)


def relabel(replay, ids, positions, batch, path, evaluate):
    # Reservoir sampling gives one future per origin without padding episodes.
    future = ids.copy()
    cursor = replay.next(ids)
    n = 2
    while (cursor != ids).any():
        use = (cursor != ids) & (np.random.rand(len(ids)) < 1 / n)
        future[use] = cursor[use]
        ids, cursor = cursor, replay.next(cursor)
        n += 1
    achieved = replay.read(future, ("obs_next",))["obs_next"]["achieved_goal"]
    goal = batch["obs"]["desired_goal"].copy()
    replace = np.random.rand(len(ids)) < 0.8
    goal[replace] = achieved[replace]
    for key in ("obs", "obs_next"):
        batch[key]["desired_goal"] = goal
        path[key]["desired_goal"] = goal[positions]
    path["rew"], path["terminated"] = evaluate(path)


class ICM(nn.Module):
    def __init__(self, obs_dim, actions, dim=16, *, optim=Adam):
        super().__init__()
        self.encoder = _mlp(obs_dim, dim)
        self.inverse = _mlp(dim * 2, actions)
        self.predictor = _mlp(dim + actions, dim)
        self.actions = actions
        self.opt = optim(self.parameters())

    def augment(self, b):
        device = next(self.parameters()).device
        x = self.encoder(vector(features(b["obs"], device)))
        y = self.encoder(vector(features(b["obs_next"], device)))
        a = torch.as_tensor(b["act"], device=device).long()
        logits = self.inverse(torch.cat([x, y], -1))
        pred = self.predictor(torch.cat([x, F.one_hot(a, self.actions).float()], -1))
        intrinsic = (pred - y.detach()).square().mean(-1)
        b["rew"] = b["rew"] + 0.1 * intrinsic.detach().cpu().numpy()
        return optimize(
            self.opt, 0.8 * F.cross_entropy(logits, a) + 0.2 * intrinsic.mean()
        )


class NStepPolicy(Policy):
    def __init__(self, *, gamma=0.99, n_step=3, her=None, icm=None):
        super().__init__()
        if type(n_step) is not int or n_step < 1 or not 0 <= gamma <= 1:
            raise ValueError("invalid return settings")
        self.gamma, self.n_step = gamma, n_step
        self.her, self.icm = her, icm

    def returns(self, replay, b):
        replay.check(b)
        ids = b["indices"]
        chain = [ids]
        for _ in range(1, self.n_step):
            chain.append(replay.next(chain[-1]))
        links = np.stack(chain)
        valid = np.ones_like(links, dtype=bool)
        valid[1:] = links[1:] != links[:-1]
        t, col = np.nonzero(valid)
        fields = None if self.her or self.icm else ("rew", "terminated")
        path = replay.read(links[t, col], fields)
        if self.her:
            relabel(replay, ids, col, b, path, self.her)
        stop = np.full(len(ids), self.n_step, np.intp)
        done = path["terminated"]
        np.minimum.at(stop, col[done], t[done])
        keep = t <= stop[col]
        t, col = t[keep], col[keep]
        path = take(path, keep)
        aux = {} if self.icm is None else {"icm": self.icm.augment(path)}
        reward = np.bincount(col, self.gamma**t * path["rew"], minlength=len(ids))
        k = np.bincount(col, minlength=len(ids))
        discount = self.gamma**k * (stop == self.n_step)
        last = links[k - 1, np.arange(len(ids))]
        tail = replay.read(last, ("obs_next", "info_next"))
        goal = b["obs"]["desired_goal"] if self.her else None
        if goal is not None:
            tail["obs_next"]["desired_goal"] = goal
        valid_actions = mask(tail.get("info_next", {}), allow_empty=True)
        if valid_actions is not None:
            empty = ~valid_actions.any(-1, keepdim=True)
            discount[empty.flatten(1).any(-1).numpy()] = 0
            valid_actions = valid_actions | empty
        device = self.device
        data = features(tail["obs_next"], device)
        # Distribution constructors can reject NaNs even before the bootstrap
        # is masked out. Only sanitize the local copy of suppressed inputs.
        suppressed = discount == 0
        if suppressed.any():
            for x in tree_leaves(data):
                if x.is_floating_point():
                    x[suppressed] = torch.nan_to_num(x[suppressed], posinf=0, neginf=0)
        extra = None
        if "history_len" in b and self.n_step > 1:
            extra = np.where(np.arange(1, self.n_step) < k[:, None], links[1:].T, -1)
        y, _ = self.inputs(replay, b, data, extra, goal=goal)
        target = (
            torch.as_tensor(reward, dtype=torch.float32, device=device),
            torch.as_tensor(discount, dtype=torch.float32, device=device),
            y,
            valid_actions,
        )
        return target, aux

    def update(self, b, *, replay):
        if self.her:
            b = dict(b, obs=dict(b["obs"]), obs_next=dict(b["obs_next"]))
        target, aux = self.returns(replay, b)
        device = target[0].device
        goal = b["obs"]["desired_goal"] if self.her else None
        x, _ = self.inputs(replay, b, goal=goal)
        b = dict(b, act=torch.as_tensor(b["act"], device=device))
        metrics, priority = self.learn(b, x, *target)
        replay.update_priority(b, priority)
        return metrics | aux
