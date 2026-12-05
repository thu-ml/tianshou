"""Policy inference, device handling and finite-history evaluation."""

from copy import deepcopy
from operator import attrgetter
from weakref import WeakKeyDictionary

import numpy as np
import torch
from optree import tree_leaves, tree_map
from torch import nn

from .net import MLP, Atari


def features(x, device=None):
    if isinstance(x, (dict, tuple)):
        return tree_map(lambda a: features(a, device), x)
    x = torch.as_tensor(x, device=device)
    if x.dtype == torch.uint8 and x.ndim >= 3:
        return x.float() / 255
    return x.float() if x.is_floating_point() else x


def mask(info, *, allow_empty=False):
    valid = info.get("players", {}).get("action_mask", info.get("action_mask"))
    if valid is None:
        return None
    valid = torch.as_tensor(valid, dtype=torch.bool)
    if not allow_empty and not valid.any(-1).all():
        raise ValueError("no legal action at a decision")
    return valid


def masked(q, valid):
    if valid is None:
        return q
    valid = valid.to(q.device)
    return q.masked_fill(~valid, -torch.inf)


def index(x, a):
    return x[torch.arange(len(a), device=x.device), a.long()]


def optimize(optimizer, loss):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.detach().item()


def frozen(m):
    return deepcopy(m).requires_grad_(False)


@torch.no_grad()
def sync(target, source, tau):
    for t, p in zip(target.parameters(), source.parameters(), strict=True):
        t.lerp_(p, tau)
    for t, p in zip(target.buffers(), source.buffers(), strict=True):
        t.copy_(p)


def weighted(errors, batch):
    if "weight" in batch:
        errors = errors * torch.as_tensor(batch["weight"], device=errors.device)
    return errors.mean()


def as_state(state, device):
    if state is None:
        return None
    return tree_map(lambda h: torch.as_tensor(h, device=device), state)


def states(*items):
    return None if all(h is None for h in items) else items


def batch_size(x):
    if isinstance(x, list):
        x = x[-1][1]
    return len(x) if isinstance(x, torch.Tensor) else len(tree_leaves(x)[0])


def select(tree, rows):
    return tree_map(lambda x: x.index_select(0, rows), tree)


def split_history(values, sizes, tail=None):
    ends = sizes.cumsum()
    steps = []
    device = tree_leaves(values)[0].device
    for offset in range(sizes.max(), 0, -1):
        rows = np.flatnonzero(sizes >= offset)
        ids = ends[rows] - offset
        rows = torch.as_tensor(rows, device=device)
        ids = torch.as_tensor(ids, device=device)
        steps.append((rows, select(values, ids)))
    if tail is not None:
        steps.append((None, tail))
    return steps


# Learn the output convention from normal calls, without imposing a model flag.
_stateful = WeakKeyDictionary()


def _forward(net, obs, state=None, **kwargs):
    if not isinstance(obs, list):
        y, h = net(obs, state, **kwargs)
        if type(net) not in (MLP, Atari):
            _stateful[net] = h is not None
        return y, h
    history, obs = obs[:-1], obs[-1][1]
    if not history or type(net) in (MLP, Atari):
        return net(obs, state, **kwargs)
    if net not in _stateful:
        # An offline model may never have acted. Probe once without advancing
        # dropout or changing running statistics on the real module.
        device = tree_leaves(obs)[0].device
        devices = [device.index] if device.type == "cuda" else []
        with torch.no_grad(), torch.random.fork_rng(devices):
            buffers = {name: v.clone() for name, v in net.named_buffers()}
            _, h = torch.func.functional_call(net, buffers, (obs, state), kwargs)
        _stateful[net] = h is not None
    if not _stateful[net]:
        return net(obs, state, **kwargs)
    for rows, x in history:
        _, h = net(x, select(state, rows), **select(kwargs, rows))
        if state is None:
            state = tree_map(lambda t: t.new_zeros(batch_size(obs), *t.shape[1:]), h)
        state = tree_map(lambda t, v, i=rows: t.index_copy(0, i, v), state, h)
    return net(obs, state, **kwargs)


class Policy(nn.Module):
    save_state = False

    def _apply(self, fn, recurse=True):
        """Keep optimizer references and accumulated moments on device moves."""
        old = list(self.parameters())
        super()._apply(fn, recurse)
        moved = dict(zip(old, self.parameters(), strict=True))
        for module in self.modules():
            for opt in vars(module).values():
                if isinstance(opt, torch.optim.Optimizer):
                    saved = opt.state_dict()
                    for group in opt.param_groups:
                        group["params"] = [moved.get(p, p) for p in group["params"]]
                    opt.load_state_dict(saved)
        return self

    def inputs(self, replay, b, tail=None, extra=None, *, goal=None):
        """Turn sampled row indices into model inputs, after any goal substitution."""
        if replay is not None:
            replay.check(b)

        def single_input(net):
            if type(net) is nn.ModuleList:
                return all(map(single_input, net))
            return type(net) in (MLP, Atari) or _stateful.get(net) is False

        device = self.device
        raw = b["obs"]
        state = b.get("state")
        if "history_len" not in b or all(map(single_input, self.children())):
            obs = features(raw, device) if tail is None else tail
            return obs, as_state(state, device)
        path = replay.history(b["indices"], b["history_len"])
        if extra is not None:
            path = np.concatenate((path, extra), axis=1)
        valid = path >= 0
        ids = path[valid]
        sizes = valid.sum(axis=1)
        obs = replay.read(ids, ("obs",))["obs"]
        if goal is not None:
            obs["desired_goal"] = np.repeat(goal, sizes, 0)
        steps = split_history(features(obs, device), sizes, tail)
        if state is not None:
            starts = ids[sizes.cumsum() - sizes]
            state = replay.read(starts, ("state",))["state"]
        return steps, as_state(state, device)

    @property
    def device(self):
        # Keep a way to find the parameter. Device moves and parameter replacement stay visible.
        try:
            return self._first_parameter(self).device
        except AttributeError:
            name, param = next(self.named_parameters())
            self._first_parameter = attrgetter(name)
            return param.device

    @torch.no_grad()
    def forward(self, b):
        device = self.device
        obs = features(b["obs"], device)
        state = as_state(b.get("state"), device)
        action, new = self.act(obs, state, mask(b.get("info", {})))
        if not action.is_floating_point():
            action = action.int()
        result = {"act": action.cpu().numpy()}
        if new is not None:
            result["state_next"] = tree_map(lambda h: h.detach().cpu().numpy(), new)
            if self.save_state:
                before = b.get("state")
                if before is None:
                    before = tree_map(np.zeros_like, result["state_next"])
                result["state"] = before
        return result
