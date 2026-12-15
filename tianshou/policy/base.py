"""Policy inference, device handling and finite-history evaluation."""

from collections.abc import Callable
from functools import cache
from operator import attrgetter
from typing import Any, Self, cast
from weakref import WeakKeyDictionary

import numpy as np
import torch
from torch import Tensor, nn

from .._tree import tree_leaves, tree_map
from .._types import Array, Columns, History, Input, Metrics, Obs, State, Tree
from ..data import Batch, ReplayBuffer
from ..utils.net import MLP, Atari
from ..utils.net.common import discrete_action, features


def mask(info: Columns, *, allow_empty: bool = False) -> Tensor | None:
    """Prefer the player action mask to the environment mask. True means legal."""
    valid = info.get("players", {}).get("action_mask", info.get("action_mask"))
    if valid is None:
        return None
    valid = torch.as_tensor(valid, dtype=torch.bool)
    if not allow_empty and not valid.any(-1).all():
        raise ValueError("no legal action at a decision")
    return valid


def masked(q: Tensor, valid: Tensor | None) -> Tensor:
    """Set scores of illegal actions to negative infinity."""
    if valid is None:
        return q
    valid = valid.to(q.device)
    return q.masked_fill(~valid, -torch.inf)


def index(x: Tensor, a: Tensor) -> Tensor:
    """Select the recorded action for each row, keeping any atom or quantile axis."""
    return x[torch.arange(len(a), device=x.device), discrete_action(a)]


@torch.no_grad()
def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """Interpolate target parameters and copy running statistics when ``tau`` is positive."""
    if tau == 0:
        return
    for t, p in zip(target.parameters(), source.parameters(), strict=True):
        if tau == 1:
            t.copy_(p)
        else:
            t.lerp_(p, tau)
    for t, p in zip(target.buffers(), source.buffers(), strict=True):
        t.copy_(p)


def weighted(errors: Tensor, weight: Array | Tensor | None) -> Tensor:
    """Apply optional row weights before averaging all entries."""
    if weight is not None:
        errors = errors * torch.as_tensor(weight, device=errors.device)
    return errors.mean()


def tanh_log_det(raw: Tensor, action: Tensor) -> Tensor:
    """Log Jacobian before tanh rounds a bounded action to an endpoint."""
    return torch.distributions.TanhTransform().log_abs_det_jacobian(raw, action).sum(-1)


def normal(params: Tensor) -> torch.distributions.Normal:
    """Build independent scalar Normals from concatenated means and log standard deviations."""
    mu, log_std = params.chunk(2, -1)
    return torch.distributions.Normal(mu, log_std.clamp(-5, 2).exp())


def tanh_entropy(dist: torch.distributions.Distribution) -> Tensor:
    """H(tanh U) = H(U) + E[log |da/du|], with a fresh differentiable draw."""
    u = dist.rsample()
    return dist.entropy() + tanh_log_det(u, u.tanh())


def bootstrap_obs(obs: Obs, suppressed: Array) -> Obs:
    """Keep nonfinite terminal inputs out of batch statistics. Preserve the stored observations."""
    if not suppressed.any():
        return obs
    rows = np.flatnonzero(suppressed)

    def clean(x: Tensor) -> Tensor:
        if not x.is_floating_point():
            return x
        i = torch.as_tensor(rows, device=x.device)
        return x.index_copy(0, i, x.index_select(0, i).nan_to_num_(posinf=0, neginf=0))

    return tree_map(clean, obs)


def as_state(state: Any, device: torch.device) -> State:
    """Move memory leaves to the policy device, preserving the structure."""
    if state is None:
        return None
    return tree_map(lambda h: torch.as_tensor(h, device=device), state)


def split_state(state: State, n: int = 2) -> tuple[State, ...]:
    """Unpack one memory per network, including the initial all-empty state."""
    if state is None:
        return (None,) * n
    if not isinstance(state, tuple) or len(state) != n:
        raise ValueError("expected one state per network")
    return state


def states(*items: State) -> State:
    """Group network memories, returning None when every network is stateless."""
    return None if all(h is None for h in items) else items


def batch_size(x: Input) -> int:
    """Read the batch dimension of the current observation."""
    if isinstance(x, History):
        x = x.obs
    return len(x) if isinstance(x, torch.Tensor) else len(tree_leaves(x)[0])


def select[T](tree: T, rows: Tensor) -> T:
    """Take the same rows along the batch axis of each tensor."""
    return cast(T, tree_map(lambda x: x.index_select(0, rows), tree))


def split_history(obs: Obs, act: Tensor, sizes: Array) -> list[tuple[Tensor, Obs, Tensor]]:
    """Group past observations and actions by time, skipping missing steps."""
    ends = sizes.cumsum()
    steps = []
    for offset in range(sizes.max(), 0, -1):
        rows = np.flatnonzero(sizes >= offset)
        ids = ends[rows] - offset
        rows = torch.as_tensor(rows, device=act.device)
        ids = torch.as_tensor(ids, device=act.device)
        steps.append((rows, select(obs, ids), act.index_select(0, ids)))
    return steps


# Learn the output convention from normal calls, without imposing a model flag.
_stateful: WeakKeyDictionary[nn.Module, bool] = WeakKeyDictionary()


def _stateless(net: nn.Module | None) -> bool:
    return net is None or type(net) in (MLP, Atari) or _stateful.get(net) is False


def _forward(
    net: nn.Module,
    obs: Input,
    state: State = None,
    *,
    action: Tensor | None = None,
    history_action: Callable[[Tensor], Tensor] | None = lambda a: a,
) -> tuple[Any, State]:
    """Replay recorded actions by default. With history_action=None, condition only the last step."""
    kwargs = {} if action is None else {"action": action}
    if not isinstance(obs, History):
        y, h = net(obs, state, **kwargs)
        if type(net) not in (MLP, Atari):
            _stateful[net] = h is not None
        return y, h
    load, obs = obs.load, obs.obs
    if _stateless(net):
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
        if h is None:
            return net(obs, state, **kwargs)
    for rows, x, a in load()[0]:
        before = select(state, rows)
        if action is None or history_action is None:
            _, h = net(x, before)
        else:
            _, h = net(x, before, action=history_action(a))
        if state is None:
            state = tree_map(lambda t: t.new_zeros(batch_size(obs), *t.shape[1:]), h)
        state = tree_map(lambda t, v, i=rows: t.index_copy(0, i, v), state, h)
    return net(obs, state, **kwargs)


class BasePolicy(nn.Module):
    """Base class for policies that act on batches and learn from replay.

    Call ``policy(batch, state=...)`` for inference. Use ``policy.eval()`` for
    evaluation and ``policy.train()`` to resume training. Move the whole policy
    with ``policy.to(device)`` to keep targets and optimizers on the same device.

    To implement a policy, supply ``act`` and ``learn``. For a TD loss, consider
    extending ``NStepPolicy`` to reuse return calculation and priority updates.
    """

    save_state = False

    def act(
        self, obs: Obs, state: State, valid: Tensor | None
    ) -> tuple[Tensor, State] | tuple[Tensor, State, Columns]:
        """Choose tensor actions inside ``forward``.

        Args:
            obs: Numeric observations on the policy device, with batch axis first.
            state: Tensor memory from the previous decision, or None.
            valid: Optional boolean mask of legal actions.

        Returns:
            ``(action, next_state)``, optionally followed by a dictionary of
            columns to store with each action.
        """
        raise NotImplementedError

    def update(
        self, sample_size: int | None, buffer: ReplayBuffer, *, history_len: int | None = None
    ) -> Metrics:
        """Sample once and pass the batch and matching indices to ``learn``.

        Args:
            sample_size: Rows to draw with replacement. Use None for the full rollout.
            buffer: Source of the samples and destination for any priority updates.
            history_len: Maximum steps per learning window, including the sampled step.

        Returns:
            Metrics from ``learn``, including any auxiliary losses.
        """
        batch, ids = buffer.sample(sample_size, history_len=history_len)
        return self.learn(batch, buffer=buffer, indices=ids)

    def learn(self, batch: Batch | Columns, *, buffer: ReplayBuffer, indices: Array) -> Metrics:
        """Learn from selected rows, including any target preparation and priority updates.

        Args:
            batch: Selected transitions. On-policy methods need trajectory boundaries.
            buffer: Buffer that supplied the rows. Finish learning before writing to it.
            indices: Live replay slots in the same order as the batch.

        Returns:
            Metrics from this update.
        """
        raise NotImplementedError

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        """Keep optimizer references and accumulated moments on device moves."""
        old = list(self.parameters())
        super()._apply(fn, recurse)
        moved = dict(zip(old, self.parameters(), strict=True))
        for module in self.modules():
            for optim in vars(module).values():
                if isinstance(optim, torch.optim.Optimizer):
                    saved = optim.state_dict()
                    for group in optim.param_groups:
                        group["params"] = [moved.get(p, p) for p in group["params"]]
                    optim.load_state_dict(saved)
        return self

    def inputs(
        self,
        buffer: ReplayBuffer | None,
        batch: Batch | Columns,
        indices: Array | None,
        tail: Obs | None = None,
        extra: Array | None = None,
        *,
        goal: Array | None = None,
    ) -> tuple[Input, State]:
        """Turn sampled row indices into model inputs, after any goal substitution."""
        device = self.device
        current = features(batch["obs"], device) if tail is None else tail
        state = batch.get("state")
        length = batch.get("history_len", 1)
        if length == 1 and tail is None:
            return current, as_state(state, device)

        @cache
        def load() -> tuple[list[tuple[Tensor, Obs, Tensor]], State]:
            if buffer is None or indices is None:
                raise ValueError("a sampled history requires its replay buffer and indices")
            path_BT = buffer.history(indices, length)
            before = None
            if state is not None:
                starts_B = path_BT[np.arange(len(path_BT)), (path_BT >= 0).argmax(1)]
                memory = buffer.read(starts_B, ("state",))["state"]
                if "state_key" in batch:
                    memory = memory[batch["state_key"]]
                before = as_state(memory, device)
            if tail is None:
                path_BT = path_BT[:, :-1]
            if extra is not None:
                path_BT = np.concatenate((path_BT, extra), axis=1)
            valid_BT = path_BT >= 0
            flat_ids = path_BT[valid_BT]
            if not len(flat_ids):
                return [], before
            sizes_B = valid_BT.sum(axis=1)
            past = buffer.read(flat_ids, ("obs", "act"))
            if goal is not None:
                past.obs["desired_goal"] = np.repeat(goal, sizes_B, 0)
            x, a = features(past.obs, device), features(past.act, device)
            return split_history(x, a, sizes_B), before

        return History(current, load), load()[1] if state is not None else None

    @property
    def device(self) -> torch.device:
        """Device of the policy's first parameter."""
        # Keep a way to find the parameter. Device moves and parameter replacement stay visible.
        try:
            return self._first_parameter(self).device
        except AttributeError:
            name, param = next(self.named_parameters())
            self._first_parameter = attrgetter(name)
            return param.device

    @torch.no_grad()
    def forward(self, batch: Batch | Columns, state: Tree[Array | Tensor | None] = None) -> Batch:
        """Choose actions without tracking gradients. Call as ``policy(batch, state=h)``.

        Args:
            batch: Rows with ``obs`` and optional ``info``, including action masks.
            state: Live memory aligned with the rows. None starts a new sequence.

        Returns:
            A batch with NumPy ``act``, the next ``state`` and any policy-specific
            fields. A feedforward policy returns None for the state.
        """
        device = self.device
        obs = features(batch["obs"], device)
        decision = self.act(obs, as_state(state, device), mask(batch.get("info", {})))
        action, new = decision[:2]
        if not action.is_floating_point():
            action = action.int()
        memory = None if new is None else tree_map(lambda h: h.detach().cpu().numpy(), new)
        extra = decision[2] if len(decision) == 3 else None
        return Batch(extra, act=action.cpu().numpy(), state=memory)
