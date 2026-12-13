"""Policy-side n-step targets, goal relabelling and intrinsic rewards."""

from collections.abc import Callable
from copy import deepcopy
from typing import NamedTuple, Self

import numpy as np
import torch
from torch import Tensor, nn
from typing_extensions import TypedDict

from .._types import Array, Columns, Input
from ..data import Batch, ReplayBuffer, take
from ..utils.net import IntrinsicCuriosityModule, NoisyLinear
from ..utils.net.common import features, optimize
from .base import BasePolicy, bootstrap_obs, mask

type GoalReward = Callable[[Batch], tuple[Array, Array]]


class NStepReturn(NamedTuple):
    reward: Tensor
    discount: Tensor
    obs_next: Input
    mask_next: Tensor | None


def bootstrap(reward: Tensor, discount: Tensor, value: Tensor) -> Tensor:
    """An undefined value at a terminal state must not enter the target."""
    return torch.where(discount == 0, reward, reward + discount * value)


def relabel(
    buffer: ReplayBuffer,
    ids: Array,
    positions: Array,
    batch: Columns,
    path: Batch,
    evaluate: GoalReward,
    ratio: float,
) -> None:
    # Reservoir sampling gives one future per origin without padding episodes.
    future = ids.copy()
    cursor = buffer.next(ids)
    n = 2
    while (cursor != ids).any():
        use = (cursor != ids) & (np.random.rand(len(ids)) < 1 / n)
        future[use] = cursor[use]
        ids, cursor = cursor, buffer.next(cursor)
        n += 1
    achieved = buffer.read(future, ("obs_next",))["obs_next"]["achieved_goal"]
    goal = batch["obs"]["desired_goal"].copy()
    replace = np.random.rand(len(ids)) < ratio
    goal[replace] = achieved[replace]
    for key in ("obs", "obs_next"):
        batch[key] = dict(batch[key], desired_goal=goal)
        path[key]["desired_goal"] = goal[positions]
    changed = replace[positions]
    reward, terminated = evaluate(path)
    path["rew"] = np.where(changed, reward, path["rew"])
    path["terminated"] = np.where(changed, terminated, path["terminated"])


# Subclasses forward these keywords. Only the constructor below supplies defaults.
class NStepFields(TypedDict, total=False):
    estimation_step: int
    her: GoalReward | None
    her_ratio: float
    icm: IntrinsicCuriosityModule | None


class NStepArgs(NStepFields, closed=True): ...


class NStepPolicy(BasePolicy):
    def __init__(
        self,
        *,
        gamma: float = 0.99,
        estimation_step: int = 1,
        her: GoalReward | None = None,
        her_ratio: float = 0.8,
        icm: IntrinsicCuriosityModule | None = None,
    ) -> None:
        super().__init__()
        if type(estimation_step) is not int or estimation_step < 1 or not 0 <= gamma <= 1:
            raise ValueError("invalid return settings")
        if not 0 <= her_ratio <= 1:
            raise ValueError("her_ratio must be in [0, 1]")
        self.gamma, self.n_step = gamma, estimation_step
        self.her = her if her_ratio else None
        self.her_ratio, self.icm = her_ratio, icm
        self._targets: list[nn.Module] = []

    def _target_mode(self, target: nn.Module) -> None:
        target.eval()
        for layer in target.modules():
            if isinstance(layer, NoisyLinear):
                layer.train(self.training)

    def _target[M: nn.Module](self, model: M) -> M:
        target = deepcopy(model).requires_grad_(False)
        self._targets.append(target)
        self._target_mode(target)
        return target

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        if mode:
            for target in self._targets:
                self._target_mode(target)
        return self

    @torch.no_grad()
    def compute_nstep_return(
        self, batch: Batch | Columns, buffer: ReplayBuffer, indices: Array
    ) -> tuple[NStepReturn, dict[str, float]]:
        """Inspect the returns for these slots without changing the sample or fitting ICM."""
        ids = buffer._check_indices(indices, len(batch["act"]))
        target, loss = self._nstep(dict(batch), buffer, ids, preview=True)
        return target, {} if loss is None else {"icm": loss.item()}

    def _nstep(
        self, batch: Columns, buffer: ReplayBuffer, ids: Array, *, preview: bool = False
    ) -> tuple[NStepReturn, Tensor | None]:
        if self.n_step == 1 and self.her is None and self.icm is None:
            rows = buffer.read(ids, ("rew", "terminated", "obs_next", "info_next"))
            discount = self.gamma * np.logical_not(rows.terminated)
            d, y, valid_actions = self._bootstrap_inputs(batch, buffer, ids, rows, discount)
            reward = torch.as_tensor(rows.rew, dtype=torch.float32, device=d.device)
            return NStepReturn(reward, d, y, valid_actions), None

        chain = [ids]
        for _ in range(1, self.n_step):
            chain.append(buffer.next(chain[-1]))
        links = np.stack(chain)
        valid = np.ones_like(links, dtype=bool)
        valid[1:] = links[1:] != links[:-1]
        t, col = np.nonzero(valid)
        fields = None if self.her or self.icm else ("rew", "terminated")
        path = buffer.read(links[t, col], fields)
        if self.her:
            relabel(buffer, ids, col, batch, path, self.her, self.her_ratio)
        stop = np.full(len(ids), self.n_step, np.intp)
        terminated = np.asarray(path["terminated"], dtype=bool)
        np.minimum.at(stop, col[terminated], t[terminated])
        keep = t <= stop[col]
        t, col = t[keep], col[keep]
        path = take(path, keep)
        k = np.bincount(col, minlength=len(ids))
        discount = self.gamma**k * (stop == self.n_step)
        last = links[k - 1, np.arange(len(ids))]
        tail = buffer.read(last, ("obs_next", "info_next"))
        extra = None
        if self.n_step > 1:
            extra = np.where(np.arange(1, self.n_step) < k[:, None], links[1:].T, -1)
        d, y, valid_actions = self._bootstrap_inputs(batch, buffer, ids, tail, discount, extra)
        rewards, loss = path.rew, None
        if self.icm is not None:
            if preview:
                # no_grad alone would still change a BatchNorm encoder's running statistics.
                buffers = {k: v.clone() for k, v in self.icm.named_buffers()}
                rewards, loss = torch.func.functional_call(self.icm, buffers, (path,))
            else:
                rewards, loss = self.icm(path)
        total = np.bincount(col, self.gamma**t * rewards, minlength=len(ids))
        reward = torch.as_tensor(total, dtype=torch.float32, device=d.device)
        if extra is not None:
            self._add_intermediate_rewards(reward, batch, buffer, ids, extra, preview)
        return NStepReturn(reward, d, y, valid_actions), loss

    def _add_intermediate_rewards(
        self,
        reward: Tensor,
        batch: Columns,
        buffer: ReplayBuffer,
        ids: Array,
        extra: Array,
        preview: bool,
    ) -> None:
        """Only soft Bellman targets include entropy between the first and final states."""

    def _bootstrap_inputs(
        self,
        batch: Columns,
        buffer: ReplayBuffer,
        ids: Array,
        tail: Batch,
        discount: Array,
        extra: Array | None = None,
    ) -> tuple[Tensor, Input, Tensor | None]:
        goal = batch["obs"]["desired_goal"] if self.her else None
        if goal is not None:
            tail["obs_next"]["desired_goal"] = goal
        valid_actions = mask(tail.get("info_next", {}), allow_empty=True)
        suppressed = discount == 0
        if valid_actions is not None:
            empty = ~valid_actions.any(-1, keepdim=True)
            if empty[~suppressed].any():
                raise ValueError("no legal action at a state that requires bootstrapping")
            valid_actions = valid_actions | empty
        device = self.device
        data = bootstrap_obs(features(tail["obs_next"], device), suppressed)
        y, _ = self.inputs(buffer, batch, ids, data, extra, goal=goal)
        return torch.as_tensor(discount, dtype=torch.float32, device=device), y, valid_actions

    def optimize_batch(
        self, batch: Columns, x: Input, returns: NStepReturn
    ) -> tuple[dict[str, float], Tensor]:
        raise NotImplementedError

    def learn(
        self, batch: Batch | Columns, *, buffer: ReplayBuffer, indices: Array
    ) -> dict[str, float]:
        ids = buffer._check_indices(indices, len(batch["act"]))
        if not len(ids):
            raise ValueError("cannot learn from an empty batch")
        batch = dict(batch)
        target, loss = self._nstep(batch, buffer, ids)
        # The policy can share the encoder. Finish its curiosity gradient before updating Q.
        aux = {}
        if self.icm is not None and loss is not None:
            aux["icm"] = optimize(self.icm.optim, loss)
        goal = batch["obs"]["desired_goal"] if self.her else None
        x, _ = self.inputs(buffer, batch, ids, goal=goal)
        batch["act"] = features(batch["act"], target.reward.device)
        metrics, priority = self.optimize_batch(batch, x, target)
        buffer.update_weight(ids, priority)
        return metrics | aux
