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
    """Ingredients for a TD target in sampled row order.

    Attributes:
        reward: One discounted sum per row as a tensor, up to the horizon
            or a boundary. Includes intermediate entropy for soft backups.
        discount: Tensor of bootstrap multipliers. Zero at task termination.
        obs_next: Input for the policy's bootstrap calculation. It may
            include history, so a network cannot always consume it directly.
        mask_next: Legal bootstrap actions, if provided by the environment.
    """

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
    """Pick one future goal per selected row and re-evaluate its path on a copy."""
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
    """Shared return options for temporal-difference policies."""

    estimation_step: int
    her: GoalReward | None
    her_ratio: float
    icm: IntrinsicCuriosityModule | None


class NStepArgs(NStepFields, closed=True):
    """Return options a policy can forward without specifying any other keywords."""


class NStepPolicy(BasePolicy):
    """Build n-step targets and update replay priorities for temporal-difference policies.

    To implement a new TD policy, supply ``act`` and ``optimize_batch``.

    Args:
        gamma: Discount per step. DQN exposes this as ``discount_factor``.
        estimation_step: Maximum rewards to accumulate. Stop early at a
            trajectory boundary. Truncation still allows bootstrapping.
        her: Optional hindsight callback. Given transitions with substituted
            goals, return reward and termination vectors. Keep task failures
            independent of the goal. Terminations may be booleans or 0/1.
        her_ratio: Probability of relabeling a sampled row with a future goal.
        icm: Optional curiosity module for a single discrete action.
    """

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
        """Keep target networks in evaluation mode except for training-time NoisyLinear noise."""
        super().train(mode)
        if mode:
            for target in self._targets:
                self._target_mode(target)
        return self

    @torch.no_grad()
    def compute_nstep_return(
        self, batch: Batch | Columns, buffer: ReplayBuffer, indices: Array
    ) -> tuple[NStepReturn, dict[str, float]]:
        """Inspect targets without fitting the policy or altering the sampled rows.

        Args:
            batch: Sampled transitions, in the same order as the indices.
            buffer: Replay containing the trajectories.
            indices: One replay slot per sampled row.

        Returns:
            The return components and any curiosity loss. Relabeling and
            stochastic policies can consume random draws during this preview.
        """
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
        slots_TB = np.stack(chain)
        valid_TB = np.ones_like(slots_TB, dtype=bool)
        valid_TB[1:] = slots_TB[1:] != slots_TB[:-1]
        t, row = np.nonzero(valid_TB)
        fields = None if self.her or self.icm else ("rew", "terminated")
        path = buffer.read(slots_TB[t, row], fields)
        if self.her:
            relabel(buffer, ids, row, batch, path, self.her, self.her_ratio)
        stop_B = np.full(len(ids), self.n_step, np.intp)
        terminated = np.asarray(path["terminated"], dtype=bool)
        np.minimum.at(stop_B, row[terminated], t[terminated])
        keep = t <= stop_B[row]
        t, row = t[keep], row[keep]
        path = take(path, keep)
        steps_B = np.bincount(row, minlength=len(ids))
        discount = self.gamma**steps_B * (stop_B == self.n_step)
        last_B = slots_TB[steps_B - 1, np.arange(len(ids))]
        tail = buffer.read(last_B, ("obs_next", "info_next"))
        extra_BT = None
        if self.n_step > 1:
            # History is batch-first and already includes the sampled step.
            extra_BT = np.where(np.arange(1, self.n_step) < steps_B[:, None], slots_TB[1:].T, -1)
        d, y, valid_actions = self._bootstrap_inputs(batch, buffer, ids, tail, discount, extra_BT)
        rewards, loss = path.rew, None
        if self.icm is not None:
            if preview:
                # no_grad alone would still change a BatchNorm encoder's running statistics.
                buffers = {k: v.clone() for k, v in self.icm.named_buffers()}
                rewards, loss = torch.func.functional_call(self.icm, buffers, (path,))
            else:
                rewards, loss = self.icm(path)
        total_B = np.bincount(row, self.gamma**t * rewards, minlength=len(ids))
        reward = torch.as_tensor(total_B, dtype=torch.float32, device=d.device)
        if extra_BT is not None:
            self._add_intermediate_rewards(reward, batch, buffer, ids, extra_BT, preview)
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
        """Implement the TD update and return metrics and one unweighted priority per row."""
        raise NotImplementedError

    def learn(
        self, batch: Batch | Columns, *, buffer: ReplayBuffer, indices: Array
    ) -> dict[str, float]:
        """Fit one batch and send priority updates to the sampled slots.

        Read the current observations and actions from ``batch``. Read rewards,
        termination flags and successors from ``buffer`` starting at ``indices``.
        Goal relabeling and curiosity change the learning targets only.
        """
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
