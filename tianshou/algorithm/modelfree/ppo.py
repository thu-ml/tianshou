from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch

from tianshou.algorithm import A2C
from tianshou.algorithm.modelfree.a2c import A2CTrainingStats
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import Batch, ReplayBuffer, SequenceSummaryStats, to_torch_as
from tianshou.data.types import LogpOldProtocol, RolloutBatchProtocol
from tianshou.utils.net.continuous import ContinuousCritic
from tianshou.utils.net.discrete import DiscreteCritic


def _info_layout(info: Batch) -> tuple:
    """Only batch decisions whose info fields can be stacked without padding."""
    return tuple(
        (key, _info_layout(value) if isinstance(value, Batch) else (value.shape[1:], value.dtype))
        for key, value in info.items()
    )


class _SequenceInfo(Batch):
    """Keep the actor's per-frame get() defaults without splitting the recurrent unroll."""

    __slots__ = ("_frames",)

    def __init__(self, frames: np.ndarray, columns: Batch | None = None) -> None:
        object.__setattr__(self, "_frames", frames)
        super().__init__(columns)
        if columns is not None:
            return
        # Collate nested and variable-length fields before Batch tries to stack them.
        rows = [frame.to_dict(recursive=False) for frame in frames.flat]
        for key in dict.fromkeys(k for row in rows for k in row):
            values = [row[key] for row in rows if key in row]
            if all(isinstance(v, Batch) for v in values):
                nested = np.fromiter((row.pop(key, Batch()) for row in rows), dtype=object)
                self[key] = _SequenceInfo(nested.reshape(frames.shape))
            elif len({v.shape for v in values if isinstance(v, torch.Tensor)}) > 1:
                tensors = np.fromiter((row.pop(key, None) for row in rows), dtype=object)
                self[key] = tensors.reshape(frames.shape)
        # Let Batch handle missing values, then restore the batch and time axes.
        for key, value in Batch(rows).items():
            self[key] = value.reshape(*frames.shape, *value.shape[1:])

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, str):
            return super().__getitem__(index)
        frames = self._frames[index]
        if not isinstance(frames, np.ndarray):
            return frames
        # Minibatches select whole windows. A time slice can have different keys.
        columns = (
            super().__getitem__(index)
            if frames.ndim == 2 and not isinstance(index, tuple)
            else None
        )
        return _SequenceInfo(frames, columns)

    def get(self, key: str, default: Any = None) -> Any:
        if key not in self or isinstance(self[key], Batch):
            return super().get(key, default)
        value = self[key]
        present = np.fromiter((key in frame for frame in self._frames.flat), dtype=bool)
        if present.all():
            return value
        if default is None:
            return np.fromiter((f.get(key) for f in self._frames.flat), dtype=object).reshape(
                self._frames.shape
            )
        mask = present.reshape(self._frames.shape + (1,) * (value.ndim - self._frames.ndim))
        if isinstance(value, torch.Tensor):
            return torch.where(torch.as_tensor(mask, device=value.device), value, default)
        return np.where(mask, value, default)


@dataclass(eq=False)
class _RecurrentGroup:
    """Rows that can share one actor call, even after minibatch shuffling."""

    padding: int
    initial: bool
    info: Batch


def _prepare_recurrent_groups(
    batch: RolloutBatchProtocol, buffer: ReplayBuffer, indices: np.ndarray
) -> None:
    """Collate the recorded inputs once for both PPO passes and all training epochs."""
    policy = batch.policy
    padding = np.zeros(len(indices), dtype=int)
    if buffer.stack_num > 1:
        env_stack = buffer.options["save_only_last_obs"]
        # Replay pads by repeating the oldest row, including its incoming state.
        start = -1 if env_stack else 0
        policy.hidden_state_in = policy.hidden_state_in[:, start]
        policy.state_is_none = policy.state_is_none[:, start]
        if env_stack:
            policy.info_in = policy.info_in[:, -1]
        elif not buffer.options["sample_avail"]:
            for _ in range(buffer.stack_num - 1):
                prev = buffer.prev(indices)
                padding += prev == indices
                indices = prev

    info = policy.info_in
    groups: dict[tuple, list[int]] = {}
    for i, (pad, initial) in enumerate(zip(padding, policy.state_is_none, strict=True)):
        entries = info[i, pad:] if info.ndim == 2 else (info[i],)
        layouts = tuple(_info_layout(entry.batch) for entry in entries)
        groups.setdefault((pad, initial, layouts), []).append(i)

    batch.ppo_group = np.empty(len(batch), dtype=object)
    batch.ppo_row = np.empty(len(batch), dtype=int)
    for (pad, initial, layouts), rows in groups.items():
        entries = info[rows, pad:] if info.ndim == 2 else info[rows]
        frames = np.fromiter(
            (e.batch[e.row] if e.batch.get_keys() else e.batch for e in entries.flat), dtype=object
        ).reshape(entries.shape)
        if info.ndim == 1:
            actor_info = Batch(frames)
        elif len(set(layouts)) == 1:
            actor_info = Batch.stack([Batch(step) for step in frames.T], axis=1)
        else:
            actor_info = _SequenceInfo(frames)
        batch.ppo_group[rows] = _RecurrentGroup(pad, initial, actor_info)
        batch.ppo_row[rows] = np.arange(len(rows))


class PPO(A2C):
    """Implementation of Proximal Policy Optimization. arXiv:1707.06347.

    For recurrent actors, PPO replays each sequence from the state that entered
    its first valid frame. Gradients flow through the sequence, excluding replay
    padding. The critic keeps the full stack.

    When keys vary within a sequence, use ``info.get(key, default)`` for a
    per-frame fallback or ``info[:, t]`` to access the keys at time ``t``.
    Variable-length tensors are kept as individual objects, so ``info[:, t]``
    can recover the original tensor shape at each step.
    With ``save_only_last_obs=True``, the reconstructed stack represents one
    decision, so the actor uses that decision's incoming state.
    Clearing the buffer mid-episode discards earlier frames. Store full observations
    or set ``sample_avail=True`` to exclude incomplete stacks in that case.
    """

    def __init__(
        self,
        *,
        policy: ProbabilisticActorPolicy,
        critic: torch.nn.Module | ContinuousCritic | DiscreteCritic,
        optim: OptimizerFactory,
        eps_clip: float = 0.2,
        dual_clip: float | None = None,
        value_clip: bool = False,
        advantage_normalization: bool = True,
        recompute_advantage: bool = False,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: float | None = None,
        gae_lambda: float = 0.95,
        max_batchsize: int = 256,
        gamma: float = 0.99,
        return_scaling: bool = False,
    ) -> None:
        r"""
        :param policy: the policy containing the actor network.
        :param critic: the critic network. (s -> V(s))
        :param optim: the optimizer factory for the policy's actor network and the critic networks.
        :param eps_clip: determines the range of allowed change in the policy during a policy update:
            The ratio of action probabilities indicated by the new and old policy is
            constrained to stay in the interval [1 - eps_clip, 1 + eps_clip].
            Small values thus force the new policy to stay close to the old policy.
            Typical values range between 0.1 and 0.3, the value of 0.2 is recommended
            in the original PPO paper.
            The optimal value depends on the environment; more stochastic environments may
            need larger values.
        :param dual_clip: a clipping parameter (denoted as c in the literature) that prevents
            excessive pessimism in policy updates for negative-advantage actions.
            Excessive pessimism occurs when the policy update too strongly reduces the probability
            of selecting actions that led to negative advantages, potentially eliminating useful
            actions based on limited negative experiences.
            When enabled (c > 1), the objective for negative advantages becomes:
            max(min(r(θ)A, clip(r(θ), 1-ε, 1+ε)A), c*A), where min(r(θ)A, clip(r(θ), 1-ε, 1+ε)A)
            is the original single-clipping objective determined by `eps_clip`.
            This creates a floor on negative policy gradients, maintaining some probability
            of exploring actions despite initial negative outcomes.
            Larger values (e.g., 2.0 to 5.0) maintain more exploration, while values closer
            to 1.0 provide less protection against pessimistic updates.
            Set to None to disable dual clipping.
        :param value_clip: flag indicating whether to enable clipping for value function updates.
            When enabled, restricts how much the value function estimate can change from its
            previous prediction, using the same clipping range as the policy updates (eps_clip).
            This stabilizes training by preventing large fluctuations in value estimates,
            particularly useful in environments with high reward variance.
            The clipped value loss uses a pessimistic approach, taking the maximum of the
            original and clipped value errors:
            max((returns - value)², (returns - v_clipped)²)
            Setting to True often improves training stability but may slow convergence.
            Implementation follows the approach mentioned in arXiv:1811.02553v3 Sec. 4.1.
        :param advantage_normalization: whether to do per mini-batch advantage
            normalization.
        :param recompute_advantage: whether to recompute advantage every update
            repeat according to https://arxiv.org/pdf/2006.05990.pdf Sec. 3.5.
        :param vf_coef: coefficient that weights the value loss relative to the actor loss in
            the overall loss function.
            Higher values prioritize accurate value function estimation over policy improvement.
            Controls the trade-off between policy optimization and value function fitting.
            Typically set between 0.5 and 1.0 for most actor-critic implementations.
        :param ent_coef: coefficient that weights the entropy bonus relative to the actor loss.
            Controls the exploration-exploitation trade-off by encouraging policy entropy.
            Higher values promote more exploration by encouraging a more uniform action distribution.
            Lower values focus more on exploitation of the current policy's knowledge.
            Typically set between 0.01 and 0.05 for most actor-critic implementations.
        :param max_grad_norm: the maximum L2 norm threshold for gradient clipping.
            When not None, gradients will be rescaled using to ensure their L2 norm does not
            exceed this value. This prevents exploding gradients and stabilizes training by
            limiting the magnitude of parameter updates.
            Set to None to disable gradient clipping.
        :param gae_lambda: the lambda parameter in [0, 1] for generalized advantage estimation (GAE).
            Controls the bias-variance tradeoff in advantage estimates, acting as a
            weighting factor for combining different n-step advantage estimators. Higher values
            (closer to 1) reduce bias but increase variance by giving more weight to longer
            trajectories, while lower values (closer to 0) reduce variance but increase bias
            by relying more on the immediate TD error and value function estimates. At λ=0,
            GAE becomes equivalent to the one-step TD error (high bias, low variance); at λ=1,
            it becomes equivalent to Monte Carlo advantage estimation (low bias, high variance).
            Intermediate values create a weighted average of n-step returns, with exponentially
            decaying weights for longer-horizon returns. Typically set between 0.9 and 0.99 for
            most policy gradient methods.
        :param max_batchsize: the maximum size of the batch when computing GAE.
        :param gamma: the discount factor in [0, 1] for future rewards.
            This determines how much future rewards are valued compared to immediate ones.
            Lower values (closer to 0) make the agent focus on immediate rewards, creating "myopic"
            behavior. Higher values (closer to 1) make the agent value long-term rewards more,
            potentially improving performance in tasks where delayed rewards are important but
            increasing training variance by incorporating more environmental stochasticity.
            Typically set between 0.9 and 0.99 for most reinforcement learning tasks
        :param return_scaling: flag indicating whether to enable scaling of estimated returns by
            dividing them by their running standard deviation without centering the mean.
            This reduces the magnitude variation of advantages across different episodes while
            preserving their signs and relative ordering.
            The use of running statistics (rather than batch-specific scaling) means that early
            training experiences may be scaled differently than later ones as the statistics evolve.
            When enabled, this improves training stability in environments with highly variable
            reward scales and makes the algorithm less sensitive to learning rate settings.
            However, it may reduce the algorithm's ability to distinguish between episodes with
            different absolute return magnitudes.
            Best used in environments where the relative ordering of actions is more important
            than the absolute scale of returns.
        """
        assert dual_clip is None or dual_clip > 1.0, (
            f"Dual-clip PPO parameter should greater than 1.0 but got {dual_clip}"
        )

        super().__init__(
            policy=policy,
            critic=critic,
            optim=optim,
            vf_coef=vf_coef,
            ent_coef=ent_coef,
            max_grad_norm=max_grad_norm,
            gae_lambda=gae_lambda,
            max_batchsize=max_batchsize,
            gamma=gamma,
            return_scaling=return_scaling,
        )
        self.eps_clip = eps_clip
        self.dual_clip = dual_clip
        self.value_clip = value_clip
        self.advantage_normalization = advantage_normalization
        self.recompute_adv = recompute_advantage

    def _log_prob_and_dists(
        self, batch: RolloutBatchProtocol
    ) -> tuple[torch.Tensor, list[torch.distributions.Distribution]]:
        if "ppo_group" not in batch.get_keys():
            dist = self.policy(batch).dist
            return dist.log_prob(batch.act), [dist]

        groups: dict[_RecurrentGroup, list[int]] = {}
        for i, group in enumerate(batch.ppo_group):
            groups.setdefault(group, []).append(i)

        log_probs, dists = [], []
        for group, rows in groups.items():
            part = batch[rows] if len(groups) > 1 else batch
            state = None if group.initial else part.policy.hidden_state_in
            obs = part.obs[:, group.padding :] if group.padding else part.obs
            info = group.info[part.ppo_row] if group.info.get_keys() else Batch()
            dist = self.policy(Batch(part, obs=obs, info=info), state).dist
            log_probs.append(dist.log_prob(part.act))
            dists.append(dist)
        if len(groups) == 1:
            return log_probs[0], dists
        # Align the probabilities with actions and advantages in the shuffled minibatch.
        order = np.argsort(np.concatenate(list(groups.values())))
        return torch.cat(log_probs)[order.tolist()], dists

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> LogpOldProtocol:
        if self.recompute_adv:
            # buffer input `buffer` and `indices` to be used in `_update_with_batch()`.
            self._buffer, self._indices = buffer, indices
        batch = self._add_returns_and_advantages(batch, buffer, indices)
        batch.act = to_torch_as(batch.act, batch.v_s)
        if hasattr(batch.get("policy"), "hidden_state_in"):
            _prepare_recurrent_groups(batch, buffer, indices)
        logp_old = []
        with torch.no_grad():
            for minibatch in batch.split(self.max_batchsize, shuffle=False, merge_last=True):
                logp, _ = self._log_prob_and_dists(minibatch)
                logp_old.append(logp)
            batch.logp_old = torch.cat(logp_old, dim=0).flatten()
        return cast(LogpOldProtocol, batch)

    def _update_with_batch(  # type: ignore[override]
        self,
        batch: LogpOldProtocol,
        batch_size: int | None,
        repeat: int,
    ) -> A2CTrainingStats:
        losses, clip_losses, vf_losses, ent_losses = [], [], [], []
        gradient_steps = 0
        split_batch_size = batch_size or -1
        for step in range(repeat):
            if self.recompute_adv and step > 0:
                batch = cast(
                    LogpOldProtocol,
                    self._add_returns_and_advantages(batch, self._buffer, self._indices),
                )
            for minibatch in batch.split(split_batch_size, merge_last=True):
                gradient_steps += 1
                # calculate loss for actor
                advantages = minibatch.adv
                logp, dists = self._log_prob_and_dists(minibatch)
                if self.advantage_normalization:
                    mean, std = advantages.mean(), advantages.std()
                    advantages = (advantages - mean) / (std + self._eps)  # per-batch norm
                ratios = (logp - minibatch.logp_old).exp().float()
                ratios = ratios.reshape(ratios.size(0), -1).transpose(0, 1)
                surr1 = ratios * advantages
                surr2 = ratios.clamp(1.0 - self.eps_clip, 1.0 + self.eps_clip) * advantages
                if self.dual_clip:
                    clip1 = torch.min(surr1, surr2)
                    clip2 = torch.max(clip1, self.dual_clip * advantages)
                    clip_loss = -torch.where(advantages < 0, clip2, clip1).mean()
                else:
                    clip_loss = -torch.min(surr1, surr2).mean()
                # calculate loss for critic
                value = self.critic(minibatch.obs).flatten()
                if self.value_clip:
                    v_clip = minibatch.v_s + (value - minibatch.v_s).clamp(
                        -self.eps_clip,
                        self.eps_clip,
                    )
                    vf1 = (minibatch.returns - value).pow(2)
                    vf2 = (minibatch.returns - v_clip).pow(2)
                    vf_loss = torch.max(vf1, vf2).mean()
                else:
                    vf_loss = (minibatch.returns - value).pow(2).mean()
                # calculate regularization and overall loss
                entropies = [dist.entropy() for dist in dists]
                ent_loss = (entropies[0] if len(entropies) == 1 else torch.cat(entropies)).mean()
                loss = clip_loss + self.vf_coef * vf_loss - self.ent_coef * ent_loss
                self.optim.step(loss)
                clip_losses.append(clip_loss.item())
                vf_losses.append(vf_loss.item())
                ent_losses.append(ent_loss.item())
                losses.append(loss.item())

        return A2CTrainingStats(
            loss=SequenceSummaryStats.from_sequence(losses),
            actor_loss=SequenceSummaryStats.from_sequence(clip_losses),
            vf_loss=SequenceSummaryStats.from_sequence(vf_losses),
            ent_loss=SequenceSummaryStats.from_sequence(ent_losses),
            gradient_steps=gradient_steps,
        )
