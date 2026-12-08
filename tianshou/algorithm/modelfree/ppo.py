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


class _WindowInfo(Batch):
    """Keep the original info at each step of a single batched actor call."""

    __slots__ = ("_steps",)

    def __init__(self, steps: list[Batch]) -> None:
        object.__setattr__(self, "_steps", steps)
        for key in dict.fromkeys(k for step in steps for k in step.get_keys()):
            values = [step[key] for step in steps if key in step]
            if all(isinstance(v, Batch) for v in values):
                self[key] = _WindowInfo([step.get(key, Batch()) for step in steps])
            elif any(isinstance(v, Batch) for v in values) or len({v.shape for v in values}) > 1:
                self[key] = self._objects(key)
            else:
                # Batch fills absent rows. Put time after the minibatch dimension.
                column = Batch([{"v": s[key]} if key in s else {} for s in steps])
                self[key] = column.v.swapaxes(0, 1)

    def _objects(self, key: str) -> np.ndarray:
        n = next(len(s[key]) for s in self._steps if key in s)
        cells = (x for step in self._steps for x in step.get(key, [None] * n))
        return np.fromiter(cells, dtype=object).reshape(len(self._steps), n).T

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, tuple) and len(index) == 2 and isinstance(index[1], int | np.integer):
            step = self._steps[index[1]]
            return step[index[0]] if step.get_keys() else step
        return super().__getitem__(index)

    def get(self, key: str, default: Any = None) -> Any:
        value = super().get(key, default)
        if key not in self or isinstance(value, Batch) or all(key in s for s in self._steps):
            return value
        if default is None:
            return self._objects(key)
        present = np.array([key in step for step in self._steps])
        mask = present.reshape(present.shape + (1,) * (value.ndim - 2))
        if isinstance(value, torch.Tensor):
            return torch.where(torch.as_tensor(mask, device=value.device), value, default)
        return np.where(mask, value, default)


class PPO(A2C):
    """Implementation of Proximal Policy Optimization. arXiv:1707.06347.

    For recurrent policies, PPO records the action's log probability during
    collection. It evaluates the current policy from the state entering the
    first real decision in each window. The actor sees the entire window in
    one call, so gradients can flow back to its first frame.

    Use ``info[:, t]`` for the original fields at time ``t``. A stack reconstructed
    with ``save_only_last_obs=True`` is one observation. If the buffer is cleared
    mid-episode, keep full observations or use ``sample_avail=True`` to exclude
    incomplete stacks.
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

    def _evaluate_actions(self, batch: LogpOldProtocol) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the current action log probabilities and mean entropy."""
        if "replay_start" not in batch.get_keys():
            dist = self.policy(batch).dist
            return dist.log_prob(batch.act), dist.entropy().mean()

        policy = batch.policy
        stacked = policy.info_in.ndim == 2
        steps = policy.info_in if stacked else policy.info_in[:, None]
        # Batch compatible windows together. An absent key can trigger an actor
        # default, so it must not be padded with a value from a different window.
        groups: dict[tuple, list[int]] = {}
        for row, start in enumerate(batch.replay_start):
            layouts = tuple(step.layout for step in steps[row, start:])
            groups.setdefault((start, policy.state_is_none[row], layouts), []).append(row)

        logp = torch.empty_like(batch.logp_old)
        entropies = []
        for (start, initial, layouts), rows in groups.items():
            part = batch if len(groups) == 1 else batch[rows]
            state = None if initial else part.policy.hidden_state_in
            obs = part.obs[:, start:] if stacked else part.obs
            infos = [Batch([s.data for s in step]) for step in steps[rows, start:].T]
            info = infos[0]
            if stacked:
                info = Batch.stack(infos, axis=1) if len(set(layouts)) == 1 else _WindowInfo(infos)
            dist = self.policy(Batch(part, obs=obs, info=info), state).dist
            logp[rows] = dist.log_prob(part.act)
            entropies.append(dist.entropy())
        return logp, torch.cat(entropies).mean()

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
        if not hasattr(batch.get("policy"), "hidden_state_in"):
            logp_old = []
            with torch.no_grad():
                for minibatch in batch.split(self.max_batchsize, shuffle=False, merge_last=True):
                    logp_old.append(self.policy(minibatch).dist.log_prob(minibatch.act))
                batch.logp_old = torch.cat(logp_old, dim=0).flatten()
            return cast(LogpOldProtocol, batch)

        policy = batch.policy
        batch.replay_start = np.zeros(len(indices), dtype=int)
        batch.logp_old = policy.logp_old
        if buffer.stack_num > 1:
            # The action belongs to the last decision. Use the state entering
            # the first one, even when replay has repeated it as left padding.
            env_stack = buffer.options["save_only_last_obs"]
            first = -1 if env_stack else 0
            batch.logp_old = policy.logp_old[:, -1]
            policy.hidden_state_in = policy.hidden_state_in[:, first]
            policy.state_is_none = policy.state_is_none[:, first]
            if env_stack:
                policy.info_in = policy.info_in[:, -1]
            elif not buffer.options["sample_avail"]:
                for _ in range(buffer.stack_num - 1):
                    prev = buffer.prev(indices)
                    batch.replay_start += prev == indices
                    indices = prev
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
                logp, ent_loss = self._evaluate_actions(minibatch)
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
