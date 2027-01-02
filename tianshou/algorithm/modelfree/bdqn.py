from typing import cast

import numpy as np
import torch

from tianshou.algorithm.modelfree.dqn import (
    DiscreteQLearningPolicy,
    QLearningOffPolicyAlgorithm,
    _uses_default_discrete_q_forward,
)
from tianshou.algorithm.modelfree.reinforce import SimpleLossTrainingStats
from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import ReplayBuffer, to_torch, to_torch_as
from tianshou.data.types import BatchWithReturnsProtocol, RolloutBatchProtocol
from tianshou.utils.net.common import BranchingNet


class BDQNPolicy(DiscreteQLearningPolicy[BranchingNet]):
    """Select one action per branch.

    The optional ``obs.mask`` has shape ``(batch_size, num_branches, action_per_branch)``.
    True entries mark legal actions for both greedy selection and epsilon-greedy exploration.
    """

    def _sample_unmasked_actions(self, shape: tuple[int, ...]) -> np.ndarray:
        return np.random.randint(self.model.action_per_branch, size=shape)


class BDQN(QLearningOffPolicyAlgorithm[BDQNPolicy]):
    """Implementation of the Branching Dueling Q-Network (BDQN) algorithm arXiv:1711.08946."""

    def __init__(
        self,
        *,
        policy: BDQNPolicy,
        optim: OptimizerFactory,
        gamma: float = 0.99,
        target_update_freq: int | None = None,
        is_double: bool = True,
    ) -> None:
        """
        :param policy: policy
        :param optim: the optimizer factory for the policy's model.
        :param gamma: the discount factor in [0, 1] for future rewards.
            This determines how much future rewards are valued compared to immediate ones.
            Lower values (closer to 0) make the agent focus on immediate rewards, creating "myopic"
            behavior. Higher values (closer to 1) make the agent value long-term rewards more,
            potentially improving performance in tasks where delayed rewards are important but
            increasing training variance by incorporating more environmental stochasticity.
            Typically set between 0.9 and 0.99 for most reinforcement learning tasks
        :param target_update_freq: gradient steps between target network updates.
            ``None`` uses the default of 0, which disables the target network.
        :param is_double: flag indicating whether to use Double Q-learning for target value calculation.
            If True, the algorithm uses the online network to select actions and the target network to evaluate their Q-values.
            This decoupling helps reduce the overestimation bias that standard Q-learning is prone to.
            If False, the algorithm selects actions by directly taking the maximum Q-value from the target network.
            Note: This parameter is most effective when used with a target network (target_update_freq > 0).
        """
        super().__init__(
            policy=policy,
            optim=optim,
            gamma=gamma,
            # BDQN implements its own returns computation (below), which supports only 1-step returns
            n_step_return_horizon=1,
            target_update_freq=target_update_freq,
        )
        self.is_double = is_double

    def _target_q(self, buffer: ReplayBuffer, indices: np.ndarray) -> torch.Tensor:
        return self._greedy_target_q(buffer, indices, is_double=self.is_double)

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> BatchWithReturnsProtocol:
        """Compute one shared 1-step target per sample by averaging over branches."""
        value_mask = self.bootstrap_mask(buffer, indices)
        with torch.no_grad():
            next_q = self._target_q(buffer, indices).mean(dim=-1)
        next_q.masked_fill_(torch.as_tensor(~value_mask, device=next_q.device), 0.0)
        returns = to_torch_as(batch.rew, next_q) + self.gamma * next_q
        batch.returns = returns[:, None, None].expand(
            -1, self.policy.model.num_branches, self.policy.model.action_per_branch
        )
        if hasattr(batch, "weight"):
            batch.weight = to_torch_as(batch.weight, next_q)
        return cast(BatchWithReturnsProtocol, batch)

    def _update_with_batch(  # type: ignore[override]
        self,
        batch: BatchWithReturnsProtocol,
    ) -> SimpleLossTrainingStats:
        self._periodically_update_lagged_network_weights()
        weight = batch.pop("weight", 1.0)
        if _uses_default_discrete_q_forward(self.policy):
            obs = batch.obs
            obs_arr = obs.obs if hasattr(obs, "obs") else obs
            q_all, _ = self.policy.model(obs_arr, state=None, info=batch.get("info"))
            act = to_torch(batch.act, dtype=torch.long, device=q_all.device).unsqueeze(-1)
            q = q_all.gather(-1, act)
        else:
            act = to_torch(batch.act, dtype=torch.long, device=batch.returns.device).unsqueeze(-1)
            q = self.policy(batch).logits.gather(-1, act)
        if isinstance(batch.returns, torch.Tensor) and batch.returns.stride(-1) == 0:
            target_q = batch.returns.select(-1, 0).unsqueeze(-1)
        else:
            target_q = batch.returns.gather(-1, act)
        td_error = (target_q - q).squeeze(-1)
        if isinstance(weight, (int, float)) and weight == 1.0:
            loss = td_error.pow(2).mean()
        else:
            loss = (td_error.pow(2).mean(-1) * weight).mean()
        # Sum of absolute per-branch TD errors (eq. 8 of arXiv:1711.08946), so that
        # errors of opposite sign in different branches do not cancel.
        batch.weight = td_error.abs().sum(-1)  # prio-buffer
        self.optim.step(loss)

        return SimpleLossTrainingStats(loss=loss.item())
