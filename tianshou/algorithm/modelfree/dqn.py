import logging
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar, cast

import gymnasium as gym
import numba
import numpy as np
import torch
from gymnasium.spaces.discrete import Discrete
from sensai.util.helper import mark_used

from tianshou.algorithm import Algorithm
from tianshou.algorithm.algorithm_base import (
    LaggedNetworkFullUpdateAlgorithmMixin,
    OffPolicyAlgorithm,
    Policy,
    TArrOrActBatch,
)
from tianshou.algorithm.modelfree.reinforce import (
    SimpleLossTrainingStats,
)
from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import Batch, ReplayBuffer, to_numpy, to_torch, to_torch_as
from tianshou.data.types import (
    ActBatchProtocol,
    BatchWithReturnsProtocol,
    ModelOutputBatchProtocol,
    ObsBatchProtocol,
    RolloutBatchProtocol,
)
from tianshou.utils.lagged_network import EvalModeModuleWrapper
from tianshou.utils.net.common import Net

mark_used(ActBatchProtocol)

TModel = TypeVar("TModel", bound=torch.nn.Module | Net)
log = logging.getLogger(__name__)


@numba.njit(fastmath=False)
def _masked_argmax_2d_f32(
    scores: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    b_size, n_actions = scores.shape
    act = np.empty(b_size, dtype=np.int64)
    has_action = np.empty(b_size, dtype=np.bool_)
    for b in range(b_size):
        first_legal = -1
        best_idx = -1
        best_val = np.float32(0.0)
        has_nan = False
        for a in range(n_actions):
            if mask[b, a]:
                if first_legal < 0:
                    first_legal = a
                v = scores[b, a]
                if np.isnan(v):
                    has_nan = True
                elif best_idx < 0 or v > best_val:
                    best_val = v
                    best_idx = a
        if first_legal < 0:
            act[b] = 0
            has_action[b] = False
        elif has_nan:
            act[b] = first_legal
            has_action[b] = True
        else:
            act[b] = best_idx
            has_action[b] = True
    return act, has_action


@numba.njit(fastmath=False)
def _masked_argmax_2d_f64(
    scores: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    b_size, n_actions = scores.shape
    act = np.empty(b_size, dtype=np.int64)
    has_action = np.empty(b_size, dtype=np.bool_)
    for b in range(b_size):
        first_legal = -1
        best_idx = -1
        best_val = 0.0
        has_nan = False
        for a in range(n_actions):
            if mask[b, a]:
                if first_legal < 0:
                    first_legal = a
                v = scores[b, a]
                if np.isnan(v):
                    has_nan = True
                elif best_idx < 0 or v > best_val:
                    best_val = v
                    best_idx = a
        if first_legal < 0:
            act[b] = 0
            has_action[b] = False
        elif has_nan:
            act[b] = first_legal
            has_action[b] = True
        else:
            act[b] = best_idx
            has_action[b] = True
    return act, has_action


@numba.njit(fastmath=False)
def _masked_argmax_3d_f32(
    scores: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    b_size, n_branches, n_actions = scores.shape
    act = np.empty((b_size, n_branches), dtype=np.int64)
    has_action = np.empty((b_size, n_branches), dtype=np.bool_)
    for b in range(b_size):
        for m in range(n_branches):
            first_legal = -1
            best_idx = -1
            best_val = np.float32(0.0)
            has_nan = False
            for a in range(n_actions):
                if mask[b, m, a]:
                    if first_legal < 0:
                        first_legal = a
                    v = scores[b, m, a]
                    if np.isnan(v):
                        has_nan = True
                    elif best_idx < 0 or v > best_val:
                        best_val = v
                        best_idx = a
            if first_legal < 0:
                act[b, m] = 0
                has_action[b, m] = False
            elif has_nan:
                act[b, m] = first_legal
                has_action[b, m] = True
            else:
                act[b, m] = best_idx
                has_action[b, m] = True
    return act, has_action


@numba.njit(fastmath=False)
def _masked_argmax_3d_f64(
    scores: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    b_size, n_branches, n_actions = scores.shape
    act = np.empty((b_size, n_branches), dtype=np.int64)
    has_action = np.empty((b_size, n_branches), dtype=np.bool_)
    for b in range(b_size):
        for m in range(n_branches):
            first_legal = -1
            best_idx = -1
            best_val = 0.0
            has_nan = False
            for a in range(n_actions):
                if mask[b, m, a]:
                    if first_legal < 0:
                        first_legal = a
                    v = scores[b, m, a]
                    if np.isnan(v):
                        has_nan = True
                    elif best_idx < 0 or v > best_val:
                        best_val = v
                        best_idx = a
            if first_legal < 0:
                act[b, m] = 0
                has_action[b, m] = False
            elif has_nan:
                act[b, m] = first_legal
                has_action[b, m] = True
            else:
                act[b, m] = best_idx
                has_action[b, m] = True
    return act, has_action


def _can_use_fused_masked_argmax(
    scores: torch.Tensor,
    mask: np.ndarray | torch.Tensor,
) -> bool:
    return (
        scores.device.type == "cpu"
        and scores.dtype in (torch.float32, torch.float64)
        and scores.ndim in (2, 3)
        and scores.shape[0] > 0
        and scores.shape[-1] > 0
        and (not isinstance(mask, torch.Tensor) or mask.device == scores.device)
        and mask.shape == scores.shape
    )


def _as_bool_mask_numpy(mask: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.flags.c_contiguous:
        return mask
    if isinstance(mask, torch.Tensor):
        t = mask if mask.dtype == torch.bool else (mask != 0)
        if not t.is_contiguous():
            t = t.contiguous()
        return t.cpu().numpy()
    return np.ascontiguousarray(mask != 0, dtype=np.bool_)


def _fused_masked_argmax(
    scores: torch.Tensor,
    mask: np.ndarray | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    s_np = scores.detach()
    if not s_np.is_contiguous():
        s_np = s_np.contiguous()
    m_np = _as_bool_mask_numpy(mask)
    if scores.ndim == 2:
        kernel = _masked_argmax_2d_f32 if scores.dtype == torch.float32 else _masked_argmax_2d_f64
    else:
        kernel = _masked_argmax_3d_f32 if scores.dtype == torch.float32 else _masked_argmax_3d_f64
    act_np, has_action_np = kernel(s_np.numpy(), m_np)
    return torch.from_numpy(act_np), torch.from_numpy(has_action_np)


def _uses_default_discrete_q_forward(policy: "DiscreteQLearningPolicy[Any]") -> bool:
    cls = type(policy)
    return (
        cls.compute_q_value is DiscreteQLearningPolicy.compute_q_value
        and cls.forward is DiscreteQLearningPolicy.forward
        and "forward" not in policy.__dict__
        and "compute_q_value" not in policy.__dict__
    )


class DiscreteQLearningPolicy(Policy, Generic[TModel]):
    def __init__(
        self,
        *,
        model: TModel,
        action_space: gym.spaces.Space,
        observation_space: gym.Space | None = None,
        eps_training: float = 0.0,
        eps_inference: float = 0.0,
    ) -> None:
        """
        :param model: a model returning action values and a hidden state.
        :param action_space: the environment's action space
        :param observation_space: the environment's observation space.
        :param eps_training: the epsilon value for epsilon-greedy exploration during training.
            When collecting data for training, this is the probability of choosing a random action
            instead of the action chosen by the policy.
            A value of 0.0 means no exploration (fully greedy) and a value of 1.0 means full
            exploration (fully random).
        :param eps_inference: the epsilon value for epsilon-greedy exploration during inference,
            i.e. non-training cases (such as evaluation during test steps).
            The epsilon value is the probability of choosing a random action instead of the action
            chosen by the policy.
            A value of 0.0 means no exploration (fully greedy) and a value of 1.0 means full
            exploration (fully random).
        """
        super().__init__(
            action_space=action_space,
            observation_space=observation_space,
            action_scaling=False,
            action_bound_method=None,
        )
        self.model = model
        self.eps_training = eps_training
        self.eps_inference = eps_inference

    def set_eps_training(self, eps: float) -> None:
        """
        Sets the epsilon value for epsilon-greedy exploration during training.

        :param eps: the epsilon value for epsilon-greedy exploration during training.
            When collecting data for training, this is the probability of choosing a random action
            instead of the action chosen by the policy.
            A value of 0.0 means no exploration (fully greedy) and a value of 1.0 means full
            exploration (fully random).
        """
        self.eps_training = eps

    def set_eps_inference(self, eps: float) -> None:
        """
        Sets the epsilon value for epsilon-greedy exploration during inference.

        :param eps: the epsilon value for epsilon-greedy exploration during inference,
            i.e. non-training cases (such as evaluation during test steps).
            The epsilon value is the probability of choosing a random action instead of the action
            chosen by the policy.
            A value of 0.0 means no exploration (fully greedy) and a value of 1.0 means full
            exploration (fully random).
        """
        self.eps_inference = eps

    def forward(
        self,
        batch: ObsBatchProtocol,
        state: Any | None = None,
        model: torch.nn.Module | None = None,
    ) -> ModelOutputBatchProtocol:
        """Compute action over the given batch data.

        If you need to mask the action, please add a "mask" into batch.obs, for
        example, if we have an environment that has "0/1/2" three actions:
        ::

            batch == Batch(
                obs=Batch(
                    obs="original obs, with batch_size=1 for demonstration",
                    mask=np.array([[False, True, False]]),
                    # action 1 is available
                    # action 0 and 2 are unavailable
                ),
                ...
            )

        :param batch:
        :param state: optional hidden state (for RNNs)
        :param model: if not passed will use `self.model`. Typically used to pass
            the lagged target network instead of using the current model.
        :return: A :class:`~tianshou.data.Batch` which has 3 keys:

            * ``act`` the action.
            * ``logits`` the network's raw output.
            * ``state`` the hidden state.
        """
        if model is None:
            model = self.model
        obs = batch.obs
        mask = getattr(obs, "mask", None)
        # TODO: this is convoluted! See also other places where this is done.
        obs_arr = obs.obs if hasattr(obs, "obs") else obs
        logits, hidden = model(obs_arr, state=state, info=batch.info)
        if mask is None and _uses_default_discrete_q_forward(self):
            act = to_numpy(logits.argmax(dim=-1))
        elif _uses_default_discrete_q_forward(self):
            act = self._greedy_action(logits, mask)
        else:
            scores = self.compute_q_value(logits, mask)
            act = self._greedy_action(scores, mask)
        result = Batch(logits=logits, act=act, state=hidden)
        return cast(ModelOutputBatchProtocol, result)

    def _greedy_action_indices(
        self,
        scores: torch.Tensor,
        mask: np.ndarray | torch.Tensor | None,
        *,
        return_has_action: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if mask is None:
            act = scores.argmax(dim=-1)
            if return_has_action:
                return act, torch.ones(act.shape, dtype=torch.bool, device=act.device)
            return act
        if _can_use_fused_masked_argmax(scores, mask):
            act_t, has_action_t = _fused_masked_argmax(scores, mask)
            return (act_t, has_action_t) if return_has_action else act_t
        legal = (
            mask != 0
            if isinstance(mask, torch.Tensor) and mask.device == scores.device
            else torch.as_tensor(mask != 0, device=scores.device)
        )
        dtype = scores.dtype
        minimum = torch.finfo(dtype).min if dtype.is_floating_point else torch.iinfo(dtype).min
        masked_scores = scores.masked_fill(~legal, minimum)
        best = masked_scores == masked_scores.amax(dim=-1, keepdim=True)
        act = torch.where(legal, best.int(), -1).argmax(dim=-1)
        if return_has_action:
            return act, legal.any(dim=-1)
        return act

    @staticmethod
    def _greedy_action(scores: torch.Tensor, mask: np.ndarray | None) -> np.ndarray:
        """Select from masked scores, preferring legal actions on ties with the fill value."""
        if mask is None:
            return to_numpy(scores.argmax(dim=-1))
        if _can_use_fused_masked_argmax(scores, mask):
            act_t, _ = _fused_masked_argmax(scores, mask)
            return to_numpy(act_t)
        legal = torch.as_tensor(mask != 0, device=scores.device)
        best = scores == scores.amax(dim=-1, keepdim=True)
        scores = torch.where(legal, best.int(), -1)
        return to_numpy(scores.argmax(dim=-1))

    def compute_q_value(self, logits: torch.Tensor, mask: np.ndarray | None) -> torch.Tensor:
        """Compute the q value based on the network's raw output and action mask."""
        if mask is None:
            return logits
        unavailable = torch.as_tensor(mask == 0, device=logits.device)
        dtype = logits.dtype
        minimum = torch.finfo(dtype).min if dtype.is_floating_point else torch.iinfo(dtype).min
        return logits.masked_fill(unavailable, minimum)

    def _sample_unmasked_actions(self, shape: tuple[int, ...]) -> np.ndarray:
        action_num = int(cast(Discrete, self.action_space).n)
        return np.random.randint(action_num, size=shape)

    def add_exploration_noise(
        self,
        act: TArrOrActBatch,
        batch: ObsBatchProtocol,
    ) -> TArrOrActBatch:
        eps = self.eps_training if self.is_within_training_step else self.eps_inference
        if np.isclose(eps, 0.0):
            return act
        if isinstance(act, np.ndarray):
            batch_size = len(act)
            rand_mask = np.random.rand(batch_size) < eps
            mask = getattr(batch.obs, "mask", None)
            if mask is None:
                rand_act = self._sample_unmasked_actions(act.shape)
            else:
                mask = to_numpy(mask)
                scores = np.random.rand(*act.shape, mask.shape[-1])
                rand_act = np.where(mask, scores, -1.0).argmax(axis=-1)
                rand_act = np.where(mask.any(axis=-1), rand_act, act)
            act[rand_mask] = rand_act[rand_mask]
            return act
        raise NotImplementedError(
            f"Currently only numpy array is supported for action, but got {type(act)}"
        )


TDQNPolicy = TypeVar("TDQNPolicy", bound=DiscreteQLearningPolicy)


class QLearningOffPolicyAlgorithm(
    OffPolicyAlgorithm[TDQNPolicy], LaggedNetworkFullUpdateAlgorithmMixin, ABC
):
    """
    Base class for Q-learning off-policy algorithms that use a Q-function to compute the
    n-step return.
    It optionally uses a lagged model, which is used as a target network and which is
    fully updated periodically.
    """

    def __init__(
        self,
        *,
        policy: TDQNPolicy,
        optim: OptimizerFactory,
        gamma: float = 0.99,
        n_step_return_horizon: int = 1,
        target_update_freq: int | None = None,
    ) -> None:
        """
        :param policy: the policy
        :param optim: the optimizer factory for the policy's model.
        :param gamma: the discount factor in [0, 1] for future rewards.
            This determines how much future rewards are valued compared to immediate ones.
            Lower values (closer to 0) make the agent focus on immediate rewards, creating "myopic"
            behavior. Higher values (closer to 1) make the agent value long-term rewards more,
            potentially improving performance in tasks where delayed rewards are important but
            increasing training variance by incorporating more environmental stochasticity.
            Typically set between 0.9 and 0.99 for most reinforcement learning tasks
        :param n_step_return_horizon: the number of future steps (> 0) to consider when computing temporal
            difference (TD) targets. Controls the balance between TD learning and Monte Carlo methods:
            higher values reduce bias (by relying less on potentially inaccurate value estimates)
            but increase variance (by incorporating more environmental stochasticity and reducing
            the averaging effect). A value of 1 corresponds to standard TD learning with immediate
            bootstrapping, while very large values approach Monte Carlo-like estimation that uses
            complete episode returns.
        :param target_update_freq: gradient steps between target network updates.
            ``None`` uses the default of 0, which disables the target network.
        """
        super().__init__(
            policy=policy,
        )
        self.optim = self._create_policy_optimizer(optim)
        LaggedNetworkFullUpdateAlgorithmMixin.__init__(self)
        assert 0.0 <= gamma <= 1.0, f"discount factor should be in [0, 1] but got: {gamma}"
        self.gamma = gamma
        assert n_step_return_horizon > 0, (
            f"n_step_return_horizon should be greater than 0 but got: {n_step_return_horizon}"
        )
        self.n_step = n_step_return_horizon
        self.target_update_freq = 0 if target_update_freq is None else target_update_freq
        # TODO: 1 would be a more reasonable initialization given how it is incremented
        self._iter = 0
        self.model_old: EvalModeModuleWrapper | None = (
            self._add_lagged_network(self.policy.model) if self.use_target_network else None
        )

    def _create_policy_optimizer(self, optim: OptimizerFactory) -> Algorithm.Optimizer:
        return self._create_optimizer(self.policy, optim)

    @property
    def use_target_network(self) -> bool:
        return self.target_update_freq > 0

    @abstractmethod
    def _target_q(self, buffer: ReplayBuffer, indices: np.ndarray) -> torch.Tensor:
        pass

    def _greedy_target_q(
        self, buffer: ReplayBuffer, indices: np.ndarray, *, is_double: bool
    ) -> torch.Tensor:
        """Return one next-action value per sample, or per branch for BDQN."""
        if not _uses_default_discrete_q_forward(self.policy):
            batch = Batch(obs=buffer[indices].obs_next, info=[None] * len(indices))
            result = self.policy(batch, model=None if is_double else self.model_old)
            target_q = result.logits
            if is_double and self.use_target_network:
                target_q = self.policy(batch, model=self.model_old).logits
            act = torch.as_tensor(result.act, dtype=torch.long, device=target_q.device)
            next_q = target_q.gather(-1, act.unsqueeze(-1)).squeeze(-1)
            mask = getattr(batch.obs, "mask", None)
            if mask is not None:
                # An empty action set contributes zero, even if all raw logits are -inf.
                has_action = torch.as_tensor(mask.any(-1), dtype=torch.bool, device=next_q.device)
                next_q.masked_fill_(~has_action, 0.0)
            return next_q

        obs_next = buffer[indices].obs_next
        mask = getattr(obs_next, "mask", None)
        obs_arr = obs_next.obs if hasattr(obs_next, "obs") else obs_next
        first_model = (
            self.policy.model if (is_double or not self.use_target_network) else self.model_old
        )
        assert first_model is not None
        online_logits, _ = first_model(obs_arr, state=None, info=None)
        has_action_t: torch.Tensor | None = None
        if mask is None:
            act = online_logits.argmax(dim=-1)
        elif isinstance(online_logits, torch.Tensor) and _can_use_fused_masked_argmax(
            online_logits, mask
        ):
            act, has_action_t = _fused_masked_argmax(online_logits, mask)
        else:
            act_res = self.policy._greedy_action_indices(
                online_logits, mask, return_has_action=True
            )
            act, has_action_t = cast(tuple[torch.Tensor, torch.Tensor], act_res)
        if is_double and self.use_target_network:
            assert self.model_old is not None
            target_q, _ = self.model_old(obs_arr, state=None, info=None)
        else:
            target_q = online_logits
        if act.device != target_q.device:
            act = act.to(device=target_q.device)
        next_q = target_q.gather(-1, act.unsqueeze(-1)).squeeze(-1)
        if has_action_t is not None:
            if has_action_t.device != next_q.device:
                has_action_t = has_action_t.to(device=next_q.device)
            if not has_action_t.all():
                next_q.masked_fill_(~has_action_t, 0.0)
        return next_q

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> BatchWithReturnsProtocol:
        """Compute the n-step return for Q-learning targets.

        More details can be found at
        :meth:`~tianshou.policy.BasePolicy.compute_nstep_return`.
        """
        return self.compute_nstep_return(
            batch=batch,
            buffer=buffer,
            indices=indices,
            target_q_fn=self._target_q,
            gamma=self.gamma,
            n_step=self.n_step,
        )

    def _periodically_update_lagged_network_weights(self) -> None:
        """
        Periodically updates the parameters of the lagged target network (if any), i.e.
        every n-th call (where n=`target_update_freq`), the target network's parameters
        are fully updated with the model's parameters.
        """
        if self.use_target_network and self._iter % self.target_update_freq == 0:
            self._update_lagged_network_weights()
        self._iter += 1


class DQN(
    QLearningOffPolicyAlgorithm[TDQNPolicy],
    Generic[TDQNPolicy],
):
    """Implementation of Deep Q Network. arXiv:1312.5602.

    Implementation of Double Q-Learning. arXiv:1509.06461.

    Implementation of Dueling DQN. arXiv:1511.06581 (the dueling DQN is
    implemented in the network side, not here).
    """

    def __init__(
        self,
        *,
        policy: TDQNPolicy,
        optim: OptimizerFactory,
        gamma: float = 0.99,
        n_step_return_horizon: int = 1,
        target_update_freq: int | None = None,
        is_double: bool = True,
        huber_loss_delta: float | None = None,
    ) -> None:
        """
        :param policy: the policy
        :param optim: the optimizer factory for the policy's model.
        :param gamma: the discount factor in [0, 1] for future rewards.
            This determines how much future rewards are valued compared to immediate ones.
            Lower values (closer to 0) make the agent focus on immediate rewards, creating "myopic"
            behavior. Higher values (closer to 1) make the agent value long-term rewards more,
            potentially improving performance in tasks where delayed rewards are important but
            increasing training variance by incorporating more environmental stochasticity.
            Typically set between 0.9 and 0.99 for most reinforcement learning tasks
        :param n_step_return_horizon: the number of future steps (> 0) to consider when computing temporal
            difference (TD) targets. Controls the balance between TD learning and Monte Carlo methods:
            higher values reduce bias (by relying less on potentially inaccurate value estimates)
            but increase variance (by incorporating more environmental stochasticity and reducing
            the averaging effect). A value of 1 corresponds to standard TD learning with immediate
            bootstrapping, while very large values approach Monte Carlo-like estimation that uses
            complete episode returns.
        :param target_update_freq: gradient steps between target network updates.
            ``None`` uses the default of 0, which disables the target network.
        :param is_double: flag indicating whether to use the Double DQN algorithm for target value computation.
            If True, the algorithm uses the online network to select actions and the target network to
            evaluate their Q-values. This approach helps reduce the overestimation bias in Q-learning
            by decoupling action selection from action evaluation.
            If False, the algorithm follows the vanilla DQN method that directly takes the maximum Q-value
            from the target network.
            Note: Double Q-learning will only be effective when a target network is used (target_update_freq > 0).
        :param huber_loss_delta: controls whether to use the Huber loss instead of the MSE loss for the TD error
            and the threshold for the Huber loss.
            If None, the MSE loss is used.
            If not None, uses the Huber loss as described in the Nature DQN paper (nature14236) with the given delta,
            which limits the influence of outliers.
            Unlike the MSE loss where the gradients grow linearly with the error magnitude, the Huber
            loss causes the gradients to plateau at a constant value for large errors, providing more stable training.
            NOTE: The magnitude of delta should depend on the scale of the returns obtained in the environment.
        """
        super().__init__(
            policy=policy,
            optim=optim,
            gamma=gamma,
            n_step_return_horizon=n_step_return_horizon,
            target_update_freq=target_update_freq,
        )
        self.is_double = is_double
        self.huber_loss_delta = huber_loss_delta

    def _target_q(self, buffer: ReplayBuffer, indices: np.ndarray) -> torch.Tensor:
        return self._greedy_target_q(buffer, indices, is_double=self.is_double)

    def _update_with_batch(
        self,
        batch: RolloutBatchProtocol,
    ) -> SimpleLossTrainingStats:
        self._periodically_update_lagged_network_weights()
        weight = batch.pop("weight", 1.0)
        if _uses_default_discrete_q_forward(self.policy):
            obs = batch.obs
            obs_arr = obs.obs if hasattr(obs, "obs") else obs
            q_all, _ = self.policy.model(obs_arr, state=None, info=batch.get("info"))
            act = to_torch(batch.act, dtype=torch.long, device=q_all.device)
            if q_all.ndim == 2 and act.numel() == q_all.shape[0]:
                q = q_all.gather(1, act.reshape(-1, 1)).squeeze(1)
            else:
                q = q_all[np.arange(len(q_all)), batch.act]
        else:
            q = self.policy(batch).logits
            q = q[np.arange(len(q)), batch.act]
        returns = to_torch_as(batch.returns, q).reshape(-1)
        td_error = returns - q

        if self.huber_loss_delta is not None:
            per_sample_loss = torch.nn.functional.huber_loss(
                q, returns, delta=self.huber_loss_delta, reduction="none"
            )
        else:
            per_sample_loss = td_error.pow(2)
        if isinstance(weight, (int, float)) and weight == 1.0:
            loss = per_sample_loss.mean()
        else:
            loss = (per_sample_loss * weight).mean()

        batch.weight = td_error  # prio-buffer
        self.optim.step(loss)

        return SimpleLossTrainingStats(loss=loss.item())
