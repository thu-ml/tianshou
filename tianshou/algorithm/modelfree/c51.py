from contextlib import ExitStack
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from tianshou.algorithm.modelfree.dqn import (
    DiscreteQLearningPolicy,
    QLearningOffPolicyAlgorithm,
)
from tianshou.algorithm.modelfree.reinforce import LossSequenceTrainingStats
from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import Batch, ReplayBuffer
from tianshou.data.types import (
    BatchWithReturnsProtocol,
    ModelOutputBatchProtocol,
    ObsBatchProtocol,
    RolloutBatchProtocol,
    TObs,
)
from tianshou.utils.lagged_network import EvalModeModuleWrapper
from tianshou.utils.net.common import Net
from tianshou.utils.net.discrete import NoisyLinear
from tianshou.utils.torch_utils import torch_train_mode


def _rows_with_legal_actions(obs: TObs) -> torch.Tensor | None:
    # A masked NumPy array's mask describes features, not actions.
    mask = None if isinstance(obs, np.ndarray | torch.Tensor) else getattr(obs, "mask", None)
    return None if mask is None else torch.as_tensor(mask != 0).any(-1)


def _needs_single_device(layer: torch.nn.DataParallel, batch_size: int) -> bool:
    devices = len(layer.device_ids)
    if devices < 2:
        return False
    # The model may have moved the batch axis before DataParallel. Regardless
    # of that axis, ceil-sized chunks can leave the last replica zero or one row.
    chunk = (batch_size + devices - 1) // devices
    return batch_size - (devices - 1) * chunk <= 1


def _scatter_on_primary(layer: torch.nn.DataParallel, stack: ExitStack) -> None:
    # Keep device_ids intact so DataParallel.forward still gathers the one replica.
    # Gather also turns scalar outputs into vectors on the primary device.
    scatter = layer.scatter

    def scatter_to_primary(
        inputs: tuple[Any, ...], kwargs: dict[str, Any] | None, device_ids: list[int]
    ) -> Any:
        return scatter(inputs, kwargs, device_ids[:1])

    # Restore a custom instance method, or expose the class method again.
    attrs = vars(layer)
    if "scatter" in attrs:
        stack.callback(attrs.update, {"scatter": attrs["scatter"]})
    else:
        stack.callback(attrs.pop, "scatter", None)
    attrs["scatter"] = scatter_to_primary


class C51Policy(DiscreteQLearningPolicy):
    def __init__(
        self,
        model: torch.nn.Module | Net,
        action_space: gym.spaces.Space,
        observation_space: gym.Space | None = None,
        num_atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        eps_training: float = 0.0,
        eps_inference: float = 0.0,
    ):
        """
        :param model: a model following the rules (s_B -> action_values_BA)
        :param num_atoms: the number of atoms in the support set of the
            value distribution. Default to 51.
        :param v_min: the value of the smallest atom in the support set.
            Default to -10.0.
        :param v_max: the value of the largest atom in the support set.
            Default to 10.0.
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
        assert isinstance(action_space, gym.spaces.Discrete)
        super().__init__(
            model=model,
            action_space=action_space,
            observation_space=observation_space,
            eps_training=eps_training,
            eps_inference=eps_inference,
        )
        assert num_atoms > 1, f"num_atoms should be greater than 1 but got: {num_atoms}"
        assert v_min < v_max, f"v_max should be larger than v_min, but got {v_min=} and {v_max=}"
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.support = torch.nn.Parameter(
            torch.linspace(self.v_min, self.v_max, self.num_atoms),
            requires_grad=False,
        )

    def forward(
        self,
        batch: ObsBatchProtocol,
        state: Any | None = None,
        model: torch.nn.Module | None = None,
    ) -> ModelOutputBatchProtocol:
        with ExitStack() as stack:
            if self.is_within_training_step and not self.training:
                # The collector computes actions in eval mode, in which NoisyLinear layers use
                # only their mean weights. Rainbow explores through the noise when collecting
                # training data, so switch just those layers to train mode for this forward pass.
                for layer in (self.model if model is None else model).modules():
                    if isinstance(layer, NoisyLinear) and not layer.training:
                        stack.enter_context(torch_train_mode(layer))
            result = super().forward(batch, state, model)
        return result

    def compute_q_value(self, logits: torch.Tensor, mask: np.ndarray | None) -> torch.Tensor:
        return super().compute_q_value((logits * self.support).sum(2), mask)


class C51(QLearningOffPolicyAlgorithm[C51Policy]):
    """Implementation of Categorical Deep Q-Network. arXiv:1707.06887."""

    def __init__(
        self,
        *,
        policy: C51Policy,
        optim: OptimizerFactory,
        gamma: float = 0.99,
        n_step_return_horizon: int = 1,
        target_update_freq: int | None = None,
    ) -> None:
        """
        :param policy: a policy following the rules (s -> action_values_BA)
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
            optim=optim,
            gamma=gamma,
            n_step_return_horizon=n_step_return_horizon,
            target_update_freq=target_update_freq,
        )
        self.delta_z = (policy.v_max - policy.v_min) / (policy.num_atoms - 1)

    def _target_q(self, buffer: ReplayBuffer, indices: np.ndarray) -> torch.Tensor:
        return self.policy.support.repeat(len(indices), 1)  # shape: [bsz, num_atoms]

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> BatchWithReturnsProtocol:
        def target_q(replay: ReplayBuffer, end_indices: np.ndarray) -> torch.Tensor:
            # Use the same endpoint for the categorical probabilities and the shifted support.
            if self.n_step > 1:
                batch.obs_next = replay[end_indices].obs_next
            support = self._target_q(replay, end_indices)
            has_action = _rows_with_legal_actions(batch.obs_next)
            if has_action is None:
                return support
            # With no legal successor, project the accumulated reward alone.
            return support.masked_fill(~has_action.to(support.device).unsqueeze(-1), 0.0)

        return self.compute_nstep_return(
            batch, buffer, indices, target_q, gamma=self.gamma, n_step=self.n_step
        )

    def _next_action_dist(self, inputs: ObsBatchProtocol) -> torch.Tensor:
        online = self.policy(inputs)
        target = self.policy(inputs, model=self.model_old) if self.use_target_network else online
        return target.logits[np.arange(len(online.act)), online.act]

    def _project(self, atoms: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        target_support = atoms.clamp(self.policy.v_min, self.policy.v_max)
        # An amazing trick for calculating the projection gracefully.
        # ref: https://github.com/ShangtongZhang/DeepRL
        projection = (
            1
            - (target_support.unsqueeze(1) - self.policy.support.view(1, -1, 1)).abs()
            / self.delta_z
        ).clamp(0, 1)
        return (projection * probs.unsqueeze(1)).sum(-1)

    def _filtered_next_action_dist(self, inputs: Batch, rows: list[int]) -> torch.Tensor:
        # Even BatchNorm without running statistics needs at least two examples.
        forward_rows = rows * 2 if len(rows) == 1 else rows
        with ExitStack() as stack:
            for model in (self.policy.model, self.model_old):
                if model is None:
                    continue
                for layer in model.modules():
                    if isinstance(layer, torch.nn.DataParallel) and _needs_single_device(
                        layer, len(forward_rows)
                    ):
                        _scatter_on_primary(layer, stack)
                    if (
                        len(rows) == 1
                        and not isinstance(model, EvalModeModuleWrapper)
                        and isinstance(layer, torch.nn.modules.batchnorm._BatchNorm)
                        and layer.training
                        and layer.track_running_stats
                    ):
                        # Use running statistics for the duplicate without changing
                        # the mode of child modules such as weight parametrizations.
                        stack.callback(setattr, layer, "training", layer.training)
                        layer.training = False
            next_dist = self._next_action_dist(inputs[forward_rows])
        return next_dist[: len(rows)]

    def _target_dist(self, batch: RolloutBatchProtocol) -> torch.Tensor:
        obs_next = batch.obs_next
        has_action = _rows_with_legal_actions(obs_next)
        if isinstance(obs_next, np.ma.MaskedArray):
            # Keep the feature mask on the model input, away from the policy's action mask.
            obs_next = Batch(obs=obs_next)
        # An empty Dict observation has no fields from which to infer the batch size.
        inputs = Batch(obs=obs_next, info=[None] * len(batch))
        if has_action is None or has_action.all():
            return self._project(batch.returns, self._next_action_dist(inputs))

        # All atoms of a fully masked row project to the same reward. Do not forward
        # these observations: undefined features can contaminate other rows via BatchNorm.
        rewards = batch.returns[:, :1]
        target_dist = self._project(rewards, torch.ones_like(rewards))
        rows: list[int] = has_action.nonzero().flatten().tolist()
        if rows:
            next_dist = self._filtered_next_action_dist(inputs, rows)
            projected = self._project(batch.returns[rows], next_dist)
            target_dist = target_dist.to(projected)
            target_dist[rows] = projected
        return target_dist

    def _update_with_batch(
        self,
        batch: RolloutBatchProtocol,
    ) -> LossSequenceTrainingStats:
        self._periodically_update_lagged_network_weights()
        with torch.no_grad():
            target_dist = self._target_dist(batch)
        weight = batch.pop("weight", 1.0)
        curr_dist = self.policy(batch).logits
        act = batch.act
        curr_dist = curr_dist[np.arange(len(act)), act, :]
        cross_entropy = -(target_dist * torch.log(curr_dist + 1e-8)).sum(1)
        loss = (cross_entropy * weight).mean()
        # ref: https://github.com/Kaixhin/Rainbow/blob/master/agent.py L94-100
        batch.weight = cross_entropy.detach()  # prio-buffer
        self.optim.step(loss)

        return LossSequenceTrainingStats(loss=loss.item())
