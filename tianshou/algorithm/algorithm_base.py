import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar, cast

import gymnasium as gym
import numpy as np
import torch
from gymnasium.spaces import Box, Discrete, MultiBinary, MultiDiscrete
from numba import njit
from numpy.typing import ArrayLike
from overrides import override
from sensai.util.hash import pickle_hash
from sensai.util.helper import mark_used
from torch import nn
from torch.optim.lr_scheduler import LRScheduler

from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import ReplayBuffer, SequenceSummaryStats, to_numpy, to_torch_as
from tianshou.data.batch import Batch, BatchProtocol, TArr
from tianshou.data.buffer.buffer_base import TBuffer
from tianshou.data.types import (
    ActBatchProtocol,
    ActStateBatchProtocol,
    BatchWithReturnsProtocol,
    ObsBatchProtocol,
    RolloutBatchProtocol,
)
from tianshou.data.utils.converter import _to_numba_array, _to_numba_scalar
from tianshou.utils.determinism import TraceLogger
from tianshou.utils.lagged_network import (
    EvalModeModuleWrapper,
    LaggedNetworkCollection,
)
from tianshou.utils.net.common import RandomActor
from tianshou.utils.print import DataclassPPrintMixin
from tianshou.utils.statistics import RunningMeanStd
from tianshou.utils.torch_utils import torch_train_mode

if TYPE_CHECKING:
    from tianshou.data.stats import InfoStats
    from tianshou.trainer import (
        OfflineTrainer,
        OfflineTrainerParams,
        OffPolicyTrainer,
        OffPolicyTrainerParams,
        OnPolicyTrainer,
        OnPolicyTrainerParams,
        Trainer,
        TrainerParams,
    )

    mark_used(TrainerParams)

logger = logging.getLogger(__name__)

TArrOrActBatch = TypeVar("TArrOrActBatch", bound="np.ndarray | ActBatchProtocol")


@dataclass(kw_only=True)
class TrainingStats(DataclassPPrintMixin):
    _non_loss_fields = ("train_time", "smoothed_loss")

    train_time: float = 0.0
    """The time for learning models."""

    # TODO: modified in the trainer but not used anywhere else. Should be refactored.
    smoothed_loss: dict = field(default_factory=dict)
    """The smoothed loss statistics of the policy learn step."""

    # Mainly so that we can override this in the TrainingStatsWrapper
    def _get_self_dict(self) -> dict[str, Any]:
        return self.__dict__

    def get_loss_stats_dict(self) -> dict[str, float]:
        """Return loss statistics as a dict for logging.

        Returns a dict with all fields except train_time and smoothed_loss. Moreover, fields with value None excluded,
        and instances of SequenceSummaryStats are replaced by their mean.
        """
        result = {}
        for k, v in self._get_self_dict().items():
            if k.startswith("_"):
                logger.debug(f"Skipping {k=} as it starts with an underscore.")
                continue
            if k in self._non_loss_fields or v is None:
                continue
            if isinstance(v, SequenceSummaryStats):
                result[k] = v.mean
            else:
                result[k] = v

        return result


class TrainingStatsWrapper(TrainingStats):
    _setattr_frozen = False
    _training_stats_public_fields = TrainingStats.__dataclass_fields__.keys()

    def __init__(self, wrapped_stats: TrainingStats) -> None:
        """In this particular case, super().__init__() should be called LAST in the subclass init."""
        self._wrapped_stats = wrapped_stats

        # HACK: special sauce for the existing attributes of the base TrainingStats class
        # for some reason, delattr doesn't work here, so we need to delegate their handling
        # to the wrapped stats object by always keeping the value there and in self in sync
        # see also __setattr__
        for k in self._training_stats_public_fields:
            super().__setattr__(k, getattr(self._wrapped_stats, k))

        self._setattr_frozen = True

    @override
    def _get_self_dict(self) -> dict[str, Any]:
        return {**self._wrapped_stats._get_self_dict(), **self.__dict__}

    @property
    def wrapped_stats(self) -> TrainingStats:
        return self._wrapped_stats

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped_stats, name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Setattr logic for wrapper of a dataclass with default values.

        1. If name exists directly in self, set it there.
        2. If it exists in self._wrapped_stats, set it there instead.
        3. Special case: if name is in the base TrainingStats class, keep it in sync between self and the _wrapped_stats.
        4. If name doesn't exist in either and attribute setting is frozen, raise an AttributeError.
        """
        # HACK: special sauce for the existing attributes of the base TrainingStats class, see init
        # Need to keep them in sync with the wrapped stats object
        if name in self._training_stats_public_fields:
            setattr(self._wrapped_stats, name, value)
            super().__setattr__(name, value)
            return

        if not self._setattr_frozen:
            super().__setattr__(name, value)
            return

        if not hasattr(self, name):
            raise AttributeError(
                f"Setting new attributes on StatsWrappers outside of init is not allowed. "
                f"Tried to set {name=}, {value=} on {self.__class__.__name__}. \n"
                f"NOTE: you may get this error if you call super().__init__() in your subclass init too early! "
                f"The call to super().__init__() should be the last call in your subclass init.",
            )
        if hasattr(self._wrapped_stats, name):
            setattr(self._wrapped_stats, name, value)
        else:
            super().__setattr__(name, value)


class Policy(nn.Module, ABC):
    """Represents a policy, which provides the fundamental mapping from observations to actions."""

    def __init__(
        self,
        action_space: gym.Space,
        observation_space: gym.Space | None = None,
        action_scaling: bool = False,
        action_bound_method: Literal["clip", "tanh"] | None = "clip",
    ):
        """
        :param action_space: the environment's action_space.
        :param observation_space: the environment's observation space.
        :param action_scaling: flag indicating whether, for continuous action spaces, actions
            should be scaled from the standard neural network output range [-1, 1] to the
            environment's action space range [action_space.low, action_space.high].
            This applies to continuous action spaces only (gym.spaces.Box) and has no effect
            for discrete spaces.
            When enabled, policy outputs are expected to be in the normalized range [-1, 1]
            (after bounding), and are then linearly transformed to the actual required range.
            This improves neural network training stability, allows the same algorithm to work
            across environments with different action ranges, and standardizes exploration
            strategies.
            Should be disabled if the actor model already produces outputs in the correct range.
        :param action_bound_method: the method used for bounding actions in continuous action spaces
            to the range [-1, 1] before scaling them to the environment's action space (provided
            that `action_scaling` is enabled).
            This applies to continuous action spaces only (`gym.spaces.Box`) and should be set to None
            for discrete spaces.
            When set to "clip", actions exceeding the [-1, 1] range are simply clipped to this
            range. When set to "tanh", a hyperbolic tangent function is applied, which smoothly
            constrains outputs to [-1, 1] while preserving gradients.
            The choice of bounding method affects both training dynamics and exploration behavior.
            Clipping provides hard boundaries but may create plateau regions in the gradient
            landscape, while tanh provides smoother transitions but can compress sensitivity
            near the boundaries.
            Should be set to None if the actor model inherently produces bounded outputs.
            Typically used together with `action_scaling=True`.
        """
        allowed_action_bound_methods = ("clip", "tanh")
        if (
            action_bound_method is not None
            and action_bound_method not in allowed_action_bound_methods
        ):
            raise ValueError(
                f"Got invalid {action_bound_method=}. "
                f"Valid values are: {allowed_action_bound_methods}.",
            )
        if action_scaling and not isinstance(action_space, Box):
            raise ValueError(
                f"action_scaling can only be True when action_space is Box but got: {action_space}",
            )
        super().__init__()
        self.observation_space = observation_space
        self.action_space = action_space
        if isinstance(action_space, Discrete | MultiDiscrete | MultiBinary):
            action_type = "discrete"
        elif isinstance(action_space, Box):
            action_type = "continuous"
        else:
            raise ValueError(f"Unsupported action space: {action_space}.")
        self._action_type = cast(Literal["discrete", "continuous"], action_type)
        self.agent_id = 0
        self.action_scaling = action_scaling
        self.action_bound_method = action_bound_method
        self.is_within_training_step = False
        """Whether this policy is collecting training data or computing a training update.

        Trainers manage this flag with :meth:`within_training_step`. Policies use it
        to select exploration settings and sample actions for Q-targets.
        """
        self._compile()

    @contextmanager
    def within_training_step(self, enabled: bool = True) -> Iterator[None]:
        """Set :attr:`is_within_training_step` on this policy and all its nested policies.

        Pass ``enabled=False`` to evaluate during a training step. Each policy's
        previous flag is restored on exit, even when agents share a policy.

        PyTorch's train/eval mode is unchanged. During collection, agents can
        explore while layers such as BatchNorm stay in evaluation mode.
        """
        previous = {p: p.is_within_training_step for p in self.modules() if isinstance(p, Policy)}
        try:
            for policy in previous:
                policy.is_within_training_step = enabled
            yield
        finally:
            for policy, was_enabled in previous.items():
                policy.is_within_training_step = was_enabled

    @property
    def action_type(self) -> Literal["discrete", "continuous"]:
        return self._action_type

    @staticmethod
    def _action_to_numpy(act: TArr) -> np.ndarray:
        act = to_numpy(act)  # NOTE: to_numpy could confusingly also return a Batch
        if not isinstance(act, np.ndarray):
            raise ValueError(
                f"act should have been be a numpy.ndarray, but got {type(act)}.",
            )
        return act

    def map_action(
        self,
        act: TArr,
    ) -> np.ndarray:
        """Map raw network output to action range in gym's env.action_space.

        This function is called in :meth:`~tianshou.data.Collector.collect` and only
        affects action sending to env. Remapped action will not be stored in buffer
        and thus can be viewed as a part of env (a black box action transformation).

        Action mapping includes 2 standard procedures: bounding and scaling. Bounding
        procedure expects original action range is (-inf, inf) and maps it to [-1, 1],
        while scaling procedure expects original action range is (-1, 1) and maps it
        to [action_space.low, action_space.high]. Bounding procedure is applied first.

        :param act: a data batch or numpy.ndarray which is the action taken by
            policy.forward.

        :return: action in the same form of input "act" but remap to the target action
            space.
        """
        act = self._action_to_numpy(act)
        if isinstance(self.action_space, gym.spaces.Box):
            if self.action_bound_method == "clip":
                act = np.clip(act, -1.0, 1.0)
            elif self.action_bound_method == "tanh":
                act = np.tanh(act)
            if self.action_scaling:
                assert np.min(act) >= -1.0 and np.max(act) <= 1.0, (
                    f"action scaling only accepts raw action range = [-1, 1], but got: {act}"
                )
                low, high = self.action_space.low, self.action_space.high
                act = low + (high - low) * (act + 1.0) / 2.0
        return act

    def map_action_inverse(
        self,
        act: TArr,
    ) -> np.ndarray:
        """Inverse operation to :meth:`map_action`.

        This function is called in :meth:`~tianshou.data.Collector.collect` for
        random initial steps. It scales [action_space.low, action_space.high] to
        the value ranges of policy.forward.

        :param act: a data batch, list or numpy.ndarray which is the action taken
            by gym.spaces.Box.sample().

        :return: action remapped.
        """
        act = self._action_to_numpy(act)
        if isinstance(self.action_space, gym.spaces.Box):
            if self.action_scaling:
                low, high = self.action_space.low, self.action_space.high
                scale = high - low
                eps = np.finfo(np.float32).eps.item()
                scale[scale < eps] += eps
                act = (act - low) * 2.0 / scale - 1.0
            if self.action_bound_method == "tanh":
                act = (np.log(1.0 + act) - np.log(1.0 - act)) / 2.0

        return act

    def compute_action(
        self,
        obs: ArrayLike,
        info: dict[str, Any] | None = None,
        state: dict | BatchProtocol | np.ndarray | None = None,
    ) -> np.ndarray | int:
        """Get action as int (for discrete env's) or array (for continuous ones) from an env's observation and info.

        :param obs: observation from the gym's env.
        :param info: information given by the gym's env.
        :param state: the hidden state of RNN policy, used for recurrent policy.
        :return: action as int (for discrete env's) or array (for continuous ones).
        """
        obs = np.array(obs)  # convert array-like to array (e.g. LazyFrames)
        obs = obs[None, :]  # add batch dimension
        obs_batch = cast(ObsBatchProtocol, Batch(obs=obs, info=info))
        act = self.forward(obs_batch, state=state).act.squeeze()
        if isinstance(act, torch.Tensor):
            act = act.detach().cpu().numpy()
        act = self.map_action(act)
        if isinstance(self.action_space, Discrete):
            # could be an array of shape (), easier to just convert to int
            act = int(act)  # type: ignore
        return act

    @staticmethod
    def _compile() -> None:
        f64 = np.array([0, 1], dtype=np.float64)
        f32 = np.array([0, 1], dtype=np.float32)
        i64 = np.array([0, 1], dtype=np.int64)
        b = np.array([False, True], dtype=np.bool_)
        _gae(f64, f64, f64, b, 0.1, 0.1)
        _gae(f32, f32, f64, b, 0.1, 0.1)
        _nstep_return(f64[None, :], b[None, :], f32.reshape(-1, 1), 0.1)
        _nstep_return(f64[None, :], b[None, :], f32.reshape(-1, 1), 0.1, b)
        _nstep_return(f32[None, :], b[None, :], f32.reshape(-1, 1), 0.1, b)
        _nstep_return_1(f64, f32.reshape(-1, 1), b, 0.1)
        _nstep_return_1(f32, f32.reshape(-1, 1), b, 0.1)
        _mark_unfinished_1d(i64, b, i64)
        _mark_unfinished_2d(i64[None, :], b[None, :], i64)

    _TArrOrActBatch = TypeVar("_TArrOrActBatch", bound="np.ndarray | ActBatchProtocol")

    def add_exploration_noise(
        self,
        act: _TArrOrActBatch,
        batch: ObsBatchProtocol,
    ) -> _TArrOrActBatch:
        """(Optionally) adds noise to an actions computed by the policy's forward method for
         exploration purposes.

        NOTE: The base implementation does not add any noise, but subclasses can override
        this method to add appropriate mechanisms for adding noise.

        :param act: a data batch or numpy.ndarray containing actions computed by the policy's
            forward method.
        :param batch: the corresponding input batch that was passed to forward; provided for
            advanced usage.
        :return: actions in the same format as the input `act` but with added exploration
            noise (if implemented - otherwise returns `act` unchanged).
        """
        return act


class LaggedNetworkAlgorithmMixin(ABC):
    """
    Base class for an algorithm mixin which adds support for lagged networks (target networks) whose weights
    are updated periodically.
    """

    def __init__(self) -> None:
        self._lagged_networks = LaggedNetworkCollection()

    def _add_lagged_network(self, src: torch.nn.Module) -> EvalModeModuleWrapper:
        """
        Adds a lagged network to the collection, returning the target network, which
        is forced to eval mode. The target network is a copy of the source network,
        which, however, supports only the forward method (hence the type torch.nn.Module);
        attribute access is not supported.

        :param src: the source network whose parameters are to be copied to the target network
        :return: the target network, which supports only the forward method and is forced to eval mode
        """
        return self._lagged_networks.add_lagged_network(src)

    @abstractmethod
    def _update_lagged_network_weights(self) -> None:
        pass


class LaggedNetworkFullUpdateAlgorithmMixin(LaggedNetworkAlgorithmMixin):
    """
    Algorithm mixin which adds support for lagged networks (target networks) where weights
    are updated by fully copying the weights of the source network to the target network.
    """

    def _update_lagged_network_weights(self) -> None:
        self._lagged_networks.full_parameter_update()


class LaggedNetworkPolyakUpdateAlgorithmMixin(LaggedNetworkAlgorithmMixin):
    """
    Algorithm mixin which adds support for lagged networks (target networks) where weights
    are updated via Polyak averaging (soft update using a convex combination of the parameters
    of the source and target networks with weight `tau` and `1-tau` respectively).
    """

    def __init__(self, tau: float) -> None:
        """
        :param tau: the fraction with which to use the source network's parameters, the inverse `1-tau` being
            the fraction with which to retain the target network's parameters.
        """
        super().__init__()
        self.tau = tau

    def _update_lagged_network_weights(self) -> None:
        self._lagged_networks.polyak_parameter_update(self.tau)


TPolicy = TypeVar("TPolicy", bound=Policy)
TTrainerParams = TypeVar("TTrainerParams", bound="TrainerParams")


class Algorithm(torch.nn.Module, Generic[TPolicy, TTrainerParams], ABC):
    """
    The base class for reinforcement learning algorithms in Tianshou.

    An algorithm critically defines how to update the parameters of neural networks
    based on a batch data, optionally applying pre-processing and post-processing to the data.
    The actual update step is highly algorithm-specific and thus is defined in subclasses.
    """

    _STATE_DICT_KEY_OPTIMIZERS = "_optimizers"
    _STATE_DICT_KEY_LR_SCHEDULERS = "_lr_schedulers"
    _STATE_DICT_KEY_RETURN_STATISTICS = "_return_statistics"

    def __init__(
        self,
        *,
        policy: TPolicy,
    ) -> None:
        """:param policy: the policy"""
        super().__init__()
        self.policy: TPolicy = policy
        self.lr_schedulers: list[LRScheduler] = []
        self._optimizers: list[Algorithm.Optimizer] = []
        """
        list of optimizers associated with the algorithm (created via `_create_optimizer`),
        whose states will be returned when calling `state_dict` and which will be restored
        when calling `load_state_dict` accordingly
        """

    class Optimizer:
        """Wrapper for a torch optimizer that optionally performs gradient clipping."""

        def __init__(
            self,
            optim: torch.optim.Optimizer,
            module: torch.nn.Module,
            max_grad_norm: float | None = None,
        ) -> None:
            """
            :param optim: the optimizer
            :param module: the module whose parameters are being affected by `optim`
            :param max_grad_norm: the maximum L2 norm threshold for gradient clipping.
                When not None, gradients will be rescaled using to ensure their L2 norm does not
                exceed this value. This prevents exploding gradients and stabilizes training by
                limiting the magnitude of parameter updates.
                Set to None to disable gradient clipping.
            """
            super().__init__()
            self._optim = optim
            self._module = module
            self._max_grad_norm = max_grad_norm

        def step(
            self,
            loss: torch.Tensor,
            retain_graph: bool | None = None,
            create_graph: bool = False,
        ) -> None:
            """Performs an optimizer step, optionally applying gradient clipping (if configured at construction).

            :param loss: the loss to backpropagate
            :param retain_graph: passed on to `backward`
            :param create_graph: passed on to `backward`
            """
            self._optim.zero_grad()
            loss.backward(retain_graph=retain_graph, create_graph=create_graph)
            if self._max_grad_norm is not None:
                nn.utils.clip_grad_norm_(self._module.parameters(), max_norm=self._max_grad_norm)
            self._optim.step()

        def state_dict(self) -> dict:
            """Returns the `state_dict` of the wrapped optimizer."""
            return self._optim.state_dict()

        def load_state_dict(self, state_dict: dict) -> None:
            """Loads the given `state_dict` into the wrapped optimizer."""
            self._optim.load_state_dict(state_dict)

    def _create_optimizer(
        self,
        module: torch.nn.Module,
        factory: OptimizerFactory,
        max_grad_norm: float | None = None,
    ) -> Optimizer:
        optimizer, lr_scheduler = factory.create_instances(module)
        if lr_scheduler is not None:
            self.lr_schedulers.append(lr_scheduler)
        optim = self.Optimizer(optimizer, module, max_grad_norm=max_grad_norm)
        self._optimizers.append(optim)
        return optim

    def _get_return_rms(self) -> RunningMeanStd | None:
        """Returns the running statistics with which the algorithm normalizes returns.

        They are part of the algorithm's state, because the outputs of a critic that is trained
        with normalized returns can only be interpreted with the matching statistics.

        :return: the statistics or None if the algorithm does not normalize returns
        """
        return None

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):  # type: ignore
        d = super().state_dict(*args, destination=destination, prefix=prefix, keep_vars=keep_vars)

        # add optimizer states
        opt_key = prefix + self._STATE_DICT_KEY_OPTIMIZERS
        assert opt_key not in d
        d[opt_key] = [o.state_dict() for o in self._optimizers]

        # add learning rate scheduler states (omitted without schedulers, so that such state
        # dicts remain loadable by older versions)
        if self.lr_schedulers:
            lr_scheduler_key = prefix + self._STATE_DICT_KEY_LR_SCHEDULERS
            assert lr_scheduler_key not in d
            d[lr_scheduler_key] = [s.state_dict() for s in self.lr_schedulers]

        return d

    def _save_to_state_dict(
        self, destination: dict[str, Any], prefix: str, keep_vars: bool
    ) -> None:
        super()._save_to_state_dict(destination, prefix, keep_vars)

        # add the running statistics of the returns (omitted without return normalization, so that
        # such state dicts remain loadable by older versions), as Python numbers, which
        # `torch.load` accepts with `weights_only=True`
        return_rms = self._get_return_rms()
        if return_rms is not None:
            destination[prefix + self._STATE_DICT_KEY_RETURN_STATISTICS] = {
                "mean": float(return_rms.mean),
                "var": float(return_rms.var),
                "count": return_rms.count,
            }

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # PyTorch visits each path, including aliases of a shared algorithm.
        opt_key = prefix + self._STATE_DICT_KEY_OPTIMIZERS
        sched_key = prefix + self._STATE_DICT_KEY_LR_SCHEDULERS
        optimizer_states = state_dict.pop(opt_key, None)
        scheduler_states = state_dict.pop(sched_key, None)  # absent in older checkpoints
        return_rms_key = prefix + self._STATE_DICT_KEY_RETURN_STATISTICS
        return_rms_state = state_dict.pop(return_rms_key, None)  # absent in older checkpoints
        if optimizer_states is None:
            if strict:
                missing_keys.append(opt_key)
        elif len(optimizer_states) != len(self._optimizers):
            error_msgs.append(
                f"The state dict contains {len(optimizer_states)} optimizer states for "
                f"'{opt_key}', but the algorithm has {len(self._optimizers)} optimizers.",
            )
        else:
            for optim, optim_state in zip(self._optimizers, optimizer_states, strict=True):
                optim.load_state_dict(optim_state)

            # Restore a schedule only with its optimizer.
            if scheduler_states is not None and len(scheduler_states) != len(self.lr_schedulers):
                logger.warning(
                    "Skipping %s. Saved %d states for %d schedulers.",
                    sched_key,
                    len(scheduler_states),
                    len(self.lr_schedulers),
                )
            elif scheduler_states:
                for scheduler, state in zip(self.lr_schedulers, scheduler_states, strict=True):
                    scheduler.load_state_dict(state)

        return_rms = self._get_return_rms()
        if return_rms_state is not None and return_rms is not None:
            return_rms.mean = return_rms_state["mean"]
            return_rms.var = return_rms_state["var"]
            return_rms.count = return_rms_state["count"]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> RolloutBatchProtocol:
        """Pre-process the data from the provided replay buffer.

        Meant to be overridden by subclasses. Typical usage is to add new keys to the
        batch, e.g., to add the value function of the next state. Used in :meth:`update`,
        which is usually called repeatedly during training.

        For modifying the replay buffer only once at the beginning
        (e.g., for offline learning) see :meth:`process_buffer`.
        """
        return batch

    def _postprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> None:
        """Post-process the data from the provided replay buffer.

        This will only have an effect if the buffer has the
        method `update_weight` and the batch has the attribute `weight`.

        Typical usage is to update the sampling weight in prioritized
        experience replay. Used in :meth:`update`.
        """
        if hasattr(buffer, "update_weight"):
            if hasattr(batch, "weight"):
                buffer.update_weight(indices, batch.weight)
            else:
                logger.warning(
                    "batch has no attribute 'weight', but buffer has an "
                    "update_weight method. This is probably a mistake."
                    "Prioritized replay is disabled for this batch.",
                )

    def _update(
        self,
        sample_size: int | None,
        buffer: ReplayBuffer | None,
        update_with_batch_fn: Callable[[RolloutBatchProtocol], TrainingStats],
    ) -> TrainingStats:
        """Orchestrates an update step.

        An update involves three algorithm-specific sub-steps:
          * pre-processing of the batch,
          * performing the actual network update with the batch, and
          * post-processing of the batch.

        The return value is that of the network update call, augmented with the
        training time within update.

        :param sample_size: 0 means it will extract all the data from the buffer,
            otherwise it will sample a batch with given sample_size. None also
            means it will extract all the data from the buffer, but it will be shuffled
            first.
        :param buffer: the corresponding replay buffer.
        :param update_with_batch_fn: the function to call for the actual update step,
            which is algorithm-specific and thus provided by the subclass.

        :return: A dataclass object containing data to be logged (e.g., loss)
        """
        if not self.policy.is_within_training_step:
            raise RuntimeError(
                "update() was called outside a training step. To update without a Trainer, "
                "call update() inside `with algorithm.policy.within_training_step():`.",
            )

        if buffer is None:
            return TrainingStats()
        start_time = time.time()
        batch, indices = buffer.sample(sample_size)
        TraceLogger.log(logger, lambda: f"Updating with batch: indices={pickle_hash(indices)}")
        batch = self._preprocess_batch(batch, buffer, indices)
        with torch_train_mode(self):
            training_stat = update_with_batch_fn(batch)
        self._postprocess_batch(batch, buffer, indices)
        self._step_lr_schedulers()
        training_stat.train_time = time.time() - start_time
        return training_stat

    def _step_lr_schedulers(self) -> None:
        """Steps all learning rate schedulers owned by this algorithm."""
        for lr_scheduler in self.lr_schedulers:
            lr_scheduler.step()

    @staticmethod
    def value_mask(buffer: ReplayBuffer, indices: np.ndarray) -> np.ndarray:
        """Value mask determines whether the obs_next of buffer[indices] is valid.

        For instance, usually "obs_next" after "done" flag is considered to be invalid,
        and its q/advantage value can provide meaningless (even misleading)
        information, and should be set to 0 by hand. But if "done" flag is generated
        because timelimit of game length (info["TimeLimit.truncated"] is set to True in
        gym's settings), "obs_next" will instead be valid. Value mask is typically used
        for assisting in calculating the correct q/advantage value.

        :param buffer: the corresponding replay buffer.
        :param numpy.ndarray indices: indices of replay buffer whose "obs_next" will be
            judged.

        :return: A bool type numpy.ndarray in the same shape with indices. "True" means
            "obs_next" of that buffer[indices] is valid.
        """
        return np.logical_not(to_numpy(buffer.terminated[indices]))

    @classmethod
    def bootstrap_mask(cls, buffer: ReplayBuffer, indices: np.ndarray) -> np.ndarray:
        """Determine which transitions of buffer[indices] may bootstrap from their obs_next.

        This is the class's :meth:`value_mask`, so subclass overrides apply, restricted
        further for buffers created with ``ignore_obs_next=True``. Such a buffer does not
        store "obs_next" but reads it from :meth:`ReplayBuffer.next`, and
        ``next(i) == i`` at episode and buffer boundaries,
        including a truncated transition and the newest, still unfinished one. There the
        returned "obs_next" is the observation of the transition itself, not its successor,
        so these transitions cannot bootstrap. Bootstrapping through a time limit needs the
        actual final observation recorded as "obs_next" in the buffer.

        :param buffer: the corresponding replay buffer.
        :param indices: indices of replay buffer whose "obs_next" will be judged.

        :return: A bool type numpy.ndarray in the same shape with indices. "True" means
            the target of that buffer[indices] may bootstrap from its "obs_next".
        """
        mask = cls.value_mask(buffer, indices)
        if buffer.options["ignore_obs_next"]:
            mask &= buffer.next(indices) != indices
        return mask

    @staticmethod
    def compute_episodic_return(
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
        v_s_: np.ndarray | torch.Tensor | None = None,
        v_s: np.ndarray | torch.Tensor | None = None,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""Compute returns over given batch.

        Use Implementation of Generalized Advantage Estimator (arXiv:1506.02438)
        to calculate q/advantage value of given batch. Returns are calculated as
        advantage + value, which is exactly equivalent to using :math:`TD(\lambda)`
        for estimating returns.

        Setting `v_s_` and `v_s` to None (or all zeros) and `gae_lambda` to 1.0 calculates the
        discounted return-to-go/ Monte-Carlo return.

        :param batch: a data batch which contains several episodes of data in
            sequential order. Mind that the end of each finished episode of batch
            should be marked by done flag, unfinished (or collecting) episodes will be
            recognized by buffer.unfinished_index().
        :param buffer: the corresponding replay buffer.
        :param indices: tells the batch's location in buffer, batch is equal
            to buffer[indices].
        :param v_s_: the value function of all next states :math:`V(s')`.
            If None, it will be set to an array of 0.
        :param v_s: the value function of all current states :math:`V(s)`. If None,
            it is set based upon `v_s_` rolled by 1.
        :param gamma: the discount factor in [0, 1] for future rewards.
            This determines how much future rewards are valued compared to immediate ones.
            Lower values (closer to 0) make the agent focus on immediate rewards, creating "myopic"
            behavior. Higher values (closer to 1) make the agent value long-term rewards more,
            potentially improving performance in tasks where delayed rewards are important but
            increasing training variance by incorporating more environmental stochasticity.
            Typically set between 0.9 and 0.99 for most reinforcement learning tasks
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

        :return: two numpy arrays (returns, advantage) with each shape (bsz, ).
        """
        rew = _to_numba_array(batch.rew)
        if v_s_ is None:
            assert np.isclose(gae_lambda, 1.0)
            v_s_ = np.zeros_like(rew)
        else:
            v_s_ = np.where(
                Algorithm.value_mask(buffer, indices), _to_numba_array(v_s_.flatten()), 0
            )
        v_s = np.roll(v_s_, 1) if v_s is None else _to_numba_array(v_s.flatten())

        end_flag = np.logical_or(batch.terminated, batch.truncated)
        end_flag[np.isin(indices, buffer.unfinished_index())] = True
        advantage = _gae(
            v_s, v_s_, rew, end_flag, _to_numba_scalar(gamma), _to_numba_scalar(gae_lambda)
        )
        returns = advantage + v_s
        # normalization varies from each policy, so we don't do it here
        return returns, advantage

    @staticmethod
    def compute_nstep_return(
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
        target_q_fn: Callable[[ReplayBuffer, np.ndarray], torch.Tensor],
        gamma: float = 0.99,
        n_step: int = 1,
    ) -> BatchWithReturnsProtocol:
        r"""
        Compute n-step Q-learning targets and store them in the batch.

        Let :math:`k` be the number of available rewards up to the requested
        horizon, the episode boundary or the last recorded transition.

        .. math::
            G_t = \sum_{j=0}^{k-1} \gamma^j r_{t+j}
                + \gamma^k (1-d_{t+k-1}) Q_{\mathrm{target}}(s_{t+k})

        Here :math:`d_t` indicates termination. A time limit still permits
        bootstrapping from the final observation.

        :param batch: a data batch, which is equal to buffer[indices].
        :param buffer: the data buffer.
        :param indices: tell batch's location in buffer
        :param target_q_fn: a function which computes the target Q value
            of "obs_next" given data buffer and wanted indices (`n_step` steps ahead).
        :param gamma: the discount factor in [0, 1] for future rewards.
            This determines how much future rewards are valued compared to immediate ones.
            Lower values (closer to 0) make the agent focus on immediate rewards, creating "myopic"
            behavior. Higher values (closer to 1) make the agent value long-term rewards more,
            potentially improving performance in tasks where delayed rewards are important but
            increasing training variance by incorporating more environmental stochasticity.
            Typically set between 0.9 and 0.99 for most reinforcement learning tasks
        :param n_step: the number of estimation step, should be an int greater
            than 0.
        :return: the batch with ``returns`` shaped as (batch size, target components).
            Half-precision inputs are promoted for Numba. The returned tensor
            uses the target Q tensor's dtype and device.
        """
        if len(indices) != len(batch):
            raise ValueError(f"Batch size {len(batch)} and indices size {len(indices)} mismatch.")

        indices_arr = np.asarray(indices)
        batch_size = len(indices_arr)
        unfinished = buffer.unfinished_index()
        gamma_scalar = float(_to_numba_scalar(gamma))

        if n_step == 1:
            with torch.no_grad():
                target_q = target_q_fn(buffer, indices_arr)
            target_q_IA = _to_numba_array(
                target_q.reshape(batch_size, -1) if batch_size else target_q.reshape(0, 0),
            )
            bootstrap_I = np.asarray(
                Algorithm.value_mask(buffer, indices_arr),
                dtype=np.bool_,
            ).reshape(batch_size)
            # Gather first so only sampled rewards need to be promoted from float16.
            rew_I = _to_numba_array(buffer.rew[indices_arr]).reshape(batch_size)
            n_step_return_IA = _nstep_return_1(
                rew_I,
                target_q_IA,
                bootstrap_I,
                gamma_scalar,
            )
        else:
            # Stack N steps for each of the I samples. An endpoint may have multiple target values.
            stacked_indices_NI = np.empty((n_step, batch_size), dtype=indices_arr.dtype)
            stacked_indices_NI[0] = indices_arr
            for step in range(1, n_step):
                stacked_indices_NI[step] = buffer.next(stacked_indices_NI[step - 1])
            last_indices = stacked_indices_NI[-1]

            with torch.no_grad():
                target_q = target_q_fn(buffer, last_indices)
            target_q_IA = _to_numba_array(
                target_q.reshape(batch_size, -1) if batch_size else target_q.reshape(0, 0),
            )
            bootstrap_I = np.asarray(
                Algorithm.value_mask(buffer, last_indices),
                dtype=np.bool_,
            ).reshape(batch_size)
            # Gather first so only the sampled rewards need to be promoted from float16.
            rew_NI = _to_numba_array(buffer.rew[stacked_indices_NI]).reshape(n_step, batch_size)
            end_NI = _gather_end_flags(
                buffer.done,
                stacked_indices_NI,
                unfinished,
            ).reshape(n_step, batch_size)
            n_step_return_IA = _nstep_return(
                rew_NI,
                end_NI,
                target_q_IA,
                gamma_scalar,
                bootstrap_I,
            )
        batch.returns = to_torch_as(n_step_return_IA, target_q)
        if hasattr(batch, "weight"):
            batch.weight = to_torch_as(batch.weight, target_q)

        return cast(BatchWithReturnsProtocol, batch)

    @abstractmethod
    def create_trainer(self, params: TTrainerParams) -> "Trainer":
        pass

    def run_training(self, params: TTrainerParams) -> "InfoStats":
        trainer = self.create_trainer(params)
        return trainer.run()


class OnPolicyAlgorithm(
    Algorithm[TPolicy, "OnPolicyTrainerParams"],
    Generic[TPolicy],
    ABC,
):
    """Base class for on-policy RL algorithms."""

    def create_trainer(self, params: "OnPolicyTrainerParams") -> "OnPolicyTrainer":
        from tianshou.trainer import OnPolicyTrainer

        return OnPolicyTrainer(self, params)

    @abstractmethod
    def _update_with_batch(
        self, batch: RolloutBatchProtocol, batch_size: int | None, repeat: int
    ) -> TrainingStats:
        """Performs an update step based on the given batch of data, updating the network
        parameters.

        :param batch: the batch of data
        :param batch_size: the minibatch size for gradient updates
        :param repeat: the number of times to repeat the update over the whole batch
        :return: a dataclas object containing statistics on the learning process, including
            the data needed to be logged (e.g. loss values).
        """

    def update(
        self,
        buffer: ReplayBuffer,
        batch_size: int | None,
        repeat: int,
    ) -> TrainingStats:
        update_with_batch_fn = lambda batch: self._update_with_batch(
            batch=batch, batch_size=batch_size, repeat=repeat
        )
        return super()._update(
            sample_size=0, buffer=buffer, update_with_batch_fn=update_with_batch_fn
        )


class OffPolicyAlgorithm(
    Algorithm[TPolicy, "OffPolicyTrainerParams"],
    Generic[TPolicy],
    ABC,
):
    """Base class for off-policy RL algorithms."""

    def create_trainer(self, params: "OffPolicyTrainerParams") -> "OffPolicyTrainer":
        from tianshou.trainer import OffPolicyTrainer

        return OffPolicyTrainer(self, params)

    @abstractmethod
    def _update_with_batch(
        self,
        batch: RolloutBatchProtocol,
    ) -> TrainingStats:
        """Performs an update step based on the given batch of data, updating the network
        parameters.

        :param batch: the batch of data
        :return: a dataclas object containing statistics on the learning process, including
            the data needed to be logged (e.g. loss values).
        """

    def update(
        self,
        buffer: ReplayBuffer,
        sample_size: int | None,
    ) -> TrainingStats:
        update_with_batch_fn = lambda batch: self._update_with_batch(batch)
        return super()._update(
            sample_size=sample_size,
            buffer=buffer,
            update_with_batch_fn=update_with_batch_fn,
        )


class OfflineAlgorithm(
    Algorithm[TPolicy, "OfflineTrainerParams"],
    Generic[TPolicy],
    ABC,
):
    """Base class for offline RL algorithms."""

    def process_buffer(self, buffer: TBuffer) -> TBuffer:
        """Pre-process the replay buffer to prepare for offline learning, e.g. to add new keys."""
        return buffer

    def run_training(self, params: "OfflineTrainerParams") -> "InfoStats":
        # NOTE: This override is required for correct typing when converting
        #  an algorithm to an offline algorithm using diamond inheritance
        #  (e.g. DiscreteCQL) in order to make it match first in the MRO
        return super().run_training(params)

    def create_trainer(self, params: "OfflineTrainerParams") -> "OfflineTrainer":
        from tianshou.trainer import OfflineTrainer

        return OfflineTrainer(self, params)

    @abstractmethod
    def _update_with_batch(
        self,
        batch: RolloutBatchProtocol,
    ) -> TrainingStats:
        """Performs an update step based on the given batch of data, updating the network
        parameters.

        :param batch: the batch of data
        :return: a dataclas object containing statistics on the learning process, including
            the data needed to be logged (e.g. loss values).
        """

    def update(
        self,
        buffer: ReplayBuffer,
        sample_size: int | None,
    ) -> TrainingStats:
        update_with_batch_fn = lambda batch: self._update_with_batch(batch)
        return super()._update(
            sample_size=sample_size,
            buffer=buffer,
            update_with_batch_fn=update_with_batch_fn,
        )


class OnPolicyWrapperAlgorithm(
    OnPolicyAlgorithm[TPolicy],
    Generic[TPolicy],
    ABC,
):
    """
    Base class for an on-policy algorithm that is a wrapper around another algorithm.

    It applies the wrapped algorithm's pre-processing and post-processing methods
    and chains the update method of the wrapped algorithm with the wrapper's own update method.
    """

    def __init__(
        self,
        wrapped_algorithm: OnPolicyAlgorithm[TPolicy],
    ):
        super().__init__(policy=wrapped_algorithm.policy)
        self.wrapped_algorithm = wrapped_algorithm

    def _step_lr_schedulers(self) -> None:
        self.wrapped_algorithm._step_lr_schedulers()
        super()._step_lr_schedulers()

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> RolloutBatchProtocol:
        """Performs the pre-processing as defined by the wrapped algorithm."""
        return self.wrapped_algorithm._preprocess_batch(batch, buffer, indices)

    def _postprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> None:
        """Performs the batch post-processing as defined by the wrapped algorithm."""
        self.wrapped_algorithm._postprocess_batch(batch, buffer, indices)

    def _update_with_batch(
        self, batch: RolloutBatchProtocol, batch_size: int | None, repeat: int
    ) -> TrainingStats:
        """Performs the update as defined by the wrapped algorithm, followed by the wrapper's update."""
        original_stats = self.wrapped_algorithm._update_with_batch(
            batch, batch_size=batch_size, repeat=repeat
        )
        return self._wrapper_update_with_batch(batch, batch_size, repeat, original_stats)

    @abstractmethod
    def _wrapper_update_with_batch(
        self,
        batch: RolloutBatchProtocol,
        batch_size: int | None,
        repeat: int,
        original_stats: TrainingStats,
    ) -> TrainingStats:
        pass


class OffPolicyWrapperAlgorithm(
    OffPolicyAlgorithm[TPolicy],
    Generic[TPolicy],
    ABC,
):
    """
    Base class for an off-policy algorithm that is a wrapper around another algorithm.

    It applies the wrapped algorithm's pre-processing and post-processing methods
    and chains the update method of the wrapped algorithm with the wrapper's own update method.
    """

    def __init__(
        self,
        wrapped_algorithm: OffPolicyAlgorithm[TPolicy],
    ):
        super().__init__(policy=wrapped_algorithm.policy)
        self.wrapped_algorithm = wrapped_algorithm

    def _step_lr_schedulers(self) -> None:
        self.wrapped_algorithm._step_lr_schedulers()
        super()._step_lr_schedulers()

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> RolloutBatchProtocol:
        """Performs the pre-processing as defined by the wrapped algorithm."""
        return self.wrapped_algorithm._preprocess_batch(batch, buffer, indices)

    def _postprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> None:
        """Performs the batch post-processing as defined by the wrapped algorithm."""
        self.wrapped_algorithm._postprocess_batch(batch, buffer, indices)

    def _update_with_batch(
        self,
        batch: RolloutBatchProtocol,
    ) -> TrainingStats:
        """Performs the update as defined by the wrapped algorithm, followed by the wrapper's update ."""
        original_stats = self.wrapped_algorithm._update_with_batch(batch)
        return self._wrapper_update_with_batch(batch, original_stats)

    @abstractmethod
    def _wrapper_update_with_batch(
        self, batch: RolloutBatchProtocol, original_stats: TrainingStats
    ) -> TrainingStats:
        pass


class RandomActionPolicy(Policy):
    def __init__(
        self,
        action_space: gym.Space,
    ) -> None:
        super().__init__(action_space=action_space)
        if not isinstance(action_space, gym.spaces.Discrete | gym.spaces.Box):
            raise NotImplementedError(
                f"RandomActionPolicy currently only supports Discrete and Box action spaces, but got {action_space}.",
            )
        self.actor = RandomActor(action_space)

    def forward(
        self,
        batch: ObsBatchProtocol,
        state: dict | BatchProtocol | np.ndarray | None = None,
        **kwargs: Any,
    ) -> ActStateBatchProtocol:
        act, next_state = self.actor.compute_action_batch(batch.obs), state
        return cast(ActStateBatchProtocol, Batch(act=act, state=next_state))


@njit
def _gae(
    v_s: np.ndarray,
    v_s_: np.ndarray,
    rew: np.ndarray,
    end_flag: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> np.ndarray:
    r"""Computes advantages with GAE.

    The return is given by the output of this + v_s. Note that the advantages plus v_s
    is exactly the same as the TD-lambda target, which is computed by the recursive
    formula:

    .. math::
        G_t^\lambda = r_t + \gamma ( \lambda G_{t+1}^\lambda + (1 - \lambda) V_{t+1} )

    The GAE is computed recursively as:

    .. math::
        \delta_t = r_t + \gamma V_{t+1} - V_t \n
        A_t^\lambda= \delta_t + \gamma \lambda A_{t+1}^\lambda

    And the following equality holds:

    .. math::
        G_t^\lambda = A_t^\lambda+ V_t

    :param v_s: values in an episode, i.e. $V_t$
    :param v_s_: next values in an episode, i.e. v_s shifted by 1, equivalent to
        $V_{t+1}$
    :param rew: rewards in an episode, i.e. $r_t$
    :param end_flag: boolean array indicating whether the episode is done
    :param gamma: the discount factor in [0, 1] for future rewards.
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
    :return:
    """
    returns = np.zeros(rew.shape)
    delta = rew + v_s_ * gamma - v_s
    discount = (1.0 - end_flag) * (gamma * gae_lambda)
    gae = 0.0
    for i in range(len(rew) - 1, -1, -1):
        gae = delta[i] + discount[i] * gae
        returns[i] = gae
    return returns


def episode_mc_return_to_go(rewards: ArrayLike, gamma: float = 0.99) -> np.ndarray:
    """Calculates discounted monte-carlo returns to go from rewards of a single episode.

    :param rewards: rewards of a single episode. Assumed to be a 1-dim array from reset till the end of the episode.
    :param gamma: discount factor
    :return: a numpy array of shape (len(rewards), ).
    """
    return _episode_mc_return_to_go(_to_numba_array(rewards), _to_numba_scalar(gamma))


@njit
def _episode_mc_return_to_go(rewards: np.ndarray, gamma: float) -> np.ndarray:
    ret2go = np.empty(len(rewards))
    remaining = 0.0
    for j in range(len(rewards) - 1, -1, -1):
        remaining = rewards[j] + gamma * remaining
        ret2go[j] = remaining
    return ret2go


_UNFINISHED_SCALAR_THRESHOLD = 64


@njit
def _mark_unfinished_1d(
    indices_I: np.ndarray,
    end_flag_I: np.ndarray,
    unfinished: np.ndarray,
) -> None:
    u_len = len(unfinished)
    if u_len == 0:
        return
    n_idx = len(indices_I)
    if u_len == 1:
        u0 = unfinished[0]
        for i in range(n_idx):
            if indices_I[i] == u0:
                end_flag_I[i] = True
        return
    for i in range(n_idx):
        idx = indices_I[i]
        for u in range(u_len):
            if idx == unfinished[u]:
                end_flag_I[i] = True
                break


@njit
def _mark_unfinished_2d(
    indices_NI: np.ndarray,
    end_flag_NI: np.ndarray,
    unfinished: np.ndarray,
) -> None:
    u_len = len(unfinished)
    if u_len == 0:
        return
    n_steps, batch_size = indices_NI.shape
    if u_len == 1:
        u0 = unfinished[0]
        for n in range(n_steps):
            for i in range(batch_size):
                if indices_NI[n, i] == u0:
                    end_flag_NI[n, i] = True
        return
    for n in range(n_steps):
        for i in range(batch_size):
            idx = indices_NI[n, i]
            for u in range(u_len):
                if idx == unfinished[u]:
                    end_flag_NI[n, i] = True
                    break


def _gather_end_flags(
    done: np.ndarray,
    indices: np.ndarray,
    unfinished: np.ndarray,
) -> np.ndarray:
    if done.dtype == np.bool_:
        end_flags = done[indices]
    else:
        end_flags = np.asarray(done[indices] > 0, dtype=np.bool_)
    if unfinished.size == 0:
        return end_flags
    if unfinished.size <= _UNFINISHED_SCALAR_THRESHOLD:
        if indices.ndim == 1:
            _mark_unfinished_1d(indices, end_flags, unfinished)
        else:
            _mark_unfinished_2d(indices, end_flags, unfinished)
    else:
        end_flags = end_flags.copy()
        end_flags |= np.isin(indices, unfinished)
    return end_flags


@njit
def _nstep_return_1(
    rew_I: np.ndarray,
    target_q_IA: np.ndarray,
    bootstrap_I: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Fused 1-step return kernel avoiding intermediate (I, A) allocations."""
    batch_size = len(target_q_IA)
    n_components = target_q_IA.shape[1]
    out = np.empty((batch_size, n_components), dtype=np.float64)
    for i in range(batch_size):
        r = rew_I[i]
        if bootstrap_I[i]:
            for a in range(n_components):
                out[i, a] = target_q_IA[i, a] * gamma + r
        else:
            for a in range(n_components):
                out[i, a] = r
    return out


@njit
def _nstep_return(
    rew_NI: np.ndarray,
    end_flag_NI: np.ndarray,
    target_q_IA: np.ndarray,
    gamma: float,
    bootstrap_I: np.ndarray | None = None,
) -> np.ndarray:
    """Combine the sampled rewards with the discounted bootstrap values.

    Rewards and episode boundaries are indexed by step and sample. Each sample
    can have multiple target values, all sharing the same rewards and horizon.
    """
    N = len(rew_NI)
    I = len(target_q_IA)
    A = target_q_IA.shape[1]
    out = np.empty((I, A), dtype=np.float64)

    gamma_pow_table = np.empty(N + 1, dtype=np.float64)
    gamma_pow_table[0] = 1.0
    for k in range(1, N + 1):
        gamma_pow_table[k] = gamma_pow_table[k - 1] * gamma
    g_init = gamma_pow_table[N]

    for i in range(I):
        acc = 0.0
        g = g_init
        for n in range(N - 1, -1, -1):
            if end_flag_NI[n, i]:
                acc = rew_NI[n, i]
                g = gamma_pow_table[n + 1]
            else:
                acc = rew_NI[n, i] + gamma * acc
        if bootstrap_I is None or bootstrap_I[i]:
            for a in range(A):
                out[i, a] = target_q_IA[i, a] * g + acc
        else:
            for a in range(A):
                out[i, a] = acc
    return out
