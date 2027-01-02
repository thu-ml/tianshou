import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, TypeVar

import numpy as np
import torch
from sensai.util.pickle import setstate
from torch import nn

from tianshou.data.types import TObs
from tianshou.utils.net.common import (
    MLP,
    AbstractContinuousActorProbabilistic,
    Actor,
    ModuleWithVectorOutput,
    TActionShape,
    TLinearLayer,
)
from tianshou.utils.torch_utils import torch_device

SIGMA_MIN = -20
SIGMA_MAX = 2

T = TypeVar("T")


class AbstractContinuousActorDeterministic(Actor, ABC):
    """Marker interface for continuous deterministic actors (DDPG like)."""


class ContinuousActorDeterministic(AbstractContinuousActorDeterministic):
    """Actor network that directly outputs actions for continuous action space.
    Used primarily in DDPG and its variants.

    It will create an actor operated in continuous action space with structure of preprocess_net ---> action_shape.

    :param preprocess_net: first part of input processing.
    :param action_shape: shape of one action.
    :param hidden_sizes: a sequence of int for constructing the MLP after
        preprocess_net.
    :param max_action: the scale for the final action.
    """

    def __init__(
        self,
        *,
        preprocess_net: ModuleWithVectorOutput,
        action_shape: TActionShape,
        hidden_sizes: Sequence[int] = (),
        max_action: float = 1.0,
    ) -> None:
        output_dim = int(np.prod(action_shape))
        super().__init__(output_dim)
        self.preprocess = preprocess_net
        input_dim = preprocess_net.get_output_dim()
        self.last = MLP(
            input_dim=input_dim,
            output_dim=self.output_dim,
            hidden_sizes=hidden_sizes,
        )
        self.max_action = max_action

    def get_preprocess_net(self) -> ModuleWithVectorOutput:
        return self.preprocess

    def get_output_dim(self) -> int:
        return self.output_dim

    def forward(
        self,
        obs: TObs,
        state: T | None = None,
        info: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, T | None]:
        """Mapping: s_B -> action_values_BA, hidden_state_BH | None.

        Returns a tensor representing the actions directly, i.e, of shape
        `(n_actions, )`, and a hidden state (which may be None).
        The hidden state is only not None if a recurrent net is used as part of the
        learning algorithm (support for RNNs is currently experimental).
        """
        action_BA, hidden_BH = self.preprocess(obs, state)
        action_BA = torch.tanh(self.last(action_BA))
        if self.max_action != 1.0:
            action_BA = self.max_action * action_BA
        return action_BA, hidden_BH


class AbstractContinuousCritic(ModuleWithVectorOutput, ABC):
    @abstractmethod
    def forward(
        self,
        obs: np.ndarray | torch.Tensor,
        act: np.ndarray | torch.Tensor | None = None,
        info: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Mapping: (s_B, a_B) -> Q(s, a)_B."""


class ContinuousCritic(AbstractContinuousCritic):
    """A critic that estimates a scalar value for a state or a state-action pair."""

    def __init__(
        self,
        *,
        preprocess_net: ModuleWithVectorOutput,
        hidden_sizes: Sequence[int] = (),
        linear_layer: TLinearLayer = nn.Linear,
        flatten_input: bool = True,
        apply_preprocess_net_to_obs_only: bool = False,
    ) -> None:
        """
        :param preprocess_net: feature extractor, typically a :class:`~tianshou.utils.net.common.Net`.
        :param hidden_sizes: widths of the hidden layers in the value head.
        :param linear_layer: constructor for the value head's linear layers.
        :param flatten_input: whether to flatten the input to the value head.
        :param apply_preprocess_net_to_obs_only: whether to preprocess observations before
            concatenating actions. This lets the critic reuse the actor's feature extractor.
        """
        super().__init__(output_dim=1)
        self.preprocess = preprocess_net
        self.apply_preprocess_net_to_obs_only = apply_preprocess_net_to_obs_only
        input_dim = preprocess_net.get_output_dim()
        self.last = MLP(
            input_dim=input_dim,
            output_dim=1,
            hidden_sizes=hidden_sizes,
            linear_layer=linear_layer,
            flatten_input=flatten_input,
        )

    def __setstate__(self, state: dict) -> None:
        setstate(
            ContinuousCritic,
            self,
            state,
            new_default_properties={"apply_preprocess_net_to_obs_only": False},
        )

    def forward(
        self,
        obs: np.ndarray | torch.Tensor,
        act: np.ndarray | torch.Tensor | None = None,
        info: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Mapping: (s_B, a_B) -> Q(s, a)_B."""
        device = torch_device(self)
        obs = torch.as_tensor(
            obs,
            device=device,
            dtype=torch.float32,
        )
        if self.apply_preprocess_net_to_obs_only:
            obs, _ = self.preprocess(obs)
        obs = obs.flatten(1)
        if act is not None:
            act = torch.as_tensor(
                act,
                device=device,
                dtype=torch.float32,
            ).flatten(1)
            obs = torch.cat([obs, act], dim=1)
        if not self.apply_preprocess_net_to_obs_only:
            obs, _ = self.preprocess(obs)
        return self.last(obs)


class ContinuousActorProbabilistic(AbstractContinuousActorProbabilistic):
    """Simple actor network that outputs `mu` and `sigma` to be used as input for a `dist_fn` (typically, a Gaussian).

    Used primarily in SAC, PPO and their variants. For deterministic policies,
    see :class:`ContinuousActorDeterministic`.

    :param preprocess_net: the pre-processing network, which returns a vector of a known dimension.
    :param action_shape: shape of one action.
    :param hidden_sizes: a sequence of int for constructing the MLP after
        preprocess_net.
    :param max_action: scale of the bounded mean.
    :param unbounded: whether to skip the ``tanh`` transform and ``max_action`` scaling of the mean.
    :param conditioned_sigma: whether to predict the standard deviation from the input.
        Otherwise, the network learns a separate parameter per action dimension.
    """

    def __init__(
        self,
        *,
        preprocess_net: ModuleWithVectorOutput,
        action_shape: TActionShape,
        hidden_sizes: Sequence[int] = (),
        max_action: float = 1.0,
        unbounded: bool = False,
        conditioned_sigma: bool = False,
    ) -> None:
        output_dim = int(np.prod(action_shape))
        super().__init__(output_dim)
        if unbounded and not np.isclose(max_action, 1.0):
            warnings.warn("Note that max_action input will be discarded when unbounded is True.")
            max_action = 1.0
        self.preprocess = preprocess_net
        input_dim = preprocess_net.get_output_dim()
        self.mu = MLP(input_dim=input_dim, output_dim=output_dim, hidden_sizes=hidden_sizes)
        self._c_sigma = conditioned_sigma
        if conditioned_sigma:
            self.sigma = MLP(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_sizes=hidden_sizes,
            )
        else:
            self.sigma_param = nn.Parameter(torch.zeros(output_dim, 1))
        self.max_action = max_action
        self._unbounded = unbounded

    def get_preprocess_net(self) -> ModuleWithVectorOutput:
        return self.preprocess

    def forward(
        self,
        obs: TObs,
        state: T | None = None,
        info: dict[str, Any] | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], T | None]:
        logits, hidden = self.preprocess(obs, state)
        mu = self.mu(logits)
        if not self._unbounded:
            mu = torch.tanh(mu)
            if self.max_action != 1.0:
                mu = self.max_action * mu
        if self._c_sigma:
            sigma = torch.clamp(self.sigma(logits), min=SIGMA_MIN, max=SIGMA_MAX).exp()
        else:
            shape = [1] * len(mu.shape)
            shape[1] = -1
            sigma = self.sigma_param.exp().view(shape).expand(mu.shape)
        return (mu, sigma), hidden


class RecurrentActorProb(nn.Module):
    """Recurrent version of :class:`ContinuousActorProbabilistic`."""

    def __init__(
        self,
        *,
        layer_num: int,
        state_shape: Sequence[int],
        action_shape: Sequence[int],
        hidden_layer_size: int = 128,
        max_action: float = 1.0,
        unbounded: bool = False,
        conditioned_sigma: bool = False,
    ) -> None:
        """
        :param layer_num: number of stacked LSTM layers.
        :param state_shape: shape of one observation.
        :param action_shape: shape of one action.
        :param hidden_layer_size: width of the LSTM hidden state.
        :param max_action: scale of the bounded mean.
        :param unbounded: whether to skip the ``tanh`` transform and ``max_action`` scaling of the mean.
        :param conditioned_sigma: whether to predict the standard deviation from the LSTM output.
        """
        super().__init__()
        if unbounded and not np.isclose(max_action, 1.0):
            warnings.warn("Note that max_action input will be discarded when unbounded is True.")
            max_action = 1.0
        self.nn = nn.LSTM(
            input_size=int(np.prod(state_shape)),
            hidden_size=hidden_layer_size,
            num_layers=layer_num,
            batch_first=True,
        )
        output_dim = int(np.prod(action_shape))
        self.mu = nn.Linear(hidden_layer_size, output_dim)
        self._c_sigma = conditioned_sigma
        if conditioned_sigma:
            self.sigma = nn.Linear(hidden_layer_size, output_dim)
        else:
            self.sigma_param = nn.Parameter(torch.zeros(output_dim, 1))
        self.max_action = max_action
        self._unbounded = unbounded

    def forward(
        self,
        obs: np.ndarray | torch.Tensor,
        state: dict[str, torch.Tensor] | None = None,
        info: dict[str, Any] | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], dict[str, torch.Tensor]]:
        """Almost the same as :class:`~tianshou.utils.net.common.Recurrent`."""
        device = self.mu.weight.device
        if not (
            isinstance(obs, torch.Tensor) and obs.dtype == torch.float32 and obs.device == device
        ):
            obs = torch.as_tensor(
                obs,
                device=device,
                dtype=torch.float32,
            )
        # obs [bsz, len, dim] (training) or [bsz, dim] (evaluation)
        # In short, the tensor's shape in training phase is longer than which
        # in evaluation phase.
        if len(obs.shape) == 2:
            obs = obs.unsqueeze(-2)
        if device.type == "cuda":
            self.nn.flatten_parameters()
        if state is None:
            obs, (hidden, cell) = self.nn(obs)
        else:
            # we store the stack data in [bsz, len, ...] format
            # but pytorch rnn needs [len, bsz, ...]
            obs, (hidden, cell) = self.nn(
                obs,
                (
                    state["hidden"].transpose(0, 1).contiguous(),
                    state["cell"].transpose(0, 1).contiguous(),
                ),
            )
        logits = obs[:, -1]
        mu = self.mu(logits)
        if not self._unbounded:
            mu = torch.tanh(mu)
            if self.max_action != 1.0:
                mu = self.max_action * mu
        if self._c_sigma:
            sigma = torch.clamp(self.sigma(logits), min=SIGMA_MIN, max=SIGMA_MAX).exp()
        else:
            shape = [1] * len(mu.shape)
            shape[1] = -1
            sigma = self.sigma_param.exp().view(shape).expand(mu.shape)
        # please ensure the first dim is batch size: [bsz, len, ...]
        return (mu, sigma), {
            "hidden": hidden.transpose(0, 1).detach(),
            "cell": cell.transpose(0, 1).detach(),
        }


class RecurrentCritic(nn.Module):
    """Recurrent version of :class:`ContinuousCritic`."""

    def __init__(
        self,
        layer_num: int,
        state_shape: Sequence[int],
        action_shape: Sequence[int] = (0,),
        hidden_layer_size: int = 128,
    ) -> None:
        """
        :param layer_num: number of stacked LSTM layers.
        :param state_shape: shape of one observation.
        :param action_shape: shape of the action appended to the last LSTM output.
            Use ``(0,)`` for a state-value function.
        :param hidden_layer_size: width of the LSTM hidden state.
        """
        super().__init__()
        self.state_shape = state_shape
        self.action_shape = action_shape
        self.nn = nn.LSTM(
            input_size=int(np.prod(state_shape)),
            hidden_size=hidden_layer_size,
            num_layers=layer_num,
            batch_first=True,
        )
        self.fc2 = nn.Linear(hidden_layer_size + int(np.prod(action_shape)), 1)

    def forward(
        self,
        obs: np.ndarray | torch.Tensor,
        act: np.ndarray | torch.Tensor | None = None,
        info: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Almost the same as :class:`~tianshou.utils.net.common.Recurrent`."""
        device = self.fc2.weight.device
        if not (
            isinstance(obs, torch.Tensor) and obs.dtype == torch.float32 and obs.device == device
        ):
            obs = torch.as_tensor(
                obs,
                device=device,
                dtype=torch.float32,
            )
        # obs [bsz, len, dim] (training) or [bsz, dim] (evaluation)
        # In short, the tensor's shape in training phase is longer than which
        # in evaluation phase.
        assert len(obs.shape) == 3
        if device.type == "cuda":
            self.nn.flatten_parameters()
        obs, (hidden, cell) = self.nn(obs)
        obs = obs[:, -1]
        if act is not None:
            if not (
                isinstance(act, torch.Tensor)
                and act.dtype == torch.float32
                and act.device == device
            ):
                act = torch.as_tensor(
                    act,
                    device=device,
                    dtype=torch.float32,
                )
            obs = torch.cat([obs, act], dim=1)
        return self.fc2(obs)


class Perturbation(nn.Module):
    """A BCQ network that perturbs a candidate action given the current state.

    :param preprocess_net: network that maps the concatenated state and action
        to a perturbation for each action dimension.
    :param max_action: maximum absolute action value per dimension.
    :param phi: maximum perturbation as a fraction of ``max_action``.

    .. seealso::

        ``examples/offline/d4rl_bcq.py``
    """

    def __init__(
        self,
        *,
        preprocess_net: nn.Module,
        max_action: float,
        phi: float = 0.05,
    ):
        # preprocess_net: input_dim=state_dim+action_dim, output_dim=action_dim
        super().__init__()
        self.preprocess_net = preprocess_net
        self.max_action = max_action
        self.phi = phi

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        # preprocess_net may return the logits alone (e.g. MLP) or (logits, state)
        out = self.preprocess_net(torch.cat([state, action], -1))
        logits = out[0] if isinstance(out, tuple) else out
        noise = self.phi * self.max_action * torch.tanh(logits)
        # clip to [-max_action, max_action]
        return (noise + action).clamp(-self.max_action, self.max_action)


class VAE(nn.Module):
    """Implementation of VAE.

    It models the distribution of action. Given a state, it can generate actions similar to those in batch.
    It is used in BCQ algorithm.

    :param encoder: the encoder in VAE. Its input_dim must be
        state_dim + action_dim, and output_dim must be hidden_dim.
    :param decoder: the decoder in VAE. Its input_dim must be
        state_dim + latent_dim, and output_dim must be action_dim.
    :param hidden_dim: the size of the last linear-layer in encoder.
    :param latent_dim: the size of latent layer.
    :param max_action: the maximum value of each dimension of action.

    .. seealso::

        ``examples/offline/d4rl_bcq.py``
    """

    def __init__(
        self,
        *,
        encoder: nn.Module,
        decoder: nn.Module,
        hidden_dim: int,
        latent_dim: int,
        max_action: float,
    ):
        super().__init__()
        self.encoder = encoder

        self.mean = nn.Linear(hidden_dim, latent_dim)
        self.log_std = nn.Linear(hidden_dim, latent_dim)

        self.decoder = decoder

        self.max_action = max_action
        self.latent_dim = latent_dim

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # [state, action] -> z , [state, z] -> action
        latent_z = self.encoder(torch.cat([state, action], -1))
        # shape of z: (state.shape[:-1], hidden_dim)

        mean = self.mean(latent_z)
        # Clamped for numerical stability
        log_std = self.log_std(latent_z).clamp(-4, 15)
        std = torch.exp(log_std)
        # shape of mean, std: (state.shape[:-1], latent_dim)

        latent_z = mean + std * torch.randn_like(std)  # (state.shape[:-1], latent_dim)

        reconstruction = self.decode(state, latent_z)  # (state.shape[:-1], action_dim)
        return reconstruction, mean, std

    def decode(
        self,
        state: torch.Tensor,
        latent_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # decode(state) -> action
        if latent_z is None:
            # state.shape[0] may be batch_size
            # latent vector clipped to [-0.5, 0.5]
            device = torch_device(self)
            latent_z = torch.randn(
                state.shape[:-1] + (self.latent_dim,),
                device=device,
            ).clamp_(-0.5, 0.5)

        # decode z with state!
        decoded = torch.tanh(self.decoder(torch.cat([state, latent_z], -1)))
        if self.max_action != 1.0:
            decoded = self.max_action * decoded
        return decoded
