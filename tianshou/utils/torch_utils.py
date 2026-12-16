from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, overload

import torch
import torch.distributions as dist
from gymnasium import spaces
from torch import nn

if TYPE_CHECKING:
    from tianshou.algorithm import algorithm_base


@contextmanager
def torch_train_mode(module: nn.Module, enabled: bool = True) -> Iterator[None]:
    """Temporarily switch to `module.training=enabled`, affecting things like `BatchNormalization`."""
    original_mode = module.training
    try:
        module.train(enabled)
        yield
    finally:
        module.train(original_mode)


@contextmanager
def policy_within_training_step(
    policy: "algorithm_base.Policy", enabled: bool = True
) -> Iterator[None]:
    """Temporarily switch to `policy.is_within_training_step=enabled`.

    Enabling this ensures that the policy is able to adapt its behavior,
    allowing it to differentiate between training and inference/evaluation,
    e.g., to sample actions instead of using the most probable action (where applicable)
    Note that for rollout, which also happens within a training step, one would usually want
    the wrapped torch module to be in evaluation mode, which can be achieved using
    `with torch_train_mode(policy, False)`. For subsequent gradient updates, the policy should be both
    within training step and in torch train mode.
    The flag is set on the given policy and on all policies nested in it (e.g. the agent policies
    of a `MultiAgentPolicy`), and each one's previous value is restored afterwards.
    """
    from tianshou.algorithm.algorithm_base import Policy

    # Apply the flag to every policy in the module tree, not just the outer one, so that e.g. the
    # agent policies of a `MultiAgentPolicy` see it too. `modules()` yields shared policies once.
    policies = [module for module in policy.modules() if isinstance(module, Policy)]
    original_modes = [p.is_within_training_step for p in policies]
    try:
        for p in policies:
            p.is_within_training_step = enabled
        yield
    finally:
        for p, original_mode in zip(policies, original_modes, strict=True):
            p.is_within_training_step = original_mode


@overload
def create_uniform_action_dist(action_space: spaces.Box, batch_size: int = 1) -> dist.Uniform: ...


@overload
def create_uniform_action_dist(
    action_space: spaces.Discrete,
    batch_size: int = 1,
) -> dist.Categorical: ...


def create_uniform_action_dist(
    action_space: spaces.Box | spaces.Discrete,
    batch_size: int = 1,
) -> dist.Uniform | dist.Categorical:
    """Create a Distribution such that sampling from it is equivalent to sampling a batch with `action_space.sample()`.

    :param action_space: the environment's action_space.
    :param batch_size: The number of environments or batch size for sampling.
    :return: A PyTorch distribution for sampling actions.
    """
    if isinstance(action_space, spaces.Box):
        low = torch.FloatTensor(action_space.low).unsqueeze(0).repeat(batch_size, 1)
        high = torch.FloatTensor(action_space.high).unsqueeze(0).repeat(batch_size, 1)
        return dist.Uniform(low, high)

    elif isinstance(action_space, spaces.Discrete):
        return dist.Categorical(torch.ones(batch_size, int(action_space.n)))

    else:
        raise ValueError(f"Unsupported action space type: {type(action_space)}")


def torch_device(module: torch.nn.Module) -> torch.device:
    """Gets the device of a torch module by retrieving the device of the parameters.

    If parameters are empty, it returns the CPU device as a fallback.
    """
    try:
        return next(module.parameters()).device
    except StopIteration:
        return torch.device("cpu")
