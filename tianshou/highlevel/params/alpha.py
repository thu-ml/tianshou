from abc import ABC, abstractmethod

import numpy as np
from sensai.util.string import ToStringMixin

from tianshou.algorithm.modelfree.sac import Alpha, AutoAlpha
from tianshou.highlevel.env import Environments
from tianshou.highlevel.module.core import TDevice
from tianshou.highlevel.params.optim import OptimizerFactoryFactory


class AutoAlphaFactory(ToStringMixin, ABC):
    @abstractmethod
    def create_auto_alpha(
        self,
        envs: Environments,
        device: TDevice,
    ) -> Alpha:
        pass


class AutoAlphaFactoryDefault(AutoAlphaFactory):
    def __init__(
        self,
        lr: float = 3e-4,
        target_entropy_coefficient: float | None = None,
        log_alpha: float = 0.0,
        optim: OptimizerFactoryFactory | None = None,
    ) -> None:
        """
        :param lr: the learning rate for the optimizer of the alpha parameter
        :param target_entropy_coefficient: the coefficient with which to multiply the target entropy.
            The base value being scaled is `dim(A)` for continuous action spaces and `log(|A|)` for discrete action spaces.
            If None, use -1 for continuous action spaces, i.e. a target of `-dim(A)`, and 0.98 for discrete
            action spaces, i.e. a target of `0.98 * log(|A|)`. A discrete policy's entropy is never negative,
            so a negative target could not be reached and alpha could only decrease.
            For discrete action spaces, 1.0 would give full entropy exploration.
        :param log_alpha: the (initial) value of the log of the entropy regularization coefficient alpha.
        :param optim: the optimizer factory to use; if None, use default
        """
        self.lr = lr
        self.target_entropy_coefficient = target_entropy_coefficient
        self.log_alpha = log_alpha
        self.optimizer_factory_factory = optim or OptimizerFactoryFactory.default()

    def create_auto_alpha(
        self,
        envs: Environments,
        device: TDevice,
    ) -> AutoAlpha:
        action_dim = np.prod(envs.get_action_shape())
        is_continuous = envs.get_type().is_continuous()
        coefficient = self.target_entropy_coefficient
        if coefficient is None:
            coefficient = -1.0 if is_continuous else 0.98
        target_entropy = coefficient * (float(action_dim) if is_continuous else np.log(action_dim))
        optim_factory = self.optimizer_factory_factory.create_optimizer_factory(lr=self.lr)
        return AutoAlpha(target_entropy, self.log_alpha, optim_factory)
