import numpy as np
import pytest
from torch.distributions import Categorical

from tianshou.highlevel.env import EnvFactoryRegistered, VectorEnvType
from tianshou.highlevel.params.alpha import AutoAlphaFactoryDefault


@pytest.mark.parametrize("task", ["CartPole-v1", "Pendulum-v1"])
def test_auto_alpha_default_target_entropy_is_attainable(task: str) -> None:
    envs = EnvFactoryRegistered(task=task, venv_type=VectorEnvType.DUMMY).create_envs(1, 1)
    alpha = AutoAlphaFactoryDefault().create_auto_alpha(envs, "cpu")
    if envs.get_type().is_continuous():
        assert alpha._target_entropy == -1.0
    else:
        assert alpha._target_entropy == pytest.approx(0.98 * np.log(2))
        deterministic = Categorical(probs=alpha._log_alpha.new_tensor([[1.0, 0.0]]))
        alpha.update(deterministic.entropy())
        assert alpha.value > 1.0
