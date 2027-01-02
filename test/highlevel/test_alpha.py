import numpy as np
import pytest
import torch

from tianshou.highlevel.env import EnvFactoryRegistered, VectorEnvType
from tianshou.highlevel.params.alpha import AutoAlphaFactoryDefault


@pytest.mark.parametrize(
    ("task", "target", "lower_entropy"),
    [("CartPole-v1", 0.98 * np.log(2), 0.0), ("Pendulum-v1", -1.0, -2.0)],
)
def test_auto_alpha_default_target_entropy(task: str, target: float, lower_entropy: float) -> None:
    envs = EnvFactoryRegistered(task=task, venv_type=VectorEnvType.DUMMY).create_envs(1, 1)
    alpha = AutoAlphaFactoryDefault().create_auto_alpha(envs, "cpu")
    alpha.update(torch.tensor(target))
    assert alpha.value == 1.0
    alpha.update(torch.tensor(lower_entropy))
    assert alpha.value > 1.0
