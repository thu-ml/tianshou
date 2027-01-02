import pickle
from typing import Any

import pytest
import torch

from test.highlevel.env_factory import DiscreteTestEnvFactory
from tianshou.algorithm import PPO
from tianshou.highlevel.config import OnPolicyTrainingConfig
from tianshou.highlevel.experiment import ExperimentConfig, PPOExperimentBuilder
from tianshou.highlevel.params.algorithm_params import PPOParams
from tianshou.highlevel.params.optim import (
    OptimizerFactoryFactoryTorch,
    OptimizerWithLearningRateProtocol,
)


@pytest.mark.parametrize("legacy_pickle", [False, True], ids=["fresh", "legacy-pickle"])
@pytest.mark.parametrize(
    "options",
    [{}, {"momentum": 0.9, "weight_decay": 1e-3, "nesterov": True}],
    ids=["defaults", "nesterov"],
)
def test_torch_optimizer_kwargs_reach_the_optimizer(
    legacy_pickle: bool,
    options: dict[str, Any],
) -> None:
    if legacy_pickle:
        # Recreate the two fields saved by the old release.
        factory = object.__new__(OptimizerFactoryFactoryTorch)
        factory.optim_class = torch.optim.SGD
        factory.kwargs = {"lr": 0.9, **options}
        factory = pickle.loads(pickle.dumps(factory))
    else:
        factory = OptimizerFactoryFactoryTorch(torch.optim.SGD, **options)

    config = ExperimentConfig(persistence_enabled=False, watch=False, device="cpu")
    training = OnPolicyTrainingConfig(num_training_envs=1)
    builder = PPOExperimentBuilder(DiscreteTestEnvFactory(), config, training)
    builder.with_optim_default(factory)
    builder.with_ppo_params(PPOParams(lr=0.02))

    algorithm = builder.build().create_experiment_world().algorithm
    assert isinstance(algorithm, PPO)
    (group,) = algorithm.optim.state_dict()["param_groups"]
    assert {"lr": 0.02, **options}.items() <= group.items()


def test_torch_optimizer_rejects_lr_in_constructor() -> None:
    with pytest.raises(ValueError, match="algorithm parameters"):
        OptimizerFactoryFactoryTorch(torch.optim.SGD, lr=0.9)
    assert OptimizerWithLearningRateProtocol is not None
