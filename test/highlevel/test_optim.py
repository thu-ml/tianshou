import torch

from test.highlevel.env_factory import DiscreteTestEnvFactory
from tianshou.algorithm import PPO
from tianshou.highlevel.config import OnPolicyTrainingConfig
from tianshou.highlevel.experiment import ExperimentConfig, PPOExperimentBuilder
from tianshou.highlevel.params.algorithm_params import PPOParams
from tianshou.highlevel.params.optim import OptimizerFactoryFactoryTorch


def test_torch_optimizer_kwargs_reach_the_optimizer() -> None:
    world = (
        PPOExperimentBuilder(
            env_factory=DiscreteTestEnvFactory(),
            experiment_config=ExperimentConfig(
                persistence_enabled=False, watch=False, device="cpu"
            ),
            training_config=OnPolicyTrainingConfig(num_training_envs=1, num_test_envs=1),
        )
        .with_optim_default(
            OptimizerFactoryFactoryTorch(torch.optim.SGD, momentum=0.9, weight_decay=1e-3)
        )
        .with_ppo_params(PPOParams(lr=2e-2))
        .build()
        .create_experiment_world()
    )
    assert isinstance(world.algorithm, PPO)
    param_group = world.algorithm.optim.state_dict()["param_groups"][0]
    assert param_group["lr"] == 2e-2
    assert param_group["momentum"] == 0.9
    assert param_group["weight_decay"] == 1e-3
