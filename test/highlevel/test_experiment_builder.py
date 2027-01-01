import subprocess
import sys

import numpy as np
import pytest
import torch

from test.highlevel.env_factory import ContinuousTestEnvFactory, DiscreteTestEnvFactory
from tianshou.data import CollectStats
from tianshou.highlevel.config import (
    OffPolicyTrainingConfig,
    OnPolicyTrainingConfig,
)
from tianshou.highlevel.experiment import (
    A2CExperimentBuilder,
    DDPGExperimentBuilder,
    DiscreteSACExperimentBuilder,
    DQNExperimentBuilder,
    ExperimentBuilder,
    ExperimentCollection,
    ExperimentConfig,
    IQNExperimentBuilder,
    OffPolicyExperimentBuilder,
    OnPolicyExperimentBuilder,
    PPOExperimentBuilder,
    REDQExperimentBuilder,
    ReinforceExperimentBuilder,
    SACExperimentBuilder,
    TD3ExperimentBuilder,
    TRPOExperimentBuilder,
)
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousCritic


def _negative_mean_return(stats: CollectStats) -> float:
    assert stats.returns_stat is not None
    return -stats.returns_stat.mean


@pytest.mark.parametrize("builder_cls", [PPOExperimentBuilder, DQNExperimentBuilder])
def test_custom_score(builder_cls: type[ExperimentBuilder]) -> None:
    config = create_training_config(
        builder_cls, epoch_num_steps=16, num_training_envs=1, num_test_envs=1
    )
    config.collection_step_num_env_steps = 16
    builder = builder_cls(
        experiment_config=ExperimentConfig(persistence_enabled=False, watch=False, device="cpu"),
        env_factory=DiscreteTestEnvFactory(),
        training_config=config,
    )
    default_experiment = builder.build()
    custom_experiment = builder.with_score_function(_negative_mean_return).build()
    default_result = default_experiment.run().trainer_result
    custom_result = custom_experiment.run().trainer_result
    assert default_result is not None
    assert custom_result is not None
    assert default_result.best_score == default_result.best_reward
    assert custom_result.best_score == -custom_result.best_reward


def create_training_config(
    builder_cls: type[ExperimentBuilder],
    num_epochs: int = 1,
    epoch_num_steps: int = 100,
    num_training_envs: int = 2,
    num_test_envs: int = 2,
) -> OffPolicyTrainingConfig | OnPolicyTrainingConfig:
    if issubclass(builder_cls, OffPolicyExperimentBuilder):
        return OffPolicyTrainingConfig(
            max_epochs=num_epochs,
            epoch_num_steps=epoch_num_steps,
            num_training_envs=num_training_envs,
            num_test_envs=num_test_envs,
        )
    elif issubclass(builder_cls, OnPolicyExperimentBuilder):
        return OnPolicyTrainingConfig(
            max_epochs=num_epochs,
            epoch_num_steps=epoch_num_steps,
            num_training_envs=num_training_envs,
            num_test_envs=num_test_envs,
        )
    else:
        raise ValueError


@pytest.mark.parametrize(
    "builder_cls",
    [
        PPOExperimentBuilder,
        A2CExperimentBuilder,
        SACExperimentBuilder,
        DDPGExperimentBuilder,
        TD3ExperimentBuilder,
        # NPGExperimentBuilder,  # TODO test fails non-deterministically
        REDQExperimentBuilder,
        TRPOExperimentBuilder,
        ReinforceExperimentBuilder,
    ],
)
def test_experiment_builder_continuous_default_params(
    builder_cls: type[ExperimentBuilder],
) -> None:
    env_factory = ContinuousTestEnvFactory()
    training_config = create_training_config(
        builder_cls,
        num_epochs=1,
        epoch_num_steps=100,
        num_training_envs=2,
        num_test_envs=2,
    )
    experiment_config = ExperimentConfig(persistence_enabled=False)
    builder = builder_cls(
        experiment_config=experiment_config,
        env_factory=env_factory,
        training_config=training_config,
    )
    experiment = builder.build()
    experiment.run(run_name="test")
    print(experiment)


@pytest.mark.parametrize(
    "builder_cls",
    [
        ReinforceExperimentBuilder,
        PPOExperimentBuilder,
        A2CExperimentBuilder,
        DQNExperimentBuilder,
        DiscreteSACExperimentBuilder,
        IQNExperimentBuilder,
    ],
)
def test_experiment_builder_discrete_default_params(
    builder_cls: type[ExperimentBuilder],
) -> None:
    env_factory = DiscreteTestEnvFactory()
    training_config = create_training_config(
        builder_cls,
        num_epochs=1,
        epoch_num_steps=100,
        num_training_envs=2,
        num_test_envs=2,
    )
    builder = builder_cls(
        experiment_config=ExperimentConfig(persistence_enabled=False),
        env_factory=env_factory,
        training_config=training_config,
    )
    experiment = builder.build()
    experiment.run(run_name="test")
    print(experiment)


def test_experiment_module_does_not_require_eval_extra() -> None:
    """A plain installation lacks joblib and rliable, which are only needed for multiple experiments."""
    code = (
        "import sys; sys.modules.update({'joblib': None, 'rliable': None}); "
        "import tianshou.highlevel.experiment"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_eval_extra_is_reported_before_training(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "rliable", None)
    monkeypatch.delitem(sys.modules, "tianshou.evaluation.rliable_evaluation", raising=False)

    def fail_if_run(*_: object) -> None:
        pytest.fail("Experiments should not have been run")

    monkeypatch.setattr(ExperimentCollection, "run", fail_if_run)
    builder = DQNExperimentBuilder(
        experiment_config=ExperimentConfig(persistence_enabled=False),
        env_factory=DiscreteTestEnvFactory(),
    )
    with pytest.raises(ModuleNotFoundError, match="rliable"):
        builder.build_and_run(num_experiments=2)


def test_continuous_critic_reuse_actor_with_action() -> None:
    training_config = OffPolicyTrainingConfig(
        max_epochs=1,
        epoch_num_steps=16,
        collection_step_num_env_steps=16,
        num_training_envs=1,
        num_test_envs=1,
        batch_size=8,
    )
    builder = SACExperimentBuilder(
        experiment_config=ExperimentConfig(persistence_enabled=False, watch=False, device="cpu"),
        env_factory=ContinuousTestEnvFactory(),
        training_config=training_config,
    ).with_common_critic_factory_use_actor()
    result = builder.build().run()
    assert result.trainer_result is not None


def test_continuous_critic_apply_preprocess_net_to_obs_only_validation() -> None:
    preprocess = Net(state_shape=(3,), hidden_sizes=[16])
    critic = ContinuousCritic(
        preprocess_net=preprocess,
        apply_preprocess_net_to_obs_only=True,
        action_shape=(2,),
    )
    obs = torch.zeros((4, 3), dtype=torch.float32)
    act = torch.ones((4, 2), dtype=torch.float32)
    out = critic(obs, act)
    assert out.shape == (4, 1)
    out.sum().backward()
    assert any(p.grad is not None for p in preprocess.parameters())

    with pytest.raises(ValueError, match="requires act"):
        critic(obs)

    # Legacy pickled critics without _action_dim remain loadable with act=None.
    legacy_critic = ContinuousCritic(
        preprocess_net=preprocess,
        apply_preprocess_net_to_obs_only=True,
    )
    state = legacy_critic.__dict__.copy()
    state.pop("_action_dim", None)
    restored = ContinuousCritic.__new__(ContinuousCritic)
    restored.__setstate__(state)
    assert restored._action_dim == 0
    assert restored(np.zeros((2, 3), dtype=np.float32)).shape == (2, 1)
