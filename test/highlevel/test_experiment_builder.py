import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from test.highlevel.env_factory import ContinuousTestEnvFactory, DiscreteTestEnvFactory
from tianshou.algorithm.modelfree.discrete_sac import DiscreteSACPolicy
from tianshou.data import Batch, CollectStats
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
from tianshou.utils.net.discrete import DiscreteActor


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


@pytest.mark.parametrize("customize_actor", [False, True])
def test_discrete_sac_default_actor_outputs_logits(customize_actor: bool) -> None:
    """The policy uses the actor's output as logits, so the actor must not apply a softmax itself.

    The second row of scores checks that the policy normalizes large logits without losing precision,
    which would change the entropy.
    """
    builder = DiscreteSACExperimentBuilder(
        experiment_config=ExperimentConfig(persistence_enabled=False, watch=False, device="cpu"),
        env_factory=DiscreteTestEnvFactory(),
        training_config=create_training_config(DiscreteSACExperimentBuilder),
    )
    if customize_actor:
        builder.with_actor_factory_default(hidden_sizes=(8,))
    world = builder.build().create_experiment_world()
    policy = world.algorithm.policy
    assert isinstance(policy, DiscreteSACPolicy)
    assert isinstance(policy.actor, DiscreteActor)

    obs, _ = world.envs.training_envs.reset()
    scores = torch.tensor([[10.0, 0.0], [2**24, 2**24]])
    with patch.object(policy.actor.last, "forward", return_value=scores):
        dist = policy(Batch(obs=obs, info={})).dist
    torch.testing.assert_close(dist.logits, scores.log_softmax(-1))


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
