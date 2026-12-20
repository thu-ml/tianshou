import shutil
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from tianshou.data import CollectStats
from tianshou.env.mujoco import MujocoEnvFactory
from tianshou.highlevel.config import OffPolicyTrainingConfig, OnPolicyTrainingConfig
from tianshou.highlevel.env import ContinuousEnvironments, VectorEnvType
from tianshou.highlevel.experiment import (
    Experiment,
    ExperimentBuilder,
    ExperimentConfig,
    PPOExperimentBuilder,
    SACExperimentBuilder,
)
from tianshou.highlevel.logger import LoggerFactoryDefault
from tianshou.highlevel.persistence import (
    Persistence,
    PersistEvent,
    PolicyPersistence,
    RestoreEvent,
)
from tianshou.highlevel.world import World


class _CustomPersistence(Persistence):
    """Reads a file of the run and updates an attribute which the user attached to the world."""

    def persist(self, event: PersistEvent, world: World) -> None:
        assert Path(world.persist_path(Experiment.EXPERIMENT_PICKLE_FILENAME)).exists()
        world.num_saves += 1  # type: ignore[attr-defined]

    def restore(self, event: RestoreEvent, world: World) -> None:
        pass


class _EnvFactory(MujocoEnvFactory):
    def __init__(self, *additional_persistence: Persistence) -> None:
        super().__init__("Pendulum-v1", obs_norm=True, venv_type=VectorEnvType.DUMMY)
        self.envpool_factory = None
        self.additional_persistence = additional_persistence

    def create_envs(
        self,
        num_training_envs: int,
        num_test_envs: int,
        create_watch_env: bool = False,
        seed: int | None = None,
    ) -> ContinuousEnvironments:
        envs = super().create_envs(num_training_envs, num_test_envs, create_watch_env, seed=seed)
        envs.set_persistence(*envs.persistence, *self.additional_persistence)
        return envs


def _constant_score(stats: CollectStats) -> float:
    """With a constant score, the policy of the initial test step remains the best one."""
    return 0.0


def _create_experiment(
    builder_cls: type[ExperimentBuilder],
    directory: Path,
    mode: PolicyPersistence.Mode = PolicyPersistence.Mode.POLICY,
    env_factory: _EnvFactory | None = None,
) -> Experiment:
    config_cls = (
        OnPolicyTrainingConfig if builder_cls is PPOExperimentBuilder else OffPolicyTrainingConfig
    )
    builder = builder_cls(
        experiment_config=ExperimentConfig(
            persistence_base_dir=str(directory),
            policy_persistence_mode=mode,
            watch=False,
            device="cpu",
        ),
        env_factory=env_factory or _EnvFactory(),
        training_config=config_cls(
            max_epochs=2,
            epoch_num_steps=8,
            collection_step_num_env_steps=8,
            num_training_envs=1,
            num_test_envs=1,
        ),
    )
    return (
        builder.with_logger_factory(LoggerFactoryDefault(save_interval=1))
        .with_score_function(_constant_score)
        .build()
    )


def _snapshot(world: World) -> tuple[dict, dict]:
    obs_rms = world.envs.test_envs.get_obs_rms()
    return deepcopy((world.algorithm.state_dict(), vars(obs_rms)))


@pytest.mark.parametrize("mode", list(PolicyPersistence.Mode))
@pytest.mark.parametrize("builder_cls", [PPOExperimentBuilder, SACExperimentBuilder])
def test_restore_best_policy_and_checkpoints(
    builder_cls: type[ExperimentBuilder],
    mode: PolicyPersistence.Mode,
    tmp_path: Path,
) -> None:
    """Restoring must reproduce the policy and its observation statistics.

    This includes a regression test for issue #1297: with torch>=2.6, ``torch.load`` defaults to
    ``weights_only=True``, which fails to unpickle the whole-policy object persisted in
    ``Mode.POLICY``.
    """
    world = _create_experiment(builder_cls, tmp_path / "log", mode).create_experiment_world()
    assert world.trainer is not None
    run_directory = Path(world.persist_directory)
    world.trainer.reset()
    snapshots = [_snapshot(world)]
    for _ in range(2):
        world.trainer.execute_epoch()
        snapshots.append(_snapshot(world))

    for epoch, snapshot in enumerate(snapshots):
        restore_directory = run_directory
        if epoch > 0:
            # bring the checkpoint into the form that can be restored
            checkpoint = run_directory / f"{mode.value}_epoch_{epoch}"
            restore_directory = tmp_path / checkpoint.name
            shutil.copytree(checkpoint, restore_directory)
            shutil.copy(f"{checkpoint}.pt", restore_directory / mode.get_filename())
        experiment = Experiment.from_directory(str(run_directory))
        experiment.config.persistence_enabled = False
        experiment.config.policy_restore_directory = str(restore_directory)
        experiment.config.seed += 1  # the initial policy must not match without being restored
        restored_world = experiment.create_experiment_world()
        torch.testing.assert_close(_snapshot(restored_world), snapshot, rtol=0, atol=0)


def test_custom_persistence_is_called_with_original_world(tmp_path: Path) -> None:
    env_factory = _EnvFactory(_CustomPersistence())
    experiment = _create_experiment(PPOExperimentBuilder, tmp_path, env_factory=env_factory)
    world = experiment.create_experiment_world()
    world.num_saves = 0  # type: ignore[attr-defined]
    assert world.trainer is not None
    world.trainer.run()
    assert world.num_saves == 3  # type: ignore[attr-defined]  # initial best policy and two epochs
