import os
import pickle
import tempfile
from pathlib import Path

import pytest
import torch
from torch import nn

from tianshou.data import CollectStats
from tianshou.env.mujoco import MujocoEnvFactory
from tianshou.highlevel.config import OffPolicyTrainingConfig, OnPolicyTrainingConfig
from tianshou.highlevel.env import VectorEnvType
from tianshou.highlevel.experiment import (
    ExperimentBuilder,
    ExperimentConfig,
    PPOExperimentBuilder,
    SACExperimentBuilder,
)
from tianshou.highlevel.logger import LoggerFactoryDefault
from tianshou.highlevel.persistence import PolicyPersistence


class _StubWorld:
    """Minimal stand-in for tianshou.highlevel.world.World.

    PolicyPersistence only relies on the path-forming methods, so a stub avoids having to
    construct the full World (which requires environments, a logger, etc.).
    """

    def __init__(self, directory: str) -> None:
        self.directory = directory

    def persist_path(self, filename: str) -> str:
        return os.path.join(self.directory, filename)

    def restore_path(self, filename: str) -> str:
        return os.path.join(self.directory, filename)


class _DummyPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Linear(3, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@pytest.mark.parametrize(
    "mode", [PolicyPersistence.Mode.POLICY, PolicyPersistence.Mode.POLICY_STATE_DICT]
)
def test_policy_persistence_restore_roundtrip(mode: PolicyPersistence.Mode) -> None:
    """Saving then restoring a policy must reproduce the same weights.

    Regression test for issue #1297: with torch>=2.6, ``torch.load`` defaults to
    ``weights_only=True``, which fails to unpickle the whole-policy object persisted in
    ``Mode.POLICY``.
    """
    with tempfile.TemporaryDirectory() as tmp:
        world = _StubWorld(tmp)
        original = _DummyPolicy()
        original_weight = original.net.weight.detach().clone()

        persistence = PolicyPersistence(mode=mode)
        persistence.persist(original, world)  # type: ignore[arg-type]

        restored = _DummyPolicy()
        persistence.restore(restored, world, device="cpu")  # type: ignore[arg-type]

        assert torch.allclose(restored.net.weight.detach(), original_weight)


def _constant_score(stats: CollectStats) -> float:
    return 0.0


@pytest.mark.parametrize(
    "builder_cls, config_cls",
    [
        (PPOExperimentBuilder, OnPolicyTrainingConfig),
        (SACExperimentBuilder, OffPolicyTrainingConfig),
    ],
)
def test_checkpoints(
    builder_cls: type[ExperimentBuilder],
    config_cls: type[OnPolicyTrainingConfig] | type[OffPolicyTrainingConfig],
    tmp_path: Path,
) -> None:
    env_factory = MujocoEnvFactory("Pendulum-v1", obs_norm=True, venv_type=VectorEnvType.DUMMY)
    env_factory.envpool_factory = None
    config = config_cls(
        max_epochs=2,
        epoch_num_steps=8,
        collection_step_num_env_steps=8,
        num_training_envs=1,
        num_test_envs=1,
    )
    builder = builder_cls(
        experiment_config=ExperimentConfig(
            persistence_base_dir=str(tmp_path), watch=False, device="cpu"
        ),
        env_factory=env_factory,
        training_config=config,
    )
    # with a constant score, the policy of the initial test step remains the best one
    experiment = (
        builder.with_logger_factory(LoggerFactoryDefault(save_interval=1))
        .with_score_function(_constant_score)
        .build()
    )
    directory = Path(experiment.run().world.persist_directory)

    def get_obs_count(path: Path) -> int:
        with open(path / "env_obs_rms.pkl", "rb") as f:
            return pickle.load(f).count

    assert (directory / "policy_epoch_1.pt").exists()
    assert (directory / "policy_epoch_2.pt").exists()
    # the observation statistics are kept separately for the best policy and each checkpoint
    best_count = get_obs_count(directory)
    assert get_obs_count(directory / "policy_epoch_1") == best_count + 8
    assert get_obs_count(directory / "policy_epoch_2") == best_count + 16
