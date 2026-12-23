import json
from pathlib import Path

import pytest
from torch.utils.tensorboard import SummaryWriter

from tianshou.utils import TensorboardLogger

pytest.importorskip("rliable")

from tianshou.evaluation.rliable_evaluation import (
    MultiRunExperimentResult,
    load_and_eval_experiment,
)


def _write_run(
    run_dir: Path,
    test_steps: tuple[int, ...] = (10, 20, 30),
    training_steps: tuple[int, ...] = (),
    test_interval: int = 1,
    offset: int = 0,
) -> None:
    """Log a run with the stock logger, each return being its env step plus `offset`."""
    writer = SummaryWriter(run_dir)
    logger = TensorboardLogger(writer, training_interval=1, test_interval=test_interval)
    for steps, log_returns in (
        (test_steps, logger.log_test_data),
        (training_steps, logger.log_training_data),
    ):
        for step in steps:
            value = float(step + offset)
            log_returns({"returns_stat": dict.fromkeys(("mean", "std", "max", "min"), value)}, step)
    writer.close()


def _read_rows(exp_dir: Path, scope: str = "test") -> list[tuple[int, float]]:
    rows = json.loads((exp_dir / f"rliable_evaluation_{scope}.json").read_bytes())
    return [(row["env_step"], row["rew"]) for row in rows]


def _exported_files(exp_dir: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in exp_dir.iterdir() if path.is_file()}


@pytest.mark.parametrize("unlabelled_training_returns", [False, True])
def test_offline_runs_export_the_test_scope_only(
    tmp_path: Path,
    unlabelled_training_returns: bool,
) -> None:
    for seed in range(2):
        _write_run(tmp_path / f"seed_{seed}", offset=seed)
        if unlabelled_training_returns:
            writer = SummaryWriter(tmp_path / f"seed_{seed}")
            for stat in ("mean", "std", "max", "min"):
                writer.add_scalar(f"training/returns_stat/{stat}", 1.0, 10)
            writer.close()
    error = "one env step per training return" if unlabelled_training_returns else "No training"

    with pytest.raises(ValueError, match=error):
        load_and_eval_experiment(str(tmp_path), show_plots=False, scope="both")
    assert not _exported_files(tmp_path)

    result = load_and_eval_experiment(str(tmp_path), show_plots=False)

    assert _read_rows(tmp_path) == [(10, 10.5), (20, 20.5), (30, 30.5)]
    assert sorted(result.test_episode_returns_RE.tolist()) == [[10, 20, 30], [11, 21, 31]]


def test_offline_runs_of_different_length_are_cut_to_the_common_steps(tmp_path: Path) -> None:
    _write_run(tmp_path / "seed_0")
    _write_run(tmp_path / "seed_1", test_steps=(10, 20), offset=1)

    load_and_eval_experiment(str(tmp_path), show_plots=False)

    assert _read_rows(tmp_path) == [(10, 10.5), (20, 20.5)]


@pytest.mark.parametrize("max_env_step", [None, 25, 100])
def test_offline_runs_tested_at_different_steps_are_not_averaged(
    tmp_path: Path,
    max_env_step: int | None,
) -> None:
    _write_run(tmp_path / "seed_0")
    _write_run(tmp_path / "seed_1", test_interval=20)  # only logs step 20
    (tmp_path / "rliable_evaluation_test.json").write_text("previous export")

    with pytest.raises(ValueError, match="one env step per test return"):
        load_and_eval_experiment(str(tmp_path), show_plots=False, max_env_step=max_env_step)

    assert _exported_files(tmp_path) == {"rliable_evaluation_test.json": b"previous export"}


@pytest.mark.parametrize("max_env_step", [None, 100])
def test_test_returns_without_a_step_label_are_rejected(
    tmp_path: Path,
    max_env_step: int | None,
) -> None:
    for seed in range(2):
        _write_run(tmp_path / f"seed_{seed}", test_steps=(10,), training_steps=(10,))
        writer = SummaryWriter(tmp_path / f"seed_{seed}")
        for stat in ("mean", "std", "max", "min"):
            writer.add_scalar(f"test/returns_stat/{stat}", 20.0, 20)
        writer.close()

    with pytest.raises(ValueError, match="one env step per test return"):
        load_and_eval_experiment(str(tmp_path), show_plots=False, max_env_step=max_env_step)

    assert not _exported_files(tmp_path)


@pytest.mark.parametrize("max_env_step", [None, 15, 100])
def test_training_returns_without_a_step_label_are_rejected(
    tmp_path: Path,
    max_env_step: int | None,
) -> None:
    for seed in range(2):
        _write_run(tmp_path / f"seed_{seed}", training_steps=(10,))
        writer = SummaryWriter(tmp_path / f"seed_{seed}")
        for stat in ("mean", "std", "max", "min"):
            writer.add_scalar(f"training/returns_stat/{stat}", 20.0, 20)
        writer.close()

    with pytest.raises(ValueError, match="one env step per training return"):
        load_and_eval_experiment(
            str(tmp_path),
            show_plots=False,
            scope="both",
            max_env_step=max_env_step,
        )

    assert not _exported_files(tmp_path)


def test_online_runs_tested_at_slightly_different_steps_are_still_evaluated(tmp_path: Path) -> None:
    """Collecting whole episodes makes the env steps of the tests differ between seeds."""
    _write_run(tmp_path / "seed_0", test_steps=(100, 205), training_steps=(100, 205))
    _write_run(tmp_path / "seed_1", test_steps=(103, 201), training_steps=(103, 201))

    result = MultiRunExperimentResult.load_from_disk(str(tmp_path))

    assert result.test_episode_returns_RE.shape == (2, 2)
    assert result.training_episode_returns_RE.shape == (2, 2)
    assert len(result.test_env_steps_E) == 2


def test_training_scope_needs_training_data_from_every_run(tmp_path: Path) -> None:
    _write_run(tmp_path / "seed_0", training_steps=(10, 20, 30))
    _write_run(tmp_path / "seed_1")

    with pytest.raises(ValueError, match="No training data"):
        load_and_eval_experiment(str(tmp_path), show_plots=False, scope="both")

    assert not _exported_files(tmp_path)
