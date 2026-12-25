import json
from pathlib import Path

import pytest
from torch.utils.tensorboard import SummaryWriter

from tianshou.utils import TensorboardLogger
from tianshou.utils.logger.logger_base import DataScope

pytest.importorskip("rliable")

from tianshou.evaluation.rliable_evaluation import (
    MultiRunExperimentResult,
    load_and_eval_experiment,
)

STATS = ("mean", "std", "max", "min")


def _write_run(
    run_dir: Path,
    test_steps: tuple[int, ...] = (10, 20, 30),
    training_steps: tuple[int, ...] = (),
    training_steps_without_return: tuple[int, ...] = (),
    test_interval: int = 1,
    offset: float = 0,
    unlabelled_scope: str | None = None,
) -> None:
    """Log a run with the stock logger, each return being its env step plus `offset`.

    :param training_steps_without_return: the training steps at which no episode was finished.
    :param unlabelled_scope: the scope that starts with an additional return without an env step.
    """
    writer = SummaryWriter(run_dir)
    logger = TensorboardLogger(writer, training_interval=1, test_interval=test_interval)
    if unlabelled_scope:
        for stat in STATS:
            writer.add_scalar(f"{unlabelled_scope}/returns_stat/{stat}", 0.0, 0)
    for step in test_steps:
        logger.log_test_data({"returns_stat": dict.fromkeys(STATS, float(step + offset))}, step)
    for step in training_steps:
        stats = dict.fromkeys(STATS, float(step + offset))
        finished = step not in training_steps_without_return
        logger.log_training_data({"returns_stat": stats if finished else None}, step)
    writer.close()


def _read_rows(
    exp_dir: Path,
    scope: str = "test",
    stat: str = "rew",
) -> list[tuple[int, float]]:
    rows = json.loads((exp_dir / f"rliable_evaluation_{scope}.json").read_bytes())
    return [(row["env_step"], row[stat]) for row in rows]


def _exported_files(exp_dir: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in exp_dir.iterdir() if path.is_file()}


@pytest.mark.parametrize("unlabelled_scope", [None, "training"])
def test_offline_runs_export_the_test_scope_only(
    tmp_path: Path,
    unlabelled_scope: str | None,
) -> None:
    for seed in range(2):
        _write_run(tmp_path / f"seed_{seed}", offset=seed, unlabelled_scope=unlabelled_scope)
    error = "one env step per training return" if unlabelled_scope else "No training data"

    with pytest.raises(ValueError, match=error):
        load_and_eval_experiment(str(tmp_path), show_plots=False, scope="both")
    assert not _exported_files(tmp_path)

    result = load_and_eval_experiment(str(tmp_path), show_plots=False)

    assert _read_rows(tmp_path) == [(10, 10.5), (20, 20.5), (30, 30.5)]
    assert sorted(result.test_episode_returns_RE.tolist()) == [[10, 20, 30], [11, 21, 31]]


@pytest.mark.parametrize(
    ("max_env_step", "expected_rows"),
    [(None, [(10, 10.5), (20, 20.5)]), (15, [(10, 10.5)])],
)
def test_offline_runs_of_different_length_are_cut_to_the_common_steps(
    tmp_path: Path,
    max_env_step: int | None,
    expected_rows: list[tuple[int, float]],
) -> None:
    _write_run(tmp_path / "seed_0")
    _write_run(tmp_path / "seed_1", test_steps=(10, 20), offset=1)

    load_and_eval_experiment(str(tmp_path), show_plots=False, max_env_step=max_env_step)

    assert _read_rows(tmp_path) == expected_rows


@pytest.mark.parametrize("max_env_step", [None, 25, 100])
def test_offline_runs_tested_at_different_steps_are_not_averaged(
    tmp_path: Path,
    max_env_step: int | None,
) -> None:
    _write_run(tmp_path / "seed_0")
    _write_run(tmp_path / "seed_1", test_interval=20)  # only logs step 20
    (tmp_path / "rliable_evaluation_test.json").write_text("previous export")

    with pytest.raises(ValueError, match="matching test steps"):
        load_and_eval_experiment(str(tmp_path), show_plots=False, max_env_step=max_env_step)

    assert _exported_files(tmp_path) == {"rliable_evaluation_test.json": b"previous export"}


@pytest.mark.parametrize("bad_scope", ["test", "training"])
@pytest.mark.parametrize("bad_seed", [0, 1])
@pytest.mark.parametrize("max_env_step", [None, 15, 100])
def test_missing_step_labels_leave_files_intact(
    tmp_path: Path,
    bad_scope: str,
    bad_seed: int,
    max_env_step: int | None,
) -> None:
    for seed in range(2):
        _write_run(
            tmp_path / f"seed_{seed}",
            training_steps=(10, 20),
            unlabelled_scope=bad_scope if seed == bad_seed else None,
        )

    with pytest.raises(ValueError, match=f"one env step per {bad_scope} return"):
        load_and_eval_experiment(
            str(tmp_path),
            show_plots=False,
            max_env_step=max_env_step,
            scope="both" if bad_scope == "training" else DataScope.TEST,
        )

    assert not _exported_files(tmp_path)


def test_test_steps_without_a_return_are_rejected(tmp_path: Path) -> None:
    """It is unknown which of the steps lacks its return, so the others would be mislabelled."""
    for seed in range(2):
        writer = SummaryWriter(tmp_path / f"seed_{seed}")
        writer.add_scalar("test/env_step", 0, 0)
        writer.close()
        _write_run(tmp_path / f"seed_{seed}")

    with pytest.raises(ValueError, match="one env step per test return"):
        load_and_eval_experiment(str(tmp_path), show_plots=False)

    assert not _exported_files(tmp_path)


def test_online_runs_may_differ_in_test_steps_and_finished_episodes(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Both happen in valid runs, e.g. when collecting whole episodes or only a few steps."""
    _write_run(tmp_path / "seed_0", (100, 205), training_steps=(100, 205))
    _write_run(tmp_path / "seed_1", (103, 201), (50, 103, 201), training_steps_without_return=(50,))
    _write_run(tmp_path / "seed_2", (100, 203), (100,), training_steps_without_return=(100,))

    result = load_and_eval_experiment(str(tmp_path), show_plots=False, scope="both")

    assert caplog.text.count("tested at different env steps") == 1
    assert sorted(result.test_episode_returns_RE.tolist()) == [[100, 203], [100, 205], [103, 201]]
    assert sorted(result.training_episode_returns_RE.tolist()) == [[100, 205], [103, 201]]
    assert [rew for _, rew in _read_rows(tmp_path)] == [101, 203]
    assert [rew for _, rew in _read_rows(tmp_path, "training")] == [101.5, 203]


def test_training_scope_needs_training_data_from_every_run(tmp_path: Path) -> None:
    _write_run(tmp_path / "seed_0", training_steps=(10, 20, 30))
    _write_run(tmp_path / "seed_1")

    with pytest.raises(ValueError, match="No training data"):
        load_and_eval_experiment(str(tmp_path), show_plots=False, scope="both")

    assert not _exported_files(tmp_path)


def test_runs_with_only_returns_or_only_steps_are_rejected(tmp_path: Path) -> None:
    _write_run(tmp_path / "returns" / "seed_0", test_steps=(), unlabelled_scope="test")
    with pytest.raises(ValueError, match="one env step per test return"):
        load_and_eval_experiment(str(tmp_path / "returns"), show_plots=False)

    writer = SummaryWriter(tmp_path / "steps" / "seed_0")
    writer.add_scalar("test/env_step", 10, 10)
    writer.close()
    with pytest.raises(RuntimeError, match="No test or train data"):
        load_and_eval_experiment(str(tmp_path / "steps"), show_plots=False)


@pytest.mark.parametrize("dtype", ["float16", "float32", "object"])
def test_numpy_types_of_other_loggers_are_exported(tmp_path: Path, dtype: str) -> None:
    for offset in (0, 600):
        _write_run(tmp_path / str(offset), test_steps=(0, 1), offset=offset)
    result = MultiRunExperimentResult.load_from_disk(str(tmp_path))
    result.test_env_steps_E = result.test_env_steps_E.astype("int64")
    result.test_episode_returns_RE = result.test_episode_returns_RE.astype(dtype)

    result.eval_results(show_plots=False, save_plots=False)

    assert _read_rows(tmp_path) == [(0, 300), (1, 301)]
    assert _read_rows(tmp_path, stat="rew_std") == [(0, 300), (1, 300)]


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("bad_scope", ["test", "training"])
def test_non_finite_returns_leave_files_intact(
    tmp_path: Path,
    value: float,
    bad_scope: str,
) -> None:
    _write_run(tmp_path / "seed_0", training_steps=(10, 20, 30))
    test_steps, training_steps = ((40,), ()) if bad_scope == "test" else ((), (40,))
    _write_run(tmp_path / "seed_0", test_steps, training_steps, offset=value)

    load_and_eval_experiment(str(tmp_path), show_plots=False, scope="both", max_env_step=25)
    assert _read_rows(tmp_path) == _read_rows(tmp_path, "training") == [(10, 10), (20, 20)]
    previous_export = _exported_files(tmp_path)

    with pytest.raises(ValueError, match=f"{bad_scope} returns .* not finite"):
        load_and_eval_experiment(str(tmp_path), show_plots=False, scope="both")

    assert _exported_files(tmp_path) == previous_export


def test_overflowing_statistics_keep_the_previous_json(tmp_path: Path) -> None:
    for seed in range(2):
        _write_run(tmp_path / f"seed_{seed}", offset=seed)
    result = MultiRunExperimentResult.load_from_disk(str(tmp_path))
    result.test_episode_returns_RE *= 1e200
    (tmp_path / "rliable_evaluation_test.json").write_text("previous export")

    with pytest.raises(ValueError, match="not JSON compliant"):
        result.eval_results(show_plots=False, save_plots=False)

    assert _exported_files(tmp_path) == {"rliable_evaluation_test.json": b"previous export"}
