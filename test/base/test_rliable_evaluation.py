import json
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from torch.utils.tensorboard import SummaryWriter

from tianshou.utils import TensorboardLogger
from tianshou.utils.logger.logger_base import DataScope


def _stats(score: int) -> dict[str, dict[str, int]]:
    return {"returns_stat": {"mean": score, "min": score, "max": score, "std": 0}}


@pytest.mark.parametrize("budget", [0, 19, 20, 80, None])
def test_load_through_budget(tmp_path: Path, budget: int | None) -> None:
    pytest.importorskip("rliable")
    from tianshou.evaluation.rliable_evaluation import MultiRunExperimentResult

    test, train = [0, 20, 40], [0, 19, 38, 57]
    for run in (0, 1):
        with SummaryWriter(tmp_path / str(run)) as writer:
            logger = TensorboardLogger(writer, training_interval=1)
            for step in test + ([80] if run else []):
                logger.log_test_data(_stats(1000 * run + step), step)
            for step in train + ([] if run else [80]):
                logger.log_training_data(_stats(1000 * run + 100 + step), step)

    result = MultiRunExperimentResult.load_from_disk(str(tmp_path), max_env_step=budget)

    for steps, offset, axis, scores in (
        (test, 0, result.test_env_steps_E, result.test_episode_returns_RE),
        (train, 100, result.training_env_steps_E, result.training_episode_returns_RE),
    ):
        kept = np.array([step for step in steps if budget is None or step <= budget])
        np.testing.assert_array_equal(axis, kept)
        first = kept + offset
        assert sorted(scores.tolist()) == [first.tolist(), (first + 1000).tolist()]


def test_scores_stay_within_each_run_budget(tmp_path: Path) -> None:
    pytest.importorskip("rliable")
    from tianshou.evaluation.rliable_evaluation import MultiRunExperimentResult

    for run, (test, train) in enumerate([(8, 9), (9, 8)]):
        with SummaryWriter(tmp_path / str(run)) as writer:
            logger = TensorboardLogger(writer, training_interval=1)
            logger.log_test_data(_stats(10 + run), 0)
            logger.log_test_data(_stats(20 + run), test)
            logger.log_training_data(_stats(30 + run), 0)
            logger.log_training_data(_stats(40 + run), train)

    result = MultiRunExperimentResult.load_from_disk(str(tmp_path), max_env_step=8)
    np.testing.assert_array_equal(result.test_env_steps_E, [0])
    np.testing.assert_array_equal(result.training_env_steps_E, [0])
    assert sorted(result.test_episode_returns_RE.tolist()) == [[10], [11]]
    assert sorted(result.training_episode_returns_RE.tolist()) == [[30], [31]]


def test_sparse_returns_use_their_own_event_step(tmp_path: Path) -> None:
    pytest.importorskip("rliable")
    from tianshou.evaluation.rliable_evaluation import MultiRunExperimentResult

    with SummaryWriter(tmp_path / "run") as writer:
        logger = TensorboardLogger(writer, training_interval=1)
        logger.log_test_data(_stats(10), 0)
        logger.log_training_data({"n_collected_steps": 1}, 1)
        logger.log_training_data(_stats(21), 2)

    before = MultiRunExperimentResult.load_from_disk(str(tmp_path), max_env_step=1)
    np.testing.assert_array_equal(before.training_env_steps_E, [])
    np.testing.assert_array_equal(before.training_episode_returns_RE, [[]])

    exact = MultiRunExperimentResult.load_from_disk(str(tmp_path), max_env_step=2)
    np.testing.assert_array_equal(exact.training_env_steps_E, [2])
    np.testing.assert_array_equal(exact.training_episode_returns_RE, [[21]])


def test_large_event_step_keeps_integer_precision(tmp_path: Path) -> None:
    pytest.importorskip("rliable")
    from tianshou.evaluation.rliable_evaluation import MultiRunExperimentResult

    with SummaryWriter(tmp_path / "run") as writer:
        logger = TensorboardLogger(writer, training_interval=1)
        logger.log_training_data(_stats(20), 0)
        logger.log_test_data(_stats(30), 0)
        logger.log_test_data(_stats(31), 16_777_217)

    below = MultiRunExperimentResult.load_from_disk(str(tmp_path), max_env_step=16_777_216)
    np.testing.assert_array_equal(below.test_env_steps_E, [0])
    np.testing.assert_array_equal(below.test_episode_returns_RE, [[30]])
    exact = MultiRunExperimentResult.load_from_disk(str(tmp_path), max_env_step=16_777_217)
    np.testing.assert_array_equal(exact.test_env_steps_E, [0, 16_777_217])
    np.testing.assert_array_equal(exact.test_episode_returns_RE, [[30, 31]])


def test_resumed_run_filters_every_event(tmp_path: Path) -> None:
    pytest.importorskip("rliable")
    from tianshou.evaluation.rliable_evaluation import MultiRunExperimentResult

    with SummaryWriter(tmp_path / "run") as writer:
        logger = TensorboardLogger(writer, training_interval=1)
        logger.log_training_data(_stats(80), 1)
        for score, step in enumerate([0, 1, 2, 3, 4, 3, 4, 5, 6, 7], start=10):
            writer.add_scalar("test/env_step", step, step)
            writer.add_scalar("test/returns_stat/mean", score, step)

    result = MultiRunExperimentResult.load_from_disk(str(tmp_path), max_env_step=3)
    np.testing.assert_array_equal(result.test_env_steps_E, [0, 1, 2, 3, 3])
    np.testing.assert_array_equal(result.test_episode_returns_RE, [[10, 11, 12, 13, 15]])


@pytest.mark.parametrize("scope", [DataScope.TEST, DataScope.TRAINING])
def test_budget_rejects_mismatched_step_labels(tmp_path: Path, scope: DataScope) -> None:
    pytest.importorskip("rliable")
    from tianshou.evaluation.rliable_evaluation import MultiRunExperimentResult

    for run in (0, 1):
        with SummaryWriter(tmp_path / str(run)) as writer:
            logger = TensorboardLogger(writer, training_interval=1)
            logger.log_test_data(_stats(10 + run), 0)
            logger.log_test_data(_stats(20 + run), 2 + run if scope == DataScope.TEST else 2)
            logger.log_training_data(_stats(30 + run), 0)
            logger.log_training_data(
                _stats(40 + run), 2 + run if scope == DataScope.TRAINING else 2
            )

    with pytest.raises(ValueError, match=str(scope)):
        MultiRunExperimentResult.load_from_disk(str(tmp_path), max_env_step=3)
    result = MultiRunExperimentResult.load_from_disk(str(tmp_path))
    assert sorted(result.test_episode_returns_RE.tolist()) == [[10, 20], [11, 21]]
    assert sorted(result.training_episode_returns_RE.tolist()) == [[30, 40], [31, 41]]


def test_empty_scope_preserves_both_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("rliable")
    from rliable import library

    from tianshou.evaluation.rliable_evaluation import load_and_eval_experiment

    with SummaryWriter(tmp_path / "run") as writer:
        logger = TensorboardLogger(writer, training_interval=1)
        logger.log_test_data(_stats(10), 0)
        logger.log_test_data(_stats(20), 1)
        logger.log_training_data(_stats(31), 1)

    monkeypatch.setattr(
        library,
        "get_interval_estimates",
        partial(
            library.get_interval_estimates,
            reps=12,
        ),
    )
    monkeypatch.setattr(
        library,
        "create_performance_profile",
        partial(
            library.create_performance_profile,
            reps=12,
        ),
    )
    test_path = tmp_path / "rliable_evaluation_test.json"
    train_path = tmp_path / "rliable_evaluation_training.json"
    try:
        load_and_eval_experiment(str(tmp_path), scope="both", show_plots=False, save_plots=False)
        before = (test_path.read_bytes(), train_path.read_bytes())

        with pytest.raises(ValueError):
            load_and_eval_experiment(
                str(tmp_path),
                scope="both",
                max_env_step=0,
                show_plots=False,
                save_plots=False,
            )
        assert (test_path.read_bytes(), train_path.read_bytes()) == before

        load_and_eval_experiment(
            str(tmp_path),
            scope=DataScope.TEST,
            max_env_step=0,
            show_plots=False,
            save_plots=False,
        )
        assert [(row["env_step"], row["rew"]) for row in json.loads(test_path.read_bytes())] == [
            (0, 10),
        ]
        assert train_path.read_bytes() == before[1]
    finally:
        plt.close("all")
