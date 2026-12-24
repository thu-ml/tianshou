from pathlib import Path
from typing import Any, Literal
from unittest.mock import Mock

import numpy as np
import pytest
from tensorboard.backend.event_processing import event_accumulator
from torch.utils.tensorboard import SummaryWriter

from tianshou.utils import BaseLogger, TensorboardLogger, WandbLogger


def _log_after_restore(logger: BaseLogger, log_dir: Path) -> dict[str, list[int]]:
    """Log training and test data 10 and 100 env steps after the restored env step 1000.

    :return: the env steps at which the logger wrote training and test data.
    """
    for step in (1010, 1100):
        logger.log_training_data({"n_collected_steps": 10}, step=step)
        logger.log_test_data({"n_collected_episodes": 1}, step=step)
    logger.finalize()
    ea = event_accumulator.EventAccumulator(str(log_dir))
    ea.Reload()
    return {
        scope: [event.step for event in ea.scalars.Items(f"{scope}/env_step")]
        for scope in ("training", "test")
    }


class TestTensorBoardLogger:
    @staticmethod
    @pytest.mark.parametrize(
        "input_dict, expected_output",
        [
            ({"a": 1, "b": {"c": 2, "d": {"e": 3}}}, {"a": 1, "b/c": 2, "b/d/e": 3}),
            ({"a": {"b": {"c": 1}}}, {"a/b/c": 1}),
        ],
    )
    def test_flatten_dict_basic(
        input_dict: dict[str, int | dict[str, int | dict[str, int]]]
        | dict[str, dict[str, dict[str, int]]],
        expected_output: dict[str, int],
    ) -> None:
        logger = TensorboardLogger(SummaryWriter("log/logger"))
        result = logger.prepare_dict_for_logging(input_dict)
        assert result == expected_output

    @staticmethod
    @pytest.mark.parametrize(
        "input_dict, delimiter, expected_output",
        [
            ({"a": {"b": {"c": 1}}}, "|", {"a|b|c": 1}),
            ({"a": {"b": {"c": 1}}}, ".", {"a.b.c": 1}),
        ],
    )
    def test_flatten_dict_custom_delimiter(
        input_dict: dict[str, dict[str, dict[str, int]]],
        delimiter: Literal["|", "."],
        expected_output: dict[str, int],
    ) -> None:
        logger = TensorboardLogger(SummaryWriter("log/logger"))
        result = logger.prepare_dict_for_logging(input_dict, delimiter=delimiter)
        assert result == expected_output

    @staticmethod
    @pytest.mark.parametrize(
        "input_dict, exclude_arrays, expected_output",
        [
            (
                {"a": np.array([1, 2, 3]), "b": {"c": np.array([4, 5, 6])}},
                False,
                {"a": np.array([1, 2, 3]), "b/c": np.array([4, 5, 6])},
            ),
            ({"a": np.array([1, 2, 3]), "b": {"c": np.array([4, 5, 6])}}, True, {}),
        ],
    )
    def test_flatten_dict_exclude_arrays(
        input_dict: dict[str, np.ndarray | dict[str, np.ndarray]],
        exclude_arrays: bool,
        expected_output: dict[str, np.ndarray],
    ) -> None:
        logger = TensorboardLogger(SummaryWriter("log/logger"))
        result = logger.prepare_dict_for_logging(input_dict, exclude_arrays=exclude_arrays)
        assert result.keys() == expected_output.keys()
        for val1, val2 in zip(result.values(), expected_output.values(), strict=True):
            assert np.all(val1 == val2)

    @staticmethod
    @pytest.mark.parametrize(
        "input_dict, expected_output",
        [
            ({"a": (1,), "b": {"c": "2", "d": {"e": 3}}}, {"b/d/e": 3}),
        ],
    )
    def test_flatten_dict_invalid_values_filtered_out(
        input_dict: dict[str, tuple[Literal[1]] | dict[str, str | dict[str, int]]],
        expected_output: dict[str, int],
    ) -> None:
        logger = TensorboardLogger(SummaryWriter("log/logger"))
        result = logger.prepare_dict_for_logging(input_dict)
        assert result == expected_output

    @staticmethod
    def test_restore_data_continues_log_intervals(tmp_path: Path) -> None:
        def save_checkpoint_fn(epoch: int, env_step: int, update_step: int) -> str:
            return str(tmp_path / "checkpoint.pth")

        logger = TensorboardLogger(SummaryWriter(str(tmp_path)), save_interval=1)
        logger.save_data(3, 1000, 50, save_checkpoint_fn)
        logger.finalize()

        restored_logger = TensorboardLogger(
            SummaryWriter(str(tmp_path)), training_interval=100, test_interval=100
        )
        assert restored_logger.restore_data() == (3, 1000, 50)
        assert _log_after_restore(restored_logger, tmp_path) == {"training": [1100], "test": [1100]}

    @staticmethod
    def test_restore_logged_data_keeps_large_steps_exact(tmp_path: Path) -> None:
        """TensorBoard stores scalars as float32, which cannot represent these steps."""
        env_steps, update_steps = [100_000_001, 100_000_002], [2**24 + 1, 2**24 + 3]
        other_value = 100_000_000  # the float32 value of both env steps
        logger = TensorboardLogger(
            SummaryWriter(str(tmp_path)), training_interval=1, update_interval=1, save_interval=1
        )
        for epoch, (env_step, update_step) in enumerate(zip(env_steps, update_steps, strict=True)):
            logger.write("train/env_step", env_step, {"eps": 0.1})
            logger.log_training_data({"update_step": other_value}, env_step)
            logger.log_test_data({"reward": other_value}, env_step)
            logger.log_update_data({}, update_step)
            logger.save_data(epoch, env_step, update_step, lambda *_: "checkpoint.pth")
        logger.finalize()

        data: dict[str, Any] = TensorboardLogger.restore_logged_data(str(tmp_path))

        for scope in "train", "training", "test", "save":
            np.testing.assert_array_equal(
                data[scope]["env_step"], np.array(env_steps, float), strict=True
            )
        for restored in data["update"]["update_step"], data["save"]["gradient_step"]:
            np.testing.assert_array_equal(restored, np.array(update_steps, float), strict=True)
        for restored in data["training"]["update_step"], data["test"]["reward"]:
            assert restored.tolist() == [other_value] * 2

    @staticmethod
    def test_restore_logged_data_keeps_env_steps_logged_over_another_step(tmp_path: Path) -> None:
        logger = TensorboardLogger(SummaryWriter(str(tmp_path)))
        # the second env step has the same float32 value as its update step
        for update_step, env_step in (1, 1024), (99_999_998, 100_000_000):
            logger.write("test/update_step", update_step, {"env_step": env_step})
        logger.finalize()

        data: dict[str, Any] = TensorboardLogger.restore_logged_data(str(tmp_path))

        assert data["test"]["env_step"].tolist() == [1024, 100_000_000]


class TestWandbLogger:
    @staticmethod
    def test_restore_data_continues_log_intervals(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        wandb = pytest.importorskip("wandb")
        wandb_run = Mock()
        wandb_run.use_artifact.return_value.metadata = {
            "save/epoch": 3,
            "save/env_step": 1000,
            "save/gradient_step": 50,
            "checkpoint_path": str(tmp_path / "checkpoint.pth"),
        }
        monkeypatch.setattr(wandb, "run", None)
        monkeypatch.setattr(wandb, "init", Mock(return_value=wandb_run))

        restored_logger = WandbLogger(training_interval=100, test_interval=100)
        restored_logger.load(SummaryWriter(str(tmp_path)))
        assert restored_logger.restore_data() == (3, 1000, 50)
        assert _log_after_restore(restored_logger, tmp_path) == {"training": [1100], "test": [1100]}

    @staticmethod
    @pytest.mark.parametrize(
        ("sync_tensorboard", "disabled"), [(True, False), (False, False), (False, True)]
    )
    def test_existing_run_leaves_tensorboard_sync_to_caller(
        sync_tensorboard: bool,
        disabled: bool,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        request: pytest.FixtureRequest,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        wandb = pytest.importorskip("wandb")
        from wandb.integration import tensorboard as wandb_tensorboard

        if wandb.patched["tensorboard"]:
            pytest.skip("TensorBoard is already patched in this process")
        run = Mock(disabled=disabled)
        monkeypatch.setattr(wandb, "run", run)
        monkeypatch.setattr(wandb, "init", Mock())
        if sync_tensorboard:
            wandb_tensorboard.patch(save=False)
        request.addfinalizer(wandb_tensorboard.unpatch)

        loggers = [WandbLogger(), WandbLogger()]
        hint = "wandb.tensorboard.patch()"
        assert caplog.text.count(hint) == (0 if sync_tensorboard or disabled else 2)
        writer = SummaryWriter(str(tmp_path))
        for logger in loggers:
            logger.load(writer)
        writer.add_scalar("x", 1.0, 0)
        for logger in loggers:
            logger.finalize()

        wandb.init.assert_not_called()
        assert bool(wandb.patched["tensorboard"]) is sync_tensorboard
        assert [call.args[0] for call in run._tensorboard_callback.call_args_list] == (
            [str(tmp_path)] if sync_tensorboard else []
        )
