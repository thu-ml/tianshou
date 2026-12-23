from pathlib import Path

import numpy as np
import pytest
from torch.utils.tensorboard import SummaryWriter

from tianshou.utils import TensorboardLogger
from tianshou.utils.logger.logger_base import DataScope

pytest.importorskip("rliable")

from tianshou.evaluation.rliable_evaluation import load_and_eval_experiment


def test_evaluation_of_runs_without_training_data(tmp_path: Path) -> None:
    """Offline runs log test data only."""
    for seed in range(2):
        writer = SummaryWriter(tmp_path / f"seed_{seed}")
        logger = TensorboardLogger(writer)
        for step in (10, 20, 30):
            returns = {"mean": float(step + seed), "std": 0.0, "max": 1.0, "min": 0.0}
            logger.log_test_data({"returns_stat": returns}, step)
        writer.close()

    result = load_and_eval_experiment(str(tmp_path), show_plots=False)

    np.testing.assert_array_equal(result.test_env_steps_E, [10, 20, 30])
    assert result.test_episode_returns_RE.shape == (2, 3)
    assert (tmp_path / "rliable_evaluation_test.json").is_file()
    with pytest.raises(ValueError, match="No training data"):
        result.eval_results(scope=DataScope.TRAINING, show_plots=False)
