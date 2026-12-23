import json
from pathlib import Path

import pytest
from torch.utils.tensorboard import SummaryWriter

from tianshou.utils import TensorboardLogger
from tianshou.utils.logger.logger_base import DataScope

pytest.importorskip("rliable")

from tianshou.evaluation.rliable_evaluation import load_and_eval_experiment


def _write_offline_runs(exp_dir: Path, unlabelled_training_returns: bool = False) -> None:
    """Offline runs log test data only, unless training returns without a step axis are added."""
    for seed in range(2):
        writer = SummaryWriter(exp_dir / f"seed_{seed}")
        logger = TensorboardLogger(writer)
        for step in (10, 20, 30):
            returns = {"mean": float(step + seed), "std": 0.0, "max": 1.0, "min": 0.0}
            logger.log_test_data({"returns_stat": returns}, step)
        if unlabelled_training_returns:
            for step in (10, 20):
                for stat in ("mean", "std", "max", "min"):
                    writer.add_scalar(f"training/returns_stat/{stat}", 1.0, step)
        writer.close()


def test_evaluation_of_runs_without_training_data(tmp_path: Path) -> None:
    _write_offline_runs(tmp_path)

    result = load_and_eval_experiment(str(tmp_path), show_plots=False)

    rows = json.loads((tmp_path / "rliable_evaluation_test.json").read_bytes())
    assert [(r["env_step"], r["rew"]) for r in rows] == [(10, 10.5), (20, 20.5), (30, 30.5)]
    assert sorted(result.test_episode_returns_RE.tolist()) == [[10, 20, 30], [11, 21, 31]]
    assert result.training_episode_returns_RE.shape == (0, 0)
    with pytest.raises(ValueError, match="No training data"):
        result.eval_results(scope=DataScope.TRAINING, show_plots=False)


@pytest.mark.parametrize(
    ("unlabelled_training_returns", "error"),
    [(False, "No training data"), (True, "one env step per training return")],
)
def test_nothing_is_exported_if_a_requested_scope_is_unusable(
    tmp_path: Path,
    unlabelled_training_returns: bool,
    error: str,
) -> None:
    _write_offline_runs(tmp_path, unlabelled_training_returns)

    with pytest.raises(ValueError, match=error):
        load_and_eval_experiment(str(tmp_path), show_plots=False, scope="both")

    assert not [path for path in tmp_path.iterdir() if path.is_file()]
