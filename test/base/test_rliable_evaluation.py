from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from torch.utils.tensorboard import SummaryWriter

from tianshou.utils import TensorboardLogger


@pytest.mark.parametrize("budget,expected_count", [(0, 1), (20, 2), (19, 1), (None, 3)])
def test_load_results_through_environment_step_budget(
    tmp_path: Path,
    budget: int | None,
    expected_count: int,
) -> None:
    """Keep real rollout scores through the requested environment step."""
    pytest.importorskip("rliable")
    from tianshou.evaluation.rliable_evaluation import MultiRunExperimentResult

    steps = [0, 20, 40]
    returns = []
    for seed in (7, 11):
        run_returns = []
        with gym.make("CartPole-v1") as env, SummaryWriter(tmp_path / str(seed)) as writer:
            logger = TensorboardLogger(writer, training_interval=1)
            for step in steps:
                obs, _ = env.reset(seed=seed + step)
                episode_return = 0.0
                while True:
                    obs, reward, terminated, truncated, _ = env.step(int(obs[2] > 0))
                    episode_return += reward
                    if terminated or truncated:
                        break
                run_returns.append(episode_return)
                stats = {"returns_stat": dict.fromkeys(("mean", "max", "min"), episode_return)}
                stats["returns_stat"]["std"] = 0.0
                logger.log_test_data(stats, step)
                logger.log_training_data(stats, step)
        returns.append(run_returns)

    result = MultiRunExperimentResult.load_from_disk(str(tmp_path), max_env_step=budget)

    np.testing.assert_array_equal(result.test_env_steps_E, steps[:expected_count])
    np.testing.assert_array_equal(result.training_env_steps_E, steps[:expected_count])
    expected = sorted(tuple(run[:expected_count]) for run in returns)
    assert sorted(map(tuple, result.test_episode_returns_RE)) == expected
    assert sorted(map(tuple, result.training_episode_returns_RE)) == expected
