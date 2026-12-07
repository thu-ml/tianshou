"""Run with pytest -m convergence to train from scratch on real EnvPool rollouts."""

from contextlib import closing
from functools import partial

import numpy as np
import pytest
import torch

from tianshou.data import Collector, ReplayBuffer
from tianshou.policy import PPOPolicy
from tianshou.trainer import OnpolicyTrainer
from tianshou.utils.net import MLP


def mean_return(policy, env):
    # Start new episodes so no score spans two versions of the policy.
    stats = Collector(policy.eval(), env).collect(n_episode=100, exact=True)
    assert stats.n_collected_episodes == 100
    np.testing.assert_array_equal(np.ravel(stats.returns), stats.lens)  # One reward per step.
    return float(np.mean(stats.returns))


@pytest.mark.convergence
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ppo_solves_cartpole(seed):
    import envpool

    np.random.seed(seed)
    torch.manual_seed(seed)
    policy = PPOPolicy(
        MLP(4, 2), MLP(4, 1), batch_size=128, repeat=4, max_grad_norm=0.5, reward_normalization=True
    )
    pool = partial(envpool.make, "CartPole-v1", env_type="gym", num_threads=1)
    with (
        closing(pool(num_envs=16, batch_size=8, seed=16 * seed)) as train_env,
        closing(pool(num_envs=100, seed=1000 + 100 * seed)) as eval_env,
    ):
        trainer = OnpolicyTrainer(
            Collector(policy, train_env, ReplayBuffer(2048)), step_per_collect=1024
        )
        threshold = eval_env.spec.reward_threshold
        before = mean_return(policy, eval_env)
        assert before < threshold

        steps = 0
        for rounds in (40, 10):
            policy.train()
            steps += trainer.run(rounds).steps
            score = mean_return(policy, eval_env)
            print(f"{seed=} {steps=} {before=:.2f} {score=:.2f}")
            assert score >= threshold
