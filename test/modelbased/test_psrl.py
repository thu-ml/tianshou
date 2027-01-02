import argparse
import os

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from tianshou.algorithm import PSRL
from tianshou.algorithm.modelbased.psrl import PSRLModel, PSRLPolicy
from tianshou.data import Batch, Collector, CollectStats, ReplayBuffer, VectorReplayBuffer
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils import LazyLogger, TensorboardLogger, WandbLogger
from tianshou.utils.torch_utils import policy_within_training_step

try:
    import envpool
except ImportError:
    envpool = None


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="NChain-v0")
    parser.add_argument("--reward_threshold", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--buffer_size", type=int, default=50000)
    parser.add_argument("--epoch", type=int, default=5)
    parser.add_argument("--epoch_num_steps", type=int, default=1000)
    parser.add_argument("--collection_step_num_episodes", type=int, default=1)
    parser.add_argument("--num_training_envs", type=int, default=1)
    parser.add_argument("--num_test_envs", type=int, default=10)
    parser.add_argument("--logdir", type=str, default="log")
    parser.add_argument("--render", type=float, default=0.0)
    parser.add_argument("--rew_mean_prior", type=float, default=0.0)
    parser.add_argument("--rew_std_prior", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--eps", type=float, default=0.01)
    parser.add_argument("--add_done_loop", action="store_true", default=False)
    parser.add_argument(
        "--logger",
        type=str,
        default="none",  # TODO: Change to "wandb" once wandb supports Gym >=0.26.0
        choices=["wandb", "tensorboard", "none"],
    )
    return parser.parse_known_args()[0]


@pytest.mark.skipif(
    envpool is None,
    reason="EnvPool is not installed. If on linux, please install it (e.g. as poetry extra)",
)
def test_psrl(args: argparse.Namespace = get_args()) -> None:
    training_envs = env = envpool.make_gymnasium(
        args.task, num_envs=args.num_training_envs, seed=args.seed
    )
    test_envs = envpool.make_gymnasium(args.task, num_envs=args.num_test_envs, seed=args.seed)
    if args.reward_threshold is None:
        default_reward_threshold = {"NChain-v0": 3400}
        args.reward_threshold = default_reward_threshold.get(args.task, env.spec.reward_threshold)
    print("reward threshold:", args.reward_threshold)
    args.state_shape = env.observation_space.shape or env.observation_space.n
    args.action_shape = env.action_space.shape or env.action_space.n

    # seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # model
    n_action = args.action_shape
    n_state = args.state_shape
    trans_count_prior = np.ones((n_state, n_action, n_state))
    rew_mean_prior = np.full((n_state, n_action), args.rew_mean_prior)
    rew_std_prior = np.full((n_state, n_action), args.rew_std_prior)
    policy = PSRLPolicy(
        trans_count_prior=trans_count_prior,
        rew_mean_prior=rew_mean_prior,
        rew_std_prior=rew_std_prior,
        action_space=env.action_space,
        discount_factor=args.gamma,
        epsilon=args.eps,
    )
    algorithm: PSRL = PSRL(
        policy=policy,
        add_done_loop=args.add_done_loop,
    )

    # collector
    training_collector = Collector[CollectStats](
        algorithm,
        training_envs,
        VectorReplayBuffer(args.buffer_size, len(training_envs)),
        exploration_noise=True,
    )
    training_collector.reset()
    test_collector = Collector[CollectStats](algorithm, test_envs)
    test_collector.reset()

    # Logger
    log_path = os.path.join(args.logdir, args.task, "psrl")
    writer = SummaryWriter(log_path)
    writer.add_text("args", str(args))
    logger: WandbLogger | TensorboardLogger | LazyLogger
    if args.logger == "wandb":
        logger = WandbLogger(save_interval=1, project="psrl", name="wandb_test", config=args)
        logger.load(writer)
    elif args.logger == "tensorboard":
        logger = TensorboardLogger(writer)
    else:
        logger = LazyLogger()

    def stop_fn(mean_rewards: float) -> bool:
        return mean_rewards >= args.reward_threshold

    training_collector.collect(n_step=args.buffer_size, random=True)

    # train
    result = algorithm.run_training(
        OnPolicyTrainerParams(
            training_collector=training_collector,
            test_collector=test_collector,
            max_epochs=args.epoch,
            epoch_num_steps=args.epoch_num_steps,
            update_step_num_repetitions=1,
            test_step_num_episodes=args.num_test_envs,
            batch_size=0,
            collection_step_num_episodes=args.collection_step_num_episodes,
            collection_step_num_env_steps=None,
            stop_fn=stop_fn,
            logger=logger,
            test_in_training=False,
        )
    )
    assert result.best_reward >= args.reward_threshold


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.float16, np.int64])
def test_psrl_transition_prior_is_unchanged(dtype: type) -> None:
    """Training one policy must leave the transition prior available for another run."""
    # A float16 counter would round 2048 + 1 back to 2048.
    prior: np.ndarray = np.array([[[1, 2048]], [[3, 4]]], dtype=dtype)
    policy = PSRLPolicy(
        trans_count_prior=prior,
        rew_mean_prior=np.zeros((2, 1)),
        rew_std_prior=np.ones((2, 1)),
        action_space=gym.spaces.Discrete(1),
    )
    algorithm = PSRL(policy=policy)
    buffer = ReplayBuffer(1)
    buffer.add(Batch(obs=0, act=0, rew=1.0, obs_next=1, terminated=False, truncated=False))
    with policy_within_training_step(policy):
        algorithm.update(buffer, batch_size=None, repeat=1)

    np.testing.assert_array_equal(prior, [[[1, 2048]], [[3, 4]]])
    np.testing.assert_array_equal(policy.model.trans_count, [[[1, 2049]], [[3, 4]]])
    np.testing.assert_allclose(policy.model.sample_trans_prob().sum(axis=-1), 1.0, rtol=1e-6)


@pytest.mark.parametrize("epsilon", [0.0, 0.01])
def test_psrl_reward_posterior(epsilon: float) -> None:
    """A tried pair's posterior mean depends only on its rewards; an untried pair keeps its prior."""
    # One state and three actions. Actions 0 and 1 have different prior means and get the
    # same reward, whose square overflows float16. Their prior std of 2**-10 overflows
    # float16 when inverted and squared. Action 2 is never tried.
    reward = 256.0
    rew_count = np.array([[1.0, 1.0, 0.0]])
    posteriors = []
    for dtype in (np.float64, np.float16):
        model = PSRLModel(
            trans_count_prior=np.ones((1, 3, 1)),
            rew_mean_prior=np.array([[0.0, reward, 1.0]], dtype=dtype),
            rew_std_prior=np.array([[2**-10, 2**-10, 0.5]], dtype=dtype),
            gamma=0.9,
            epsilon=epsilon,
        )
        model.observe(
            trans_count=rew_count[..., None],
            rew_sum=reward * rew_count,
            rew_square_sum=reward**2 * rew_count,
            rew_count=rew_count,
        )
        assert model.rew_mean[0, 0] == model.rew_mean[0, 1] == reward
        assert model.rew_std[0, 0] == model.rew_std[0, 1]
        assert 0.0 < model.rew_std[0, 0] < 1.0
        assert model.rew_mean[0, 2] == 1.0
        assert model.rew_std[0, 2] == 0.5
        posteriors.append((model.rew_mean, model.rew_std))
        # A NaN reward made value iteration loop forever.
        model.solve_policy()
    float64_posterior, float16_posterior = posteriors
    np.testing.assert_array_equal(float64_posterior, float16_posterior)


@pytest.mark.parametrize(
    ("rewards", "mean"),
    [
        (np.array([255, 257], dtype=np.float16), 256),
        (np.array([99, 101], dtype=np.int8), 100),
        (np.array([9999, 10001], dtype=np.float32), 10000),
    ],
    ids=["float16", "int8", "float32"],
)
def test_psrl_update_squares_rewards_in_float64(rewards: np.ndarray, mean: float) -> None:
    """The batch update gives the same posterior for any reward dtype."""
    # Each pair has variance 1. In its own dtype, its squares overflow (float16), wrap around
    # (int8) or lose precision (float32).
    policy = PSRLPolicy(
        trans_count_prior=np.ones((1, 1, 1)),
        rew_mean_prior=np.zeros((1, 1)),
        rew_std_prior=np.ones((1, 1)),
        action_space=gym.spaces.Discrete(1),
    )
    algorithm = PSRL(policy=policy)
    index = np.zeros(len(rewards), dtype=int)
    flags = np.zeros(len(rewards), dtype=bool)
    # `from_data` keeps the reward dtype, unlike `add`.
    buffer = ReplayBuffer.from_data(
        obs=index,
        act=index,
        rew=rewards,
        terminated=flags,
        truncated=flags,
        done=flags,
        obs_next=index,
    )
    with policy_within_training_step(policy):
        algorithm.update(buffer, batch_size=None, repeat=1)
    assert policy.model.rew_mean.item() == mean
    assert policy.model.rew_std.item() == pytest.approx(1 / np.sqrt(3))


@pytest.mark.parametrize(
    ("terminated", "truncated"), [(False, False), (False, True), (True, False), (True, True)]
)
def test_psrl_done_loop_only_on_termination(terminated: bool, truncated: bool) -> None:
    """`add_done_loop` adds a self-loop only when the episode terminates."""
    policy = PSRLPolicy(
        trans_count_prior=np.ones((2, 2, 2)),
        rew_mean_prior=np.zeros((2, 2)),
        rew_std_prior=np.ones((2, 2)),
        action_space=gym.spaces.Discrete(2),
    )
    algorithm = PSRL(policy=policy, add_done_loop=True)
    # One transition from state 0 to state 1. `add` derives `done` from the two flags.
    buffer = ReplayBuffer(1)
    buffer.add(Batch(obs=0, act=0, rew=1.0, obs_next=1, terminated=terminated, truncated=truncated))
    with policy_within_training_step(policy):
        algorithm.update(buffer, batch_size=None, repeat=1)
    # Each action at state 1 gets one self-loop and one zero reward only on termination.
    added = int(terminated)
    np.testing.assert_array_equal(policy.model.trans_count[1, :, 1], 1 + added)
    np.testing.assert_array_equal(policy.model.rew_count[1], added)
