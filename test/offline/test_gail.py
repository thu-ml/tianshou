import argparse
import os
import pickle
from collections.abc import Sequence

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Distribution, Independent, Normal
from torch.utils.tensorboard import SummaryWriter

from test.determinism_test import AlgorithmDeterminismTest
from test.offline.gather_pendulum_data import expert_file_name, gather_data
from tianshou.algorithm import GAIL, Algorithm
from tianshou.algorithm.imitation.gail import GailTrainingStats
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, Collector, CollectStats, ReplayBuffer, VectorReplayBuffer
from tianshou.env import DummyVectorEnv
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils import TensorboardLogger
from tianshou.utils.net.common import ActorCritic, Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic, ContinuousCritic
from tianshou.utils.space_info import SpaceInfo


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="Pendulum-v1")
    parser.add_argument("--reward_threshold", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--buffer_size", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--disc_lr", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epoch", type=int, default=5)
    parser.add_argument("--epoch_num_steps", type=int, default=150000)
    parser.add_argument("--collection_step_num_episodes", type=int, default=16)
    parser.add_argument("--update_step_num_repetitions", type=int, default=2)
    parser.add_argument("--disc_update_num", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--hidden_sizes", type=int, nargs="*", default=[64, 64])
    parser.add_argument("--num_training_envs", type=int, default=16)
    parser.add_argument("--num_test_envs", type=int, default=100)
    parser.add_argument("--logdir", type=str, default="log")
    parser.add_argument("--render", type=float, default=0.0)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    # ppo special
    parser.add_argument("--vf_coef", type=float, default=0.25)
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--eps_clip", type=float, default=0.2)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--return_scaling", type=int, default=1)
    parser.add_argument("--dual_clip", type=float, default=None)
    parser.add_argument("--value_clip", type=int, default=1)
    parser.add_argument("--advantage_normalization", type=int, default=1)
    parser.add_argument("--recompute_adv", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save_interval", type=int, default=4)
    parser.add_argument("--load_buffer_name", type=str, default=expert_file_name())
    return parser.parse_known_args()[0]


def _gaussian_dist(loc_scale: tuple[torch.Tensor, torch.Tensor]) -> Distribution:
    # replace DiagGuassian with Independent(Normal) which is equivalent
    # pass *logits to be consistent with policy.forward
    loc, scale = loc_scale
    return Independent(Normal(loc, scale), 1)


def _build_gail_setup(
    *,
    state_shape: int | Sequence[int],
    action_space: gym.spaces.Box,
    action_shape: int | Sequence[int],
    max_action: float,
    hidden_sizes: list[int],
    lr: float,
    disc_lr: float,
    device: str | torch.device,
    expert_buffer: ReplayBuffer,
    disc_update_num: int,
    **gail_kwargs: object,
) -> tuple[ProbabilisticActorPolicy, GAIL]:
    actor = ContinuousActorProbabilistic(
        preprocess_net=Net(state_shape=state_shape, hidden_sizes=hidden_sizes),
        action_shape=action_shape,
        max_action=max_action,
    ).to(device)
    critic = ContinuousCritic(
        preprocess_net=Net(state_shape=state_shape, hidden_sizes=hidden_sizes),
    ).to(device)
    actor_critic = ActorCritic(actor, critic)
    for m in actor_critic.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.orthogonal_(m.weight)
            torch.nn.init.zeros_(m.bias)
    disc_net = ContinuousCritic(
        preprocess_net=Net(
            state_shape=state_shape,
            action_shape=action_shape,
            hidden_sizes=hidden_sizes,
            activation=torch.nn.Tanh,
            concat=True,
        ),
    ).to(device)
    for m in disc_net.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            torch.nn.init.zeros_(m.bias)
    policy = ProbabilisticActorPolicy(
        actor=actor,
        dist_fn=_gaussian_dist,
        action_space=action_space,
    )
    algorithm = GAIL(
        policy=policy,
        critic=critic,
        optim=AdamOptimizerFactory(lr=lr),
        expert_buffer=expert_buffer,
        disc_net=disc_net,
        disc_optim=AdamOptimizerFactory(lr=disc_lr),
        disc_update_num=disc_update_num,
        **gail_kwargs,  # type: ignore[arg-type]
    )
    return policy, algorithm


def _make_rollout_buffer(
    num_steps: int,
    obs_dim: int,
    act_dim: int,
) -> ReplayBuffer:
    buffer = ReplayBuffer(num_steps)
    for step in range(num_steps):
        buffer.add(
            Batch(
                obs=np.full((1, obs_dim), float(step), dtype=np.float32),
                act=np.zeros((1, act_dim), dtype=np.float32),
                rew=np.array([1.0], dtype=np.float32),
                terminated=np.array([step == num_steps - 1]),
                truncated=np.array([False]),
                obs_next=np.full((1, obs_dim), float(step + 1), dtype=np.float32),
            ),
            buffer_ids=[0],
        )
    return buffer


def test_gail(args: argparse.Namespace = get_args(), enable_assertions: bool = True) -> None:
    if os.path.exists(args.load_buffer_name) and os.path.isfile(args.load_buffer_name):
        if args.load_buffer_name.endswith(".hdf5"):
            buffer = VectorReplayBuffer.load_hdf5(args.load_buffer_name)
        else:
            with open(args.load_buffer_name, "rb") as f:
                buffer = pickle.load(f)
    else:
        buffer = gather_data()
    env = gym.make(args.task)
    if args.reward_threshold is None:
        default_reward_threshold = {"Pendulum-v0": -1100, "Pendulum-v1": -1100}
        args.reward_threshold = default_reward_threshold.get(
            args.task,
            env.spec.reward_threshold if env.spec else None,
        )
    space_info = SpaceInfo.from_env(env)
    args.state_shape = space_info.observation_info.obs_shape
    args.action_shape = space_info.action_info.action_shape
    args.max_action = space_info.action_info.max_action
    training_envs = DummyVectorEnv(
        [lambda: gym.make(args.task) for _ in range(args.num_training_envs)]
    )
    test_envs = DummyVectorEnv([lambda: gym.make(args.task) for _ in range(args.num_test_envs)])
    # seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    training_envs.seed(args.seed)
    test_envs.seed(args.seed)
    assert isinstance(env.action_space, gym.spaces.Box)
    policy, algorithm = _build_gail_setup(
        state_shape=args.state_shape,
        action_space=env.action_space,
        action_shape=args.action_shape,
        max_action=args.max_action,
        hidden_sizes=args.hidden_sizes,
        lr=args.lr,
        disc_lr=args.disc_lr,
        device=args.device,
        expert_buffer=buffer,
        disc_update_num=args.disc_update_num,
        gamma=args.gamma,
        max_grad_norm=args.max_grad_norm,
        eps_clip=args.eps_clip,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        return_scaling=args.return_scaling,
        advantage_normalization=args.advantage_normalization,
        recompute_advantage=args.recompute_adv,
        dual_clip=args.dual_clip,
        value_clip=args.value_clip,
        gae_lambda=args.gae_lambda,
    )
    # collector
    training_collector = Collector[CollectStats](
        algorithm,
        training_envs,
        VectorReplayBuffer(args.buffer_size, len(training_envs)),
    )
    test_collector = Collector[CollectStats](algorithm, test_envs)
    # log
    log_path = os.path.join(args.logdir, args.task, "gail")
    writer = SummaryWriter(log_path)
    logger = TensorboardLogger(writer, save_interval=args.save_interval)

    def save_best_fn(policy: Algorithm) -> None:
        torch.save(policy.state_dict(), os.path.join(log_path, "policy.pth"))

    def stop_fn(mean_rewards: float) -> bool:
        return mean_rewards >= args.reward_threshold

    def save_checkpoint_fn(epoch: int, env_step: int, gradient_step: int) -> str:
        # see also: https://pytorch.org/tutorials/beginner/saving_loading_models.html
        ckpt_path = os.path.join(log_path, "checkpoint.pth")
        # Example: saving by epoch num
        # ckpt_path = os.path.join(log_path, f"checkpoint_{epoch}.pth")
        torch.save(
            algorithm.state_dict(),
            ckpt_path,
        )
        return ckpt_path

    if args.resume:
        # load from existing checkpoint
        print(f"Loading agent under {log_path}")
        ckpt_path = os.path.join(log_path, "checkpoint.pth")
        if os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location=args.device)
            algorithm.load_state_dict(checkpoint)
            print("Successfully restore policy and optim.")
        else:
            print("Fail to restore policy and optim.")

    # trainer
    result = algorithm.run_training(
        OnPolicyTrainerParams(
            training_collector=training_collector,
            test_collector=test_collector,
            max_epochs=args.epoch,
            epoch_num_steps=args.epoch_num_steps,
            update_step_num_repetitions=args.update_step_num_repetitions,
            test_step_num_episodes=args.num_test_envs,
            batch_size=args.batch_size,
            collection_step_num_episodes=args.collection_step_num_episodes,
            collection_step_num_env_steps=None,
            stop_fn=stop_fn,
            save_best_fn=save_best_fn,
            logger=logger,
            resume_from_log=args.resume,
            save_checkpoint_fn=save_checkpoint_fn,
            test_in_training=True,
        )
    )

    if enable_assertions:
        assert stop_fn(result.best_reward)


def test_gail_determinism() -> None:
    main_fn = lambda args: test_gail(args, enable_assertions=False)
    AlgorithmDeterminismTest("offline_gail", main_fn, get_args(), is_offline=True).run()


def _make_small_expert_buffer(expert_rows: int = 10) -> ReplayBuffer:
    obs_dim, act_dim = 3, 1
    expert_buffer = ReplayBuffer(expert_rows)
    for row in range(expert_rows):
        expert_buffer.add(
            Batch(
                obs=np.full((1, obs_dim), float(row), dtype=np.float32),
                act=np.zeros((1, act_dim), dtype=np.float32),
                rew=np.array([1.0], dtype=np.float32),
                terminated=np.array([True]),
                truncated=np.array([False]),
                obs_next=np.full((1, obs_dim), float(row + 1), dtype=np.float32),
            ),
            buffer_ids=[0],
        )
    return expert_buffer


@pytest.mark.parametrize("disc_update_num", [0, -2])
def test_gail_invalid_disc_update_num(disc_update_num: int) -> None:
    with pytest.raises(ValueError, match="disc_update_num"):
        _build_gail_setup(
            state_shape=3,
            action_space=gym.spaces.Box(low=-2.0, high=2.0, shape=(1,)),
            action_shape=1,
            max_action=2.0,
            hidden_sizes=[8],
            lr=1e-3,
            disc_lr=1e-3,
            device="cpu",
            expert_buffer=_make_small_expert_buffer(),
            disc_update_num=disc_update_num,
        )


@pytest.mark.parametrize(
    ("rollout_steps", "expected_disc_steps", "expected_expert_rows"),
    [
        (3, 3, 3),
        (1, 1, 1),
        (8, 4, 8),
    ],
)
def test_gail_update_with_small_batch(
    monkeypatch: pytest.MonkeyPatch,
    rollout_steps: int,
    expected_disc_steps: int,
    expected_expert_rows: int,
) -> None:
    torch.manual_seed(0)
    _, gail = _build_gail_setup(
        state_shape=3,
        action_space=gym.spaces.Box(low=-2.0, high=2.0, shape=(1,)),
        action_shape=1,
        max_action=2.0,
        hidden_sizes=[8],
        lr=1e-3,
        disc_lr=1e-3,
        device="cpu",
        expert_buffer=_make_small_expert_buffer(expert_rows=10),
        disc_update_num=4,
    )

    sampled_expert_rows = 0
    orig_sample = gail.expert_buffer.sample

    def _counting_sample(batch_size: int | None = None) -> tuple[object, np.ndarray]:
        nonlocal sampled_expert_rows
        batch, indices = orig_sample(batch_size)
        sampled_expert_rows += len(batch)
        return batch, indices

    monkeypatch.setattr(gail.expert_buffer, "sample", _counting_sample)

    rollout_buffer = _make_rollout_buffer(rollout_steps, obs_dim=3, act_dim=1)
    with gail.policy.within_training_step():
        stats = gail.update(rollout_buffer, batch_size=None, repeat=1)

    assert isinstance(stats, GailTrainingStats)
    assert np.isfinite(stats.disc_loss.mean)
    assert np.isfinite(stats.loss.mean)

    disc_state = gail.disc_optim.state_dict()["state"]
    assert disc_state
    for param_state in disc_state.values():
        assert int(param_state["step"].item()) == expected_disc_steps
    assert sampled_expert_rows == expected_expert_rows
