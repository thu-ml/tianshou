import argparse
import os
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook
from torch.utils.tensorboard import SummaryWriter

from examples.atari import atari_ppo
from test.determinism_test import AlgorithmDeterminismTest
from tianshou.algorithm import PPO
from tianshou.algorithm.algorithm_base import Algorithm
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Collector, CollectStats, VectorReplayBuffer
from tianshou.env import DummyVectorEnv
from tianshou.env.atari.atari_wrapper import FrameStack, ScaledFloatFrame
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils import TensorboardLogger
from tianshou.utils.net.common import (
    ActionReprNet,
    ActionReprNetDataParallelWrapper,
    ActorCritic,
    DataParallelNet,
    Net,
)
from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic
from tianshou.utils.space_info import SpaceInfo


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="CartPole-v1")
    parser.add_argument("--reward_threshold", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1626)
    parser.add_argument("--buffer_size", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epoch", type=int, default=10)
    parser.add_argument("--epoch_num_steps", type=int, default=50000)
    parser.add_argument("--collection_step_num_env_steps", type=int, default=2000)
    parser.add_argument("--update_step_num_repetitions", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden_sizes", type=int, nargs="*", default=[64, 64])
    parser.add_argument("--num_training_envs", type=int, default=20)
    parser.add_argument("--num_test_envs", type=int, default=100)
    parser.add_argument("--logdir", type=str, default="log")
    parser.add_argument("--render", type=float, default=0.0)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    # ppo special
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--eps_clip", type=float, default=0.2)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--return_scaling", type=int, default=0)
    parser.add_argument("--advantage_normalization", type=int, default=0)
    parser.add_argument("--recompute_adv", type=int, default=0)
    parser.add_argument("--dual_clip", type=float, default=None)
    parser.add_argument("--value_clip", type=int, default=0)
    return parser.parse_known_args()[0]


def test_ppo(args: argparse.Namespace = get_args(), enable_assertions: bool = True) -> None:
    env = gym.make(args.task)
    space_info = SpaceInfo.from_env(env)
    args.state_shape = space_info.observation_info.obs_shape
    args.action_shape = space_info.action_info.action_shape
    if args.reward_threshold is None:
        default_reward_threshold = {"CartPole-v1": 195}
        args.reward_threshold = default_reward_threshold.get(
            args.task,
            env.spec.reward_threshold if env.spec else None,
        )
    # training_envs = gym.make(args.task)
    # you can also use tianshou.env.SubprocVectorEnv
    training_envs = DummyVectorEnv(
        [lambda: gym.make(args.task) for _ in range(args.num_training_envs)]
    )
    # test_envs = gym.make(args.task)
    test_envs = DummyVectorEnv([lambda: gym.make(args.task) for _ in range(args.num_test_envs)])
    # seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    training_envs.seed(args.seed)
    test_envs.seed(args.seed)
    # model
    net = Net(state_shape=args.state_shape, hidden_sizes=args.hidden_sizes)
    critic: DiscreteCritic | DataParallelNet
    actor: ActionReprNet
    if torch.cuda.is_available():
        actor = ActionReprNetDataParallelWrapper(
            DiscreteActor(preprocess_net=net, action_shape=args.action_shape).to(args.device)
        )
        critic = DataParallelNet(DiscreteCritic(preprocess_net=net).to(args.device))
    else:
        actor = DiscreteActor(preprocess_net=net, action_shape=args.action_shape).to(args.device)
        critic = DiscreteCritic(preprocess_net=net).to(args.device)
    actor_critic = ActorCritic(actor, critic)
    # orthogonal initialization
    for m in actor_critic.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.orthogonal_(m.weight)
            torch.nn.init.zeros_(m.bias)
    optim = AdamOptimizerFactory(lr=args.lr)
    dist = torch.distributions.Categorical
    policy = DiscreteActorPolicy(
        actor=actor,
        dist_fn=dist,
        action_space=env.action_space,
        deterministic_eval=True,
    )
    algorithm: PPO = PPO(
        policy=policy,
        critic=critic,
        optim=optim,
        gamma=args.gamma,
        max_grad_norm=args.max_grad_norm,
        eps_clip=args.eps_clip,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        gae_lambda=args.gae_lambda,
        return_scaling=args.return_scaling,
        dual_clip=args.dual_clip,
        value_clip=args.value_clip,
        advantage_normalization=args.advantage_normalization,
        recompute_advantage=args.recompute_adv,
    )
    # collector
    training_collector = Collector[CollectStats](
        algorithm,
        training_envs,
        VectorReplayBuffer(args.buffer_size, len(training_envs)),
    )
    test_collector = Collector[CollectStats](algorithm, test_envs)
    # log
    log_path = os.path.join(args.logdir, args.task, "ppo")
    writer = SummaryWriter(log_path)
    logger = TensorboardLogger(writer)

    def save_best_fn(policy: Algorithm) -> None:
        torch.save(policy.state_dict(), os.path.join(log_path, "policy.pth"))

    def stop_fn(mean_rewards: float) -> bool:
        return mean_rewards >= args.reward_threshold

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
            collection_step_num_env_steps=args.collection_step_num_env_steps,
            stop_fn=stop_fn,
            save_best_fn=save_best_fn,
            logger=logger,
            test_in_training=True,
        )
    )

    if enable_assertions:
        assert stop_fn(result.best_reward)


def test_ppo_determinism() -> None:
    main_fn = lambda args: test_ppo(args, enable_assertions=False)
    AlgorithmDeterminismTest("discrete_ppo", main_fn, get_args()).run()


@pytest.mark.parametrize("frames_stack", [1, 4])
@pytest.mark.parametrize("scale_obs", [False, True])
def test_atari_ppo_replay(
    frames_stack: int, scale_obs: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FrameEnv(gym.Env):
        spec = gym.envs.registration.EnvSpec("Frame-v0")
        action_space = gym.spaces.Discrete(2)
        observation_space = gym.spaces.Box(0, 255, (84, 84), dtype=np.uint8)

        def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:
            self.index = 0
            return np.zeros((84, 84), dtype=np.uint8), {}

        def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
            self.index += 1
            frame = np.full((84, 84), self.index, dtype=np.uint8)
            return frame, 1.0, self.index == 4, False, {}

    def make_envs(*args: Any, frame_stack: int, scale: bool) -> tuple:
        def make_env() -> FrameStack:
            env = FrameEnv()
            return FrameStack(ScaledFloatFrame(env) if scale else env, frame_stack)

        env = make_env()
        assert env.reset()[0].dtype == env.observation_space.dtype
        return env, DummyVectorEnv([make_env]), DummyVectorEnv([make_env])

    monkeypatch.setattr(atari_ppo, "make_atari_env", make_envs)
    replay_path = str(tmp_path / "rollout.hdf5")
    optimizer_step = Mock()
    with register_optimizer_step_post_hook(optimizer_step):
        atari_ppo.main(
            frames_stack=frames_stack,
            scale_obs=scale_obs,
            device="cpu",
            num_training_envs=1,
            num_test_envs=1,
            epoch=1,
            epoch_num_steps=2,
            collection_step_num_env_steps=2,
            update_step_num_repetitions=1,
            batch_size=2,
            hidden_size=8,
            buffer_size=4,
            persistence_base_dir=str(tmp_path),
            save_buffer_name=replay_path,
        )
    optimizer_step.assert_called()

    replay = VectorReplayBuffer.load_hdf5(replay_path)
    assert replay.obs.size == len(replay) * 84 * 84  # One stored frame per transition
    batch = replay[:]
    assert isinstance(batch.obs, np.ndarray) and isinstance(batch.obs_next, np.ndarray)
    assert batch.obs.shape == batch.obs_next.shape == (4, frames_stack, 84, 84)
    expected = np.arange(4)[-frames_stack:] / (255 if scale_obs else 1)
    np.testing.assert_allclose(batch.obs[-1, :, 0, 0], expected)
    np.testing.assert_array_equal(batch.obs_next[:-1], batch.obs[1:])
