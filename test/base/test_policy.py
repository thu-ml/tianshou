from typing import Any
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Categorical, Distribution, Independent, Normal

from test.base.env import MoveToRightEnv
from tianshou.algorithm import PPO, RainbowDQN
from tianshou.algorithm.algorithm_base import (
    RandomActionPolicy,
    episode_mc_return_to_go,
)
from tianshou.algorithm.modelfree.c51 import C51Policy
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.modelfree.sac import SACPolicy
from tianshou.algorithm.multiagent.marl import MultiAgentPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, Collector, CollectStats, VectorReplayBuffer
from tianshou.env import DummyVectorEnv
from tianshou.exploration import GaussianNoise
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic, ContinuousCritic
from tianshou.utils.net.discrete import DiscreteActor, NoisyLinear
from tianshou.utils.torch_utils import policy_within_training_step

obs_shape = (5,)


def _to_hashable(x: np.ndarray | int) -> int | tuple[list]:
    return x if isinstance(x, int) else tuple(x.tolist())


def test_calculate_discounted_returns() -> None:
    assert np.all(
        episode_mc_return_to_go([1, 1, 1], 0.9) == np.array([0.9**2 + 0.9 + 1, 0.9 + 1, 1]),
    )
    rewards = np.array([1, 2, 3], dtype=np.float16)
    np.testing.assert_array_equal(episode_mc_return_to_go(rewards, 0.5), [2.75, 3.5, 3])


@pytest.fixture(params=["continuous", "discrete"])
def algorithm(request: pytest.FixtureRequest) -> PPO:
    action_type = request.param
    action_space: gym.spaces.Box | gym.spaces.Discrete
    actor: DiscreteActor | ContinuousActorProbabilistic
    if action_type == "continuous":
        action_space = gym.spaces.Box(low=-1, high=1, shape=(3,))
        actor = ContinuousActorProbabilistic(
            preprocess_net=Net(
                state_shape=obs_shape,
                hidden_sizes=[64, 64],
                action_shape=action_space.shape,
            ),
            action_shape=action_space.shape,
        )

        def dist_fn(loc_scale: tuple[torch.Tensor, torch.Tensor]) -> Distribution:
            loc, scale = loc_scale
            return Independent(Normal(loc, scale), 1)

    elif action_type == "discrete":
        action_space = gym.spaces.Discrete(3)
        actor = DiscreteActor(
            preprocess_net=Net(
                state_shape=obs_shape,
                hidden_sizes=[64, 64],
                action_shape=action_space.n,
            ),
            action_shape=action_space.n,
        )
        dist_fn = Categorical
    else:
        raise ValueError(f"Unknown action type: {action_type}")

    critic = ContinuousCritic(
        preprocess_net=Net(state_shape=obs_shape, hidden_sizes=[64, 64]),
    )

    optim = AdamOptimizerFactory(lr=1e-3)

    algorithm: PPO
    policy = ProbabilisticActorPolicy(
        actor=actor,
        dist_fn=dist_fn,
        action_space=action_space,
        action_scaling=False,
    )
    algorithm = PPO(
        policy=policy,
        critic=critic,
        optim=optim,
    )
    algorithm.eval()
    return algorithm


class TestPolicyBasics:
    def test_get_action(self, algorithm: PPO) -> None:
        policy = algorithm.policy
        policy.is_within_training_step = False
        sample_obs = torch.randn(obs_shape)
        policy.deterministic_eval = False
        actions = [policy.compute_action(sample_obs) for _ in range(10)]
        assert all(policy.action_space.contains(a) for a in actions)

        # check that the actions are different in non-deterministic mode
        assert len(set(map(_to_hashable, actions))) > 1

        policy.deterministic_eval = True
        actions = [policy.compute_action(sample_obs) for _ in range(10)]
        # check that the actions are the same in deterministic mode
        assert len(set(map(_to_hashable, actions))) == 1

    @staticmethod
    def test_random_policy_discrete_actions() -> None:
        action_space = gym.spaces.Discrete(3)
        policy = RandomActionPolicy(action_space=action_space)

        # forward of actor returns discrete probabilities, in compliance with the overall discrete actor
        action_probs = policy.actor(np.zeros((10, 2)))[0]
        assert np.allclose(action_probs, 1 / 3 * np.ones((10, 3)))

        actions = []
        for _ in range(10):
            action = policy.compute_action(np.array([0]))
            assert action_space.contains(action)
            actions.append(action)

        # not all actions are the same
        assert len(set(actions)) > 1

        # test batched forward
        action_batch = policy(Batch(obs=np.zeros((10, 2))))
        assert action_batch.act.shape == (10,)
        assert len(set(action_batch.act.tolist())) > 1

    @staticmethod
    def test_random_policy_continuous_actions() -> None:
        action_space = gym.spaces.Box(low=-1, high=1, shape=(3,))
        policy = RandomActionPolicy(action_space=action_space)

        actions = []
        for _ in range(10):
            action = policy.compute_action(np.array([0]))
            assert action_space.contains(action)
            actions.append(action)

        # not all actions are the same
        assert len(set(map(_to_hashable, actions))) > 1

        # test batched forward
        action_batch = policy(Batch(obs=np.zeros((10, 2))))
        assert action_batch.act.shape == (10, 3)
        assert len(set(map(_to_hashable, action_batch.act))) > 1


@pytest.mark.parametrize("action_scaling", [True, False])
@pytest.mark.parametrize(("noise", "scaled"), [(-1.5, -2.0), (0.5, 1.75), (1.5, 3.0)])
def test_sac_maps_noisy_actions(action_scaling: bool, noise: float, scaled: float) -> None:
    policy = SACPolicy(
        actor=torch.nn.Identity(),
        action_space=gym.spaces.Box(-2.0, 3.0, shape=(1,)),
        action_scaling=action_scaling,
        exploration_noise=GaussianNoise(mu=noise, sigma=0),
    )
    noisy = policy.add_exploration_noise(np.zeros((1, 1), dtype=np.float32), Batch())
    np.testing.assert_array_equal(policy.map_action(noisy), [[scaled if action_scaling else noise]])


class _NoisyCategoricalNet(torch.nn.Module):
    """Ignores the observation; only the noise of its NoisyLinear layer can prefer an action."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = NoisyLinear(1, 2 * 3, noisy_std=1.0)
        with torch.no_grad():
            self.layer.mu_W.zero_()
            self.layer.mu_bias.zero_()

    def forward(self, obs: np.ndarray, state: Any = None, info: Any = None) -> tuple[Any, Any]:
        logits = self.layer(torch.ones(len(obs), 1)).view(-1, 2, 3)
        return logits.softmax(-1), state


def test_rainbow_collects_training_data_with_noisy_layers() -> None:
    torch.manual_seed(0)
    model = _NoisyCategoricalNet()
    policy = C51Policy(model=model, action_space=gym.spaces.Discrete(2), num_atoms=3)
    RainbowDQN(policy=policy, optim=AdamOptimizerFactory(lr=0))
    envs = DummyVectorEnv([lambda: MoveToRightEnv(size=100)])
    collector = Collector[CollectStats](policy, envs, VectorReplayBuffer(100, 1))

    def collect_actions(within_training_step: bool) -> set[int]:
        collector.reset()
        with policy_within_training_step(policy, enabled=within_training_step):
            for _ in range(20):
                RainbowDQN._sample_noise(model)
                collector.collect(n_step=1)
        return set(collector.buffer.act[: len(collector.buffer)].tolist())

    # The mean weights are zero, so the greedy action is always 0 without noise.
    assert collect_actions(within_training_step=False) == {0}
    assert collect_actions(within_training_step=True) == {0, 1}
    assert model.layer.training


@pytest.mark.parametrize("has_next_observation", [False, True])
def test_multiagent_policy_inference_without_action_mask(
    algorithm: PPO, has_next_observation: bool
) -> None:
    policy = MultiAgentPolicy({"agent_0": algorithm.policy, "agent_1": algorithm.policy})
    policy.eval()
    algorithm.policy.deterministic_eval = True
    observations = np.arange(3 * np.prod(obs_shape), dtype=np.float32).reshape(3, *obs_shape)
    batch = Batch(
        obs=Batch(agent_id=np.array(["agent_0", "agent_1", "agent_0"]), obs=observations),
        info=Batch(),
    )
    if has_next_observation:
        batch.obs_next = Batch(obs=observations + observations.size)
    original = Batch(batch, copy=True)

    with patch.object(algorithm.policy, "forward", wraps=algorithm.policy.forward) as forward:
        result = policy(batch)

    expected = algorithm.policy(Batch(obs=observations, info=Batch())).act
    torch.testing.assert_close(result.act, expected)
    assert set(result.out.get_keys()) == {"agent_0", "agent_1"}
    assert batch == original
    for call, rows in zip(forward.call_args_list, ([0, 2], [1]), strict=True):
        agent_batch = call.kwargs["batch"]
        np.testing.assert_array_equal(agent_batch.obs, observations[rows])
        if has_next_observation:
            np.testing.assert_array_equal(agent_batch.obs_next, original.obs_next.obs[rows])
        else:
            assert "obs_next" not in agent_batch
