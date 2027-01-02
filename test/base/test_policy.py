from collections.abc import Callable
from typing import Any, Literal
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Categorical, Distribution, Independent, Normal

from test.base.env import MoveToRightEnv
from tianshou.algorithm import PPO
from tianshou.algorithm.algorithm_base import (
    Policy,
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


def test_rainbow_collects_training_data_with_noisy_layers() -> None:
    # Zero mean weights and a fixed noise draw: without noise the greedy action is 0, and only the
    # noise on the last output unit can make action 1 preferable.
    model = Net(state_shape=1, action_shape=2, num_atoms=3, softmax=True, linear_layer=NoisyLinear)
    (layer,) = (m for m in model.modules() if isinstance(m, NoisyLinear))
    with torch.no_grad():
        for tensor in (layer.mu_W, layer.mu_bias, layer.eps_p, layer.eps_q):
            tensor.zero_()
        layer.eps_q[-1] = 1.0
    policy = C51Policy(model=model, action_space=gym.spaces.Discrete(2), num_atoms=3)
    collector = Collector[CollectStats](
        policy, DummyVectorEnv([lambda: MoveToRightEnv(size=100)]), VectorReplayBuffer(100, 1)
    )
    collector.reset()

    collector.collect(n_step=1)  # evaluation: mean weights only
    with policy_within_training_step(policy):
        collector.collect(n_step=1)  # training: the noise prefers action 1
        with torch.no_grad():
            layer.eps_q[-1] = -1.0
        collector.collect(n_step=1)  # training: the noise prefers action 0
    assert collector.buffer[:].act.tolist() == [0, 1, 0]

    # Called directly in eval mode, the policy restores the NoisyLinear layer afterwards.
    policy.eval()
    with policy_within_training_step(policy):
        policy(Batch(obs=np.zeros((1, 1)), info=Batch()))
    assert not layer.training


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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_map_action_inverse_is_finite_at_the_bounds(dtype: type[np.floating]) -> None:
    # The second control is fixed: low == high
    space = gym.spaces.Box(np.array([-0.3, 0], dtype), np.array([1, 0], dtype), dtype=dtype)
    policy = SACPolicy(actor=torch.nn.Identity(), action_space=space)
    policy.action_bound_method = "tanh"
    act = np.array([space.low, space.high, [0.5, 0]], dtype)
    for legal_act in (act, act.astype(np.float64)):
        raw = policy.map_action_inverse(legal_act)
        assert np.isfinite(raw).all()
        sent = policy.map_action(raw)
        np.testing.assert_allclose(sent, act, atol=1e-6)
        assert all(space.contains(a) for a in sent)


@pytest.mark.parametrize(
    ("space", "action", "expected_raw"),
    [
        (gym.spaces.Box(2, 6, ()), 4, 0),
        (gym.spaces.Box(0, 1e-8, (1,)), 5e-9, 0),
        (gym.spaces.Box(3, 3, (1,)), 3, -1),
        (gym.spaces.Box(0, 49152, (1,), np.float16), 36864, 0.5),
    ],
)
def test_map_action_inverse_scaling_round_trip(
    space: gym.spaces.Box, action: float, expected_raw: float
) -> None:
    policy = SACPolicy(actor=torch.nn.Identity(), action_space=space)
    act = np.full((2, *space.shape), action, space.dtype)
    raw = policy.map_action_inverse(act)
    np.testing.assert_allclose(raw, expected_raw, atol=1e-6)
    sent = policy.map_action(raw)
    np.testing.assert_allclose(sent, act, rtol=1e-6)
    assert all(space.contains(a) for a in sent)


@pytest.mark.parametrize(
    ("space", "action_scaling", "act"),
    [
        (gym.spaces.Box(-2, 2, (1,)), False, np.array([1.75])),
        (gym.spaces.Box(-128, 127, (1,), np.int8), False, np.array([-128], np.int8)),
        (gym.spaces.Box(3, 3, (1,)), True, np.array([3.5])),
    ],
)
def test_map_action_inverse_without_tanh_inverse(
    space: gym.spaces.Box, action_scaling: bool, act: np.ndarray
) -> None:
    policy = SACPolicy(actor=torch.nn.Identity(), action_space=space, action_scaling=action_scaling)
    policy.action_bound_method = "tanh"
    with pytest.raises(ValueError, match="inverse of tanh"):
        policy.map_action_inverse(act)


def test_map_action_masks_overflow_of_masked_array() -> None:
    """The width of the first interval is infinite in float64."""
    high = np.array([1e308, 1])
    space = gym.spaces.Box(-high, high, dtype=np.float64)
    policy = SACPolicy(actor=torch.nn.Identity(), action_space=space)
    act = policy.map_action(np.ma.array([[0.0, 1.0]]))
    for result in (act, policy.map_action_inverse(act)):
        np.testing.assert_array_equal(np.ma.getmaskarray(result), [[True, False]])
        # Also valid for an environment that ignores the mask
        np.testing.assert_array_equal(np.asarray(result), [[space.low[0], 1.0]], strict=True)


def test_map_action_inverse_preserves_numpy_mask() -> None:
    policy = SACPolicy(actor=torch.nn.Identity(), action_space=gym.spaces.Box(-1, 1, (3,)))
    policy.action_bound_method = "tanh"
    raw = policy.map_action_inverse(np.ma.masked_equal(np.array([[0, 0.5, 1]], np.float32), 0))
    np.testing.assert_array_equal(np.ma.getmaskarray(raw), [[True, False, False]])
    assert np.isfinite(np.ma.filled(raw, 0)).all()


class _MappingPolicy(RandomActionPolicy):
    """Uses the given function as `map_action` and `map_action_inverse`."""

    def __init__(
        self, action_space: gym.Space, mapping: Callable[[np.ndarray], np.ndarray]
    ) -> None:
        super().__init__(action_space)
        self.mapping = mapping

    def map_action(self, act: Any) -> np.ndarray:
        return self.mapping(act)

    map_action_inverse = map_action


class TestMultiAgentActionMapping:
    obs = Batch(agent_id=np.array(["B", "A"]), obs=np.zeros((2, 1)))

    @staticmethod
    def _create_agent(shape: tuple[int, ...] = (1,), action_scaling: bool = True) -> SACPolicy:
        return SACPolicy(
            actor=torch.nn.Identity(),
            action_space=gym.spaces.Box(-1, 9, shape, dtype=np.float64),
            action_scaling=action_scaling,
        )

    @pytest.mark.parametrize("inverse", [False, True])
    def test_manager_override_takes_precedence(self, inverse: bool) -> None:
        """Only the overridden direction is taken from the manager."""
        name = "map_action_inverse" if inverse else "map_action"
        override = {name: lambda _, act: act[:, ::-1]}
        agent = self._create_agent(shape=(2,))
        policy = type("ReversedControls", (MultiAgentPolicy,), override)({"A": agent, "B": agent})
        act = np.array([[0.25, 0.75], [0.5, 1.0]])
        mapped = policy._map_collected_actions(act, self.obs, inverse=inverse)
        np.testing.assert_array_equal(mapped, act[:, ::-1])
        other = policy._map_collected_actions(act, self.obs, inverse=not inverse)
        expected = agent.map_action(act) if inverse else agent.map_action_inverse(act)
        np.testing.assert_array_equal(other, expected)

    @pytest.mark.parametrize(
        ("action_scaling", "bound_method", "raw", "mapped", "inverse"),
        [(True, None, 0.0, 4.0, 0.0), (False, "clip", 3.0, 1.0, 1.0)],
    )
    def test_settings_of_the_manager_take_precedence(
        self,
        action_scaling: bool,
        bound_method: Literal["clip"] | None,
        raw: float,
        mapped: float,
        inverse: float,
    ) -> None:
        policy = MultiAgentPolicy(
            {"A": self._create_agent(), "B": self._create_agent(action_scaling=False)}
        )
        policy.action_scaling = action_scaling
        policy.action_bound_method = bound_method
        env_act = policy._map_collected_actions(np.full((2, 1), raw), self.obs, inverse=False)
        np.testing.assert_array_equal(env_act, [[mapped], [mapped]])
        raw_act = policy._map_collected_actions(env_act, self.obs, inverse=True)
        np.testing.assert_array_equal(raw_act, [[inverse], [inverse]])

    def test_nested_managers(self) -> None:
        team = MultiAgentPolicy(
            {"A": self._create_agent(), "B": self._create_agent(action_scaling=False)}
        )
        policy = MultiAgentPolicy({"team": team})
        obs = Batch(agent_id=np.array(["team", "team"]), obs=self.obs)
        raw = np.array([[3.0], [0.0]])
        mapped = policy._map_collected_actions(raw, obs, inverse=False)
        np.testing.assert_array_equal(mapped, [[3], [4]])
        np.testing.assert_array_equal(policy._map_collected_actions(mapped, obs, inverse=True), raw)

    def test_random_agent_keeps_its_samples(self) -> None:
        space = gym.spaces.Box(2, 4, (1,), dtype=np.float64)
        agent = RandomActionPolicy(space)
        expected = np.array([[3.0], [2.5]])
        mapped = MultiAgentPolicy({"A": agent, "B": agent})._map_collected_actions(
            expected.astype(np.float32), self.obs, inverse=False
        )
        np.testing.assert_array_equal(mapped, expected, strict=True)
        assert not np.shares_memory(agent.map_action(expected), expected)

    def test_mapping_preserves_numpy_mask(self) -> None:
        manager = MultiAgentPolicy(
            {"A": self._create_agent((2,)), "B": self._create_agent((2,), action_scaling=False)}
        )
        for dtype in (np.float32, np.float64):  # the first gives an object array
            raw = np.ma.array(
                np.full((2, 2), 0.5, dtype),
                mask=[[False, True], [True, False]],
                fill_value=0,
                hard_mask=True,
            )
            mapped = manager._map_collected_actions(raw, self.obs, inverse=False)
            assert [np.ma.filled(act).tolist() for act in mapped] == [[0.5, 0], [0, 6.5]]
            assert all(act.hardmask for act in mapped)

    @pytest.mark.parametrize(("fill_a", "fill_b"), [(1_000_000, 1_000_001), (0.0, -0.0)])
    def test_agents_keep_their_own_fill_value(self, fill_a: float, fill_b: float) -> None:
        space = gym.spaces.Box(0, 2_000_000, (2,))

        def create_agent(fill_value: float) -> Policy:
            return _MappingPolicy(
                space, lambda act: np.ma.array(act, mask=[[False, True]], fill_value=fill_value)
            )

        manager = MultiAgentPolicy({"A": create_agent(fill_a), "B": create_agent(fill_b)})
        act = np.zeros((2, 2), space.dtype)
        with np.printoptions(legacy="1.13"):  # prints both fill values as 1000000.0
            mapped = manager._map_collected_actions(act, self.obs, inverse=False)
        # `==` ignores the sign of zeros
        np.testing.assert_equal(
            [np.ma.filled(act).tolist() for act in mapped], [[0, fill_b], [0, fill_a]]
        )

    @pytest.mark.parametrize(("dtype", "fill_value"), [(np.float16, None), (np.longdouble, 1e20)])
    def test_default_fill_value(self, dtype: type[np.floating], fill_value: float | None) -> None:
        """The default 1e20 is too large for float16, and equal to an explicit 1e20."""
        space = gym.spaces.Box(0, 1, (1,), dtype)
        agent_a = _MappingPolicy(space, np.ma.asarray)
        agent_b = _MappingPolicy(space, lambda act: np.ma.array(act, fill_value=fill_value))
        act = np.ones((2, 1), dtype)
        with np.errstate(over="raise"):
            mapped = MultiAgentPolicy({"A": agent_a, "B": agent_b})._map_collected_actions(
                act, self.obs, inverse=False
            )
        np.testing.assert_array_equal(np.asarray(mapped), act, strict=True)

    def test_random_agent_preserves_numpy_mask(self) -> None:
        agent = RandomActionPolicy(gym.spaces.Box(2, 4, (1,)))
        mapped = agent.map_action(np.ma.array([[3.0], [3.0]], mask=[[True], [False]]))
        np.testing.assert_array_equal(np.ma.filled(mapped, 0), [[0], [3]])

    def test_group_can_be_fully_masked(self) -> None:
        """Neither the check of the raw range nor the one of the integer range fails."""
        raw = np.ma.array([[0.5], [0.5]], mask=[[True], [False]])
        manager = MultiAgentPolicy({"A": self._create_agent(), "B": self._create_agent()})
        mapped = manager._map_collected_actions(raw, self.obs, inverse=False)
        np.testing.assert_array_equal(np.ma.filled(mapped, 0), [[0.0], [6.5]])

        space = gym.spaces.Discrete(2)
        manager = MultiAgentPolicy(
            {
                "A": _MappingPolicy(space, lambda act: np.ma.array(act, np.int64, mask=True)),
                "B": _MappingPolicy(space, lambda act: act.astype(np.uint64)),
            }
        )
        stored = manager._map_collected_actions(np.array([1, 1]), self.obs, inverse=True)
        np.testing.assert_array_equal(np.ma.filled(stored, 0), [1, 0])

    def test_matrix_of_one_agent_keeps_the_row_shape(self) -> None:
        space = gym.spaces.Box(-1, 1, (2,))
        manager = MultiAgentPolicy(
            {"A": _MappingPolicy(space, np.asarray), "B": _MappingPolicy(space, np.asmatrix)}
        )
        act = np.zeros((2, 2), np.float32)
        mapped = manager._map_collected_actions(act, self.obs, inverse=False)
        assert all(space.contains(row) for row in mapped)

    def test_forward_preserves_numpy_mask(self) -> None:
        agent = self._create_agent()
        manager = MultiAgentPolicy({"B": agent})
        masked = np.ma.array([[7]], mask=True, dtype=np.float32)
        with patch.object(agent, "forward", return_value=Batch(act=masked)):
            result = manager(Batch(obs=self.obs[:1]))
        np.testing.assert_array_equal(np.ma.filled(result.act, 0), [[0]])

    def test_forward_rejects_lossy_tensor_mix(self) -> None:
        agent = RandomActionPolicy(gym.spaces.Box(2048, 2050, (1,), np.float32))
        actions = [
            torch.tensor([[2048]], dtype=torch.float16),
            torch.tensor([[2049]], dtype=torch.int16),
        ]
        with (
            patch.object(agent.actor, "compute_action_batch", side_effect=actions),
            pytest.raises(ValueError, match="integer and floating-point"),
        ):
            MultiAgentPolicy({"A": agent, "B": agent})(Batch(obs=self.obs))

    def test_forward_with_different_action_dtypes(self) -> None:
        """Interleaved rows keep their order and gradients, also if an agent is not active."""
        scale = 1 + 2**-40  # 1 in float32

        class ScalingPolicy(_MappingPolicy):
            def __init__(self, dtype: torch.dtype) -> None:
                super().__init__(gym.spaces.Box(-9, 9, (1,)), lambda act: act)
                self.weight = torch.nn.Parameter(torch.tensor([scale], dtype=dtype))

            def forward(self, batch: Any, state: Any = None, **kwargs: Any) -> Any:
                return Batch(act=self.weight * torch.as_tensor(batch.obs), state=batch.obs + 1)

        dtypes = {"A": torch.float32, "C": torch.float32, "B": torch.float64}
        agents: dict[str | int, Any] = {k: ScalingPolicy(dtype) for k, dtype in dtypes.items()}
        obs = np.arange(1, 6, dtype=np.float32)[:, None]
        batch = Batch(obs=Batch(agent_id=np.array(list("BABBA")), obs=obs), info=Batch())
        result = MultiAgentPolicy(agents)(batch)
        expected = np.array([scale, 2, 3 * scale, 4 * scale, 5])[:, None]
        np.testing.assert_array_equal(result.act.detach().numpy(), expected, strict=True)
        (result.act * torch.as_tensor(obs)).sum().backward()
        assert agents["A"].weight.grad == 2**2 + 5**2
        assert agents["B"].weight.grad == 1**2 + 3**2 + 4**2
        assert agents["C"].weight.grad is None
        np.testing.assert_array_equal(result.state["A"], [[3], [6]])
        np.testing.assert_array_equal(result.state["B"], [[2], [4], [5]])
        assert len(result.state["C"].get_keys()) == len(result.out["C"].get_keys()) == 0

    @pytest.mark.parametrize("inverse", [False, True])
    def test_shared_policy_reuses_its_output_array(self, inverse: bool) -> None:
        workspace = np.empty((1, 1, 2))
        agent = _MappingPolicy(
            gym.spaces.Box(-1, 1, (1, 2)),
            lambda act: np.multiply(act[:, None], [1, -1], out=workspace),
        )
        mapped = MultiAgentPolicy({"A": agent, "B": agent})._map_collected_actions(
            np.array([[0.25], [0.75]]), self.obs, inverse=inverse
        )
        np.testing.assert_array_equal(mapped, [[[0.25, -0.25]], [[0.75, -0.75]]])

    @pytest.mark.parametrize("agents", ["BA", "ACB"])
    @pytest.mark.parametrize(
        ("act_b", "act_a", "dtype"),
        [
            (1, 0, np.int64),
            (2**53 + 1, 2**53 + 3, np.int64),
            (2**63 + 1, 1, np.uint64),
        ],
    )
    def test_stored_integers_stay_exact(
        self, act_b: int, act_a: int, dtype: type, agents: str
    ) -> None:
        mapped = self._map_mixed_integers(act_b, act_a, agents)
        assert mapped.dtype == dtype
        assert mapped.tolist() == [{"A": act_a, "B": act_b, "C": 1}[agent] for agent in agents]

    @pytest.mark.parametrize("agents", ["BA", "ACB"])
    def test_stored_integers_without_common_dtype(self, agents: str) -> None:
        with pytest.raises(ValueError, match="No integer dtype"):
            self._map_mixed_integers(2**63 + 1, -1, agents)

    @staticmethod
    def _map_mixed_integers(act_b: int, act_a: int, agents: str) -> np.ndarray:
        space = gym.spaces.Discrete(2)
        policies: dict[str | int, Policy] = {
            "A": _MappingPolicy(space, lambda _: np.array([act_a], np.int64)),
            "B": _MappingPolicy(space, lambda _: np.array([act_b], np.uint64)),
            "C": _MappingPolicy(space, lambda _: np.array([True])),
        }
        return MultiAgentPolicy(policies)._map_collected_actions(
            np.zeros(len(agents), np.int64), Batch(agent_id=np.array(list(agents))), inverse=True
        )
