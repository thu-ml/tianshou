from decimal import Decimal
from fractions import Fraction
from typing import cast

import numpy as np
import pytest
import torch
import torch.distributions as dist
from gymnasium import spaces
from torch import nn

from tianshou.exploration import GaussianNoise, OUNoise
from tianshou.utils import MovAvg, RunningMeanStd
from tianshou.utils.net.common import MLP, BranchingNet, Net, Recurrent
from tianshou.utils.net.continuous import (
    ContinuousActorProbabilistic,
    RecurrentActorProb,
    RecurrentCritic,
)
from tianshou.utils.torch_utils import create_uniform_action_dist, torch_train_mode


def test_noise() -> None:
    size = (3, 4, 5)
    assert GaussianNoise()(size).shape == size
    assert OUNoise()(size).shape == size


@pytest.mark.parametrize("resized", [[4], [1, 3]])
def test_ou_noise_keeps_state_for_list_size(resized: list[int]) -> None:
    # sigma=0 removes the random part, so the state decays from x0 by 0.9 per call
    noise = OUNoise(sigma=0.0, theta=1.0, dt=0.1, x0=np.ones(3))
    assert np.allclose(noise([3]), 0.9)
    assert np.allclose(noise([3]), 0.81)
    # a different shape starts again from zero
    assert np.array_equal(noise(resized), np.zeros(resized))
    noise.reset()
    assert np.allclose(noise((3,)), 0.9)


def test_moving_average() -> None:
    stat = MovAvg(10)
    assert np.allclose(stat.get(), 0)
    assert np.allclose(stat.mean(), 0)
    assert np.allclose(stat.std() ** 2, 0)
    stat.add(torch.tensor([1]))
    stat.add(np.array([2]))
    stat.add([3, 4])
    stat.add(5.0)
    assert np.allclose(stat.get(), 3)
    assert np.allclose(stat.mean(), 3)
    assert np.allclose(stat.std() ** 2, 2)


@pytest.mark.parametrize(
    "values",
    [
        float("nan"),
        np.float64("nan"),
        [float("nan"), float("inf"), -float("inf")],
        np.array([np.nan, np.inf, -np.inf], dtype=np.float32),
        torch.tensor([float("nan"), float("inf"), -float("inf")]),
    ],
)
def test_moving_average_ignores_non_finite_values(
    values: float | np.number | list | np.ndarray | torch.Tensor,
) -> None:
    stat = MovAvg(2)
    stat.add([1.0, 3.0])
    assert stat.add(values) == 2.0
    assert stat.cache == [1.0, 3.0]
    assert stat.std() == 1.0


@pytest.mark.parametrize("size", [0, 2])
def test_moving_average_mixed_finite_values(size: int) -> None:
    stat = MovAvg(size)
    assert stat.add([float("nan"), -float("inf")]) == 0.0
    assert stat.std() == 0.0
    assert stat.add([1.0, float("nan"), 3.0, float("inf"), 5.0]) == (3.0 if size == 0 else 4.0)
    assert stat.cache == ([1.0, 3.0, 5.0] if size == 0 else [3.0, 5.0])


def test_rms() -> None:
    rms = RunningMeanStd()
    batch = np.array([[[1, 2], [3, 5]]], dtype=np.float32)
    np.testing.assert_allclose(rms.norm(batch), batch)
    rms.update(batch)
    assert np.asarray(rms.norm(batch)).dtype == batch.dtype
    rms.update(np.array([[[1, 2], [3, 4]], [[1, 2], [0, 0]]]))
    assert np.allclose(rms.mean, np.array([[1, 2], [2, 3]]), atol=1e-3)
    assert np.allclose(rms.var, np.array([[0, 0], [2, 14 / 3.0]]), atol=1e-3)


def test_rms_initial_std() -> None:
    rms = RunningMeanStd(mean=1.0, std=2.0)
    assert rms.norm(5.0) == pytest.approx(2.0)
    batch = np.array([8.0, 10.0])
    rms.update(batch)
    np.testing.assert_allclose(rms.norm(batch), [-1.0, 1.0])


@pytest.mark.parametrize(
    ("std", "obs"),
    [
        (np.array([16, 3], dtype=np.uint8), [32.0, -2.0]),
        (np.array([300, 3], dtype=np.float16), [600.0, -2.0]),
    ],
)
def test_rms_initial_std_array(std: np.ndarray, obs: list[float]) -> None:
    rms = RunningMeanStd(mean=np.array([0.0, 1.0]), std=std)
    np.testing.assert_allclose(rms.norm(np.array(obs)), [2.0, -1.0])


@pytest.mark.parametrize("clip_max", [-1.0, np.nan])
def test_rms_rejects_invalid_clip_max(clip_max: float) -> None:
    with pytest.raises(ValueError, match="clip_max"):
        RunningMeanStd(clip_max=clip_max)


def test_net() -> None:
    # here test the networks that does not appear in the other script
    bsz = 64
    # MLP
    data = torch.rand([bsz, 3])
    mlp = MLP(input_dim=3, output_dim=6, hidden_sizes=[128])
    assert list(mlp(data).shape) == [bsz, 6]
    # output == 0 and len(hidden_sizes) == 0 means identity model
    mlp = MLP(input_dim=6, output_dim=0)
    assert data.shape == mlp(data).shape
    # common net
    state_shape = (10, 2)
    action_shape = (5,)
    data = torch.rand([bsz, *state_shape])
    expect_output_shape = [bsz, *action_shape]
    net = Net(
        state_shape=state_shape,
        action_shape=action_shape,
        hidden_sizes=[128, 128],
        norm_layer=torch.nn.LayerNorm,
        activation=None,
    )
    assert list(net(data)[0].shape) == expect_output_shape
    assert str(net).count("LayerNorm") == 2
    assert str(net).count("ReLU") == 0
    Q_param = V_param = {"hidden_sizes": [128, 128]}
    net = Net(
        state_shape=state_shape,
        action_shape=action_shape,
        hidden_sizes=[128, 128],
        dueling_param=(Q_param, V_param),
    )
    assert list(net(data)[0].shape) == expect_output_shape
    # concat
    net = Net(
        state_shape=state_shape,
        action_shape=action_shape,
        hidden_sizes=[128],
        concat=True,
    )
    data = torch.rand([bsz, int(np.prod(state_shape)) + int(np.prod(action_shape))])
    expect_output_shape = [bsz, 128]
    assert list(net(data)[0].shape) == expect_output_shape
    net = Net(
        state_shape=state_shape,
        action_shape=action_shape,
        hidden_sizes=[128],
        concat=True,
        dueling_param=(Q_param, V_param),
    )
    assert list(net(data)[0].shape) == expect_output_shape
    # recurrent actor/critic
    data = torch.rand([bsz, *state_shape]).flatten(1)
    expect_output_shape = [bsz, *action_shape]
    net = RecurrentActorProb(layer_num=3, state_shape=state_shape, action_shape=action_shape)
    mu, sigma = net(data)[0]
    assert mu.shape == sigma.shape
    assert list(mu.shape) == [bsz, 5]
    net = RecurrentCritic(layer_num=3, state_shape=state_shape, action_shape=action_shape)
    data = torch.rand([bsz, 8, int(np.prod(state_shape))])
    act = torch.rand(expect_output_shape)
    assert list(net(data, act).shape) == [bsz, 1]


def test_continuous_actor_probabilistic_passes_on_recurrent_state() -> None:
    """Stepping through a sequence with the returned state matches running it all at once."""
    actor = ContinuousActorProbabilistic(
        preprocess_net=Recurrent(layer_num=1, state_shape=3, action_shape=4, hidden_layer_size=8),
        action_shape=2,
        conditioned_sigma=True,
    )
    obs = torch.rand(5, 4, 3)  # batch size 5, sequence length 4
    expected, _ = actor(obs)
    state = None
    for frame in obs.unbind(1):
        actual, state = actor(frame, state=state)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("common_hidden_sizes", [None, []])
def test_branching_net_without_shared_layers(common_hidden_sizes: list[int] | None) -> None:
    net = BranchingNet(
        state_shape=(2, 3),
        num_branches=3,
        action_per_branch=4,
        common_hidden_sizes=common_hidden_sizes,
    )
    obs = torch.rand(2, 2, 3)
    logits, _ = net(obs)
    assert logits.shape == (2, 3, 4)
    torch.testing.assert_close(logits, net(obs.flatten(1))[0])


def test_branching_net_default_branch() -> None:
    net = BranchingNet(state_shape=3, common_hidden_sizes=[5])
    logits, _ = net(torch.rand(1, 3))
    assert logits.shape == (1, 1, 2)


@pytest.mark.parametrize(("branches", "actions"), [(0, 2), (-1, 2), (2, 0), (2, -1)])
def test_branching_net_rejects_invalid_dimensions(branches: int, actions: int) -> None:
    with pytest.raises(ValueError):
        BranchingNet(
            state_shape=3, num_branches=branches, action_per_branch=actions, common_hidden_sizes=[5]
        )


def test_in_eval_mode() -> None:
    module = nn.Linear(3, 4)
    module.train()
    with torch_train_mode(module, False):
        assert not module.training
    assert module.training


def test_in_train_mode() -> None:
    module = nn.Linear(3, 4)
    module.eval()
    with torch_train_mode(module):
        assert module.training
    assert not module.training


class TestCreateActionDistribution:
    @classmethod
    def setup_class(cls) -> None:
        # Set random seeds for reproducibility
        torch.manual_seed(0)
        np.random.seed(0)

    @pytest.mark.parametrize(
        "action_space, batch_size",
        [
            (spaces.Box(low=-1.0, high=1.0, shape=(3,)), 1),
            (spaces.Box(low=-1.0, high=1.0, shape=(3,)), 5),
            (spaces.Discrete(5), 1),
            (spaces.Discrete(5), 5),
        ],
    )
    def test_distribution_properties(
        self,
        action_space: spaces.Box | spaces.Discrete,
        batch_size: int,
    ) -> None:
        distribution = create_uniform_action_dist(action_space, batch_size)

        # Correct distribution type
        if isinstance(action_space, spaces.Box):
            assert isinstance(distribution, dist.Uniform)
        elif isinstance(action_space, spaces.Discrete):
            assert isinstance(distribution, dist.Categorical)

        # Samples are within correct range
        samples = distribution.sample()
        if isinstance(action_space, spaces.Box):
            low = torch.tensor(action_space.low, dtype=torch.float32)
            high = torch.tensor(action_space.high, dtype=torch.float32)
            assert torch.all(samples >= low)
            assert torch.all(samples <= high)
        elif isinstance(action_space, spaces.Discrete):
            assert torch.all(samples >= 0)
            assert torch.all(samples < action_space.n)

    @pytest.mark.parametrize(
        "action_space, batch_size",
        [
            (spaces.Box(low=-1.0, high=1.0, shape=(3,)), 1),
            (spaces.Box(low=-1.0, high=1.0, shape=(3,)), 5),
            (spaces.Discrete(5), 1),
            (spaces.Discrete(5), 5),
        ],
    )
    def test_distribution_uniformity(
        self,
        action_space: spaces.Box | spaces.Discrete,
        batch_size: int,
    ) -> None:
        distribution = create_uniform_action_dist(action_space, batch_size)

        # Test 7: Uniform distribution (statistical test)
        large_sample = distribution.sample(torch.Size((10000,)))
        if isinstance(action_space, spaces.Box):
            # For Box, check if mean is close to 0 and std is close to 1/sqrt(3)
            assert torch.allclose(large_sample.mean(), torch.tensor(0.0), atol=0.1)
            assert torch.allclose(large_sample.std(), torch.tensor(1 / 3**0.5), atol=0.1)
        elif isinstance(action_space, spaces.Discrete):
            # For Discrete, check if all actions are roughly equally likely
            n_actions = cast(int, action_space.n)
            counts = torch.bincount(large_sample.flatten(), minlength=n_actions).float()
            expected_count = 10000 * batch_size / n_actions
            assert torch.allclose(counts, torch.tensor(expected_count).float(), rtol=0.1)

    def test_unsupported_space(self) -> None:
        # Test 6: Raises ValueError for unsupported space
        with pytest.raises(ValueError):
            create_uniform_action_dist(spaces.MultiBinary(5))  # type: ignore

    @pytest.mark.parametrize(
        "space, batch_size, expected_shape, distribution_type",
        [
            (spaces.Box(low=-1.0, high=1.0, shape=(3,)), 1, (1, 3), dist.Uniform),
            (spaces.Box(low=-1.0, high=1.0, shape=(3,)), 5, (5, 3), dist.Uniform),
            (spaces.Box(low=-1.0, high=1.0, shape=(3,)), 10, (10, 3), dist.Uniform),
            (spaces.Discrete(5), 1, (1,), dist.Categorical),
            (spaces.Discrete(5), 5, (5,), dist.Categorical),
            (spaces.Discrete(5), 10, (10,), dist.Categorical),
        ],
    )
    def test_batch_sizes(
        self,
        space: spaces.Box | spaces.Discrete,
        batch_size: int,
        expected_shape: tuple[int, ...],
        distribution_type: type[dist.Distribution],
    ) -> None:
        distribution = create_uniform_action_dist(space, batch_size)

        # Check distribution type
        assert isinstance(distribution, distribution_type)

        # Check sample shape
        samples = distribution.sample()
        assert samples.shape == expected_shape

        # Check internal distribution shapes
        if isinstance(space, spaces.Box):
            distribution = cast(dist.Uniform, distribution)
            assert distribution.low.shape == expected_shape
            assert distribution.high.shape == expected_shape
        elif isinstance(space, spaces.Discrete):
            distribution = cast(dist.Categorical, distribution)
            assert distribution.probs.shape == (batch_size, space.n)


@pytest.mark.parametrize("value", [Fraction(1, 2), Decimal("0.5"), 0.5 + 0j])
def test_moving_average_preserves_finite_number_inputs(value: object) -> None:
    stat = MovAvg()
    assert stat.add([value]) == 0.5
    assert stat.cache == [value]


def test_moving_average_ignores_decimal_nan() -> None:
    stat = MovAvg()
    stat.add([Decimal("1"), Decimal("3")])
    assert stat.add([Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")]) == 2.0
    assert stat.cache == [Decimal("1"), Decimal("3")]
