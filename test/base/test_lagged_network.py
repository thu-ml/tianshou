import gymnasium as gym
import pytest
import torch
from torch import nn

from test.base.test_algorithm import create_replay_buffer
from tianshou.algorithm import DQN
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.utils.lagged_network import LaggedNetworkCollection, polyak_parameter_update
from tianshou.utils.net.common import MLP, Net
from tianshou.utils.torch_utils import policy_within_training_step, torch_train_mode


@pytest.mark.parametrize("tau", [None, 0.0, 0.25, 1.0])
def test_lagged_network_receives_batch_norm_statistics(tau: float | None) -> None:
    source = MLP(input_dim=3, output_dim=2, hidden_sizes=[4], norm_layer=nn.BatchNorm1d)
    lagged_networks = LaggedNetworkCollection()
    target = lagged_networks.add_lagged_network(source)
    initial_params = [p.detach().clone() for p in target.parameters()]
    with torch.no_grad():
        for param in source.parameters():
            param.add_(1.0)
        source.train()
        source(torch.randn(16, 3) + 5.0)

    if tau is None:
        lagged_networks.full_parameter_update()
        tau = 1.0
    else:
        lagged_networks.polyak_parameter_update(tau)

    # Parameters are averaged, whereas buffers, including the integer batch counter, are copied.
    for initial, param in zip(initial_params, target.parameters(), strict=True):
        torch.testing.assert_close(param, initial + tau)
    buffers = list(source.buffers())
    assert len(buffers) == 3
    for source_buffer, target_buffer in zip(buffers, target.buffers(), strict=True):
        assert torch.equal(source_buffer, target_buffer)
        assert source_buffer is not target_buffer


@pytest.mark.parametrize("tau", [None, 0.25])
def test_lagged_network_leaves_other_buffers_untouched(tau: float | None) -> None:
    source = nn.BatchNorm1d(2)
    source.register_buffer("other", torch.zeros(2))
    lagged_networks = LaggedNetworkCollection()
    target = lagged_networks.add_lagged_network(source)
    source.other = torch.ones(2)

    if tau is None:
        lagged_networks.full_parameter_update()
    else:
        lagged_networks.polyak_parameter_update(tau)

    assert torch.equal(target.module.get_buffer("other"), torch.zeros(2))


def test_polyak_parameter_update_accepts_wrapped_target() -> None:
    source = nn.BatchNorm1d(1, momentum=1.0)
    target = LaggedNetworkCollection().add_lagged_network(source)
    source(torch.tensor([[0.0], [4.0]]))

    polyak_parameter_update(target, source, 1.0)

    assert target.module.get_buffer("running_mean").item() == 2


def test_normalization_statistics_are_matched_by_module_path() -> None:
    def create_network(names: str) -> nn.ModuleDict:
        return nn.ModuleDict({n: nn.BatchNorm1d(1, affine=False, momentum=1.0) for n in names})

    source, target = create_network("ab"), create_network("bac")
    source["a"](torch.tensor([[0.0], [2.0]]))
    source["b"](torch.tensor([[10.0], [12.0]]))

    polyak_parameter_update(target, source, 1.0)

    assert [target[n].get_buffer("running_mean").item() for n in "abc"] == [1, 11, 0]


@pytest.mark.parametrize(("source_channels", "target_channels"), [(2, 1), (1, 2)])
def test_normalization_layers_of_different_size_are_skipped(
    source_channels: int,
    target_channels: int,
) -> None:
    def create_network(channels: int, weight: float) -> nn.Sequential:
        linear = nn.Linear(2, 1, bias=False)
        nn.init.constant_(linear.weight, weight)
        return nn.Sequential(
            nn.Unflatten(1, (channels, -1)),
            nn.BatchNorm1d(channels, affine=False, momentum=1.0),
            nn.Flatten(),
            linear,
        )

    source, target = create_network(source_channels, 4.0), create_network(target_channels, 0.0)
    source(torch.tensor([[0.0, 10.0], [2.0, 12.0]]))

    polyak_parameter_update(target, source, 0.25)

    assert torch.equal(target[3].get_parameter("weight"), torch.ones(1, 2))
    assert torch.equal(target[1].get_buffer("running_mean"), torch.zeros(target_channels))


def test_polyak_parameter_update_accepts_nested_wrappers() -> None:
    source = nn.BatchNorm1d(1, momentum=1.0)
    first_target = LaggedNetworkCollection().add_lagged_network(source)
    second_target = LaggedNetworkCollection().add_lagged_network(first_target)
    source(torch.tensor([[0.0], [4.0]]))

    polyak_parameter_update(first_target, source, 1.0)
    polyak_parameter_update(second_target, first_target, 1.0)

    assert [b.item() for b in second_target.buffers()] == [b.item() for b in source.buffers()]


def test_lagged_network_receives_statistics_after_tracking_is_turned_off() -> None:
    source = nn.BatchNorm1d(1, momentum=1.0)
    lagged_networks = LaggedNetworkCollection()
    target = lagged_networks.add_lagged_network(source)
    x = torch.tensor([[0.0], [4.0]])
    source(x)
    source.track_running_stats = False

    lagged_networks.full_parameter_update()

    # The stored statistics remain in use in eval mode.
    torch.testing.assert_close(target(x), source.eval()(x))


def test_lagged_network_update_skips_missing_statistics() -> None:
    source = nn.BatchNorm1d(1, track_running_stats=False)
    source.track_running_stats = True
    lagged_networks = LaggedNetworkCollection()
    lagged_networks.add_lagged_network(source)

    lagged_networks.full_parameter_update()


def test_dqn_target_network_matches_online_network_with_batch_norm() -> None:
    buffer = create_replay_buffer()
    net = Net(
        state_shape=1,
        action_shape=2,
        hidden_sizes=[1],
        norm_layer=nn.BatchNorm1d,
        norm_args={"momentum": 1.0},
    )
    for param in net.parameters():
        nn.init.ones_(param)
    policy = DiscreteQLearningPolicy(model=net, action_space=gym.spaces.Discrete(2))
    # With a learning rate of 0, only the statistics of BatchNorm change.
    algorithm = DQN(
        policy=policy,
        optim=AdamOptimizerFactory(lr=0.0),
        target_update_freq=1,
        is_double=False,
    )
    with policy_within_training_step(policy), torch_train_mode(algorithm):
        # The first update learns the statistics, the second one copies them to the target network.
        for _ in range(2):
            algorithm.update(buffer=buffer, sample_size=0)

    net.eval()
    assert algorithm.model_old is not None
    obs = buffer[:].obs
    with torch.no_grad():
        torch.testing.assert_close(algorithm.model_old(obs)[0], net(obs)[0])
