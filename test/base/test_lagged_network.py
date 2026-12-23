import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

from tianshou.algorithm import DQN
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, ReplayBuffer
from tianshou.utils.lagged_network import LaggedNetworkCollection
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
    source = nn.Linear(2, 2)
    source.register_buffer("other", torch.zeros(2))
    lagged_networks = LaggedNetworkCollection()
    target = lagged_networks.add_lagged_network(source)
    source.other = torch.ones(2)

    if tau is None:
        lagged_networks.full_parameter_update()
    else:
        lagged_networks.polyak_parameter_update(tau)

    assert torch.equal(next(iter(target.buffers())), torch.zeros(2))


def test_dqn_target_network_matches_online_network_with_batch_norm() -> None:
    buffer = ReplayBuffer(32)
    for i in range(32):
        obs = np.random.normal(5.0, 3.0, size=4)
        buffer.add(
            Batch(
                obs=obs,
                act=i % 2,
                rew=1.0,
                terminated=False,
                truncated=False,
                obs_next=obs,
                info={},
            )
        )
    net = Net(state_shape=4, action_shape=2, hidden_sizes=[8], norm_layer=nn.BatchNorm1d)
    policy = DiscreteQLearningPolicy(model=net, action_space=gym.spaces.Discrete(2))
    # With a learning rate of 0, only the statistics of BatchNorm change.
    algorithm = DQN(policy=policy, optim=AdamOptimizerFactory(lr=0.0), target_update_freq=1)
    with policy_within_training_step(policy), torch_train_mode(algorithm):
        for _ in range(5):
            algorithm.update(buffer=buffer, sample_size=16)
    algorithm._update_lagged_network_weights()

    net.eval()
    test_obs = torch.randn(8, 4) * 3.0 + 5.0
    assert algorithm.model_old is not None
    with torch.no_grad():
        torch.testing.assert_close(algorithm.model_old(test_obs)[0], net(test_obs)[0])
