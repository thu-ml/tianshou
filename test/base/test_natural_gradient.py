import gymnasium as gym
import pytest
import torch

from tianshou.algorithm import NPG, TRPO
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, ReplayBuffer
from tianshou.utils.net.common import Net
from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic
from tianshou.utils.torch_utils import policy_within_training_step


def _update_actor(
    algorithm_class: type[NPG], num_transitions: int, advantage_normalization: bool, reward: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the action probabilities before and after an update on terminal transitions."""
    torch.manual_seed(0)
    actor = DiscreteActor(preprocess_net=Net(state_shape=1), action_shape=2, softmax_output=False)
    critic = DiscreteCritic(preprocess_net=Net(state_shape=1))
    for param in critic.parameters():
        torch.nn.init.zeros_(param)  # predicts 0, so each advantage is the reward
    algorithm = algorithm_class(
        policy=DiscreteActorPolicy(actor=actor, action_space=gym.spaces.Discrete(2)),
        critic=critic,
        optim=AdamOptimizerFactory(),
        advantage_normalization=advantage_normalization,
    )
    buffer = ReplayBuffer(num_transitions)
    for _ in range(num_transitions):
        buffer.add(
            Batch(obs=[1.0], obs_next=[1.0], act=0, rew=reward, terminated=True, truncated=False)
        )
    obs = torch.ones(1, 1)
    with policy_within_training_step(algorithm.policy):
        before = actor(obs)[0].softmax(-1).detach()
        algorithm.update(buffer, batch_size=None, repeat=1)
        after = actor(obs)[0].softmax(-1).detach()
    return before, after


@pytest.mark.filterwarnings("ignore:Line search failed")
@pytest.mark.parametrize("algorithm_class", [NPG, TRPO])
@pytest.mark.parametrize("advantage_normalization", [True, False])
def test_equal_zero_advantages_leave_the_policy_unchanged(
    algorithm_class: type[NPG], advantage_normalization: bool
) -> None:
    before, after = _update_actor(algorithm_class, 4, advantage_normalization, reward=0.0)
    torch.testing.assert_close(after, before, rtol=0, atol=0)


@pytest.mark.parametrize("algorithm_class", [NPG, TRPO])
def test_single_transition_uses_the_unnormalized_advantage(algorithm_class: type[NPG]) -> None:
    before, after = _update_actor(algorithm_class, 1, True, reward=1.0)
    _, reference = _update_actor(algorithm_class, 1, False, reward=1.0)
    assert after[0, 0] > before[0, 0]
    torch.testing.assert_close(after, reference)
