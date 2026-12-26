import gymnasium as gym
import pytest
import torch

from tianshou.algorithm import NPG, TRPO
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, ReplayBuffer
from tianshou.utils.net.common import Net
from tianshou.utils.net.discrete import DiscreteCritic
from tianshou.utils.torch_utils import policy_within_training_step

# 15 rewards and the next larger float32 number, with their normalized advantages
ADJACENT_REWARDS = [2**-126] * 15 + [2**-126 + 2**-149]
ADJACENT_ADVANTAGES = [-0.25] * 15 + [3.75]


def _setup(
    algorithm_class: type[NPG],
    acts: list[int],
    rewards: list[float],
    advantage_normalization: bool = True,
    logits: tuple[float, float] = (0.0, 0.0),
) -> tuple[NPG, ReplayBuffer]:
    """Create an algorithm with a critic that predicts 0, and terminal transitions with observation 0."""
    actor = Net(state_shape=1, action_shape=2)
    critic = DiscreteCritic(preprocess_net=Net(state_shape=1))
    for param in (*actor.parameters(), *critic.parameters()):
        torch.nn.init.zeros_(param)
    *_, bias = actor.parameters()
    bias.data.copy_(torch.tensor(logits))
    algorithm = algorithm_class(
        policy=DiscreteActorPolicy(actor=actor, action_space=gym.spaces.Discrete(2)),
        critic=critic,
        optim=AdamOptimizerFactory(),
        advantage_normalization=advantage_normalization,
    )
    buffer = ReplayBuffer(len(acts))
    for act, rew in zip(acts, rewards, strict=True):
        buffer.add(
            Batch(obs=[0.0], obs_next=[0.0], act=act, rew=rew, terminated=True, truncated=False)
        )
    return algorithm, buffer


def _update(
    algorithm_class: type[NPG],
    acts: list[int],
    rewards: list[float],
    advantage_normalization: bool = True,
    logits: tuple[float, float] = (0.0, 0.0),
) -> tuple[torch.Tensor, float]:
    """Return the logits and the critic's prediction after one update."""
    algorithm, buffer = _setup(algorithm_class, acts, rewards, advantage_normalization, logits)
    with policy_within_training_step(algorithm.policy):
        algorithm.update(buffer, batch_size=None, repeat=1)
    obs = torch.zeros(1, 1)
    with torch.no_grad():
        return algorithm.policy.actor(obs)[0][0], algorithm.critic(obs).item()


@pytest.mark.parametrize("algorithm_class", [NPG, TRPO])
@pytest.mark.parametrize(
    ("acts", "reward", "advantage_normalization"),
    [
        pytest.param([0] * 4, 0.0, True, id="zero-normalized"),
        pytest.param([0] * 4, 0.0, False, id="zero"),
        pytest.param([0] * 7, 0.1, True, id="mean-is-rounded"),
        pytest.param([0, 1], 1.0, False, id="gradients-cancel"),
    ],
)
def test_no_policy_gradient_leaves_the_actor_unchanged(
    algorithm_class: type[NPG], acts: list[int], reward: float, advantage_normalization: bool
) -> None:
    logits, value = _update(algorithm_class, acts, [reward] * len(acts), advantage_normalization)
    assert logits.tolist() == [0.0, 0.0]
    # the critic must still learn
    assert value > 0 if reward else value == 0


@pytest.mark.parametrize("algorithm_class", [NPG, TRPO])
def test_single_transition_uses_the_unnormalized_advantage(algorithm_class: type[NPG]) -> None:
    logits, _ = _update(algorithm_class, [0], [1.0])
    reference, _ = _update(algorithm_class, [0], [1.0], advantage_normalization=False)
    assert logits[0] > logits[1]
    torch.testing.assert_close(logits, reference)


@pytest.mark.parametrize("algorithm_class", [NPG, TRPO])
@pytest.mark.parametrize(
    ("acts", "rewards", "advantages"),
    [
        pytest.param([0, 1, 1], [3e-9, 2e-9, 1e-9], [1.0, 0.0, -1.0], id="tiny"),
        pytest.param([0] * 16, ADJACENT_REWARDS, ADJACENT_ADVANTAGES, id="underflow-cancel"),
        pytest.param([1] * 15 + [0], ADJACENT_REWARDS, ADJACENT_ADVANTAGES, id="underflow-learn"),
    ],
)
def test_tiny_unequal_advantages_are_normalized(
    algorithm_class: type[NPG], acts: list[int], rewards: list[float], advantages: list[float]
) -> None:
    logits, _ = _update(algorithm_class, acts, rewards)
    reference, _ = _update(algorithm_class, acts, advantages, advantage_normalization=False)
    torch.testing.assert_close(logits, reference)


@pytest.mark.parametrize("large_first", [True, False])
def test_order_of_tiny_advantages_does_not_matter(large_first: bool) -> None:
    large, small = 2.5 * 2**-126, 2**-149
    pair, zeros = [large, -large], [0.0, 0.0]
    rewards = (pair + zeros if large_first else zeros + pair) + [small, -small] * 6
    algorithm, buffer = _setup(NPG, [0] * len(rewards), rewards)
    batch, indices = buffer.sample(0)
    result = algorithm._preprocess_batch(batch, buffer, indices)
    expected = torch.tensor(rewards, dtype=torch.float64)  # the mean is 0
    # The small advantages are about 1e-7, so an absolute tolerance would hide them.
    torch.testing.assert_close(result.adv.double(), expected / expected.std(), atol=0, rtol=1e-6)


@pytest.mark.filterwarnings("ignore:Line search failed")
@pytest.mark.parametrize("algorithm_class", [NPG, TRPO])
@pytest.mark.parametrize("logit", [-48.0, -51.0])
def test_saturated_policy_stays_finite(algorithm_class: type[NPG], logit: float) -> None:
    logits, value = _update(algorithm_class, [0], [1.0], logits=(0.0, logit))
    assert logits.isfinite().all()
    assert value > 0
