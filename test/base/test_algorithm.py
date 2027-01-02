from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import DQN, PPO, ICMOnPolicyWrapper, Reinforce
from tianshou.algorithm.algorithm_base import (
    Algorithm,
    OffPolicyAlgorithm,
    OffPolicyWrapperAlgorithm,
    OnPolicyAlgorithm,
    OnPolicyWrapperAlgorithm,
    TrainingStats,
)
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.multiagent.marl import (
    MultiAgentOffPolicyAlgorithm,
    MultiAgentOnPolicyAlgorithm,
    MultiAgentPolicy,
)
from tianshou.algorithm.optim import AdamOptimizerFactory, LRSchedulerFactoryLinear
from tianshou.data import Batch, ReplayBuffer, VectorReplayBuffer
from tianshou.data.types import RolloutBatchProtocol
from tianshou.utils.net.common import Net
from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic, IntrinsicCuriosityModule
from tianshou.utils.torch_utils import policy_within_training_step


def scheduled_adam() -> AdamOptimizerFactory:
    return AdamOptimizerFactory(lr=3e-4).with_lr_scheduler_factory(
        LRSchedulerFactoryLinear(max_epochs=3, epoch_num_steps=1, collection_step_num_env_steps=1)
    )


def make_ppo(return_scaling: bool = False) -> PPO:
    net = Net(state_shape=1, hidden_sizes=[4])
    policy = ProbabilisticActorPolicy(
        actor=DiscreteActor(preprocess_net=net, action_shape=2),
        dist_fn=torch.distributions.Categorical,
        action_space=gym.spaces.Discrete(2),
        action_scaling=False,
    )
    return PPO(
        policy=policy,
        critic=DiscreteCritic(preprocess_net=net),
        optim=scheduled_adam(),
        return_scaling=return_scaling,
    )


def make_reinforce() -> Reinforce:
    return Reinforce(policy=make_ppo().policy, optim=scheduled_adam(), return_standardization=True)


def make_dqn(optim: AdamOptimizerFactory | None = None) -> DQN:
    policy = DiscreteQLearningPolicy(
        model=Net(state_shape=1, action_shape=2), action_space=gym.spaces.Discrete(2)
    )
    return DQN(policy=policy, optim=optim or scheduled_adam())


def create_replay_buffer(rew: float = 1.0) -> ReplayBuffer:
    buffer = ReplayBuffer(size=4)
    for i in range(4):
        buffer.add(
            Batch(obs=[i], obs_next=[i + 1], act=i % 2, rew=rew, terminated=i == 3, truncated=False)
        )
    return buffer


def test_linear_lr_scheduler_stays_at_zero_after_the_last_update() -> None:
    optim = AdamOptimizerFactory(lr=4e-4).with_lr_scheduler_factory(
        LRSchedulerFactoryLinear(max_epochs=2, epoch_num_steps=3, collection_step_num_env_steps=2)
    )
    dqn = make_dqn(optim)
    buffer = create_replay_buffer()
    group = dqn.lr_schedulers[0].optimizer.param_groups[0]
    with policy_within_training_step(dqn.policy):
        for expected in (4e-4, 3e-4, 2e-4, 1e-4, 0, 0, 0):
            assert group["lr"] == pytest.approx(expected)
            dqn.update(buffer, sample_size=0)


class ScheduledOnPolicyWrapper(OnPolicyWrapperAlgorithm):
    def __init__(self, wrapped_algorithm: OnPolicyAlgorithm) -> None:
        super().__init__(wrapped_algorithm)
        self.model = torch.nn.Linear(1, 1)
        self.optim = self._create_optimizer(self.model, scheduled_adam())

    def _wrapper_update_with_batch(
        self,
        batch: RolloutBatchProtocol,
        batch_size: int | None,
        repeat: int,
        original_stats: TrainingStats,
    ) -> TrainingStats:
        self.optim.step(self.model(torch.ones(1, 1)).sum())
        return original_stats


class ScheduledOffPolicyWrapper(OffPolicyWrapperAlgorithm):
    def __init__(self, wrapped_algorithm: OffPolicyAlgorithm) -> None:
        super().__init__(wrapped_algorithm)
        self.model = torch.nn.Linear(1, 1)
        self.optim = self._create_optimizer(self.model, scheduled_adam())

    def _wrapper_update_with_batch(
        self, batch: RolloutBatchProtocol, original_stats: TrainingStats
    ) -> TrainingStats:
        self.optim.step(self.model(torch.ones(1, 1)).sum())
        return original_stats


@pytest.mark.parametrize("make_algorithm", [make_ppo, make_dqn])
def test_nested_wrappers_step_all_lr_schedulers_once(
    make_algorithm: Callable[[], PPO | DQN],
) -> None:
    base = make_algorithm()
    buffer = create_replay_buffer()
    outer: ScheduledOnPolicyWrapper | ScheduledOffPolicyWrapper
    with policy_within_training_step(base.policy):
        if isinstance(base, PPO):
            outer = ScheduledOnPolicyWrapper(ScheduledOnPolicyWrapper(base))
            outer.update(buffer, batch_size=2, repeat=1)
        else:
            outer = ScheduledOffPolicyWrapper(ScheduledOffPolicyWrapper(base))
            outer.update(buffer, sample_size=0)

    for owner in (base, outer.wrapped_algorithm, outer):
        assert owner.lr_schedulers[0].optimizer.param_groups[0]["lr"] == pytest.approx(2e-4)


def test_shared_agents_restore_exploration_after_nested_evaluation() -> None:
    shared, other = make_dqn().policy, make_dqn().policy
    for agent in (shared, other):
        agent.set_eps_training(1.0)
    other.is_within_training_step = True
    policy = MultiAgentPolicy({"a": shared, "b": shared, "c": other})
    batch = Batch(obs=Batch(agent_id=list(policy.policies)), info=Batch())

    def actions() -> list[int]:
        return policy.add_exploration_noise(np.zeros(len(batch), dtype=int), batch).tolist()

    # A greedy action of 0 becomes 1 whenever the agent explores.
    with patch.object(
        DiscreteQLearningPolicy, "_sample_unmasked_actions", return_value=np.array([1])
    ):
        assert actions() == [0, 0, 1]
        with pytest.raises(InterruptedError), policy.within_training_step():
            assert actions() == [1, 1, 1]
            with policy_within_training_step(policy, enabled=False):
                assert actions() == [0, 0, 0]
            assert actions() == [1, 1, 1]
            raise InterruptedError
        assert actions() == [0, 0, 1]


def test_ppo_single_transition_preserves_the_unnormalized_update() -> None:
    buffer = ReplayBuffer(size=1)
    buffer.add(Batch(obs=[0], obs_next=[1], act=0, rew=1.0, terminated=True, truncated=False))
    ppo = make_ppo()
    reference = make_ppo()
    reference.load_state_dict(ppo.state_dict())
    reference.advantage_normalization = False

    def update(algorithm: PPO) -> float:
        with policy_within_training_step(algorithm.policy):
            stats = algorithm.update(buffer, batch_size=8, repeat=1)
        return stats.get_loss_stats_dict()["actor_loss"]

    assert update(ppo) == pytest.approx(update(reference))
    torch.testing.assert_close(dict(ppo.named_parameters()), dict(reference.named_parameters()))


def test_icm_without_scheduler_steps_ppo_lr_once_per_update() -> None:
    ppo = make_ppo()
    icm = ICMOnPolicyWrapper(
        wrapped_algorithm=ppo,
        model=IntrinsicCuriosityModule(
            feature_net=torch.nn.Identity(), feature_dim=1, action_dim=2
        ),
        optim=AdamOptimizerFactory(),
        lr_scale=1.0,
        reward_scale=0.1,
        forward_loss_weight=0.2,
    )
    optimizer = ppo.lr_schedulers[0].optimizer
    minibatch_lrs: list[float] = []
    optimizer.register_step_pre_hook(
        lambda opt, *_: minibatch_lrs.append(opt.param_groups[0]["lr"])
    )
    with policy_within_training_step(icm.policy):
        icm.update(create_replay_buffer(), batch_size=2, repeat=3)

    assert minibatch_lrs == pytest.approx([3e-4] * 6)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(2e-4)


def make_multi_agent(
    on_policy: bool, agents: list[str]
) -> MultiAgentOnPolicyAlgorithm | MultiAgentOffPolicyAlgorithm:
    """Creates a multi-agent algorithm, where the first two agents share an algorithm wrapped
    twice (so that its states are saved under two paths) and every other agent has a plain one.
    """
    env = Mock(agents=agents, agent_idx={agent: i for i, agent in enumerate(agents)})
    shared: ScheduledOnPolicyWrapper | ScheduledOffPolicyWrapper
    if on_policy:
        shared = ScheduledOnPolicyWrapper(ScheduledOnPolicyWrapper(make_ppo()))
        return MultiAgentOnPolicyAlgorithm(
            algorithms=[shared, shared, *(make_ppo() for _ in agents[2:])], env=env
        )
    shared = ScheduledOffPolicyWrapper(ScheduledOffPolicyWrapper(make_dqn()))
    return MultiAgentOffPolicyAlgorithm(
        algorithms=[shared, shared, *(make_dqn() for _ in agents[2:])], env=env
    )


def update_agents(
    marl: MultiAgentOnPolicyAlgorithm | MultiAgentOffPolicyAlgorithm, active_agents: list[str]
) -> None:
    """Performs one update of the multi-agent algorithm with transitions of the given agents."""
    buffer = ReplayBuffer(size=2 * len(active_agents))
    for i, agent_id in enumerate(active_agents * 2):
        obs = Batch(agent_id=agent_id, obs=[i])
        buffer.add(
            Batch(obs=obs, obs_next=obs, act=0, rew=[1.0] * 3, terminated=True, truncated=False)
        )
    with policy_within_training_step(marl.policy):
        if isinstance(marl, MultiAgentOnPolicyAlgorithm):
            marl.update(buffer, batch_size=2, repeat=2)
        else:
            marl.update(buffer, sample_size=0)


@pytest.mark.parametrize("on_policy", [True, False], ids=["ppo", "dqn"])
def test_multi_agent_steps_schedulers_once_per_updated_algorithm(on_policy: bool) -> None:
    marl = make_multi_agent(on_policy, ["a", "b", "c"])
    optimizers = [
        s.optimizer for m in marl.modules() if isinstance(m, Algorithm) for s in m.lr_schedulers
    ]
    for active_agents, shared_lr, other_lr in [
        (["a", "b"], 2e-4, 3e-4),
        (["c"], 2e-4, 2e-4),
        (["b", "c"], 1e-4, 1e-4),
    ]:
        update_agents(marl, active_agents)

        lrs = [opt.param_groups[0]["lr"] for opt in optimizers]
        assert lrs == pytest.approx([shared_lr] * 3 + [other_lr])


@pytest.mark.parametrize("make_algorithm", [make_ppo, make_dqn])
def test_load_state_dict_restores_lr_schedulers(
    make_algorithm: Callable[[], PPO | DQN],
    tmp_path: Path,
) -> None:
    def update(algorithm: PPO | DQN) -> None:
        with policy_within_training_step(algorithm.policy):
            if isinstance(algorithm, PPO):
                algorithm.update(create_replay_buffer(), batch_size=2, repeat=1)
            else:
                algorithm.update(create_replay_buffer(), sample_size=0)

    saved = make_algorithm()
    update(saved)
    # round trip through disk with the default safe loading of PyTorch >= 2.6
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(saved.state_dict(), checkpoint_path)
    resumed = make_algorithm()
    resumed.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    update(resumed)

    # the linear decay continues from the checkpoint (3e-4 -> 2e-4 -> 1e-4)
    assert resumed.lr_schedulers[0].optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)


def test_state_dict_without_lr_schedulers_omits_key() -> None:
    # keeps state dicts of unscheduled runs loadable by older versions
    state = make_dqn(optim=AdamOptimizerFactory(lr=3e-4)).state_dict()
    assert DQN._STATE_DICT_KEY_LR_SCHEDULERS not in state
    # state dicts without the key, as in older checkpoints, still load with schedulers
    make_dqn().load_state_dict(state, strict=True)


@pytest.mark.parametrize("on_policy", [True, False], ids=["ppo", "dqn"])
def test_resume_matches_uninterrupted_training(on_policy: bool, tmp_path: Path) -> None:
    agents = ["a", "b", "c"]
    reference = make_multi_agent(on_policy, agents)
    update_agents(reference, agents)
    update_agents(reference, ["c"])  # agents are at different points in their LR schedules

    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(reference.state_dict(), checkpoint)
    state = torch.load(checkpoint, weights_only=True)
    resumed = make_multi_agent(on_policy, agents)
    resumed.load_state_dict(state)
    resumed.load_state_dict(state)  # the first load must leave the checkpoint keys intact
    torch.testing.assert_close(resumed.state_dict(), reference.state_dict())

    update_agents(reference, agents)
    update_agents(resumed, agents)
    torch.testing.assert_close(resumed.state_dict(), reference.state_dict())


@pytest.mark.parametrize(
    "make_algorithm",
    [
        lambda: make_ppo(return_scaling=True),
        lambda: ScheduledOnPolicyWrapper(make_ppo(return_scaling=True)),
        make_reinforce,
    ],
    ids=["ppo", "wrapped_ppo", "reinforce"],
)
def test_resume_with_normalized_returns_matches_uninterrupted_training(
    make_algorithm: Callable[[], OnPolicyAlgorithm], tmp_path: Path
) -> None:
    def update(algorithm: OnPolicyAlgorithm, rew: float = 1.0) -> None:
        with policy_within_training_step(algorithm.policy):
            algorithm.update(create_replay_buffer(rew), batch_size=None, repeat=1)

    reference = make_algorithm()
    update(reference, rew=10.0)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(reference.state_dict(), checkpoint)
    resumed = make_algorithm()
    resumed.load_state_dict(torch.load(checkpoint, weights_only=True))

    # the optimizer states hold the gradients, which depend on the scale of the returns
    update(reference)
    update(resumed)
    torch.testing.assert_close(resumed.state_dict(), reference.state_dict())


def test_state_dict_without_return_normalization_omits_statistics() -> None:
    # keeps these state dicts loadable by older versions
    state = make_ppo().state_dict()
    assert PPO._STATE_DICT_KEY_RETURN_STATISTICS not in state
    # state dicts without the key, as in older checkpoints, still load with return scaling
    ppo = make_ppo(return_scaling=True)
    ppo.load_state_dict(state, strict=True)
    # and return scaling can be turned off when loading a state dict with the key
    make_ppo().load_state_dict(ppo.state_dict(), strict=True)


def test_load_state_dict_reports_missing_optimizer_states_of_nested_algorithms() -> None:
    state = make_multi_agent(False, ["a", "b"]).state_dict()
    # the third agent's states are missing in the state dict of a two-agent algorithm
    with pytest.raises(RuntimeError, match=r"Missing key\(s\).*_submodules\.2\._optimizers"):
        make_multi_agent(False, ["a", "b", "c"]).load_state_dict(state)
    result = make_multi_agent(False, ["a", "b", "c"]).load_state_dict(state, strict=False)
    assert "_submodules.2._optimizers" in result.missing_keys
    assert result.unexpected_keys == []


def test_load_state_dict_without_optimizer_states_keeps_initial_lr_schedule() -> None:
    saved = ScheduledOffPolicyWrapper(make_dqn())
    with policy_within_training_step(saved.policy):
        saved.update(create_replay_buffer(), sample_size=0)
    state = saved.state_dict()
    # a partial checkpoint with the wrapped algorithm's scheduler but not its optimizer
    del state["wrapped_algorithm._optimizers"]
    resumed = ScheduledOffPolicyWrapper(make_dqn())
    result = resumed.load_state_dict(state, strict=False)
    assert result.missing_keys == ["wrapped_algorithm._optimizers"]

    optimizer = resumed.wrapped_algorithm.lr_schedulers[0].optimizer
    step_lrs: list[float] = []
    optimizer.register_step_pre_hook(lambda opt, *_: step_lrs.append(opt.param_groups[0]["lr"]))
    with policy_within_training_step(resumed.policy):
        resumed.update(create_replay_buffer(), sample_size=0)

    # the fresh optimizer keeps its initial schedule instead of a restored one
    assert step_lrs == pytest.approx([3e-4])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(2e-4)
    # the outer algorithm's optimizer and scheduler are restored (3e-4 -> 2e-4 -> 1e-4)
    assert resumed.lr_schedulers[0].optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)


def make_constant_critic_ppo(value: float = 0.0) -> PPO:
    ppo = make_ppo()
    ppo.gamma = 1.0
    ppo.gae_lambda = 1.0
    ppo.recompute_adv = True
    for parameter in ppo.critic.parameters():
        torch.nn.init.zeros_(parameter)
    torch.nn.init.constant_(list(ppo.critic.parameters())[-1], value)
    return ppo


@pytest.mark.parametrize("vector", [False, True])
def test_multi_agent_ppo_keeps_returns_within_each_episode(vector: bool) -> None:
    env = Mock(agents=["a", "b"], agent_idx={"a": 0, "b": 1})
    marl = MultiAgentOnPolicyAlgorithm(
        algorithms=[make_constant_critic_ppo(10.0) for _ in env.agents], env=env
    )
    buffer = VectorReplayBuffer(10, 2) if vector else ReplayBuffer(5)

    def add(
        agent: str,
        reward: float,
        *,
        terminated: bool = False,
        truncated: bool = False,
        env_id: int = 0,
    ) -> None:
        obs = Batch(agent_id=[agent], obs=[[0.0]])
        row = Batch(
            obs=obs,
            obs_next=obs,
            act=[0],
            rew=[[reward, reward]],
            terminated=[terminated],
            truncated=[truncated],
        )
        buffer.add(row, buffer_ids=[env_id])

    add("b", 99.0, terminated=True)  # overwritten, leaving a wrapped buffer
    add("a", 1.0)
    add("b", 2.0, truncated=True)
    add("b", 3.0)
    add("a", 4.0, terminated=True)
    add("a", 5.0)
    if vector:
        add("a", 6.0, env_id=1)
        add("b", 7.0, env_id=1)
        add("b", 8.0)  # unfinished; only b sees the end of env 0's rollout
        add("a", 9.0, env_id=1)
    batch, indices = buffer.sample(0)
    result = marl._preprocess_batch(batch, buffer, indices)

    def assert_targets() -> None:
        for agent in env.agents:
            processed = result[agent]
            v = processed.v_s[0].item()
            if agent == "a":
                expected = [4, 5 + v, 6 + 9 + v, 9 + v] if vector else [1 + v, 4, 5 + v]
            else:
                expected = [2 + v, 3 + v, 8 + v, 7 + v] if vector else [2 + v, 3 + v]
            expected_returns = torch.tensor(expected)
            torch.testing.assert_close(processed.returns, expected_returns)
            torch.testing.assert_close(processed.adv, expected_returns - processed.v_s)

    assert_targets()
    marl._update_with_batch(result, batch_size=None, repeat=2)
    assert not torch.all(result["b"].v_s == 10.0)
    assert_targets()


@pytest.mark.parametrize("depth", [1, 2])
def test_nested_on_policy_managers_keep_outer_episode_ids(depth: int) -> None:
    env = Mock(agents=["a", "b"], agent_idx={"a": 0, "b": 1})
    inner_env = Mock(agents=["inner"], agent_idx={"inner": 0})
    algorithms: list[OnPolicyAlgorithm] = []
    for _ in env.agents:
        algorithm: OnPolicyAlgorithm = make_constant_critic_ppo()
        for _ in range(depth):
            algorithm = MultiAgentOnPolicyAlgorithm(algorithms=[algorithm], env=inner_env)
        algorithms.append(algorithm)
    marl = MultiAgentOnPolicyAlgorithm(algorithms=algorithms, env=env)
    buffer = ReplayBuffer(4)
    for agent, reward in (("a", 0.0), ("b", 0.0), ("a", 10.0), ("b", 0.0)):
        obs: np.ndarray | Batch = np.array([0.0])
        for _ in range(depth):
            obs = Batch(agent_id="inner", obs=obs)
        obs = Batch(agent_id=agent, obs=obs)
        buffer.add(
            Batch(
                obs=obs,
                obs_next=obs,
                act=0,
                rew=np.full((2,) + (1,) * depth, reward),
                terminated=agent == "b",
                truncated=False,
            )
        )
    batch, indices = buffer.sample(0)
    before = buffer[indices]
    for _ in range(2):
        processed = marl._preprocess_batch(batch, buffer, indices)["a"]
        for _ in range(depth):
            processed = processed["inner"]
        torch.testing.assert_close(processed.returns, torch.tensor([0.0, 10.0]))
        np.testing.assert_array_equal(processed._marl_episode_id, [0, 1])
        assert batch == before
        assert buffer[indices] == before


def test_single_agent_ppo_accepts_custom_replay_columns() -> None:
    buffer = create_replay_buffer()
    for key in ("get", "view", "_marl_episode_id"):
        buffer.set_array_at_key(np.arange(len(buffer)), key)
    batch, indices = buffer.sample(0)
    actual = make_constant_critic_ppo()._preprocess_batch(batch, buffer, indices)
    expected = torch.tensor([4.0, 3.0, 2.0, 1.0])
    torch.testing.assert_close(actual.returns, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual.adv, expected, rtol=0, atol=0)
    for key in ("get", "view", "_marl_episode_id"):
        np.testing.assert_array_equal(actual[key], np.arange(len(buffer)))
