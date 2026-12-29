from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Literal
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import DQN, PPO, ICMOnPolicyWrapper
from tianshou.algorithm.algorithm_base import (
    Algorithm,
    OffPolicyAlgorithm,
    OffPolicyWrapperAlgorithm,
    OnPolicyAlgorithm,
    OnPolicyWrapperAlgorithm,
    TrainingStats,
)
from tianshou.algorithm.imitation.imitation_base import (
    ImitationPolicy,
    OffPolicyImitationLearning,
)
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.multiagent.marl import (
    MultiAgentOffPolicyAlgorithm,
    MultiAgentOnPolicyAlgorithm,
    MultiAgentPolicy,
)
from tianshou.algorithm.optim import AdamOptimizerFactory, LRSchedulerFactoryLinear
from tianshou.algorithm.random import (
    MARLRandomDiscreteMaskedOffPolicyAlgorithm,
    MARLRandomTrainingStats,
)
from tianshou.data import (
    Batch,
    CachedReplayBuffer,
    PrioritizedReplayBuffer,
    ReplayBuffer,
    VectorReplayBuffer,
)
from tianshou.data.types import RolloutBatchProtocol
from tianshou.utils.net.common import Net
from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic, IntrinsicCuriosityModule
from tianshou.utils.torch_utils import policy_within_training_step


def scheduled_adam() -> AdamOptimizerFactory:
    return AdamOptimizerFactory(lr=3e-4).with_lr_scheduler_factory(
        LRSchedulerFactoryLinear(max_epochs=3, epoch_num_steps=1, collection_step_num_env_steps=1)
    )


def make_ppo() -> PPO:
    net = Net(state_shape=1, hidden_sizes=[4])
    policy = ProbabilisticActorPolicy(
        actor=DiscreteActor(preprocess_net=net, action_shape=2),
        dist_fn=torch.distributions.Categorical,
        action_space=gym.spaces.Discrete(2),
        action_scaling=False,
    )
    return PPO(policy=policy, critic=DiscreteCritic(preprocess_net=net), optim=scheduled_adam())


def make_dqn(optim: AdamOptimizerFactory | None = None, state_shape: int = 1) -> DQN:
    policy = DiscreteQLearningPolicy(
        model=Net(state_shape=state_shape, action_shape=2), action_space=gym.spaces.Discrete(2)
    )
    return DQN(policy=policy, optim=optim or scheduled_adam())


def make_imitation() -> OffPolicyImitationLearning:
    policy = ImitationPolicy(
        actor=Net(state_shape=1, action_shape=2), action_space=gym.spaces.Discrete(2)
    )
    return OffPolicyImitationLearning(policy=policy, optim=AdamOptimizerFactory())


def make_random() -> MARLRandomDiscreteMaskedOffPolicyAlgorithm:
    return MARLRandomDiscreteMaskedOffPolicyAlgorithm(gym.spaces.Discrete(2))


def create_replay_buffer() -> ReplayBuffer:
    buffer = ReplayBuffer(size=4)
    for i in range(4):
        buffer.add(
            Batch(obs=[i], obs_next=[i + 1], act=i % 2, rew=1.0, terminated=i == 3, truncated=False)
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


def make_marl_env(agents: list[str]) -> Mock:
    return Mock(agents=agents, agent_idx={agent: i for i, agent in enumerate(agents)})


def make_multi_agent(
    on_policy: bool, agents: list[str]
) -> MultiAgentOnPolicyAlgorithm | MultiAgentOffPolicyAlgorithm:
    """Creates a multi-agent algorithm, where the first two agents share an algorithm wrapped
    twice (so that its states are saved under two paths) and every other agent has a plain one.
    """
    env = make_marl_env(agents)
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


def add_episode(buffer: ReplayBuffer, agents: list[str], rewards: list[list[float]]) -> None:
    """Adds an episode with one transition, whose TD error is its reward if all Q-values are 0,
    per given agent.
    """
    for i, (agent_id, rew) in enumerate(zip(agents, rewards, strict=True)):
        obs = Batch(agent_id=agent_id, obs=[i])
        done = i == len(agents) - 1
        row = Batch(
            obs=obs, obs_next=obs, act=0, rew=np.array(rew), terminated=done, truncated=False
        )
        buffer.add(Batch.stack([row]), buffer_ids=[0])


def update_agents(
    marl: MultiAgentOnPolicyAlgorithm | MultiAgentOffPolicyAlgorithm, active_agents: list[str]
) -> ReplayBuffer:
    """Performs one update of the multi-agent algorithm with two transitions per given agent.

    :return: the buffer with the transitions
    """
    agents = active_agents * 2
    buffer = ReplayBuffer(size=len(agents))
    add_episode(buffer, agents, [[1.0] * len(marl.policy.policies)] * len(agents))
    with policy_within_training_step(marl.policy):
        if isinstance(marl, MultiAgentOnPolicyAlgorithm):
            marl.update(buffer, batch_size=2, repeat=2)
        else:
            marl.update(buffer, sample_size=0)
    return buffer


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


@pytest.mark.parametrize("stack_num", [1, 2])
def test_multi_agent_updates_replay_priorities_of_each_agent(stack_num: int) -> None:
    algorithms: list[OffPolicyAlgorithm] = [make_dqn(state_shape=stack_num) for _ in range(3)]
    marl = MultiAgentOffPolicyAlgorithm(algorithms=algorithms, env=make_marl_env(["a", "b", "c"]))
    for param in marl.parameters():
        param.data.zero_()  # so that all Q-values are 0
    buffer = PrioritizedReplayBuffer(size=6, alpha=1.0, beta=1.0, stack_num=stack_num)
    add_episode(buffer, list("cabacc"), [[10.0 * i, 0.0, 100.0 * i] for i in range(1, 7)])
    buffer.update_weight(np.arange(6), np.arange(1.0, 7.0))

    # The agents' transitions are interleaved, and one is sampled twice.
    indices = np.array([5, 3, 0, 1, 5])
    with (
        patch.object(buffer, "sample_indices", return_value=indices),
        policy_within_training_step(marl.policy),
    ):
        marl.update(buffer, sample_size=len(indices))

    # The transitions 2 and 4 aren't part of the batch.
    np.testing.assert_allclose(
        buffer.weight[np.arange(6)], [100.0, 20.0, 3.0, 40.0, 5.0, 600.0], rtol=1e-5
    )


@pytest.mark.parametrize("make_algorithm", [make_imitation, make_random])
def test_multi_agent_keeps_replay_priorities_without_td_errors(
    make_algorithm: Callable[[], OffPolicyAlgorithm],
) -> None:
    marl = MultiAgentOffPolicyAlgorithm(
        algorithms=[make_zero_dqn(), make_algorithm()],
        env=make_marl_env(["a", "b"]),
    )
    buffer = PrioritizedReplayBuffer(size=2, alpha=1.0, beta=1.0)
    add_episode(buffer, ["a", "b"], [[10.0, 0.0], [0.0, 10.0]])
    buffer.update_weight(np.arange(2), np.array([4.0, 9.0]))
    with policy_within_training_step(marl.policy):
        marl.update(buffer, sample_size=0)

    np.testing.assert_allclose(buffer.weight[np.arange(2)], [10.0, 9.0], rtol=1e-5)


def test_multi_agent_calls_postprocessing_hooks_with_ordinary_buffer() -> None:
    marl = make_multi_agent(False, ["a", "b", "c", "d"])
    with (
        patch.object(marl.get_algorithm("a"), "_postprocess_batch") as hook_a,
        patch.object(marl.get_algorithm("c"), "_postprocess_batch") as hook_c,
        patch.object(marl.get_algorithm("d"), "_postprocess_batch") as hook_d,
    ):
        buffer = update_agents(marl, list("cac"))

    for hook, expected_indices in ((hook_a, [1, 4]), (hook_c, [0, 2, 3, 5])):
        hook.assert_called_once()
        batch, hook_buffer, indices = hook.call_args.args
        assert hook_buffer is buffer
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_array_equal(batch.obs, np.array(expected_indices)[:, None])
    hook_d.assert_not_called()


def make_zero_dqn() -> DQN:
    """Creates a DQN whose Q-values are 0 and stay 0."""
    dqn = make_dqn(AdamOptimizerFactory(lr=0.0))
    for param in dqn.parameters():
        param.data.zero_()
    return dqn


def make_zero_dqn_team(agents: list[str]) -> MultiAgentOffPolicyAlgorithm:
    return MultiAgentOffPolicyAlgorithm(
        algorithms=[make_zero_dqn() for _ in agents], env=make_marl_env(agents)
    )


def make_two_player_buffer(agents: list[str], rewards: list[float]) -> PrioritizedReplayBuffer:
    buffer = PrioritizedReplayBuffer(size=len(agents), alpha=1.0, beta=1.0)
    add_episode(buffer, agents, [[rew, rew] for rew in rewards])
    return buffer


class DemonstrationWrapper(OffPolicyWrapperAlgorithm):
    """Updates the wrapped algorithm with a second buffer before the first batch is post-processed.

    Optionally copies the batch before or after the wrapped algorithm's pre-processing.
    """

    def __init__(
        self,
        wrapped_algorithm: OffPolicyAlgorithm,
        demos: ReplayBuffer,
        copied: Literal["input", "result"] | None,
    ) -> None:
        super().__init__(wrapped_algorithm)
        self.demos = demos
        self.copied = copied

    def _preprocess_batch(
        self, batch: RolloutBatchProtocol, buffer: ReplayBuffer, indices: np.ndarray
    ) -> RolloutBatchProtocol:
        incoming = Batch(batch) if self.copied == "input" else batch
        processed = super()._preprocess_batch(incoming, buffer, indices)
        return Batch(processed) if self.copied == "result" else processed

    def _wrapper_update_with_batch(
        self, batch: RolloutBatchProtocol, original_stats: TrainingStats
    ) -> TrainingStats:
        self.wrapped_algorithm.update(self.demos, sample_size=0)
        return original_stats


@pytest.mark.parametrize("copied", [None, "input", "result"])
def test_multi_agent_update_within_update_keeps_priorities_apart(
    copied: Literal["input", "result"] | None, caplog: pytest.LogCaptureFixture
) -> None:
    # The name of an agent must not be mistaken for the indices, which a copy doesn't have.
    agents = ["_agent_indices", "b"]
    marl = make_zero_dqn_team(agents)
    buffer = make_two_player_buffer(agents, [2.0, 7.0])
    demos = make_two_player_buffer(agents[::-1], [3.0, 5.0])
    with policy_within_training_step(marl.policy):
        DemonstrationWrapper(marl, demos, copied).update(buffer, sample_size=0)

    skipped = copied == "result"
    assert ("Post-processing is skipped" in caplog.text) == skipped
    expected = [1.0, 1.0] if skipped else [2.0, 7.0]
    np.testing.assert_allclose(buffer.weight[np.arange(2)], expected, rtol=1e-5)
    np.testing.assert_allclose(demos.weight[np.arange(2)], [3.0, 5.0], rtol=1e-5)


class RewardPriorities(MARLRandomDiscreteMaskedOffPolicyAlgorithm):
    """Uses the rewards as priorities."""

    _postprocess_batch = Algorithm._postprocess_batch

    def _update_with_batch(self, batch: RolloutBatchProtocol) -> MARLRandomTrainingStats:
        batch.weight = batch.rew
        return MARLRandomTrainingStats()


def test_agents_sharing_a_multi_agent_algorithm_keep_priorities_apart() -> None:
    action_space = gym.spaces.Discrete(2)
    inner = MultiAgentOffPolicyAlgorithm(
        algorithms=[RewardPriorities(action_space), RewardPriorities(action_space)],
        env=make_marl_env(["a", "b"]),
    )
    outer = MultiAgentOffPolicyAlgorithm(
        algorithms=[inner, inner],
        env=make_marl_env(["x", "y"]),
    )
    buffer = PrioritizedReplayBuffer(size=4, alpha=1.0, beta=1.0)
    for i, (outer_id, inner_id) in enumerate([("x", "a"), ("y", "b"), ("x", "b"), ("y", "a")]):
        obs = Batch(agent_id=outer_id, obs=Batch(agent_id=inner_id, obs=[i]))
        rew = (i + 1) * np.array([[2.0, 3.0], [5.0, 7.0]])
        buffer.add(Batch(obs=obs, obs_next=obs, act=0, rew=rew, terminated=i == 3, truncated=False))
    with policy_within_training_step(outer.policy):
        outer.update(buffer, sample_size=0)

    np.testing.assert_allclose(buffer.weight[np.arange(4)], [2.0, 14.0, 9.0, 20.0], rtol=1e-5)


@pytest.mark.parametrize("fail", [False, True])
def test_multi_agent_postprocessing_hooks_change_the_reward_of_their_agent(fail: bool) -> None:
    marl = make_zero_dqn_team(["a", "b"])
    buffer = ReplayBuffer(size=2)
    add_episode(buffer, ["a", "b"], [[2.0, -2.0], [-7.0, 7.0]])
    buffer.set_array_at_key(buffer.rew.astype(np.float32), "rew")

    def change_reward(
        batch: RolloutBatchProtocol, buffer: ReplayBuffer, indices: np.ndarray
    ) -> None:
        buffer.set_array_at_key(batch.rew + 1, "rew", indices)
        buffer.set_array_at_key((buffer.rew * 2).astype(np.float64), "rew")
        if fail:
            raise ValueError("hook failed")

    with (
        patch.object(marl.get_algorithm("a"), "_postprocess_batch", change_reward),
        patch.object(marl.get_algorithm("b"), "_postprocess_batch", change_reward),
        policy_within_training_step(marl.policy),
        pytest.raises(ValueError, match="hook failed") if fail else nullcontext(),
    ):
        marl.update(buffer, sample_size=0)

    # If the first hook fails, the second one isn't called.
    expected = [[6.0, -2.0], [-14.0, 7.0]] if fail else [[6.0, -4.0], [-14.0, 16.0]]
    np.testing.assert_array_equal(buffer.rew, np.array(expected, np.float32), strict=True)


@pytest.mark.parametrize("replacement", [[3.5, -1.5], [256, -7]], ids=["float", "overflow"])
def test_replaced_reward_must_fit_the_reward_storage(replacement: list[float]) -> None:
    marl = make_zero_dqn_team(["a", "b"])
    buffer = ReplayBuffer(size=2)
    add_episode(buffer, ["a", "b"], [[7.0, -7.0], [-3.0, 3.0]])
    original = buffer.rew.astype(np.int8)
    buffer.set_array_at_key(original.copy(), "rew")

    def replace_reward(
        batch: RolloutBatchProtocol, buffer: ReplayBuffer, indices: np.ndarray
    ) -> None:
        buffer.set_array_at_key(np.array(replacement), "rew")

    with (
        patch.object(marl.get_algorithm("a"), "_postprocess_batch", replace_reward),
        policy_within_training_step(marl.policy),
        pytest.raises(TypeError, match="Cannot cast"),
    ):
        marl.update(buffer, sample_size=0)

    np.testing.assert_array_equal(buffer.rew, original, strict=True)


@pytest.mark.parametrize("fail", [False, True])
def test_hook_that_sets_the_batch_keeps_the_rewards_of_later_episodes(fail: bool) -> None:
    marl = make_zero_dqn_team(["a", "b"])
    buffer = CachedReplayBuffer(ReplayBuffer(1), cached_buffer_num=1, max_episode_length=1)

    def set_same_batch(
        batch: RolloutBatchProtocol, buffer: ReplayBuffer, indices: np.ndarray
    ) -> None:
        buffer.set_batch(buffer[np.arange(buffer.maxsize)])
        if fail:
            raise ValueError("hook failed")

    add_episode(buffer, ["a"], [[2.0, -2.0]])
    with (
        patch.object(marl.get_algorithm("a"), "_postprocess_batch", set_same_batch),
        policy_within_training_step(marl.policy),
        pytest.raises(ValueError, match="hook failed") if fail else nullcontext(),
    ):
        marl.update(buffer, sample_size=0)
    add_episode(buffer, ["b"], [[-7.0, 7.0]])

    batch, indices = buffer.sample(0)
    np.testing.assert_array_equal(buffer.obs.agent_id[indices], ["b"])
    np.testing.assert_array_equal(batch.rew, [[-7.0, 7.0]])


@pytest.mark.parametrize("sampled_indices", [[2], [0, 2]], ids=["alone", "with_teammate"])
def test_teammate_sees_the_rewards_of_all_teams_in_the_sub_buffers(
    sampled_indices: list[int],
) -> None:
    action_space = gym.spaces.Discrete(2)
    team = MultiAgentOffPolicyAlgorithm(
        algorithms=[RewardPriorities(action_space), RewardPriorities(action_space)],
        env=make_marl_env(["a", "b"]),
    )
    outer = MultiAgentOffPolicyAlgorithm(algorithms=[team, team], env=make_marl_env(["x", "y"]))
    buffer = VectorReplayBuffer(total_size=3, buffer_num=1)
    rew = np.array([[1.0, 2.0], [4.0, 8.0]])
    for i, (outer_id, inner_id) in enumerate([("x", "a"), ("y", "a"), ("x", "b")]):
        obs = Batch(agent_id=outer_id, obs=Batch(agent_id=inner_id, obs=[i]))
        row = Batch(obs=obs, obs_next=obs, act=0, rew=rew, terminated=i == 2, truncated=False)
        buffer.add(Batch.stack([row]))
    worker = buffer.buffers[0]
    seen = []

    def record_rewards(
        batch: RolloutBatchProtocol, buffer: ReplayBuffer, indices: np.ndarray
    ) -> RolloutBatchProtocol:
        seen.append(worker.rew.copy())
        return batch

    with (
        patch.object(buffer, "sample_indices", return_value=np.array(sampled_indices)),
        patch.object(team.get_algorithm("b"), "_preprocess_batch", record_rewards),
        policy_within_training_step(outer.policy),
    ):
        outer.update(buffer, sample_size=len(sampled_indices))

    np.testing.assert_array_equal(seen, [[rew] * 3])
    assert np.shares_memory(worker.rew, buffer.rew)


def test_on_policy_batch_of_multiple_agents_has_no_reserved_agent_name() -> None:
    agents = ["_agent_indices", "b"]
    marl = MultiAgentOnPolicyAlgorithm(
        algorithms=[make_ppo(), make_ppo()], env=make_marl_env(agents)
    )
    buffer = make_two_player_buffer(agents, [2.0, 7.0])
    batch, indices = buffer.sample(0)
    processed = marl._preprocess_batch(batch, buffer, indices)

    for agent, rew in zip(agents, [2.0, 7.0], strict=True):
        np.testing.assert_array_equal(getattr(processed, agent).rew, [rew])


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
