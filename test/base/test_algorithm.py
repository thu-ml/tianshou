from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import pytest
import torch

from tianshou.algorithm import (
    A2C,
    DQN,
    NPG,
    PPO,
    TRPO,
    DiscreteSAC,
    ICMOnPolicyWrapper,
    Reinforce,
)
from tianshou.algorithm.algorithm_base import (
    Algorithm,
    OffPolicyAlgorithm,
    OffPolicyWrapperAlgorithm,
    OnPolicyAlgorithm,
    OnPolicyWrapperAlgorithm,
    TrainingStats,
)
from tianshou.algorithm.modelfree.discrete_sac import DiscreteSACPolicy
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy, ProbabilisticActorPolicy
from tianshou.algorithm.multiagent.marl import (
    MultiAgentOffPolicyAlgorithm,
    MultiAgentOnPolicyAlgorithm,
    MultiAgentPolicy,
)
from tianshou.algorithm.optim import AdamOptimizerFactory, LRSchedulerFactoryLinear
from tianshou.data import Batch, Collector, CollectStats, ReplayBuffer, VectorReplayBuffer
from tianshou.data.types import RolloutBatchProtocol
from tianshou.env import DummyVectorEnv
from tianshou.env.pettingzoo_env import PettingZooEnv
from tianshou.utils.net.common import MLP, Net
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


def make_dqn(optim: AdamOptimizerFactory | None = None) -> DQN:
    policy = DiscreteQLearningPolicy(
        model=Net(state_shape=1, action_shape=2), action_space=gym.spaces.Discrete(2)
    )
    return DQN(policy=policy, optim=optim or scheduled_adam())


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


class _SimpleDiscreteAECEnv:
    """Minimal two-agent discrete PettingZoo AEC game without an explicit action_mask dict."""

    def __init__(self, *, with_action_mask: bool) -> None:
        self.possible_agents = ["A", "B"]
        self.agents = self.possible_agents[:]
        self.with_action_mask = with_action_mask
        self._step_count = 0
        self.agent_selection = "A"
        self.rewards = {"A": 0.0, "B": 0.0}
        self.terminations = {"A": False, "B": False}
        self.truncations = {"A": False, "B": False}
        self.infos: dict[str, dict[str, object]] = {"A": {}, "B": {}}
        self._obs = np.array([1.0, 2.0], dtype=np.float32)

    def observation_space(self, agent: str) -> gym.Space:
        obs_box = gym.spaces.Box(low=0.0, high=4.0, shape=(2,), dtype=np.float32)
        if self.with_action_mask:
            return gym.spaces.Dict(
                {"observation": obs_box, "action_mask": gym.spaces.MultiBinary(4)}
            )
        return obs_box

    def action_space(self, agent: str) -> gym.spaces.Discrete:
        return gym.spaces.Discrete(4)

    def reset(self, seed: int | None = None, options: dict[str, object] | None = None) -> None:
        self.agents = self.possible_agents[:]
        self._step_count = 0
        self.agent_selection = "A"
        self.rewards = {"A": 0.0, "B": 0.0}
        self.terminations = {"A": False, "B": False}
        self.truncations = {"A": False, "B": False}
        self.infos = {"A": {}, "B": {}}
        self._obs = np.array([1.0, 2.0], dtype=np.float32)

    def last(
        self, observe: object = True
    ) -> tuple[np.ndarray | dict[str, np.ndarray], float, bool, bool, dict[str, object]]:
        agent = self.agent_selection
        if self.with_action_mask:
            mask = np.array([0, 1, 0, 1] if agent == "A" else [1, 0, 1, 0], dtype=np.int8)
            obs: np.ndarray | dict[str, np.ndarray] = {
                "observation": self._obs.copy(),
                "action_mask": mask,
            }
        else:
            obs = self._obs.copy()
        return (
            obs,
            self.rewards[agent],
            self.terminations[agent],
            self.truncations[agent],
            self.infos[agent],
        )

    def step(self, action: int | np.integer) -> None:
        act = int(action)
        agent = self.agent_selection
        if self.with_action_mask:
            legal = {1, 3} if agent == "A" else {0, 2}
            assert act in legal, f"Illegal masked action {act} selected for agent {agent}"
        self._step_count += 1
        self._obs = np.array([float(act), float(self._step_count)], dtype=np.float32)
        self.rewards = {"A": 1.0, "B": -0.5}
        done = self._step_count >= 4
        self.terminations = {"A": done, "B": done}
        self.agent_selection = "B" if agent == "A" else "A"

    def close(self) -> None:
        pass


@pytest.mark.parametrize("with_action_mask", [False, True])
@pytest.mark.parametrize("algo_name", ["reinforce", "a2c", "ppo", "npg", "trpo", "discrete_sac"])
def test_pettingzoo_discrete_actor_critic_collect_and_update(
    with_action_mask: bool,
    algo_name: str,
) -> None:
    def make_pz_env() -> PettingZooEnv:
        return PettingZooEnv(_SimpleDiscreteAECEnv(with_action_mask=with_action_mask))

    env = make_pz_env()
    action_dim = int(env.action_space.n)
    optim = AdamOptimizerFactory(lr=1e-3)

    if algo_name == "discrete_sac":
        sac_agents: list[OffPolicyAlgorithm] = []
        for _ in env.agents:
            actor = DiscreteActor(
                preprocess_net=Net(state_shape=(2,), hidden_sizes=[8]),
                action_shape=action_dim,
                softmax_output=False,
            )
            critic1 = DiscreteCritic(
                preprocess_net=Net(state_shape=(2,), hidden_sizes=[8]),
                last_size=action_dim,
            )
            critic2 = MLP(input_dim=2, output_dim=action_dim, hidden_sizes=[8])
            sac_agents.append(
                DiscreteSAC(
                    policy=DiscreteSACPolicy(actor=actor, action_space=env.action_space),
                    policy_optim=optim,
                    critic=critic1,
                    critic_optim=optim,
                    critic2=critic2,
                    critic2_optim=optim,
                )
            )
        marl: MultiAgentOnPolicyAlgorithm | MultiAgentOffPolicyAlgorithm = (
            MultiAgentOffPolicyAlgorithm(algorithms=sac_agents, env=env)
        )
    else:
        on_policy_agents: list[OnPolicyAlgorithm] = []
        for idx, _ in enumerate(env.agents):
            net = Net(state_shape=(2,), hidden_sizes=[8])
            use_probs = idx == 0
            actor = DiscreteActor(
                preprocess_net=net,
                action_shape=action_dim,
                softmax_output=use_probs,
            )
            policy = (
                DiscreteActorPolicy(
                    actor=actor,
                    dist_fn=torch.distributions.Categorical,
                    action_space=env.action_space,
                )
                if use_probs
                else DiscreteActorPolicy(actor=actor, action_space=env.action_space)
            )
            # Exercise both DiscreteCritic and a plain nn.Module critic.
            critic: torch.nn.Module = (
                DiscreteCritic(preprocess_net=net)
                if idx == 0
                else MLP(input_dim=2, output_dim=1, hidden_sizes=[8])
            )
            if algo_name == "reinforce":
                on_policy_agents.append(Reinforce(policy=policy, optim=optim))
            elif algo_name == "a2c":
                on_policy_agents.append(A2C(policy=policy, critic=critic, optim=optim))
            elif algo_name == "ppo":
                on_policy_agents.append(
                    PPO(policy=policy, critic=critic, optim=optim, recompute_advantage=True)
                )
            elif algo_name == "npg":
                on_policy_agents.append(NPG(policy=policy, critic=critic, optim=optim))
            elif algo_name == "trpo":
                on_policy_agents.append(TRPO(policy=policy, critic=critic, optim=optim))
            else:
                raise AssertionError(f"Unexpected {algo_name=}")
        marl = MultiAgentOnPolicyAlgorithm(algorithms=on_policy_agents, env=env)

    buffer = VectorReplayBuffer(32, 2)
    collector = Collector[CollectStats](
        marl,
        DummyVectorEnv([make_pz_env, make_pz_env]),
        buffer,
    )
    collector.reset()
    with marl.policy.within_training_step():
        stats = collector.collect(n_episode=2)
        assert stats.n_collected_episodes >= 2
        stored = buffer[:]
        assert isinstance(stored.obs, Batch)
        assert np.all(stored.obs.mask[np.arange(len(stored)), stored.act])
        if isinstance(marl, MultiAgentOnPolicyAlgorithm):
            train_stats = marl.update(buffer, batch_size=4, repeat=2)
        else:
            train_stats = marl.update(buffer, sample_size=4)
    loss_dict = train_stats.get_loss_stats_dict()
    assert loss_dict
    assert all(np.isfinite(val) for val in loss_dict.values())
