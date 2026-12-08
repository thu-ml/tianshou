from collections.abc import Callable
from typing import Any
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch

from test.base.env import MoveToRightEnv
from tianshou.algorithm import DQN, PPO, ICMOnPolicyWrapper
from tianshou.algorithm.algorithm_base import (
    OffPolicyAlgorithm,
    OffPolicyWrapperAlgorithm,
    OnPolicyAlgorithm,
    OnPolicyWrapperAlgorithm,
    TrainingStats,
)
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy, ProbabilisticActorPolicy
from tianshou.algorithm.multiagent.marl import (
    MultiAgentOffPolicyAlgorithm,
    MultiAgentOnPolicyAlgorithm,
)
from tianshou.algorithm.optim import AdamOptimizerFactory, LRSchedulerFactoryLinear
from tianshou.data import AsyncCollector, Batch, Collector, ReplayBuffer, VectorReplayBuffer
from tianshou.data.types import DistBatchProtocol, RolloutBatchProtocol, TObs
from tianshou.env import DummyVectorEnv
from tianshou.env.atari.atari_wrapper import FrameStack
from tianshou.utils.net.common import ActionReprNet, Net, Recurrent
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


def wrap_with_icm(ppo: PPO) -> ICMOnPolicyWrapper:
    return ICMOnPolicyWrapper(
        wrapped_algorithm=ppo,
        model=IntrinsicCuriosityModule(
            feature_net=torch.nn.Identity(), feature_dim=1, action_dim=2
        ),
        optim=AdamOptimizerFactory(),
        lr_scale=1.0,
        reward_scale=0.1,
        forward_loss_weight=0.2,
    )


def make_dqn() -> DQN:
    policy = DiscreteQLearningPolicy(
        model=Net(state_shape=1, action_shape=2), action_space=gym.spaces.Discrete(2)
    )
    return DQN(policy=policy, optim=scheduled_adam())


def create_replay_buffer() -> ReplayBuffer:
    buffer = ReplayBuffer(size=4)
    for i in range(4):
        buffer.add(
            Batch(obs=[i], obs_next=[i + 1], act=i % 2, rew=1.0, terminated=i == 3, truncated=False)
        )
    return buffer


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


def _recurrent_ppo(actor: ActionReprNet, critic_inputs: int = 1) -> PPO:
    return PPO(
        policy=DiscreteActorPolicy(actor=actor, action_space=gym.spaces.Discrete(2)),
        critic=DiscreteCritic(preprocess_net=Net(state_shape=critic_inputs, hidden_sizes=[4])),
        optim=AdamOptimizerFactory(lr=0.0),  # Keep the rollout policy fixed across minibatches.
        max_batchsize=2,
        advantage_normalization=False,
    )


def _track_rollout_logp(ppo: PPO) -> list[int]:
    checked: list[int] = []

    def check_logp(_: torch.nn.Module, args: tuple[Batch, ...], result: DistBatchProtocol) -> None:
        batch = args[0]
        if "act" not in batch:
            logp = result.dist.log_prob(torch.as_tensor(result.act)).detach()
            result.policy = Batch(result.get("policy"), logp=logp)
        elif "logp_old" in batch:
            expected = batch.policy.logp.reshape(len(batch), -1)[:, -1]
            torch.testing.assert_close(batch.logp_old, expected)
            torch.testing.assert_close(result.dist.log_prob(batch.act), expected)
            checked.append(len(expected))

    ppo.policy.register_forward_hook(check_logp)
    return checked


@pytest.mark.parametrize(
    ("stack_num", "with_icm", "env_stack", "save_last"),
    [
        pytest.param(1, False, False, False, id="single"),
        pytest.param(1, True, False, False, id="icm"),
        pytest.param(3, False, False, False, id="replay-stack"),
        pytest.param(2, False, True, True, id="reconstructed-env-stack"),
        pytest.param(2, False, True, False, id="stacked-env-stacks"),
    ],
)
def test_ppo_reuses_recurrent_state_from_collection(
    stack_num: int, with_icm: bool, env_stack: bool, save_last: bool
) -> None:
    ppo = _recurrent_ppo(
        Recurrent(layer_num=1, state_shape=1, action_shape=2, hidden_layer_size=8),
        stack_num**2 if env_stack and not save_last else stack_num,
    )
    checked = _track_rollout_logp(ppo)

    def make_env() -> gym.Env:
        env = MoveToRightEnv(10)
        return FrameStack(env, stack_num) if env_stack else env

    env = DummyVectorEnv([lambda: gym.wrappers.TimeLimit(make_env(), 2), make_env])
    algorithm = wrap_with_icm(ppo) if with_icm else ppo
    buffer = VectorReplayBuffer(
        8, len(env), stack_num=stack_num, save_only_last_obs=save_last, sample_avail=save_last
    )
    collector: Collector = Collector(algorithm, env, buffer)
    collector.collect(n_step=2, reset_before_collect=True)
    # Both episodes continue across a buffer reset, then only the first one ends.
    collector.reset_buffer(keep_statistics=True)
    collector.collect(n_step=6)
    collector.close()

    with policy_within_training_step(ppo.policy):
        algorithm.update(buffer, batch_size=2, repeat=2)
    assert sum(checked) == 2 * len(buffer.sample_indices(0)) > 0


def test_ppo_backpropagates_through_the_first_replay_frame() -> None:
    class FirstFrameSignal(MoveToRightEnv):
        def _get_state(self) -> np.ndarray:
            return np.array([self.steps == 0], dtype=np.float32)

    actor = Recurrent(layer_num=1, state_shape=1, action_shape=2, hidden_layer_size=4)
    ppo = _recurrent_ppo(actor, critic_inputs=2)
    buffer = ReplayBuffer(2, stack_num=2, sample_avail=True)
    collector: Collector = Collector(ppo, FirstFrameSignal(10), buffer)
    collector.collect(n_step=2, reset_before_collect=True)
    collector.close()

    # Only the last decision in [1, 0] is sampled. Its input alone gives zero gradient.
    with policy_within_training_step(ppo.policy):
        ppo.update(buffer, batch_size=1, repeat=1)
    assert actor.fc1.weight.grad is not None and actor.fc1.weight.grad.norm() > 0


@pytest.mark.parametrize(
    ("collector_class", "stack_num"), [(Collector, 1), (Collector, 2), (AsyncCollector, 2)]
)
def test_ppo_replays_initial_state_and_optional_info(
    collector_class: type[Collector], stack_num: int
) -> None:
    class ResetInfoEnv(MoveToRightEnv):
        def reset(self, *args: Any, **kwargs: Any) -> tuple[Any, dict]:
            obs, info = super().reset(*args, **kwargs)
            return obs, dict(info, scenario="easy", bias=np.float32(0), ids=torch.arange(1))

        def step(self, action: np.ndarray | int) -> tuple:
            obs, rew, terminated, truncated, info = super().step(action)
            return obs, rew, terminated, truncated, dict(info, ids=torch.arange(2))

    class Actor(ActionReprNet[Batch]):
        def __init__(self) -> None:
            super().__init__()
            self.initial = torch.nn.Parameter(torch.tensor(1.5))

        def forward(
            self, obs: TObs, state: Batch | None = None, info: dict[str, Any] | None = None
        ) -> tuple[torch.Tensor, Batch]:
            assert info is not None
            h = self.initial.expand(len(obs)) if state is None else state.h
            # Only reset supplies a bias. Its real zero differs from the actor's default.
            bias = torch.as_tensor(info.get("bias", 1.0))
            if bias.ndim == 2:
                for t in range(bias.shape[1]):
                    torch.testing.assert_close(info["ids"][0, t], torch.arange(t + 1))
                bias = bias.sum(dim=1)
            h = h + bias
            return torch.stack((h, torch.zeros_like(h)), dim=1), Batch(h=h.detach())

    actor = Actor()
    ppo = _recurrent_ppo(actor, critic_inputs=stack_num)
    checked = _track_rollout_logp(ppo)
    env = DummyVectorEnv(
        [lambda: gym.wrappers.TimeLimit(ResetInfoEnv(10), 2)] * 2,
        wait_num=1 if collector_class is AsyncCollector else 2,
    )
    buffer = VectorReplayBuffer(6, len(env), stack_num=stack_num)
    collector = collector_class(ppo, env, buffer)
    collector.collect(n_step=6, reset_before_collect=True)
    collector.close()
    with policy_within_training_step(ppo.policy):
        ppo.update(buffer, batch_size=6, repeat=1)
    assert sum(checked) == 6
    assert actor.initial.grad is not None and actor.initial.grad.abs() > 0


def test_icm_without_scheduler_steps_ppo_lr_once_per_update() -> None:
    ppo = make_ppo()
    icm = wrap_with_icm(ppo)
    optimizer = ppo.lr_schedulers[0].optimizer
    minibatch_lrs: list[float] = []
    optimizer.register_step_pre_hook(
        lambda opt, *_: minibatch_lrs.append(opt.param_groups[0]["lr"])
    )
    with policy_within_training_step(icm.policy):
        icm.update(create_replay_buffer(), batch_size=2, repeat=3)

    assert minibatch_lrs == pytest.approx([3e-4] * 6)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(2e-4)


@pytest.mark.parametrize("on_policy", [True, False], ids=["ppo", "dqn"])
def test_multi_agent_steps_schedulers_once_per_updated_algorithm(on_policy: bool) -> None:
    env = Mock(agents=["a", "b", "c"], agent_idx={"a": 0, "b": 1, "c": 2})
    shared: ScheduledOnPolicyWrapper | ScheduledOffPolicyWrapper
    marl: MultiAgentOnPolicyAlgorithm | MultiAgentOffPolicyAlgorithm
    if on_policy:
        shared = ScheduledOnPolicyWrapper(make_ppo())
        marl = MultiAgentOnPolicyAlgorithm(algorithms=[shared, shared, make_ppo()], env=env)
    else:
        shared = ScheduledOffPolicyWrapper(make_dqn())
        marl = MultiAgentOffPolicyAlgorithm(algorithms=[shared, shared, make_dqn()], env=env)

    owners = (shared.wrapped_algorithm, shared, marl.get_algorithm("c"))
    for active_agents, shared_lr, other_lr in [
        (["a", "b"], 2e-4, 3e-4),
        (["c"], 2e-4, 2e-4),
        (["b", "c"], 1e-4, 1e-4),
    ]:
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

        lrs = [owner.lr_schedulers[0].optimizer.param_groups[0]["lr"] for owner in owners]
        assert lrs == pytest.approx([shared_lr, shared_lr, other_lr])
