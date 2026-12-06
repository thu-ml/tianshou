# Tianshou 3.0 implementation plan

[English specification](spec/en/README.md) · [中文规范](spec/zh/README.md) · [45 use cases](spec/en/requirements.md) · [45 个用例](spec/zh/requirements.md) · [Algorithm checks](spec/en/algorithms.md) · [算法验收](spec/zh/algorithms.md)

The first milestone is a small training library that can be read from the manual loop down. The behavior specification defines the acceptance criteria. This branch starts a new source tree and API. Packaging, the previous test suite, CI and published documentation are outside this change.

Import classes from their Tianshou submodules, as in 0.4.x. With `import tianshou as ts`, use `ts.data.ReplayBuffer` and `ts.policy.DQNPolicy`. Use `policy.update(64, buffer)` for a fresh sample. To inspect or select rows first, pass them to `policy.learn(batch, buffer=buffer)`.

## Run the core

Use Python 3.12 or later in an isolated environment. Run from the root of this checkout. The core needs NumPy, optree, PyTorch and typing-extensions. The Python subprocess example below also uses Gymnasium. EnvPool can be used directly on supported platforms.

```sh
python -m pip install numpy optree torch 'typing-extensions>=4.10' 'gymnasium>=1.1'
python -B -c "import tianshou as ts; print(ts.__file__)"
```

To check the checkout, install the development tools in the same environment as the dependencies above. The `--group` option requires pip 25.1 or later.

```sh
python -m pip install --group dev
ruff check .
ruff format --check .
ty check
```

Run the following as a script with a main guard so that subprocesses can import it safely.

```python
import gymnasium as gym
from tianshou.data import Collector, ReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.policy import DQNPolicy
from tianshou.trainer import OffpolicyTrainer
from tianshou.utils.net import MLP


def cartpole():
    return gym.make("CartPole-v1")


def train(q):
    env = SubprocVectorEnv([cartpole] * 4, seed=7)
    try:
        policy = DQNPolicy(model=q, estimation_step=3)
        buffer = ReplayBuffer(size=4096, alpha=0.6)
        collector = Collector(policy, env, buffer)
        collector.collect(n_step=128)
        print(policy.update(32, buffer))

        # A second update with a hand-picked batch. Keep indices and weights aligned.
        batch = buffer.sample(64)
        print(policy.learn(batch[:32], buffer=buffer))

        trainer = OffpolicyTrainer(
            train_collector=collector,
            batch_size=32,
            step_per_collect=64,
            update_per_step=0.125,
        )
        print(trainer.run(2))
    finally:
        env.close()


if __name__ == "__main__":
    train(MLP(input_dim=4, output_dim=2))
```

Both online trainers use the policy and buffer of their training collector. For random warm-up, start with `collector.collect(n_step=128, random=True)`. For evaluation, call `policy.eval()` and use `Collector(policy, test_env).collect(n_episode=10)` on a separate environment. Without replay, the collector assigns quotas before the first result and scores exactly ten episodes. Actual step counts include extra work required by a vector batch. Training with replay keeps every completed transition. Call `policy.train()` before resuming training.

For partial batches, substitute `envpool.make("CartPole-v1", env_type="gym", num_envs=5, batch_size=2)` after installing and importing EnvPool.

To check case 24, change only the network passed to `train`. The state has a leading batch dimension. The same convention works for a pair of LSTM tensors. Append the following to the script. `Recurrent` is an optional concrete model. A custom PyTorch module just implements `y, state = net(obs, state=None)`.

```python
from torch import nn
from tianshou.utils.net import Recurrent

if __name__ == "__main__":
    train(Recurrent(nn.GRU(4, 64), nn.Linear(64, 2)))
    train(Recurrent(nn.LSTM(4, 64), nn.Linear(64, 2)))
```

## Implementation milestones

| Area | Implementation in this branch | How to check it |
| --- | --- | --- |
| Collection · 01–02, 07–15 | [Collector](tianshou/data/collector.py) stores one pending decision per stream. Check evaluation quotas with unequal episode lengths and reordered results. [SubprocVectorEnv](tianshou/env.py) adapts Gymnasium workers to the same send and receive protocol as EnvPool. | Replay a serial trace with interleaved arrivals. Alternate terminal and reset results. Compare counts, masks, state and final observations. |
| Experience · 16–20 | [ReplayBuffer](tianshou/data/buffer.py) is a global FIFO with per-stream links. [Batch](tianshou/data/batch.py) keeps row selection aligned. Optional frame storage reconstructs stacks. PER weights use the minimum probability in the live pool. | Compare a wrapped ring against the last C rows of an append-only log. Check both stacks, segment boundaries, duplicate feedback and stale samples. |
| Networks · 21–25 | [MLP and Recurrent](tianshou/utils/net/common.py) and [Atari](tianshou/utils/net/discrete.py) implement the same single-step interface as a user model. [BasePolicy](tianshou/policy/base.py) runs finite histories and keeps devices aligned. | Swap the network in the script above. Compare outputs, both LSTM states and gradients with a serial calculation. Check a feedforward model with dropout and running statistics. |
| Algorithms · 26–38 | [N-step and HER](tianshou/policy/returns.py) and the [intrinsic curiosity module](tianshou/utils/net/discrete.py) serve [discrete Q](tianshou/policy/dqn.py) and [actor-critic](tianshou/policy/actor_critic.py) methods. [Policy gradients](tianshou/policy/pg.py) share GAE. [Offline methods](tianshou/policy/imitation.py) reuse these families where appropriate. | Run the [25 algorithm checks](spec/en/algorithms.md) with fixed samples. Independently calculate a target, loss and gradient before evaluating learning curves. |
| Scheduling · 03–06 | [Three trainers](tianshou/trainer.py) consume a rollout, reuse past experience or sample a fixed dataset. | Compare updates to a manual loop. Split runs at awkward boundaries. Inject on-policy overflow and learning failures. |
| Composition · 39–41 | [MultiAgentPolicyManager](tianshou/policy/multiagent.py) groups simultaneous players by policy. [Planning and short rollouts](tianshou/policy/modelbased.py) exercise a dynamics model through ordinary policy calls. | Compare shared updates with a combined batch. Freeze an opponent. Verify that simulated rows and priorities remain separate from real experience. |

## Decisions that affect results

- **Time.** `ReplayBuffer(size=4096, stack_num=4)` stores four-frame observations incrementally. `buffer.sample(32, history_len=8)` requests up to eight observations ending at each anchor. The default window is four for ordered data. The policy may skip unused history. `DQNPolicy(q, estimation_step=3)` takes up to three rewards starting at the anchor. The collection budget `n_step` counts environment steps independently of this horizon.
- **Ownership.** `policy.update(32, buffer)` samples once. `policy.update(None, buffer)` uses every row in stream order. For selected rows, call `policy.learn(batch[indices], buffer=buffer)`. On-policy learning requires a rollout from `buffer.sample()`. A missing successor ends its advantage trace. Complete learning before adding or clearing rows. Give disconnected trajectories distinct stream IDs or close the preceding segment. An `ImitationPolicy` can learn from unordered pairs via `bc.learn({"obs": x, "act": a})`.
- **Updates.** A family can share a prepared learning step internally. Trainers invoke only `update`. For instance, overriding `DQNPolicy.td_loss` preserves sampling, return construction and priority feedback. On-policy data is cleared after a successful update. Size the rollout for actual completions, including overshoot while draining.
- **Models.** Call `result = policy(batch, state=h)`. Use `result.act` and carry `result.state` into the next decision. Stored `batch.state`, when present, holds the memory before each action. A feedforward model returns `(prediction, None)`. Move the assembled policy with `policy.to(device)` so target networks and optimizer state move too. The built-in vector models concatenate observation and desired goal for goal tasks. Batched byte images are scaled to `[0, 1]`. Metadata stays in the batch.
- **Continuous control.** Critics accept `action=` alongside the observation and optional state. The policy computes actions and log densities in normalized coordinates. The buffer retains these actions. The collector maps `[-1, 1]` to the environment's finite action bounds when sending a command.
- **Composition.** Rainbow uses a categorical policy with Double selection, dueling noisy heads, multi-step targets and PER. Import `C51Policy` from `tianshou.policy` and `Dueling` and `NoisyLinear` from `tianshou.utils.net`. Use `q = MLP(4, 64, head=lambda: Dueling(64, 2, 51, NoisyLinear))` with `C51Policy(q, eps=0, is_double=True, estimation_step=3)`. For simultaneous players, pass the same policy object twice to share weights. A frozen opponent can use `requires_grad_(False).eval()`.

## Choosing algorithm settings

A fixed value in a numerical check is one test input. Set coefficients on the policy or network that uses them. Change the update-to-data ratio on the trainer. Keep the same collector and replay calls.

```python
from tianshou.data import Collector, ReplayBuffer
from tianshou.policy import DiscreteCQLPolicy, PPOPolicy, REDQPolicy
from tianshou.trainer import OffpolicyTrainer
from tianshou.utils.net import MLP

ppo = PPOPolicy(
    MLP(4, 2),
    MLP(4, 1),
    eps_clip=0.1,
    dual_clip=3.0,
    value_clip=True,
    vf_coef=0.5,
    ent_coef=0.01,
    max_grad_norm=0.5,
    advantage_normalization=True,
    recompute_advantage=True,
    repeat=4,
    batch_size=64,
)
# Two actions, 32 quantiles per action. The output width is actions * num_quantiles.
offline = DiscreteCQLPolicy(MLP(4, 2 * 32), num_quantiles=32, min_q_weight=1.0)


def redq_trainer(env):
    # Three observation coordinates and one normalized continuous action.
    policy = REDQPolicy(
        MLP(3, 2),
        [MLP(3, 1, cond=1) for _ in range(10)],
        subset_size=2,
        actor_delay=20,
        estimation_step=1,
        alpha=0.2,
        target_entropy=-1.0,
        alpha_lr=3e-4,
    )
    collector = Collector(policy, env, ReplayBuffer(100_000))
    collector.collect(n_step=256, random=True)
    return OffpolicyTrainer(collector, 256, step_per_collect=1, update_per_step=20)
```

Use a single environment to reproduce the paper's order of one transition followed by 20 updates. A vector batch of four steps schedules 80 updates after that batch. Each update samples again. Use `alpha` alone for a fixed SAC temperature. With `target_entropy`, it sets the positive starting value. A common continuous target is minus the action dimension. Use entropy in nats for discrete actions, taking legal actions into account.

| Family | Settings to vary independently |
| --- | --- |
| DQN | Choose `tau` for soft targets or `target_update_freq` for periodic copies. Frequency zero uses the online network. The default is a soft update of 0.05. Use `clip_loss_grad` for scalar Huber loss. |
| HER and ICM | `her` evaluates rewards and terminations for substituted goals. `her_ratio` controls their probability. Set `reward_scale` and `forward_loss_weight` on the curiosity module. |
| PPO | The default clip is 0.2. Dual and value clipping, advantage normalization, advantage recomputation and running return normalization are opt-in. Keep the behavior statistics with the actions. For manually supplied rollouts without them, use an unchanged, reproducible behavior policy. |
| DDPG, TD3 and TD3+BC | Supply one critic for DDPG and two for TD3. Choose the exploration noise standard deviation or disable it with `None`. TD3 adds `policy_noise`, `noise_clip` and `update_actor_freq`. TD3+BC uses `alpha` for the normalized Q term. Use `actor_optim` and `critic_optim` to override the common optimizer factory separately. |
| BCQ | Set `forward_sampled_times`, `num_sampled_action`, `phi`, `lmbda`, `kl_weight`, `latent_dim` and `latent_clip`. Discrete BCQ has a relative action threshold and an imitation logit penalty. |
| CQL | Continuous CQL adds `temperature`, `num_repeat_actions` and `cql_weight`. A `lagrange_threshold` enables a separate multiplier with `cql_alpha_lr`, `alpha_min` and `alpha_max`. Discrete CQL defaults to 200 quantiles and `min_q_weight=10`. Zero conservative weight recovers the matching base objective. |

See the paired [English](spec/en/algorithms.md#changing-algorithm-settings) and [Chinese](spec/zh/algorithms.md#调整算法参数) checks for the expected effects.

## Validation and follow-up

The initial checks exercised 25 algorithms with MLP, GRU and LSTM networks at the default window and explicit lengths 1, 4 and 8. Separate checks compared replay, returns, advantages, PER and recurrent gradients to direct calculations. Short environment runs included Python CartPole, asynchronous EnvPool CartPole, Pendulum and GPU Pong with frame stacking, recurrent history, n-step and PER.

1. **Finish independent algorithm checks.** A finite loss and a changed parameter show that a path runs. Verify every numerical example in both specifications, including distributional gradients, constrained optimization and continuous-action transformations. Supply complete trajectories when using PG for episodic Monte Carlo returns.
2. **Exercise experiment management · 42–45.** Keep logging, normalization and checkpoint selection in the experiment. Count optimizer steps separately from trainer updates. Check replay round trips and match the next update after restoring parameters, optimizers, scheduler credit, random generators and a restorable environment. Start new streams if the environment cannot resume.
3. **Measure learning quality.** Compare multiple seeds and throughput with fixed workloads on control, Atari and offline tasks. Record completed steps, sampled rows, policy updates, optimizer steps and hardware. Check maintenance cost with a new loss and a network swap before considering smaller implementations.
