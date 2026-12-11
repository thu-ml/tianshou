# Tianshou 3.0 implementation plan

[English specification](spec/en/README.md) · [中文规范](spec/zh/README.md) · [45 use cases](spec/en/requirements.md) · [45 个用例](spec/zh/requirements.md) · [Algorithm checks](spec/en/algorithms.md) · [算法验收](spec/zh/algorithms.md) · [Runnable examples](examples/README.md)

The first milestone is a small training library that can be read from the manual loop down. The behavior specification defines the acceptance criteria. This branch starts a new source tree and API. Packaging, the previous test suite, CI and published documentation are outside this change.

Import classes from their Tianshou submodules, as in 0.4.x. With `import tianshou as ts`, use `ts.data.ReplayBuffer` and `ts.policy.DQNPolicy`. Use `policy.update(64, buffer)` for a fresh sample. For a manual update, use `batch, ids = buffer.sample(64)` and `policy.learn(batch, buffer=buffer, indices=ids)`.

## Run the core

Use Python 3.12 or later in an isolated environment. Run from the root of this checkout. The core needs NumPy, optree, PyTorch and typing-extensions. The Python subprocess examples use Gymnasium. The Pong example uses EnvPool.

```sh
python -m pip install numpy optree torch 'typing-extensions>=4.10' 'gymnasium>=1.1'
python -B -c "import tianshou as ts; print(ts.__file__)"
```

For the full checks install the development tools and EnvPool with `IntersectionMultiAgent-v0`. The `--group` option requires pip 25.1 or later.

```sh
python -m pip install --group dev envpool
ruff check .
ruff format --check .
ty check
```

Run the [CartPole example](examples/cartpole.py) to train and evaluate DQN. The three commands check case 24 by changing only the network. The [manual update example](README.md#update-by-hand) shows how to select rows before learning.

```sh
python -m examples.cartpole --rounds 2
python -m examples.cartpole --model gru --rounds 2
python -m examples.cartpole --model lstm --rounds 2
```

Both online trainers use the policy and buffer of their training collector. For random warm-up, start with `collector.collect(n_step=128, random=True)`. By default `n_step` and `n_episode` are minimums. The collector finishes the batch that meets the budget.

For evaluation, construct `test = Collector(policy, test_env)` on separate environments. Call `policy.eval()` and `test.collect(n_episode=10, exact=True)`. The collector divides the scored episodes in advance to limit bias from short episodes. Reuse it to rotate any remainder across calls. All completed steps count, and an attached buffer stores every transition. Call `policy.train()` before resuming training.

A custom PyTorch module implements `y, state = net(obs, state=None)`. Memory tensors, including both LSTM tensors, have a leading batch dimension. For a reset row, zero memory must mean the same as `None`. The [Pong example](examples/atari.py) uses the Atari encoder with and without a GRU.

## CPU tests

The [routine test requirements](spec/en/README.md#routine-tests) apply to the whole package. Run a single test file while iterating. These two subsets can run independently.

```sh
export OMP_NUM_THREADS=1
python -m pytest -q tests --ignore=tests/test_collector.py
python -m pytest -q tests/test_collector.py
```

The offline tests use [FrozenLake](tests/lake.csv) and [Pendulum](tests/pendulum.csv) trajectories recorded with Gymnasium 1.2.3. The [data loaders](tests/helpers.py) give the map, time limits, seeds and action units. The [environment tests](tests/test_collector.py) exercise Gymnasium workers and EnvPool without fitting a policy.

Before delivery, run both subsets together. The [coverage check](tests/check_coverage.py) applies the threshold in [pyproject.toml](pyproject.toml) to the line and branch totals independently. Use `python -m coverage report -m` to locate missed code.

```sh
export COVERAGE_FILE="$(mktemp -d)/.coverage"
python -m coverage run -m pytest -q tests
python -m tests.check_coverage
```

## CartPole DQN convergence

After changing the [CartPole example](examples/cartpole.py) or DQN training, run the [three-seed check](spec/en/README.md#cartpole-dqn-convergence) separately. It uses Gymnasium and the example's default training budget.

```sh
OMP_NUM_THREADS=1 python -m pytest -qs -m convergence tests/test_dqn.py
```

## EnvPool convergence

Run the [PPO integration test](tests/test_envpool.py) separately after changes to the online training loop. It trains from scratch on CartPole-v1. The default pytest run omits tests marked `convergence`. See the [acceptance criteria](spec/en/README.md#envpool-convergence) for the training budget and the two evaluation points.

```sh
OMP_NUM_THREADS=1 python -m pytest -qs -m convergence tests/test_envpool.py
```

## Implementation milestones

| Area | Implementation in this branch | How to check it |
| --- | --- | --- |
| Collection · 01–02, 07–15 | [Collector](tianshou/data/collector.py) stores one pending decision per player in each environment. Check evaluation quotas with unequal episode lengths and reordered results. [SubprocVectorEnv](tianshou/env.py) adapts Gymnasium workers to the same send and receive protocol as EnvPool. | Replay a serial trace with interleaved arrivals. Alternate terminal and reset results. Compare counts, masks, state and final observations. |
| Experience · 16–20 | [ReplayBuffer](tianshou/data/buffer.py) is a shared FIFO with links between consecutive steps of each trajectory. [Batch](tianshou/data/batch.py) keeps row selection aligned. Optional frame storage reconstructs stacks. PER weights use the minimum probability in the live pool. | Compare a wrapped ring against the last C rows of an append-only log. Check both stacks, segment boundaries and duplicate feedback. Trace writes across trainer updates. |
| Networks · 21–25 | [MLP](tianshou/utils/net/common.py), [Atari](tianshou/utils/net/discrete.py) and the [GRU and LSTM example](examples/recurrent.py) share a single-step interface. [BasePolicy](tianshou/policy/base.py) runs finite histories and keeps devices aligned. | Swap the network in the script above. Compare outputs, both LSTM states and gradients with a serial calculation. Check a feedforward model with dropout and running statistics. |
| Algorithms · 26–38 | [N-step and HER](tianshou/policy/returns.py) and the [intrinsic curiosity module](tianshou/utils/net/discrete.py) serve [discrete Q](tianshou/policy/dqn.py) and [actor-critic](tianshou/policy/actor_critic.py) methods. [Policy gradients](tianshou/policy/pg.py) share GAE. [Offline methods](tianshou/policy/imitation.py) reuse these families where appropriate. | Run the [25 algorithm checks](spec/en/algorithms.md) with fixed samples. Independently calculate a target, loss and gradient before evaluating learning curves. |
| Scheduling · 03–06 | [Three trainers](tianshou/trainer.py) consume a rollout, reuse past experience or sample a fixed dataset. | Compare updates to a manual loop. Split runs at awkward boundaries. Inject on-policy overflow and learning failures. |
| Composition · 39–41 | [MultiAgentPolicyManager](tianshou/policy/multiagent.py) groups simultaneous players by policy. [Planning and short rollouts](examples/modelbased.py) use the ordinary policy interface. | Preserve player identity under reordering. Freeze an opponent. Track real and simulated trajectories and priority updates by source. |
| Experiment management · 42–45 | [Offline BC](examples/checkpoint.py) logs progress, reloads replay and resumes with observation statistics. [PPO](examples/onpolicy.py) normalizes value targets. | Run `python -m examples.checkpoint`. Freeze both kinds of statistics for evaluation. Round-trip a wrapped replay with frame stacks and PER. Reusing an environment ID after restart must begin a new trajectory. |

## Decisions that affect results

- **Time.** `stack_num=4` stores four-frame observations incrementally. `buffer.sample(32)` defaults to `history_len=1`. Request a longer window for gradients through earlier observations. TD policies default to `estimation_step=1`. Use `DQNPolicy(q, estimation_step=3)` for up to three rewards. The collection budget `n_step` counts environment steps independently.
- **Ownership.** `policy.update(32, buffer)` samples once. `policy.update(None, buffer)` uses every live row. To select rows first, call `policy.learn(batch[rows], buffer=buffer, indices=ids[rows])`. Inspect one row with `batch[0]` or select one for training with `batch[:1]` and `ids[:1]`. BC can learn from unordered pairs via `bc.learn({"obs": x, "act": a})`.
- **Trajectories.** Use `buffer.add(batch)` for independent rows. Use `buffer.add(batch, env_id=env_ids)` to link consecutive rows by environment and, when present, `info["players"]["id"]`. Termination or truncation ends the segment. Assign a new environment ID after a gap. A new collector starts fresh trajectories for the environments it resets and preserves existing replay. At a time limit, bootstrap from the true final observation. Reject an empty action mask if that estimate needs a legal action.
- **Sample lifetime.** Use the sampled indices only with their source buffer. Finish learning and priority updates before the next `add` or `reset` on that buffer. The caller enforces this ordering. Draw a new batch after writing.
- **Updates.** A family can share a prepared learning step internally. Trainers invoke only `update`. For instance, overriding `DQNPolicy.td_loss` preserves sampling, return construction and priority feedback. On-policy data is cleared after a successful update. Size the rollout for actual completions, including overshoot while draining.
- **Models.** Call `result = policy(batch, state=h)`. Use `result.act` and carry `result.state` into the next decision. Stored `batch.state`, when present, holds the memory before each action. A feedforward model returns `(prediction, None)`. Use `policy.to(device)` to move targets and optimizer state too. The MLP takes vectors. For structured observations, the [task model and ICM encoder](examples/goals.py) choose their input fields. `Atari.encoder` scales byte pixels to `[0, 1]`. Other models receive integer inputs unchanged.
- **Continuous control.** Critics accept `action=` alongside the observation and optional state. The policy computes actions and log densities in normalized coordinates. The buffer retains these actions. Recurrent critics replay each past `act` before scoring the current action or candidates. The collector maps `[-1, 1]` to the environment's finite action bounds when sending a command.
- **Composition.** [Rainbow](examples/discrete.py) combines a categorical policy with Double selection, dueling noisy heads, multi-step targets and PER. For [simultaneous players](examples/multiagent.py), pass the same policy object twice to share weights. A frozen opponent can use `requires_grad_(False).eval()`.

## Choosing algorithm settings

A fixed value in a numerical check is one test input. Set coefficients on the policy or network that uses them. Change the update-to-data ratio on the trainer. Keep the same collector and replay calls.

The [discrete CartPole example](examples/discrete.py) sets `v_min=0, v_max=100` for C51 and Rainbow and sets FQF's `num_fractions` on the network. A reward of 1 per step at γ = 0.99 gives an upper bound of 100 on the discounted return.

Run [PPO on CartPole](examples/onpolicy.py) to change clipping and advantage settings, [REDQ on Pendulum](examples/pendulum.py) to change the critic ensemble and update schedule, and [discrete CQL](examples/offline.py) to change the number of quantiles per action.

```sh
python -m examples.discrete
python -m examples.onpolicy
python -m examples.pendulum
python -m examples.offline
```

For REDQ, use a single environment to reproduce the paper's order of one transition followed by 20 updates. A vector batch of four steps schedules 80 updates after that batch. Each update samples again. Use `alpha` alone for a fixed SAC temperature. With `target_entropy`, it sets the positive starting value. A common continuous target is minus the action dimension. Use entropy in nats for discrete actions, taking legal actions into account.

| Family | Settings to vary independently |
| --- | --- |
| DQN | Training starts at `eps=0.1`. Change it with `set_eps`. For targets, choose `tau` for soft updates (default 0.05) or `target_update_freq` for periodic copies. Frequency zero uses the online network. Use `clip_loss_grad` for scalar Huber loss. |
| HER and ICM | `her` evaluates rewards and terminations for substituted goals. `her_ratio` controls their probability. Set `reward_scale` and `forward_loss_weight` on the curiosity module. |
| PPO and GAIL | The defaults are `eps_clip=0.2` and `advantage_normalization=True`. Dual and value clipping, advantage recomputation and running return normalization are opt-in. Keep the behavior statistics with the actions. For manually supplied rollouts without them, use an unchanged, reproducible behavior policy. |
| DDPG, TD3 and TD3+BC | Supply one critic for DDPG and two for TD3. Choose the exploration noise standard deviation or disable it with `None`. TD3 adds `policy_noise`, `noise_clip` and `update_actor_freq`. TD3+BC uses `alpha` for the normalized Q term. Use `actor_optim` and `critic_optim` to override the common optimizer factory separately. |
| BCQ | Set `forward_sampled_times`, `num_sampled_action`, `phi`, `lmbda`, `kl_weight`, `latent_dim` and `latent_clip`. Discrete BCQ has a relative action threshold and an imitation logit penalty. |
| CQL | Continuous CQL adds `temperature`, `num_repeat_actions` and `cql_weight`. A `lagrange_threshold` enables a separate multiplier with `cql_alpha_lr`, `alpha_min` and `alpha_max`. Discrete CQL defaults to 200 quantiles and `min_q_weight=10`. Zero conservative weight recovers the matching base objective. |

See the paired [English](spec/en/algorithms.md#changing-algorithm-settings) and [Chinese](spec/zh/algorithms.md#调整算法参数) checks for the expected effects.

## Validation and follow-up

The initial checks exercised 25 algorithms with MLP, GRU and LSTM networks at the default window and explicit lengths 1, 4 and 8. Separate checks compared replay, returns, advantages, PER and recurrent gradients to direct calculations. Short environment runs included Python CartPole, asynchronous EnvPool CartPole, Pendulum and GPU Pong with frame stacking, recurrent history, n-step and PER.

1. **Finish independent algorithm checks.** A finite loss and a changed parameter show that a path runs. Verify every numerical example in both specifications, including distributional gradients, constrained optimization and continuous-action transformations. Supply complete trajectories when using PG for episodic Monte Carlo returns.
2. **Check resumption for each experiment.** Save after a completed update. Include target parameters, all active optimizers, running statistics, counters and any fractional update credit. Restarted environments begin new trajectories. Exact continuation with environment snapshots, pending actions and random states is optional.
3. **Measure learning quality.** Compare multiple seeds and throughput with fixed workloads on control, Atari and offline tasks. Record completed steps, sampled rows, policy updates, optimizer steps and hardware. Check maintenance cost with a new loss and a network swap before considering smaller implementations.
