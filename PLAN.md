# Tianshou 3.0 implementation plan

[English specification](spec/en/README.md) · [中文规范](spec/zh/README.md) · [45 use cases](spec/en/requirements.md) · [45 个用例](spec/zh/requirements.md) · [Algorithm checks](spec/en/algorithms.md) · [算法验收](spec/zh/algorithms.md) · [Runnable examples](examples/README.md) · [Sources and derivations · 依据与推导](spec/references.md)

The first milestone is a small training library that can be read from the manual loop down. The behavior specification defines the acceptance criteria. This branch starts a new source tree and API. Packaging, the previous test suite, CI and hosting the documentation are outside this change.

The runnable examples use the current API. Import classes from their Tianshou submodules, as in 0.4.x. With `import tianshou as ts`, use `ts.data.ReplayBuffer` and `ts.policy.DQNPolicy`. Use `policy.update(64, buffer)` for a fresh sample. For a manual update, use `batch, ids = buffer.sample(64)` and `policy.learn(batch, buffer=buffer, indices=ids)`.

## Next API changes

1. **Reject unused arguments first.** Enforce the [constructor requirements](spec/en/algorithms.md#constructor-arguments) in the current API. Exercise the listed cases in plain Python, compare supported settings on fixed data and bind the NPG and TRPO optimizers to the critic. Keep ordinary optimizer callables.
2. **Separate acting from learning.** Implement the [policy and algorithm interfaces](spec/en/README.md#planned-policy-and-algorithm-interfaces). Keep the three trainers independent. Share the replay update between off-policy and offline training. Reuse the target network helpers without adding a mixin. Verify standalone inference, PPO behavior statistics and recurrent state, and reuse of the TD3 critic update in TD3+BC. Update the manual loop, examples and API docs together. Compare inference and training costs separately at equal work.

## Run the core

Use Python 3.12 or later in an isolated environment. Run from the root of this checkout. The core needs NumPy, optree, PyTorch and typing-extensions. The Python subprocess examples use Gymnasium. The Pong example uses EnvPool.

```sh
python -m pip install numpy optree torch 'typing-extensions>=4.10' 'gymnasium>=1.1'
python -B -c "import tianshou as ts; print(ts.__file__)"
```

For the full checks install the development tools and EnvPool with `IntersectionMultiAgent-v0` and `InvertedPendulum-v5`. The `--group` option requires pip 25.1 or later.

```sh
python -m pip install --group dev envpool
ruff check .
ruff format --check .
ty check
```

Run the [CartPole example](examples/cartpole.py) to train and evaluate DQN. The three commands check case 24 by changing only the network. The [manual update tutorial](docs/tutorials/replay.md#update-by-hand) shows how to select rows before learning.

```sh
python -m examples.cartpole --rounds 2
python -m examples.cartpole --model gru --rounds 2
python -m examples.cartpole --model lstm --rounds 2
```

Both online trainers use the policy and buffer of their training collector. For random warm-up, start with `collector.collect(n_step=128, random=True)`. By default `n_step` and `n_episode` are minimums. The collector finishes the batch that meets the budget.

To evaluate a new policy version, call `policy.eval()`, create `test = Collector(policy, test_env)` on separate environments and run `test.collect(n_episode=10, exact=True)`. Reuse the collector only for the same version. Before handing an asynchronous pool to a new collector, use `drain=True` on the last collection. Restore training mode afterwards.

A custom PyTorch module implements `y, state = net(obs, state=None)`. Memory tensors, including both LSTM tensors, have a leading batch dimension. For a reset row, zero memory must mean the same as `None`. The [Pong example](examples/atari.py) uses the Atari encoder with and without a GRU.

## Build the documentation

The [tutorials](docs/tutorials/cartpole.md), [中文入门](docs/tutorials/zh.md), Python API and both versions of the specification share one site. Build it from the repository root with the core dependencies and pip 25.1 or later. EnvPool is optional for building and testing the docs.

```sh
python -m pip install --group docs
out=$(mktemp -d)
python -m sphinx -W -c docs -b html . "$out/html"
python -m sphinx -W -c docs -b doctest . "$out/doctest"
echo "$out/html/docs/index.html"
```

Open the printed file in a browser. Use Google-style docstrings for public interfaces. Describe shapes, units, side effects and special values. Prefer type annotations and signature defaults to repeating them in prose. Document constructor arguments on the class. Ruff checks docstrings and formats their Python examples. Sphinx checks each documented constructor's argument list against its signature and links forwarded keywords to their definitions. Both builds fail on warnings, including unresolved internal references.

Use executable doctests for small calculations. Include longer examples directly from the scripts or tests with `literalinclude`. Run the relevant script or convergence test separately when the recipe changes.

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

After changing the [CartPole example](examples/cartpole.py) or DQN training, run the [DQN check](tests/test_dqn.py) separately on CPU. Train the default MLP for 100 rounds with each of seeds 7, 2 and 3. Evaluate the final greedy policy in fresh Gymnasium environments for exactly 100 episodes. The [acceptance criterion](spec/en/README.md#cartpole-dqn-convergence) uses the environment's reward threshold (475 for CartPole-v1).

```sh
OMP_NUM_THREADS=1 python -m pytest -qs -m convergence tests/test_dqn.py
```

## EnvPool convergence

Run the [continuous PPO test](tests/test_envpool.py) on CPU after changing online training. For each of seeds 0, 1 and 2, train on MuJoCo `InvertedPendulum-v5` with 16 EnvPool environments returning batches of 8. The actor predicts a mean and a log standard deviation for one action. The collector scales it to the environment's range of [−3, 3]. Train for 50 rounds of at least 1,024 completed steps each.

Score 100 fresh episodes before training and after rounds 40 and 50. For [each seed](spec/en/README.md#envpool-convergence), the mean return must start below the task threshold (950) and reach it at both later checks. Routine tests omit both convergence checks.

```sh
OMP_NUM_THREADS=1 python -m pytest -qs -m convergence tests/test_envpool.py
```

## Proposed GitHub checks

Use one Linux CPU job on pull requests and pushes to `master`. Give it read-only access to the repository and cancel superseded runs for the same pull request. Start with Python 3.12, CPU PyTorch and the dependencies above. Set `OMP_NUM_THREADS=1`.

Run Ruff, ty, the [documentation checks](#build-the-documentation) and the [CPU tests](#cpu-tests) first. Enforce at least 95% for lines and branches separately. Then run `python -m pytest -qs -m convergence tests` without coverage. Require all three seeds for discrete DQN and all three for continuous PPO to pass. Report each score and fail the run if an environment is unavailable.

## Implementation milestones

| Area | Implementation in this branch | How to check it |
| --- | --- | --- |
| Collection · 01–02, 07–15 | [Collector](tianshou/data/collector.py) stores one pending decision per player in each environment. Check evaluation quotas with unequal episode lengths and reordered results. [SubprocVectorEnv](tianshou/env.py) adapts Gymnasium workers to the same send and receive protocol as EnvPool. | Replay a serial trace with interleaved arrivals. Alternate terminal and reset results. Compare counts, masks, state and final observations. |
| Experience · 16–20 | [ReplayBuffer](tianshou/data/buffer.py) is a shared FIFO with links between consecutive steps of each trajectory. [Batch](tianshou/data/batch.py) keeps row selection aligned. Optional frame storage reconstructs stacks. PER weights use the minimum probability in the live pool. | Compare a wrapped ring against the last C rows of an append-only log. Check both stacks, segment boundaries and duplicate feedback. Trace writes across trainer updates. |
| Networks · 21–25 | [MLP](tianshou/utils/net/common.py), [Atari](tianshou/utils/net/discrete.py) and the [GRU and LSTM example](examples/recurrent.py) share a single-step interface. [BasePolicy](tianshou/policy/base.py) runs finite histories and keeps devices aligned. | Swap the network in the script above. Compare outputs, both LSTM states and gradients with a serial calculation. Check a feedforward model with dropout and running statistics. |
| Algorithms · 26–38 | [N-step and HER](tianshou/policy/returns.py) and the [intrinsic curiosity module](tianshou/utils/net/discrete.py) serve [discrete Q](tianshou/policy/dqn.py) and [actor-critic](tianshou/policy/actor_critic.py) methods. [Policy gradients](tianshou/policy/pg.py) share GAE. [Offline methods](tianshou/policy/imitation.py) reuse these families where appropriate. | For each step record the published equation, any gap resolved by the authors’ code and any remaining assumptions in the [sources](spec/references.md). Run the [25 algorithm checks](spec/en/algorithms.md) with fixed samples. Independently calculate a target, loss and gradient before evaluating learning curves. |
| Scheduling · 03–06 | [Three trainers](tianshou/trainer.py) consume a rollout, reuse past experience or sample a fixed dataset. | Compare updates to a manual loop. Split runs at awkward boundaries. Inject on-policy overflow and learning failures. |
| Composition · 39–41 | [MultiAgentPolicyManager](tianshou/policy/multiagent.py) groups simultaneous players by policy. [Planning and short rollouts](examples/modelbased.py) use the ordinary policy interface. | Preserve player identity under reordering. Freeze an opponent. Track real and simulated trajectories and priority updates by source. |
| Experiment management · 42–45 | [Offline BC](examples/checkpoint.py) logs progress, reloads replay and resumes with observation statistics. [PPO](examples/onpolicy.py) normalizes value targets. | Run `python -m examples.checkpoint`. Freeze both kinds of statistics for evaluation. Round-trip a wrapped replay with frame stacks and PER. Reusing an environment ID after restart must begin a new trajectory. |

## Decisions that affect results

- The four counts are independent. `n_step` sets the collection budget, `stack_num` the number of frames in an observation, `history_len` the learning window, and `estimation_step` the TD reward horizon.
- When writing a manual loop, check the [inputs by field](spec/en/README.md#inputs-to-learning) and [sampling rules](spec/en/README.md#3-replay-history-and-sampling). Keep each row paired with its slot until learning and feedback finish.
- Size on-policy replay for all completions, including those received while draining. See the [boundary rules](spec/en/README.md#returns-and-advantages) before using episodic PG.
- Use `policy.to(device)` to move targets and optimizer state too. See [network inputs and memory](spec/en/README.md#4-networks-actions-and-memory) and the [structured observation example](examples/goals.py).
- [Rainbow](examples/discrete.py) combines C51 with Double selection, dueling noisy heads, n-step and PER. For [simultaneous players](examples/multiagent.py), pass the same policy twice to share weights or use `opponent.requires_grad_(False).eval()` for a fixed opponent.

## Choosing algorithm settings

A fixed value in a numerical check is one test input. In the current API, set coefficients on the policy or network that uses them. Change the update-to-data ratio on the trainer. Keep the same collector and replay calls.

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
| PPO and GAIL | Put clipping, normalization and advantage recomputation on PPO. Pass the policy to `GAILPolicy`. For GAIL Algorithm 1, use TRPO. Set the causal entropy coefficient on GAIL. |
| DDPG, TD3 and TD3+BC | Supply one critic for DDPG and two for TD3. Choose the exploration noise standard deviation or disable it with `None`. TD3 adds `policy_noise`, `noise_clip` and `update_actor_freq`. TD3+BC uses `alpha` for the normalized Q term. Use `actor_optim` and `critic_optim` to override `optim` separately. |
| BCQ | Set `forward_sampled_times`, `num_sampled_action`, `phi`, `lmbda`, `kl_weight`, `latent_dim` and `latent_clip`. Discrete BCQ has a relative action threshold and an imitation logit penalty. |
| CQL | Continuous CQL offers `soft_backup`, `temperature`, `num_repeat_actions` and `cql_weight`. The optional `lagrange_threshold` enables a multiplier with `cql_alpha_lr`, `alpha_min` and `alpha_max`. To match SAC, set `cql_weight=0, soft_backup=True` and use fixed α. Discrete CQL defaults to 200 quantiles, `is_double=False` and `min_q_weight=10`. |
| CRR | Use a categorical critic with `num_atoms`, `v_min` and `v_max`, or supply scalar action values. Both targets use the same `target_update_freq`. |

See the paired [English](spec/en/algorithms.md#changing-algorithm-settings) and [Chinese](spec/zh/algorithms.md#调整算法参数) checks for the expected effects.

## Validation and follow-up

The initial checks exercised 25 algorithms with MLP, GRU and LSTM networks at the default window and explicit lengths 1, 4 and 8. Separate checks compared replay, returns, advantages, PER and recurrent gradients to direct calculations. Short environment runs included Python CartPole, asynchronous EnvPool CartPole, Pendulum and GPU Pong with frame stacking, recurrent history, n-step and PER.

1. **Finish independent algorithm checks.** Compare losses and gradients on fixed data. Before release, run the [network substitutions and manual-loop comparisons](spec/en/README.md#acceptance-procedure) separately from the convergence checks.
2. **Check resumption for each experiment.** Save after a completed update. Include target parameters, all active optimizers, running statistics, counters and any fractional update credit. Restarted environments begin new trajectories. Exact continuation with environment snapshots, pending actions and random states is optional.
3. **Measure learning quality.** Compare multiple seeds and throughput with fixed workloads on control, Atari and offline tasks. Record completed steps, sampled rows, policy updates, optimizer steps and hardware. Check maintenance cost with a new loss and a network swap before considering smaller implementations.
