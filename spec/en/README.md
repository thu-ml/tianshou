# Tianshou core specification

[中文 · 核心行为规范](../zh/README.md) · [Tutorials](../../docs/tutorials/cartpole.md) · [Runnable examples](../../examples/README.md)

The [45 use cases](requirements.md#use-cases) describe what users need. The [requirements](requirements.md#requirements) link those goals to the interfaces below and to the [algorithm checks](algorithms.md).

For each learning rule, start with the published equation or algorithm. Resolve gaps with the authors’ code at a fixed commit. If neither settles the question, state the assumptions and derive the result. The [sources and derivations](../references.md) record conflicts, v3 choices and the corresponding tests. Defaults and numerical examples are identified separately. Compare the implementation with these independent expectations.

In [Section 2 and Figure 2 of the Tianshou paper](https://jmlr.org/papers/volume23/21-1127/21-1127.pdf#page=3), the policy acts and learns, the collector pairs actions with feedback, replay stores experience and trainers schedule the work. The current `*Policy` classes and runnable examples follow that design. The [planned v3 interfaces](#planned-policy-and-algorithm-interfaces) separate acting from learning while preserving the data flow.

A network change should leave the algorithm intact. A storage change should preserve the return formula. A different collection backend should work with the same training loop.

## 1. Scope and usage

Support three trainers, a standalone collector, EnvPool and a Python `SubprocVectorEnv`, ordinary PyTorch networks, recurrent training over finite histories, single-frame Atari storage, n-step returns, PER, GAE, HER, ICM, and [25 algorithms plus Double and Dueling options](algorithms.md). See [Extensions](#7-extensions-and-composition) for simultaneous players, planning and short simulated rollouts, and [Scope](requirements.md#scope-and-trade-offs) for exclusions.

In the following example, `q` predicts one value per discrete action, `env` and `test_env` are separate pools, and `bc` is a behavior cloning policy. The example uses three-step TD returns. The default is one step. See [the CartPole example](../../examples/cartpole.py) for a complete script.

```python
from tianshou.data import Collector, ReplayBuffer
from tianshou.policy import DQNPolicy

buffer = ReplayBuffer(size=4096, alpha=0.6)
policy = DQNPolicy(model=q, estimation_step=3)

# Act independently, supplying masks and memory as needed.
decision = policy(decision_batch, state=None)
action, h = decision.act, decision.state

collector = Collector(policy, env, buffer)

# Optionally collect random legal actions before off-policy training.
collector.collect(n_step=512, random=True)

# Keep these calls fixed when swapping networks.
collector.collect(n_step=256)
metrics = policy.update(128, buffer)

# For a second update we select rows ourselves.
batch, ids = buffer.sample(256, history_len=8)
metrics = policy.learn(batch[:128], buffer=buffer, indices=ids[:128])

# Discrete behavioral cloning can learn directly from pairs.
bc.learn({"obs": observations, "act": actions})

# Evaluate this policy version from fresh episodes in separate environments.
test_collector = Collector(policy, test_env)
policy.eval()
stats = test_collector.collect(n_episode=10, exact=True)
assert len(stats.returns) == 10
policy.train()

# Networks can run on their own. A feedforward model returns (y, None).
y, next_state = net(obs, state=None)
```

Bind the policy, environment and optional replay buffer once per collector. Without a buffer, collection reports statistics and skips storage. Both online trainers use the policy and buffer of their training collector. A manual loop should give the same result as the corresponding trainer.

`policy.update(size, buffer, history_len=L)` samples once from the training buffer and calls `policy.learn(batch, buffer=buffer, indices=ids)`. Calling `learn` directly skips that draw. Select or reorder `batch` and `ids` together. For on-policy learning, `buffer.sample()` or `policy.update(None, buffer)` uses the whole rollout. A rollout may include unfinished episodes.

### Planned policy and algorithm interfaces

These are v3 design requirements. The [plan](../../PLAN.md#next-api-changes) puts [constructor checks](algorithms.md#constructor-arguments) first. Calls elsewhere in this document use the current API.

- **Policy** selects actions. `policy(batch, state=h)` returns a `Batch` with `act` and the next `state`. Keep masks, exploration, action distributions and any observation statistics needed for decisions with the policy. The caller owns each player's live memory. The [network call](#4-networks-actions-and-memory) stays unchanged.
- **Algorithm** holds that same policy as `algo.policy`. Learning updates its online parameters in place. The algorithm owns returns, losses, optimizers, target networks, training-only modules and priority feedback. The policy has no reference back to the algorithm.
- **Trainer** schedules collection and updates. All three trainers stay independent. A manual loop can call the algorithm without a trainer.

Share action selection and learning steps independently. Each option belongs to the operation that uses it. Algorithms can share how they copy, freeze and synchronize targets while deciding separately when to synchronize.

| Methods | Needed to choose actions | Learning |
| --- | --- | --- |
| DQN variants | Online network and the rule for scoring legal actions, including C51's support. Share ε-greedy exploration. | Share n-step returns, target synchronization and PER feedback. Keep scalar, branching, categorical and quantile losses distinct. |
| DDPG, TD3, TD3+BC | Deterministic actor with optional exploration noise. | TD3+BC reuses TD3's critic update, target smoothing and delay. Only the actor objective changes. |
| Continuous SAC, REDQ, CQL | Actor with a tanh-squashed Gaussian distribution. | Each method specifies its critic objective, temperature update and timing. |
| PPO | Actor or shared actor–value network. | A separate critic and behavior statistics are only needed for training. |
| Continuous BCQ | Decoder, perturbation network and first critic to rank candidates. | The VAE encoder and second critic stay with the algorithm. |

**Inference check.** After a learning step that changes a decision, the existing `algo.policy` must reflect the change. Rebuild it from the policy configuration and PyTorch `state_dict()` alone. In evaluation mode, with identical observations, masks, random draws and initial memory, match the live policy's actions and next memory. Neither policy carries an optimizer, a separate target or any training-only network.

**Training collection.** When learning needs extra fields, the collector gets them with the decision from the algorithm. For evaluation it can call the policy alone. The presence of replay does not determine which statistics to compute. For PPO, obtain `act` and `logp` from one actor forward pass and one draw. Keep `value_old`, the pre-action memory of each recurrent network and, for continuous actions, `act_raw`. Advance each memory once. With a shared network, use both outputs of the same call. Inference alone skips a separate critic and the log probability calculation.

| Trainer | Planned algorithm signature | Input to one update |
| --- | --- | --- |
| `OnpolicyTrainer` | `update(buffer, *, history_len=1)` | Read the entire ordered rollout once. Only the trainer clears it, after success. PPO owns `repeat` and its optimizer minibatch size. |
| `OffpolicyTrainer`, `OfflineTrainer` | `update(sample_size, buffer, *, history_len=1)` | Use the same sampling and learning code. Both trainers pass a positive integer for a fresh draw with replacement. A manual call can pass `None` to read all rows. |

Declare the inputs to `algo.update` explicitly. `buffer` is a `ReplayBuffer`, `history_len` is a positive `int` passed to `sample` and `sample_size` is `int | None`. Both signatures return learning metrics. For selected rows use `algo.learn(batch, buffer=b, indices=ids)` without resampling. BC also accepts `learn(batch)` for unmasked, equally weighted pairs. [Sample lifetime](#3-replay-history-and-sampling) and [feedback](#5-policy-updates) are the same in both paths.

### Inputs to learning

Let B be the number of selected rows. Unmasked, equally weighted BC needs only `obs` and `act`. To store independent TD samples, also provide `rew`, `terminated` and `obs_next`. For a trajectory, include `truncated` and pass `env_id=` to `buffer.add`. The collector supplies these fields automatically.

| Input | Shape and meaning | Where learning reads it |
| --- | --- | --- |
| `obs`, `act` | Each observation array has B rows. Actions have shape `[B]` for a single discrete choice, `[B, branches]` for multiple branches, or `[B, A]` for A continuous coordinates in `[-1, 1]`. | Read the current step from the batch and past observations and actions from replay. Convert `[B, 1]` to `[B]` only for single discrete actions. Preserve branch and continuous action axes and the batch axis even when B = 1. |
| `rew`, `terminated`, `truncated`, `obs_next` | Rewards and flags have shape `[B]`. Each flag independently accepts booleans or integer `0/1`. The next observation has the same structure as `obs`. | TD reads rewards, termination flags and the final observation from replay starting at `ids`, even for one step. Policy gradients use the supplied rows and replay adjacency. |
| `info`, `info_next` | The current and next action masks, when needed, are `info["action_mask"]` and `info_next["action_mask"]`. `info["players"]["action_mask"]` takes precedence, with the same rule for `info_next`. True means legal. Use `[B, A]` or `[B, branches, A]` for A choices per branch. | Decisions use the current mask. TD uses the mask at the last transition's next observation from replay. Other diagnostics stay on the host. |
| `act_raw` | For continuous policy gradients, the sampled Gaussian vector before `tanh`, with the same shape as `act`. | The collector saves it during training. Keep it when importing a rollout. If omitted, learning can invert `tanh` only for actions strictly inside (−1, 1). Rounding near the bounds makes that approximation less accurate. SAC computes densities from fresh draws and needs no extra replay field. |
| `state`, `logp`, `value_old` | Memory **before** the recorded action, its behavior log probability and the old value estimate. Memory is batch-first. Each statistic has shape `[B]`. | PPO, including PPO used inside GAIL, retains the behavior statistics across epochs. Omit a statistic only if the behavior policy and inputs can reproduce it. See [recurrent training](#4-networks-actions-and-memory) for the initial memory. |
| `ids`, `end`, `history_len`, `weight` | `ids` is a separate array of B replay slots. `end` and `weight`, if supplied, have shape `[B]`. `history_len` is a single integer for the batch. | Use `ids` for chronology and priority feedback. On-policy learning needs `batch.end` from a full or indexed read. Reserve top-level `weight` for loss weights even on uniform replay. See [which terms use them](algorithms.md#replay-weights-and-priorities). See [sampling](#3-replay-history-and-sampling). |

Editing `batch.rew` changes the reward used by plain PG. TD reads the stored reward at every step. For a custom TD reward, apply the change to the selected trajectory before summing it, as with [HER and ICM](#returns-and-advantages). Keep the original data intact.

## 2. Environments, collection and batches

**Count environment steps, player actions and sampled rows separately.** One environment step can generate several player transitions. A transition can be sampled more than once. Initial observations and automatic resets contribute no transitions.

| Component | Observable behavior | Verification |
| --- | --- | --- |
| Vector environment | Follow the [EnvPool](https://envpool.readthedocs.io/en/latest/content/python_interface.html) contract of `async_reset`, `recv`, `send(action, env_id)`, and `close`. At most one command is outstanding per environment. Report the real final observation first. The next reset returns an initial observation only. | For deterministic environments and identical per-environment actions, compare serial, full-batch and partial results per environment. Check subprocess startup, error propagation and shutdown. A failed call must never become a successful transition. |
| Collector | Pair records by source, environment and player. Act on the observation and information available before the action. Preserve the true feedback. Reset placeholders bypass the policy. | Reorder arrivals across environments and players. Compare each player's actions and feedback to a serial trace. Each action completes exactly once, even with zero rewards and nonzero timers around resets. |
| Budgets and statistics | Set exactly one of `n_step` and `n_episode` to a positive integer. By default report all completions in the last batch. `exact=True` applies only to `n_episode` and returns exactly that many scores and lengths. Always count all completed steps, store all transitions if replay is attached, and carry over unfinished episodes. | Four environments run in full batches of four. With one-step episodes, `n_episode=10` takes 12 steps. Report 12 scores by default and 10 with `exact=True`. Test with and without storage, with unequal episode lengths and partial arrivals. Short episodes must not dominate exact evaluation. |
| Batch | Accept regular dictionaries. Use `Batch` for sampled rows and policy outputs, with top-level `b.obs` and `b["obs"]`, row selection `b[rows]` and row count `len(b)`. Use string keys for names that collide with methods. Nested dictionaries and tuples retain their structure. Preserve copyable metadata in `info`. | Test empty, single, boolean and repeated selections. For `b.obs.shape == (64, 4)`, `b[0].obs` has shape `(4,)`. Both `b[:1].obs` and `b[[0]].obs` have shape `(1, 4)`. Select `[2, 0, 2]` and check observations, memory, masks and weights. The window size stays unchanged. After the environment reuses its arrays, recorded values must still match. |

The current collector assigns episode quotas before collection and rotates the remainder across calls. In the example above the first two exact calls assign `[3,3,2,2]` then `[2,2,3,3]`. `drain=True` settles all outstanding commands, including any needed to fill a final receive batch. Neither option guarantees that every episode ended.

[Case 11](requirements.md#connecting-and-collecting-environments) is optional. `random=True` samples legal actions to prefill replay and drains outstanding actions. With one legal action it must always choose it. Warm-up before the trainer runs accrues no update credit. The next ordinary call resumes the bound policy.

For a custom vector environment, expose `len(env)` and `env.config["max_num_players"]` (1 for single-player tasks). The collector uses `env.action_space` for random actions and continuous bounds. `SubprocVectorEnv` sends and receives full batches in environment order.

`recv()` returns `(obs, rew, terminated, truncated, info)`. `info["env_id"]` lists distinct ready IDs from `0` to `len(env) - 1`. Each of the two flags has one boolean or integer `0/1` per environment. For [simultaneous players](https://github.com/sail-sg/envpool/blob/4886c7489732d61b31b503465d51c8877b10f127/docs/env/pettingzoo.rst#L16-L47), observations and rewards have one row per player. `info["players"]["env_id"]` maps those rows to environments and `info["players"]["id"]` identifies the player within each one. An adapter supplies missing player IDs.

The collector aligns shared information and episode boundaries with player rows. For ready environments `[2, 0]`, the player rows could have environment IDs `[2, 2, 0, 0]` and player IDs `[0, 1, 0, 1]`. On `send`, the outer `env_id` identifies the ready environments. `action["players"]["env_id"]` identifies the owner of each row of `action["players"]["action"]`. Preserve the player order and the two ID dtypes independently, also when collection resumes. Tianshou requires all players in one environment to finish together.

At `recv()` or offline import, represent observations as numeric or boolean arrays, optionally nested in string-keyed dictionaries and tuples. Every array has the same leading row dimension. Encode other task inputs before collection or import. For example, tokenize text and pad it with a validity mask. Use the same representation after reset, at every step and at the true final observation.

Keep the column structure, trailing shapes and dtypes consistent across writes. Diagnostics such as strings and records belong in `info`. For variable metadata use appropriately sized or object arrays. Replay snapshots data on write and deep-copies object arrays on read. Their elements must support `deepcopy`. Ordinary array slices in a `Batch` can be views.

Construction, column assignment and `update` turn regular lists into NumPy arrays, even within dictionaries and tuples. `Batch(obs=[1, 2])` has two rows. Pass NumPy array columns to `buffer.add` directly or wrap lists in `Batch` first. Arrays and tensors are shared by default. `Batch(batch_dict=data, copy=True)` deep-copies all columns, including keyword fields and nested objects.

`b.update(y)` and `b.update(batch=y)` merge columns. Extra keyword fields take precedence. For a name that conflicts with an argument, use a dictionary such as `Batch({"copy": flags})` or `b.update({"batch": ids})`.

`for row in b` yields `b[i]` in order. `b.keys()`, `b.values()` and `b.items()` yield names, whole columns and name–column pairs. `dict(b)` preserves the columns. `print(b)` shows names and data. `len(Batch())` is zero and `Batch()[0]` raises `IndexError`.

`batch, ids = buffer.sample(2)` returns a two-row `Batch` and an integer NumPy array of shape `(2,)`, as in 0.4.x. `buffer.sample(2)[0]` is the whole batch. `batch[0]` is its first row.

**Cross-module check.** At a time limit, only action 0 is legal at the current state and only action 1 at the final state. With reward 1, discount 0.5 and final Q values `[2, 10]`, the target is 6 even at the end of replay. Using the reset observation or the earlier mask would change it.

## 3. Replay, history and sampling

Capacity C, frames per observation K, history length L and return horizon n are positive integers. Use an append-only list of full observations as an independent reference. Give every write a unique test ID, including writes with identical observations.

| Component | Observable behavior | Verification |
| --- | --- | --- |
| `ReplayBuffer` | All environments share capacity. Evict in insertion order. Link consecutive rows only within one source, environment, player and episode. Pass `env_id=` to `add` for ordered data. | Compare against the last C rows after interleaving and wraparound. For `A0, B0, B1, A1`, A0 leads to A1. Omit the argument but keep the same IDs in `info`. Ask for multi-step returns and history. Each row then uses just its own transition. |
| Full and random sampling | `batch, ids = buffer.sample(n)` returns rows and their slot indices separately. Omit `n` or use `None` for all live rows sorted by environment, player and then time, or in insertion order for independent rows. Positive `n` draws with replacement, uniformly by default. | Match `batch[rows]` with `ids[rows]` when reordering, duplicating or grouping. Reserve `history_len` and `end` on write, plus `weight` for PER and `frame` for compressed frames. Preserve user columns such as `indices` and `version` and all these names inside `info`. |
| Sample lifetime | Finish all uses of the selected slots, including learning and priority feedback, before adding to or resetting the source buffer. The caller enforces this order. A slot used after a write or with another buffer can silently refer to different data. | Trace each trainer from sampling through learning and feedback. Fill four slots with `A0, A1, B0, B1`. Finish the update, add `B2`, then sample again. `A1` has no visible predecessor and `B1` leads to `B2`. |
| Frame stacks | Set `stack_num=K` to store Atari frames incrementally. Pass `env_id=` and supply overlapping stacks. Store one new frame per continuous step plus the boundary frames. Recover both current and next stacks. | Compare both stacks to the original pixels across life loss, reset, interleaving and wraparound. Extra stress cases include K = 1, starting mid-episode and capacity below K. |
| Training history | Sampling selects up to L consecutive observations ending at each anchor, within the same episode. L defaults to 1. The algorithm selects the reward horizon starting at that anchor. | Sample different lengths from the same replay with the same network. Check against a backward walk along each trajectory. Vary K, L and n independently, for example `4, 8, 3`. At fixed anchors, changing L preserves frame contents, rewards and sampling weights. |
| Priorities | Sample and update at the anchor. Write unweighted errors only where learning produced a signal. By default combine duplicates by maximum absolute error in this batch. | Enumerate probabilities and weights. Reordering duplicates changes nothing. An old priority signal of 9 followed by −2 and 3 yields 3. Moving the last step of a return cannot redirect the priority update. |

`buffer.add(batch)` stores independent rows, even if `info` includes environment IDs. For ordered data pass one integer per row via `env_id=` on every write. It must match any existing `info["env_id"]` and appears there on read. `info["players"]["id"]` distinguishes players. The collector supplies these IDs. An environment ID is local to one pool. Linking transitions by ID is a Tianshou replay convention. Currently `reset()` retains the column layout and choice of ordered or independent writes. The old top-level `stream` column is rejected.

For example, `buffer.add(batch, env_id=[0, 1, 1, 0])` in an empty buffer links slot 0 to 3 and slot 1 to 2 for single-player environments with no episode ends. Either `terminated` or `truncated` breaks the link. The next episode can reuse the same environment ID. Assign distinct IDs to independent sources or after a gap. The `ids` returned by `sample` are buffer slots.

`buffer[ids]` returns just the `Batch` in the given slot order, including duplicates. A boolean mask indexes the same slots. `buffer[i]` gives a row and `buffer[[i]]` gives a one-row batch. As in 0.4.x, `buffer[:]` reads all rows in trajectory order. Other slices address slots, so `buffer[:1]` selects slot 0 even after wraparound. To select the first row in trajectory order with a longer history, use `batch, ids = buffer.sample(history_len=L)` and take `batch[:1]` and `ids[:1]`. For rewards alone use `buffer.read(ids, fields=("rew",))` to skip observation reconstruction and sampling metadata.

Learning requires a nonempty batch. When learning from replay, pass one live slot per row as a one-dimensional NumPy integer array. Row `i` must come from `ids[i]`. Permuting valid slots alone can silently change targets and priorities. Full and indexed reads of transitions include `batch.end`, which marks rows with no visible successor in replay. See [policy updates](#returns-and-advantages) for gaps in a selection.

`buffer.prev(ids)` and `buffer.next(ids)` return the slot itself when there is no visible neighbor in that direction. `buffer.history(ids, L)` pads missing predecessors with `-1` so they do not become repeated inputs.

Repeated calls to `collect` on the same collector continue unfinished episodes. A new collector resets its environments and starts fresh trajectories for their IDs, even when reusing a saved buffer. Existing rows keep their final observations and both boundary flags. If handing a running environment to another collector, use `drain=True` on the last collection to finish any outstanding actions.

For example, save a CartPole replay after step 3 of an unfinished episode. Two consecutive steps earning 1 give a two-step reward of 1.99 at γ = 0.99. If the environment restarts after step 3, the target for step 3 is `1 + 0.99 * V(obs_next[2])`. The first reward after restart belongs to a new episode.

Uniform replay is the default. Supplying `alpha` enables [proportional PER](https://arxiv.org/abs/1511.05952). Here the combined absolute signal e gives mass `m = (e + ε)^α`, with `ε = 1e-6` and `α ≥ 0`. Draw with `P(i) = mᵢ / Σⱼ mⱼ`. The current weights `wᵢ = (minⱼ P(j) / P(i))^β` use all live rows and `β ≥ 0`. New rows inherit the current maximum mass, or 1 for an empty pool. With α = 0, sampling is uniform. With β = 0, weights are one. Widen the signal before taking its absolute value or raising it to a power. Choose exponents and magnitudes for which masses and their sum are finite and positive.

Only a random draw from PER adds importance weights. `buffer.set_beta(beta)` changes future weights and survives `reset()`. The method requires PER and a finite nonnegative β. Hold the random draws fixed and change β from 0 to 1. The indices and probabilities must stay the same and earlier batches must retain their weights.

## 4. Networks, actions and memory

At the network boundary, `obs` is a tensor or a dictionary or tuple of such inputs. Convert each observation leaf on the model's device, preserving the structure in live decisions, training histories and bootstrap inputs. The model chooses which fields to encode and in what order. The built-in MLP takes `[B, D]` vectors. Use `MLP(D, 1, cond=A)` for a critic with action width A. The Atari CNN takes `[B, C, 84, 84]` and expects floating-point pixels to be already scaled.

| Component | Observable behavior | Verification |
| --- | --- | --- |
| Network | Provide a three-layer MLP and an Atari CNN. A custom model can be called independently. A policy respects the model's public computation, including multiple outputs. | Swap two scores in a custom model. Check its standalone, collection and training calls. Use both separate and shared encoders in PPO. See [TRPO](algorithms.md#policy-gradients) for its parameter constraint. |
| Inputs and devices | For learning, move the model, targets and optimizer state together. Read action masks as needed and leave other metadata on the host. Floating observations and actions become `float32`. Integer and boolean observations keep their dtypes. `Atari.encoder` divides byte pixels by 255. Replay retains the original columns. | Represent the same trajectory as vectors and as nested fields. With equivalent encoders, compare decisions, losses and gradients. Check an integer category `[[[7]]]` and compare raw bytes with scaled pixels. After a device move compare the next update with an equivalent model on the destination. |
| Action selection | Apply the appropriate mask to random, exploratory, greedy and target choices. With finite continuous bounds the collector sends `low + (a + 1) * (high - low) / 2`, clipped to those bounds. Replay and log densities use the normalized action `a`. | If only action 0 is legal, it must win even for scores `[−2×10⁹, 5]`. Varying an illegal score with legal scores fixed cannot change the choice. If no action is legal, the environment must designate a valid fallback or the policy must fail. Check the squashed density. A stored action of 0.5 maps to 4 with bounds `[1, 5]`. |
| Live state | `policy(batch, state=h)` uses the explicit memory for this decision. Its result holds the next memory in `state`. Replay stores pre-action `state` when learning requires it. Resets affect only the players in that environment. Global environment state is separate from policy memory. | Interleave two histories with identical final observations and compare actions and memory to independent runs. Reset one and compare it to a fresh episode while the other continues. A training round boundary alone cannot end an episode. |
| Recurrent training | Unroll valid history from the chosen initial state. Truncate gradients outside the window and keep them connected inside it. The default loss and priority apply at the anchor. | Compare batched outputs, states and gradients with an independent step-by-step calculation. Vary padding and row order and undo the permutation. Use a model that genuinely depends on an earlier input. |
| Multiple models | Each stateful model keeps its own temporal state. Trying several action candidates during a decision advances time only once. | Use different online and target parameters and compare each to its own serial unroll. Changing candidate order or count while choosing the same action must preserve next-step memory. |

**[Case 24](requirements.md#swapping-networks-and-devices) changes only the network.** Use `y, next_state = net(obs, state=None)` for a single step. A feedforward model returns `(y, None)`. The [GRU and LSTM example](../../examples/recurrent.py) shows how to return memory. Keep the same inputs and prediction heads for each role. No sequence method, recurrent switch or network-declared history length is required. Assume a stable return structure. Equality between batched and sequential calls requires matching random draws and model state, and outputs independent of other rows. BatchNorm in training mode can violate the last condition.

- **Prediction heads.** Shared discrete PPO returns `((logits, value), h)`. Continuous PPO and SAC actors concatenate the mean and log standard deviation in `y`. In IQN and FQF the encoder carries memory and `QuantileHead` evaluates fractions. A recurrent [BCQ decoder](algorithms.md#imitation-and-offline-learning) must advance memory on `obs` alone and use `action=z` only for generating output.
- **Initial memory.** Each memory tensor is batch-first, including both LSTM tensors. The collector resets rows individually. A row of zeros must therefore behave like `state=None`.
- **Learning window.** Omitting `history_len` in `buffer.sample` must match setting it to 1. Gradients then stop at the current step. A longer window permits gradients through earlier steps. Changing the window leaves live state and feedforward results unchanged, including PyTorch random draws and running statistics.
- **Respect data boundaries.** Use only available predecessors from the same episode. Unordered transitions and demonstration pairs have no implied history.
- **Replay actual actions.** For `q, h = critic(obs, h, action=a)`, pair each past observation with `act` from the same replay slot. Continuous actions use replay coordinates. For an n-step bootstrap, include the actions from the anchor through the last transition before evaluating its `obs_next`. Only the final call receives the queried action `[B, A]` or candidates `[B, candidates, A]`. All candidates share the same history. Observation-only networks receive no action argument. No `prev_action` field is required.

For `hₜ = 2hₜ₋₁ + xₜ`, zero initial state and inputs `[1, 3]`, selecting the second step with `history_len=2` gives 5. Its input derivatives are 2 and 1. With `history_len=1` and a saved initial state of 1, the output is still 5, but no gradient flows to the first input.

For a critic that sums actions, replay `[-1, +1]` with `history_len=2`. At the second step the recorded action gives Q = 0. Querying the actor's action `0.5` gives Q = −0.5 with derivative 1 with respect to that action.

For recurrent on-policy learning, the collector records pre-action `state`. Start each window with the memory from its first row. For longer windows, read that memory from replay. If a manual rollout omits `state` for any recurrent network, each window must reach the episode's reset to reconstruct that network’s memory. An evicted predecessor also leaves a gap, so its absence alone cannot prove a reset. Before evaluating `obs_next`, advance the critic through the current observation, even with saved `logp` and `value_old`. See the [PPO check](algorithms.md#policy-gradients).

Off-policy and offline methods reconstruct the visible window from each model's initial state. With one step and zero initial memory, recurrent weights can have zero gradients. Estimating the final value still requires advancing each model to the actual final observation. A manual `buffer.read(ids)` without `history_len` has the same one-step window.

## 5. Policy updates

Replay determines which steps are consecutive. The algorithm determines the target and loss. TD methods share n-step returns and priority feedback. Policy gradients share return and advantage calculations. A change to one loss must preserve the rest of the update, including optimizer scheduling, without exposing history storage or requiring new collector or trainer calls.

Inspect the inputs to a TD target with `returns, metrics = policy.compute_nstep_return(batch, buffer, ids)`. `returns` includes `reward`, `discount`, `obs_next` and `mask_next`. `obs_next` can carry history that the algorithm unrolls. Do not pass it directly to `net`. Inspection applies HER and ICM without modifying the sample, replay, parameters, running statistics or optimizer state. HER and soft returns can draw fresh goals and actions, respectively. Overriding this inspection method alone does not change `learn`.

`learn` uses the same n-step calculation, trains ICM once if enabled and applies the policy loss. After a successful TD update it calls `buffer.update_weight(ids, errors)` once, with one finite, unweighted signal per sampled row. Uniform replay ignores this call. To test a loss override with two-step returns and PER, triple each per-row loss returned by `DQNPolicy.td_loss`. Given identical inputs and parameters, the loss and its gradients triple while priorities stay unchanged.

HER reads `achieved_goal` and replaces `desired_goal` before model encoding. In the [goal example](../../examples/goals.py), `observation` already contains the achieved goal. The example network concatenates `observation` and `desired_goal`. Other tasks can use additional fields. For discrete actions, `IntrinsicCuriosityModule(feature_net, feature_dim, action_dim)` trains an explicit encoder. Its `feature_net(obs)` returns a tensor of shape `[B, feature_dim]`. For images, one choice is `Atari.encoder()` with `feature_dim=512`. `rewards, loss = icm(batch)` returns the input rewards plus the exploration bonus and a differentiable loss. The algorithm steps the ICM optimizer. For each valid step the forward error is half the sum of squared feature differences. Detach the bonus used for policy learning. In the curiosity loss, train the encoder on both observations.

### Returns and advantages

For n-step TD, take up to n consecutive actions including the first boundary step. Let k be the number of steps used and j the final step, with `1 ≤ k ≤ n`. Both γ and λ are in `[0, 1]`. **Stopping a trajectory and suppressing its bootstrap are separate decisions.** The table applies when a value estimate is available. The [time-limit convention](https://arxiv.org/abs/1712.00378) assumes the limit is external to the task.

| Boundary | Later rewards or advantages | Bootstrap |
| --- | --- | --- |
| True termination, including both flags set | Stop | Suppress |
| External time limit only | Stop | Use the actual final observation and information |
| End of visible data or current rollout | Stop | Use the actual final observation and information |
| n-step horizon alone | End this return. GAE has its own boundary. | Use the actual final observation and information |

- **n-step returns.** TD methods default to `estimation_step=1`. For ordinary TD the accumulated reward is $R=\sum_{i=0}^{k-1}\gamma^i r_i$. A scalar target is `R + D × V(nextⱼ)` with D = 0 at true termination and γᵏ otherwise. When D is nonzero and the target needs an action, an empty mask in any branch is an error, even at a time limit. D = 0 needs no next action. Distributional methods transform the return distribution accordingly.
- **Soft n-step returns.** SAC, discrete SAC, REDQ and CQL with `soft_backup=True` add `α Σⱼ₌₁ᵏ⁻¹ γʲ H(π(·∣sⱼ))` to the accumulated reward. Use the same history, substituted goal and current legal set at each decision. The final state contributes entropy only through the bootstrap. See the [derivation and off-policy limitation](../references.md#soft-returns).
- **[GAE](https://arxiv.org/abs/1506.02438).** Use `δᵢ = rᵢ + γ V(nextᵢ) − V(i)`. Within a segment, reuse `V(i+1)` as `V(nextᵢ)`. At a cut, use the actual successor observation. At termination, omit its value. Use `Aᵢ = δᵢ` at a segment end and `Aᵢ = δᵢ + γλ Aᵢ₊₁` elsewhere. The value target is `Aᵢ + V(i)`.
- **Unused values.** A nonfinite terminal observation must not corrupt another row through batch statistics when evaluating the bootstrap. Keep the original data intact. ICM still needs a usable next observation to compute its reward. With γ = 0, GAE uses only the reward and current value. With λ = 0, a later residual cannot affect an earlier one.
- **Episodic PG without a baseline.** Each selected row needs every reward through termination or truncation. At a time limit this gives the observed return with no bootstrap. If any selected segment ends early or skips a required step, reject the rollout before any optimizer step. The trainer must keep the data.

| Component | Independent check | Cases to distinguish |
| --- | --- | --- |
| n-step | Sum each trajectory's rewards and compare reward, discount and final observation for each anchor. | With γ = 0.5, rewards `[1, 2]`, n = 3 and last value 8, the target is 2 at termination and 4 at truncation or the data boundary. Another player, environment or episode cannot affect it. A suppressed NaN value cannot contaminate the result. |
| GAE | Sum discounted residuals separately for each anchor. Let the collector and the current critic disagree on an intermediate value. | At λ = 0 only the current residual remains. At λ = 1 the intermediate values cancel and adding the current value gives the bootstrapped segment return. Huge values and NaNs in the next segment must stay there. |
| [HER](https://arxiv.org/abs/1707.01495) | Choose a future goal within the same player's episode and use it for the history, current and final observations. The callback returns `(reward, terminated)` with one reward and a boolean or integer `0/1` flag per row. | The original trajectory bounds the path. Relabelling can end it earlier. The returned flag determines bootstrapping for the new goal. Retain goal-independent terminations such as collisions. A terminal condition due solely to reaching the old goal can disappear. Check both cases and keep the original records intact. |
| [ICM](https://arxiv.org/abs/1705.05363) | With rewards `[0, 1]`, a bonus of 1 per step and γ = 0.5, the two-step reward is 2. Inspect it with a BatchNorm encoder and check parameters, gradients, running statistics and optimizer state. | Fit ICM once per `learn`, including when PPO repeats minibatches or recomputes advantages. Exclude steps after an HER termination. Reusing the batch must never accumulate bonuses. Keep environment returns and replay rewards intact. |
| Learning and feedback | Fix anchors, optimizer state, randomness and minibatch order. Calculate one update independently. | Compare losses, gradients, parameters, targets and priorities. Stop target gradients where required. Leave priorities alone without a learning signal. Only the sampled source receives feedback. |

For a PPO rollout with rewards `[1, 2, 4, 8]`, zero values, γ = 0.5 and λ = 1, select rows `[0, 1, 3]` in order. `policy.learn(buffer[ids], buffer=buffer, indices=ids)` uses replay adjacency to stop GAE at the gap. The raw advantages are `[2, 2, 8]`. Standalone `gae` takes the supplied `value` and `tail` directly. Its caller pairs `tail[i]` with `value[i+1]` within each segment. It receives no replay indices. Its caller must mark **every** segment end in the selected order, here `batch.end = [False, True, True]`.

## 6. Three training loops

`TrainStats` reports completed environment steps, episodes, sampled rows, policy updates and the last update’s metrics. One policy update can take several optimizer steps. Count those separately in algorithm checks or experiment logs when needed.

| Component | Observable behavior | Verification |
| --- | --- | --- |
| OnpolicyTrainer | Settle all actions from the behavior policy before updating. Keep unconsumed rows intact. This trainer starts with empty replay, learns once from the full rollout and clears it on success. | With five environments returning two at a time, check for missing or mixed rows. An undersized buffer raises before overwriting. A failed learning call leaves the rollout available for inspection. Earlier optimizer steps may already have changed the parameters. |
| OffpolicyTrainer | Reuse past data and allow outstanding actions between rounds. Resample for every update. With nonnegative fixed rate r and S completed, eligible steps from zero, schedule `floor(S × r)` updates. | Split the same eligible steps across calls and include batch overshoot. For example, 100,000 steps at 0.29 updates per step yield 29,000 updates. Reordering updates may change learned parameters. |
| OfflineTrainer | Learn from supplied data for a given update budget without a training environment. Sampling metadata can change. Preserve demonstrations. | Compare counts and updates to a hand-written loop over fixed data. Check the original records and avoid fabricating feedback or an environment. |
| Evaluation and statistics | Score a policy version on separate environments from fresh episodes. Evaluation can skip storage. A collector may continue its unfinished episodes when scoring the same version. | Give the old policy a head start in one environment. After switching policies, compare the scores to a run from reset. Training replay, live memory, unfinished episodes, normalization statistics, optimizer and counters must stay unchanged. |

`exact=True` limits which episodes are scored. It does not reset environments or track policy changes. When the policy changes, create a fresh evaluation collector. To reuse asynchronous evaluation environments, finish the previous collection with `drain=True` before the new collector resets them.

## 7. Extensions and composition

`MultiAgentPolicyManager(policies=[p, q, p])` assigns the same policy to players 0 and 2. Supply the environment separately to `Collector`.

| Component | Observable behavior | Verification |
| --- | --- | --- |
| Multi-agent | Give each player its own memory, even with shared weights. Each ready environment provides all N players with stable IDs `0..N-1` and a common episode boundary. Preserve the environment ID and dtype on send. Shared policies currently learn once from their combined rows. | Reorder players and compare actions, rewards, memory and priority updates by ID. Count one step for three simultaneous actions. Mark an opponent `requires_grad_(False).eval()`. After `team.eval().train()`, its weights, running statistics and evaluation mode must stay fixed. Only compare actions under the same random choices. |
| Model planning | A model can evaluate multiple candidate actions. Only the selected action reaches the environment. | Fix the model and candidates. A permutation preserves a unique optimum. Additional imagined steps cannot advance live state, environment counts or real replay. |
| Model-generated data | Start [short rollouts](https://arxiv.org/abs/1906.08253) from real observations. Preserve source and boundaries. A predicted termination suppresses the bootstrap. A simulation budget alone can retain it. | Give real and simulated experience overlapping local row numbers. After learning, check neighbors, weights, feedback and real step counts by source. |
| Experiment tools | Keep logging, normalization, storage and recovery in the experiment. Freeze observation and value statistics at evaluation. Save after a completed update. | Reload stacked frames, episode boundaries, priorities and serializable metadata. Resume learning. After an environment restart, verify that new feedback and replay links never refer to an old action. |

[Model-based examples](../../examples/modelbased.py) implement planning and short rollouts with `BasePolicy`. Their model, two-step search, separate buffers and two learning steps are example choices. Real and simulated data must stay distinguishable. While learning from one buffer, finish sampling and feedback before writing to it.

[Offline BC](../../examples/checkpoint.py) uses a PyTorch layer for observation statistics and resumes from model and optimizer state plus an update count. [PPO](../../examples/onpolicy.py) can scale value targets using running return statistics. Use `policy.eval()` for evaluation and restore the training mode afterwards. Keep other required state, such as a target update counter, temperature optimizer or the trainer’s fractional credit, when resuming those algorithms.

A replay file can include numerical arrays, strings and structured records. Python objects must support the chosen serializer, even if they can be deep-copied. The example pickles the entire allocated buffer for local use with the same code. Only load trusted files. Exact continuation midway through a run is optional and also requires restoring random generators, the environment, pending actions and the collector’s live state.

## 8. Verification

### Routine tests

- Keep the CPU tests runnable by module. Use short recorded trajectories and small, hand-checkable boundary cases. Exercise the real replay, policy, network and optimizer. Compare targets, losses, gradients or resulting parameters against an independent calculation. For a bug fix, include a case that fails before the fix. Avoid mocks, checks of implementation text and snapshots of default settings.
- Test environment interaction separately with real EnvPool and Python subprocesses. Check action and feedback pairing, episode boundaries, memory, and counts. Freezing the policies lets the test exercise online scheduling and replay lifetime without fitting a model. Check learning on fixed data. Routine tests require no GPU, downloads, end-to-end training or reward thresholds.
- Across the full `tianshou` package, require **at least 95% line coverage and 95% branch coverage separately** from these CPU tests. Report both by module and in total, plus elapsed time. Include unexecuted modules. Use the default coverage.py exclusions. Examples, benchmarks and end-to-end runs do not contribute. Investigate missed behavior before adding tests.

The [plan](../../PLAN.md#cpu-tests) has commands for the offline subset, the environment checks and the full coverage run.

After changes to the public API or tutorials, [build the documentation and run its examples](../../PLAN.md#build-the-documentation). Check signatures, internal references and the results of executable examples separately from CPU coverage.

### CartPole DQN convergence

Run the [three-seed CartPole-v1 DQN check](../../PLAN.md#cartpole-dqn-convergence) separately on CPU. Use the example's default MLP and training budget. For every seed, the final greedy policy must reach the environment's reward threshold on the mean raw return across fresh evaluation episodes with separate seeds.

### EnvPool convergence

Run the [three-seed MuJoCo InvertedPendulum-v5 PPO check](../../PLAN.md#envpool-convergence) separately on CPU using randomly initialized MLPs, continuous actions, partial EnvPool batches and `OnpolicyTrainer`. For each seed, require a mean raw return below the environment's reward threshold before training and at least that threshold at **both** later checks.

Use a separate pool with different seeds, fresh episodes, `policy.eval()` and `exact=True`. The plan fixes the seeds, budgets and evaluation points for both convergence checks. Report each mean, actual training steps and elapsed time. DQN covers discrete actions and PPO covers continuous actions. Both checks stay outside routine coverage.

### Acceptance procedure

1. Follow the changed call path and its immediate inputs and outputs. Start with a small case that fails on an incorrect implementation. Then vary capacities, permutations, boundaries and batch sizes. Save reproducible failing inputs. Record the source, objective, gradient boundaries and update order alongside the test. Coverage and convergence check different properties.
2. Before release, check [case 24](requirements.md#swapping-networks-and-devices) on short fixed trajectories for all 25 algorithms. Swap only the network between feedforward, GRU and LSTM. Compare the default window to 1, then try a longer window. Check at least three combinations against manual loops. [Case 20](requirements.md#replay-and-history) combines Atari DQN, frame stacking, recurrent history, n-step and PER. [Cases 04 and 05](requirements.md#running-an-experiment) combine asynchronous collection, shared recurrent PPO, GAE and an incomplete final minibatch. [Case 31](requirements.md#choosing-and-extending-algorithms) trains BC on pairs alone.
3. Compare identities, counts, masks and boundaries exactly. Choose numeric tolerances by dtype and operation before running. Freeze random samples for deterministic checks and test distributions separately. Two implementations can agree on the same mistake.
4. Compare designs after checking behavior. Count the modules touched to swap a network or change one loss. Time collection and learning together at fixed environment steps, sampled rows, optimizer steps, seeds and hardware. Count code including examples. Treat roughly ten lines as a tie and prefer the change that stays local.
