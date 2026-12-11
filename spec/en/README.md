# Tianshou core specification

[中文 · 核心行为规范](../zh/README.md) · [Runnable examples](../../examples/README.md)

Start with the [use cases](requirements.md#use-cases). The [requirements table](requirements.md#requirements) maps each case to a check here or in the [algorithm checks](algorithms.md). The [plan](../../PLAN.md) describes the implementation and validation work.

For independent checks, fix the model, configuration, data, optimizer state and random choices. Compare transitions and targets first, then compare updates in the same order.

Following [Section 2 and Figure 2 of the Tianshou paper](https://jmlr.org/papers/volume23/21-1127/21-1127.pdf#page=3), the collector pairs actions with feedback, replay stores experience and temporal relationships, policies decide how to act and learn, and trainers decide when to collect, reuse or retire data. A network change should leave the algorithm intact. A storage change should preserve the return formula. A different collection backend should work with the same training loop.

## 1. Scope and usage

Support three trainers, a standalone collector, EnvPool and a Python `SubprocVectorEnv`, ordinary PyTorch networks, recurrent training over finite histories, single-frame Atari storage, n-step returns, PER, GAE, HER, ICM, and [25 algorithms plus Double and Dueling options](algorithms.md). Multi-agent support covers simultaneous moves with stable player IDs. A dynamics model may plan actions or produce short rollouts. The scope excludes PSRL, a high-level configuration API, environment hooks, a separate asynchronous collector and a complete world-model training system.

The [requirements](requirements.md#requirements) define the minimum behavior. The tables here also describe the current implementation and how to check it. Values in worked examples can be varied. For example, the following script requests a three-step TD return explicitly. The default horizon is one.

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

# Evaluate separately without writing to training replay.
test_collector = Collector(policy, test_env)
policy.eval()
stats = test_collector.collect(n_episode=10, exact=True)
assert len(stats.returns) == 10
policy.train()

# Networks can run on their own. A feedforward model returns (y, None).
y, next_state = net(obs, state=None)
```

Bind the policy, environment and optional replay buffer once per collector. Without a buffer, collection reports statistics and skips storage. Both online trainers use the policy and buffer of their training collector. A manual loop should give the same result as the corresponding trainer.

`policy.update(size, buffer, history_len=L)` calls `buffer.sample` once, then `policy.learn(batch, buffer=buffer, indices=ids)`. For on-policy learning, use `batch, ids = buffer.sample()` or `policy.update(None, buffer)` to read a complete rollout. Direct learning uses the supplied rows without resampling. Replay supplies neighbors and receives priority feedback. BC can also learn directly from pairs.

## 2. Environments, collection and batches

**Count environment steps, player actions and sampled rows separately.** One environment step can generate several player transitions. A transition can be sampled more than once. Initial observations and automatic resets contribute no transitions.

| Component | Observable behavior | Verification |
| --- | --- | --- |
| Vector environment | Follow the [EnvPool](https://envpool.readthedocs.io/en/latest/content/python_interface.html) contract of `async_reset`, `recv`, `send(action, env_id)`, and `close`. At most one command is outstanding per environment. Report the real final observation first. The next reset returns an initial observation only. | For deterministic environments and identical per-environment actions, compare serial, full-batch and partial results per environment. Check subprocess startup, error propagation and shutdown. A failed call must never become a successful transition. |
| Collector | Pair records by source, environment and player. Act on the observation and information available before the action. Preserve the true feedback. Reset placeholders bypass the policy. | Reorder arrivals across environments and players. Compare each player's actions and feedback to a serial trace. Each action completes exactly once, even with zero rewards and nonzero timers around resets. |
| Budgets and statistics | Supply one positive integer budget. By default, finish the batch that reaches `n_step` or `n_episode` and report all completions. With `exact=True`, split the episode count evenly in advance. On the same collector, start the next remainder after the last recipient. Only assigned episodes contribute scores and lengths. Count all completed steps and store every transition if replay is attached. Unfinished episodes carry over. | Four simultaneous one-step environments complete 12 steps for `n_episode=10`. Report 12 episodes by default and 10 with `exact=True`. Consecutive exact quotas are `[3,3,2,2]` then `[2,2,3,3]`. Verify both modes with and without storage, uneven durations and partial arrivals. Reject `exact=True` with `n_step`. |
| Batch | Accept regular dictionaries. Use `Batch` for sampled rows and policy outputs, with top-level `b.obs` and `b["obs"]`, row selection `b[rows]` and row count `len(b)`. Use string keys for names that collide with methods. Nested dictionaries and tuples retain their structure. Preserve copyable metadata in `info`. | Test empty, single, boolean and repeated selections. For `b.obs.shape == (64, 4)`, `b[0].obs` has shape `(4,)`. Both `b[:1].obs` and `b[[0]].obs` have shape `(1, 4)`. Select `[2, 0, 2]` and check observations, memory, masks and weights. The window size stays unchanged. After the environment reuses its arrays, recorded values must still match. |

[Case 11](requirements.md#connecting-and-collecting-environments) is optional random warm-up. Sampling 128 times with replacement from two transitions yields at most two distinct records. Use `random=True` on the same collector to build a larger pool first. Existing data or a learned policy can also be used from the first step.

Make exactly one action legal. Warm-up must choose it and exclude reset placeholders from the step count. The current collector drains outstanding actions during random warm-up. Warm-up before the trainer runs accrues no update credit. The next call resumes the bound policy.

In EnvPool's `recv()`, `info["env_id"]` lists ready environments. For [simultaneous players](https://github.com/sail-sg/envpool/blob/4886c7489732d61b31b503465d51c8877b10f127/docs/env/pettingzoo.rst#L16-L47), `info["players"]["env_id"]` gives the environment of each player row. Tianshou also needs a stable `info["players"]["id"]` within each environment. Supply it in the adapter if the task omits it. The collector aligns environment fields with player rows before acting or writing to replay. For two players in each of environments `[2, 0]`, the row-level environment IDs might be `[2, 2, 0, 0]` and the player IDs `[0, 1, 0, 1]`.

Unmasked, equally weighted BC needs only `obs` and `act`, even with a recurrent model. Independent TD rows also need `rew`, `obs_next` and `terminated`. For ordered transitions include `truncated` and call `buffer.add(batch, env_id=env_ids)`. In `env.recv()` results and `buffer.add` inputs, each flag is a one-dimensional array of booleans or integers (`0` for false, `1` for true). The two arrays can have different dtypes. Supply `info` and `info_next` when the task needs masks or other data. The collector records both, along with any required pre-action memory and behavior statistics.

At `recv()` or offline import, represent observations as numeric or boolean arrays, optionally nested in string-keyed dictionaries and tuples. Every array has the same leading row dimension. Encode other task inputs before collection or import. For example, tokenize text and pad it with a validity mask. Use the same representation after reset, at every step and at the true final observation.

Keep the column structure, trailing shapes and dtypes consistent across writes. Diagnostics such as strings and records belong in `info`. For variable metadata use appropriately sized or object arrays. Replay snapshots data on write and deep-copies object arrays on read. Their elements must support `deepcopy`. Ordinary array slices in a `Batch` can be views.

`Batch(obs=[1, 2])` has two rows. Construction, column assignment and `update` convert regular list columns to NumPy arrays, including inside dictionaries and tuples. Pass NumPy array columns to `buffer.add` directly or wrap lists in `Batch` first. Keep per-row Python objects in an object array. Arrays and tensors are shared by default. `Batch(batch_dict=data, copy=True)` deep-copies the values, including keyword fields and nested mutable objects.

`b.update(batch=y)` and `b.update(y)` merge columns. Extra keyword fields take precedence. Pass literal column names that conflict with arguments in a dictionary, e.g. `Batch({"copy": flags})` or `b.update({"batch": ids})`.

The first axis indexes rows. `for row in b` yields `b[i]` in order. Use `b.keys()`, `b.values()` and `b.items()` for names, whole columns and name–column pairs. `dict(b)` keeps the column values. `print(b)` shows names and data. With three rows and two columns, `list(b)` has three entries and `list(b.keys())` has two. `len(Batch())` is zero and `Batch()[0]` raises `IndexError`.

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
| Training history | Sampling selects up to L consecutive observations ending at each anchor, within the same episode. L defaults to 1. The policy selects the reward horizon starting at that anchor. | Sample different lengths from the same replay with the same network. Check against a backward walk along each trajectory. Vary K, L and n independently, for example `4, 8, 3`. At fixed anchors, changing L preserves frame contents, rewards and sampling weights. |
| Priorities | Sample and update at the anchor. Write unweighted errors only where learning produced a signal. By default combine duplicates by maximum absolute error in this batch. | Enumerate probabilities and weights. Reordering duplicates changes nothing. An old priority signal of 9 followed by −2 and 3 yields 3. Moving the last step of a return cannot redirect the priority update. |

Use `buffer.add(batch)` for independent rows, even if `info` contains environment IDs. For consecutive steps, pass `env_id=` on every write. Supply one integer per row. Replay keeps it in `batch.info["env_id"]` on read. If already present on input, the values must agree. For multiple players, replay also uses `info["players"]["id"]`. `Collector` supplies the IDs automatically.

For example, `buffer.add(batch, env_id=[0, 1, 1, 0])` in an empty buffer links slot 0 to 3 and slot 1 to 2 for single-player environments with no episode ends. Either `terminated` or `truncated` breaks the link. The next episode can reuse the same environment ID. Assign distinct IDs to independent sources or after a gap. The `ids` returned by `sample` are buffer slots.

`buffer[ids]` returns just the `Batch` in the given slot order, including duplicates. A boolean mask indexes the same slots. `buffer[i]` gives a row and `buffer[[i]]` gives a one-row batch. As in 0.4.x, `buffer[:]` reads all rows in trajectory order. Other slices address slots, so `buffer[:1]` selects slot 0 even after wraparound. To select the first row in trajectory order with a longer history, use `batch, ids = buffer.sample(history_len=L)` and take `batch[:1]` and `ids[:1]`. For rewards alone use `buffer.read(ids, fields=("rew",))` to skip observation reconstruction and sampling metadata.

Learning requires a nonempty batch. For replay, pass one live slot per row in a one-dimensional NumPy integer array. Row `i` must come from slot `ids[i]`. The caller must keep both in the same order. A permutation of valid slots alone can silently change targets and priorities. Full and indexed reads of transitions include `batch.end`. It marks rows without a visible successor. GAE also stops at gaps in the selected rows. Only `terminated` suppresses bootstrapping at such a boundary.

`buffer.prev(ids)` and `buffer.next(ids)` return the slot itself when there is no visible neighbor in that direction. `buffer.history(ids, L)` pads missing predecessors with `-1` so they do not become repeated inputs.

Repeated calls to `collect` on the same collector continue unfinished episodes. A new collector resets its environments and starts fresh trajectories for their IDs, even when reusing a saved buffer. Existing rows keep their final observations and both boundary flags. If handing a running environment to another collector, use `drain=True` on the last collection to finish any outstanding actions.

For example, save a CartPole replay after step 3 of an unfinished episode. Two consecutive steps earning 1 give a two-step reward of 1.99 at γ = 0.99. If the environment restarts after step 3, the target for step 3 is `1 + 0.99 * V(obs_next[2])`. The first reward after restart belongs to a new episode.

Uniform replay is the default. Supplying `alpha` enables [proportional PER](https://arxiv.org/abs/1511.05952). Here the combined absolute error e gives mass `m = (e + ε)^α`, with `ε > 0` and `α ≥ 0`. Draw with `P(i) = mᵢ / Σⱼ mⱼ`. The current weights `wᵢ = (minⱼ P(j) / P(i))^β` use all live rows and `β ≥ 0`. New rows inherit the current maximum mass, or 1 for an empty pool. With α = 0, sampling is uniform. With β = 0, weights are one.

Only a random draw from PER adds importance weights. `buffer.set_beta(beta)` changes future weights and survives `reset()`. The method requires PER and a finite nonnegative β. Hold the random draws fixed and change β from 0 to 1. The indices and probabilities must stay the same and earlier batches must retain their weights.

## 4. Networks, actions and memory

At the network boundary, `obs` is a tensor or a dictionary or tuple of such inputs. The policy converts every observation leaf on its device, preserving the structure in live decisions, training histories and bootstrap inputs. The model chooses which fields to encode and in what order. The built-in MLP takes `[B, D]` vectors. Use `MLP(D, 1, cond=A)` for a critic with action width A. The Atari CNN takes `[B, C, 84, 84]` and expects floating-point pixels to be already scaled.

| Component | Observable behavior | Verification |
| --- | --- | --- |
| Network | Provide a three-layer MLP and an Atari CNN. The [GRU and LSTM example](../../examples/recurrent.py) uses the same single-step interface. Users can call their own feedforward or recurrent models independently. Respect the public model computation, including multiple output heads. | Give a model a forward pass that swaps two scores. Compare standalone, collection and training calls. Swap models in independent and shared actor/critic setups without changing the algorithm or trainer. A second prediction head is distinct from hidden state. |
| Inputs and devices | Move the model, targets and optimizer state together. Read action masks as needed and leave other metadata on the host. Floating observations and actions become `float32`. Integer and boolean observations keep their dtypes. `Atari.encoder` divides byte pixels by 255. Replay retains the original columns. | Represent the same trajectory as vectors and as nested fields. With equivalent encoders, compare decisions, losses and gradients. Check an integer category `[[[7]]]` and compare raw bytes with scaled pixels. After a device move compare the next update with an equivalent model on the destination. |
| Action selection | A policy can act independently. Respect the applicable mask during random, exploratory, greedy and target selection. | Match direct decisions to a collector trace given the same choices. If only action 0 is legal, it must win even for scores `[−2×10⁹, 5]`. Changing an illegal score has no effect. An empty decision mask needs an explicit environment fallback or an error. For continuous control, check the squashed-action log density in replay coordinates. A stored action of 0.5 maps to 4 in an environment with bounds `[1, 5]`. |
| Live state | `policy(batch, state=h)` uses the explicit memory for this decision. Its result holds the next memory in `state`. Replay stores pre-action `state` when learning requires it. Resets affect only the players in that environment. Global environment state is separate from policy memory. | Interleave two histories with identical final observations and compare actions and memory to independent runs. Reset one and compare it to a fresh episode while the other continues. A training round boundary alone cannot end an episode. |
| Recurrent training | Unroll valid history from the chosen initial state. Truncate gradients outside the window and keep them connected inside it. The default loss and priority apply at the anchor. | Compare batched outputs, states and gradients with an independent step-by-step calculation. Vary padding and row order and undo the permutation. Use a model that genuinely depends on an earlier input. |
| Multiple models | Each stateful model keeps its own temporal state. Trying several action candidates during a decision advances time only once. | Use different online and target parameters and compare each to its own serial unroll. Changing candidate order or count while choosing the same action must preserve next-step memory. |

**[Case 24](requirements.md#swapping-networks-and-devices) changes only network construction.** For [every algorithm](algorithms.md), run the same script with a feedforward model, GRU and LSTM. Retain task inputs and outputs. Use `y, state = net(obs, state)`, with `None` allowed initially. A feedforward model returns `(y, None)`. Action-conditioned critics retain their action input. A network that accepts only single-step observations must work without packed sequences, a second sequence interface, manual memory transfer, a recurrent switch or a network-declared history length.

- **Keep calls fixed.** Use identical policy, collector, replay and trainer arguments and call order. First omit `history_len`, then repeat with an explicit window held fixed across models. Check GRU states and both LSTM tensors for each player. Resetting one environment must leave the others unchanged.
- **Initial memory.** Each memory tensor has the batch dimension first. The collector resets individual rows to zero, so an all-zero row must behave like `state=None`. This works for standard GRUs and LSTMs. A model with a nonzero initial state can return the offset from that state and restore it internally.
- **Check learning.** Omitting `history_len` in `buffer.sample` must match setting it to 1. In that case, gradients do not flow back to earlier observations. For a longer window, compare outputs and gradients with a step-by-step calculation. Changing the window leaves live state and feedforward results unchanged. Probing a model must leave random generators and running statistics unchanged.
- **Respect data boundaries.** Use only available predecessors from the same episode. Unordered transitions and demonstration pairs have no implied history.
- **Replay actual actions.** For `q, h = critic(obs, h, action=a)`, pair each past observation with `act` from the same replay slot. Continuous actions use replay coordinates. For an n-step bootstrap, include the actions from the anchor through the last transition before evaluating its `obs_next`. Only the final call receives the queried action `[B, A]` or candidates `[B, K, A]`. All candidates share the same history. Observation-only networks receive no action argument. No `prev_action` field is required.

For `hₜ = 2hₜ₋₁ + xₜ`, zero initial state and inputs `[1, 3]`, selecting the second step with `history_len=2` gives 5. Its input derivatives are 2 and 1. With `history_len=1` and a saved initial state of 1, the output is still 5, but no gradient flows to the first input.

For a critic that sums actions, replay `[-1, +1]` with `history_len=2`. At the second step the recorded action gives Q = 0. Querying the actor's action `0.5` gives Q = −0.5 with derivative 1 with respect to that action.

On-policy training normally starts from the saved behavior state just before the window. Off-policy and offline training reconstruct the visible window from the model’s initial state. A one-step window starting from zero can give zero gradients to recurrent weights. To learn across observations, request a longer window in `sample`. For a bootstrap, extend each model’s own history to the actual final observation.

## 5. Policy updates

`ReplayBuffer` determines temporal adjacency. Policies decide how to use it. TD methods share n-step returns. Policy gradients share return and advantage calculations. A new algorithm can specialize its action distribution, estimate, target or loss through shared functions or inheritance. `update` samples once and calls `learn`. The TD family computes returns before its loss and writes priorities once after a successful step. PPO prepares the rollout before optimizing minibatches. Override a loss to reuse these steps.

To inspect TD returns, call `returns, metrics = policy.compute_nstep_return(batch, buffer, ids)`. It reads rewards and terminations from replay starting at `ids`. It returns the accumulated reward, bootstrap discount, final model input with the requested history, and action mask. It applies any configured HER and ICM without modifying the sample, replay, model parameters, running statistics or optimizer state. HER can draw a different goal on each call.

`learn` uses the same return calculation, fits ICM once if enabled, and applies the policy loss. It then calls `buffer.update_weight(ids, errors)` with one finite, unweighted error per selected row, in the same order. Uniform replay ignores this call. The original goals and rewards stay intact.

HER reads `achieved_goal` and replaces `desired_goal` before model encoding. In the [goal example](../../examples/goals.py), `observation` already contains the achieved goal. The example network concatenates `observation` and `desired_goal`. Other tasks can use additional fields. For discrete actions, `IntrinsicCuriosityModule(feature_net, feature_dim, action_dim)` trains an explicit encoder. Its `feature_net(obs)` returns a tensor of shape `[B, feature_dim]`. For images, one choice is `Atari.encoder()` with `feature_dim=512`. `rewards, loss = icm(batch)` returns the input rewards plus the exploration bonus and a differentiable loss. The policy runs the ICM optimizer.

### Returns and advantages

From an anchor take at most n consecutive actions, including the first boundary step. Let k be the number of steps used and j the final step, with `1 ≤ k ≤ n`. Both γ and λ are in `[0, 1]`. **Stopping reward accumulation and suppressing a bootstrap are independent decisions.** The [time-limit convention](https://arxiv.org/abs/1712.00378) assumes the limit is external to the task.

| Boundary | Later rewards or advantages | Bootstrap |
| --- | --- | --- |
| True termination, including both flags set | Stop | Suppress |
| External time limit only | Stop | Use the actual final observation and information |
| End of visible data or current rollout | Stop | Use the actual final observation and information |
| n-step horizon alone | End this return. GAE has its own boundary. | Use the actual final observation and information |

- **n-step returns.** TD policies default to `estimation_step=1`. The accumulated reward is $R=\sum_{i=0}^{k-1}\gamma^i r_i$. A scalar target is `R + D × V(nextⱼ)` with D = 0 at true termination and γᵏ otherwise. When D is nonzero and the target needs an action, an empty mask in any branch is an error, even at a time limit. D = 0 needs no next action. Distributional methods transform the return distribution accordingly.
- **[GAE](https://arxiv.org/abs/1506.02438).** Use `δᵢ = rᵢ + γ V(nextᵢ) − V(i)` and omit the next value at a true termination. Use `Aᵢ = δᵢ` at a segment end and `Aᵢ = δᵢ + γλ Aᵢ₊₁` elsewhere. The value target is `Aᵢ + V(i)`. Baseline-free PG using complete episodic returns must wait for the episode to end.

| Component | Independent check | Cases to distinguish |
| --- | --- | --- |
| n-step | Sum each trajectory's rewards and compare reward, discount and final observation for each anchor. | With γ = 0.5, rewards `[1, 2]`, n = 3 and last value 8, the target is 2 at termination and 4 at truncation or the data boundary. Another player, environment or episode cannot affect it. A suppressed NaN value cannot contaminate the result. |
| GAE | Sum discounted residuals separately for each anchor. | At λ = 0 only the current residual remains. With λ = 1 and consistent adjacent values, adding the current value gives the bootstrapped segment return. Huge values and NaNs in the next segment must stay there. |
| [HER](https://arxiv.org/abs/1707.01495) | Fix the relabelled goal and compute rewards and terminations by hand along the learning path. | Future goals must be reachable within the same player episode. Use the goal for history, current and final observations. The HER callback returns `(reward, terminated)`. Its `terminated` vector can use booleans or integer `0/1` regardless of the stored dtype. A new termination can shorten the path. Relabelling cannot extend it past a real boundary. Reuse the same batch in `learn` and check its original goals, rewards and other fields. |
| [ICM](https://arxiv.org/abs/1705.05363) | With rewards `[0, 1]`, a bonus of 1 per step and γ = 0.5, the two-step reward is 2. Inspect it with a BatchNorm encoder and check parameters, gradients, running statistics and optimizer state. | Fit ICM once per `learn`, including when PPO repeats minibatches or recomputes advantages. Exclude steps after an HER termination. Reusing the batch must never accumulate bonuses. Keep environment returns and replay rewards intact. |
| Learning and feedback | Fix anchors, optimizer state, randomness and minibatch order. Calculate one update independently. | Compare losses, gradients, parameters, targets and priorities. Stop target gradients where required. Leave priorities alone without a learning signal. Only the sampled source receives feedback. |

[Cases 34 and 35](requirements.md#choosing-and-extending-algorithms) use `OfflineTrainer`. Share return calculation and priority feedback where the objectives call for them. Check each method’s candidates, estimates and losses in the [algorithm checks](algorithms.md#imitation-and-offline-learning).

## 6. Three training loops

`TrainStats` reports completed environment steps, episodes, sampled rows, policy updates and the last update’s metrics. One policy update can take several optimizer steps. Count those separately in algorithm checks or experiment logs when needed.

| Component | Observable behavior | Verification |
| --- | --- | --- |
| OnpolicyTrainer | Settle all actions from the behavior policy before updating. Keep unconsumed rows intact. This trainer starts with empty replay, learns once from the full rollout and clears it on success. | With five environments returning two at a time, check for missing or mixed rows. An undersized buffer raises before overwriting. A failed learning call leaves the rollout available for inspection. Earlier optimizer steps may already have changed the parameters. |
| OffpolicyTrainer | Reuse past data and allow outstanding actions between rounds. Resample for every update. With nonnegative fixed rate r and S completed, eligible steps from zero, schedule `floor(S × r)` updates. | Split the same eligible steps across calls and include batch overshoot. For example, 100,000 steps at 0.29 updates per step yield 29,000 updates. Reordering updates may change learned parameters. |
| OfflineTrainer | Learn from supplied data for a given update budget without a training environment. Sampling metadata can change. Preserve demonstrations. | Compare counts and updates to a hand-written loop over fixed data. Check the original records and avoid fabricating feedback or an environment. |
| Evaluation and statistics | Evaluation can skip storage entirely. Isolate its data, state and counts from training. | Use a separate evaluation collector. Check that training replay, unfinished episodes, memory, normalization statistics, optimizer and counters are unchanged. In a controlled test, hold the training randomness fixed and compare the next update. |

PPO computes GAE before shuffling rows and slot indices together. In `policy.learn(buffer[ids], buffer=buffer, indices=ids)`, a gap in the selected trajectory stops the recursion. For rewards `[1, 2, 4, 8]`, zero values, γ = 0.5 and λ = 1, selecting rows `[0, 1, 3]` in order gives raw advantages `[2, 2, 8]`. PPO normalizes these for the policy loss within each minibatch by default. It keeps the last partial minibatch and leaves a single advantage unchanged.

## 7. Extensions and composition

`MultiAgentPolicyManager(policies=[p, q, p])` assigns the same policy to players 0 and 2. Supply the environment separately to `Collector`.

| Component | Observable behavior | Verification |
| --- | --- | --- |
| Multi-agent | Route simultaneous players to shared, independent or frozen policies. Keep each action, reward and memory with its player. The environment adapter maps stable IDs to positions `0..N-1` and returns all N players of each ready environment. Commands preserve the environment ID and its dtype for every player, even if player IDs use a wider integer type. Currently a shared policy learns once from its combined rows. | Permute players and compare by ID. Three simultaneous actions count as one environment step. Check that frozen parameters stay fixed and priorities go to the right rows. For an extra check, mix a GRU and an LSTM and compare to independent decisions. |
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

### CartPole DQN convergence

Run the [CartPole-v1 example](../../PLAN.md#cartpole-dqn-convergence) separately on CPU with the default MLP and seed (7), then with seeds 2 and 3. After 100 rounds, evaluate the final greedy policy over exactly 100 episodes in fresh Gymnasium environments with different seeds. For each run, the mean of the unmodified returns must reach the environment's reward threshold (475).

### EnvPool convergence

Run [PPO on CartPole-v1](../../PLAN.md#envpool-convergence) separately on CPU. For each seed (0, 1, 2), start with randomly initialized MLPs. Use an `OnpolicyTrainer` with 16 EnvPool environments returning batches of 8. Train for 50 rounds of at least 1,024 completed steps each.

Evaluate before training and after rounds 40 and 50. Use a separate pool with different seeds, fresh episodes, `policy.eval()` and `collect(n_episode=100, exact=True)`. Average the unmodified episode returns. For **each seed**, the initial mean must be below the environment's reward threshold (475) and **both** later means must reach it. Report each mean, actual training steps and elapsed time. This checks learning on one task and stays outside routine coverage.

### Acceptance procedure

1. Follow the changed call path and its immediate inputs and outputs. Start with a small case that fails on an incorrect implementation. Then vary capacities, permutations, boundaries and batch sizes. Save reproducible failing inputs.
2. For release validation, check at least three combined paths against manual loops. [Case 20](requirements.md#replay-and-history) combines Atari DQN, frame stacking, recurrent history, n-step and PER. [Cases 04 and 05](requirements.md#running-an-experiment) combine asynchronous collection, shared recurrent PPO, GAE and an incomplete final minibatch. [Case 31](requirements.md#choosing-and-extending-algorithms) trains BC on pairs alone.
3. Compare identities, counts, masks and boundaries exactly. Choose numeric tolerances by dtype and operation before running. Freeze random samples for deterministic checks and test distributions separately. Two implementations can agree on the same mistake.
4. After behavioral checks pass, compare maintenance cost, end-to-end throughput and line count at matched workload. Treat about ten lines as a tie and favor the design that localizes routine changes. Learning quality requires separate multi-seed evaluation.
