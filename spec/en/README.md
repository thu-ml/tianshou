# Tianshou core specification

[中文 · 核心行为规范](../zh/README.md) · [Runnable examples](../../examples/README.md)

Start with the [use cases](requirements.md#use-cases). The [requirements table](requirements.md#requirements) maps each case to a check here or in the [algorithm checks](algorithms.md). The [plan](../../PLAN.md) describes the implementation and validation work.

**Given identical models, parameters, optimizer state, configuration, environment events and random choices, which transitions, targets and updates should two implementations agree on?** Each section defines observable behavior and gives a way to distinguish a correct implementation from a plausible mistake. Run the updates in the same order.

Following [Section 2 and Figure 2 of the Tianshou paper](https://jmlr.org/papers/volume23/21-1127/21-1127.pdf#page=3), the collector pairs actions with feedback, replay stores experience and temporal relationships, policies decide how to act and learn, and trainers decide when to collect, reuse or retire data. A network change should leave the algorithm intact. A storage change should preserve the return formula. A different collection backend should work with the same training loop.

## 1. Scope and usage

Support three trainers, a standalone collector, EnvPool and a Python `SubprocVectorEnv`, ordinary PyTorch networks, recurrent training over finite histories, single-frame Atari storage, n-step returns, PER, GAE, HER, ICM, and [25 algorithms plus Double and Dueling options](algorithms.md). Multi-agent support covers simultaneous moves with stable player IDs. A dynamics model may plan actions or produce short rollouts. The scope excludes PSRL, a high-level configuration API, environment hooks, a separate asynchronous collector and a complete world-model training system.

The tables define acceptance criteria. A default applies to the specified mode. Document how alternatives change the results. The following calls illustrate the intended usage. Names, argument order and example values can change.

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
batch = buffer.sample(256, history_len=8)
metrics = policy.learn(batch[:128], buffer=buffer)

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

`policy.update(size, buffer, history_len=L)` draws one batch and calls `policy.learn(batch, buffer=buffer)`. Passing `None` for the size selects every row in stream order. A caller supplying an existing batch gets the same learning step with no resampling. On-policy updates require a rollout from `buffer.sample()` or `policy.update(None, buffer)`. GAE stops at a gap in the selected rows. For rewards `[1, 2, 4, 8]`, zero values, γ = 0.5 and λ = 1, selecting `[0, 1, 3]` gives advantages `[2, 2, 8]`. The buffer supplies trajectory neighbors and receives priority feedback. Demonstration pairs can go straight to `bc.learn`.

## 2. Environments, collection and batches

**Count environment steps, player actions and sampled rows separately.** One environment step can generate several player transitions. A transition can be sampled more than once. Initial observations and automatic resets contribute no transitions.

| Component | Observable behavior | Verification |
| --- | --- | --- |
| Vector environment | Follow the [EnvPool](https://envpool.readthedocs.io/en/latest/content/python_interface.html) contract of `async_reset`, `recv`, `send(action, env_id)`, and `close`. At most one command is outstanding per environment. Report the real final observation first. The next reset returns an initial observation only. | For deterministic environments and identical per-environment actions, compare serial, full-batch and partial results per stream. Check subprocess startup, error propagation and shutdown. A failed call must never become a successful transition. |
| Collector | Pair records by source, environment and player. Act on the observation and information available before the action. Preserve the true feedback. Reset placeholders bypass the policy. | Keep each stream's actions and feedback fixed, permute arrivals between streams, and compare each stream to a serial trace. Each action completes exactly once, even with zero rewards and nonzero timers around resets. |
| Budgets and statistics | Supply one positive integer budget. By default `n_step` and `n_episode` are minimums. Include all completions from the last batch. With `exact=True`, split `n_episode` evenly among environments in advance and give any remainder to the lowest environment IDs. Report only the assigned returns and lengths. Count every completed step and store every transition if replay is attached. Unfinished episodes carry over. | Four simultaneous one-step environments and `n_episode=10` yield twelve steps. Report twelve episodes by default and ten with `exact=True` from quotas [3, 3, 2, 2]. Check both cases with and without replay. A buffer receives twelve rows in either case. Reject `exact=True` with `n_step`. Repeat with unequal lengths, reordered partial batches, resets and multiple players. |
| Batch | Accept regular dictionaries. Sampling and inference return a `Batch` with top-level `b.obs` and `b["obs"]`, row selection `b[ids]` and row count `len(b)`. Use string keys for names that collide with methods. Nested dictionaries and tuples retain their structure. Preserve copyable metadata in `info`. | Test empty, single-row, boolean and repeated selections. With `b.obs.shape == (64, 4)`, `b[0].obs` has shape `(4,)` like `b.obs[0]`. Both `b[:1].obs` and `b[[0]].obs` have shape `(1, 4)`. Reorder with `[2, 0, 2]` and check observations, memory, masks, weights and indices against individual reads. Keep `buffer_version` and `history_len` unchanged. Check that reused arrays or edits to sampled objects leave storage intact. |

[Case 11](requirements.md#connecting-and-collecting-environments) is optional random warm-up. Sampling 128 times with replacement from two transitions yields at most two distinct records. Use `random=True` on the same collector to build a larger pool first. Existing data or a learned policy can also be used from the first step.

Make exactly one action valid in some states. Warm-up must choose it, ignore reset placeholders in step counts and finish all outstanding actions before returning. It performs no learning and incurs no future updates for these steps. The next call uses the original policy and keeps the collected data available.

The minimum fields depend on the task. Unmasked feedforward BC needs only observations and actions. Online experience must recover the observations and relevant information on both sides of an action, the action, reward, termination and truncation. Trajectory use requires source, ordering and boundaries. Recover behavior-policy quantities and window initial states when needed. Lossless reconstruction is acceptable.

**Cross-module check.** At a time limit, only action 0 is legal at the current state and only action 1 at the final state. With reward 1, discount 0.5 and final Q values `[2, 10]`, the target is 6 even at the end of replay. Using the reset observation or the earlier mask would change it.

## 3. Replay, history and sampling

Capacity C, frames per observation K, history length L and return horizon n are positive integers. Use an append-only list of full observations as an independent reference. Give every write a unique test ID, including writes with identical observations.

| Component | Observable behavior | Verification |
| --- | --- | --- |
| `ReplayBuffer` | Bounded replay evicts globally in insertion order by default. Neighbors must be consecutive, visible steps from the same source, environment, player and episode. | Compare against the last C rows after interleaving, wrapping, clearing and refilling. For `A0, B0, B1, A1` the successor of A0 is A1. A gap ends the segment. Never skip a missing step or count the last reward twice. |
| Full and random sampling | A full read covers each row once in stream order. Random sampling is uniform with replacement by default. `batch.buffer_indices[i]` is the slot of row `i`. The batch shares one `buffer_version` identifying the source buffer, its last reset and the number of rows written at sampling. | Shuffle, slice, repeat and group rows. Keep the slots aligned and the version unchanged. Preserve user columns `indices` and `version`. Reject top-level `buffer_indices` and `buffer_version` before writing. |
| Sample lifetime | Writes between sampling and learning are allowed. Keep n-step, HER and GAE within the trajectory visible at sampling. If any selected row or any step then visible in its requested history is evicted, reject the selection before updating any parameters. Priority feedback only requires the selected rows. Both operations reject a foreign buffer or an intervening reset. Serialize writes and learning. | Fill four slots with `A0, A1, B0, B1` and sample with `history_len=2`. Adding `B2` evicts `A0`. Reject learning on `A1` but accept its priority update. Both B rows are usable and their trajectory still ends at `B1`. A fresh sample can see `B2`. |
| Frame stacks | K counts frames in one observation. Atari storage adds one frame per continuous step plus segment boundary data. Recover both current and next stacks. | Compare both stacks pixel by pixel against uncompressed data for K = 1, capacity below K, interleaving, life loss, resets, mid-episode starts and overwrite. Check incremental storage over a long unbroken segment. |
| Training history | Sampling selects the last L observations up to and including each anchor, in chronological order, stopping at invisible predecessors and episode boundaries. The policy selects the reward horizon starting at that anchor. | Sample different lengths from the same replay with the same network. Check against a backward walk per stream. Vary K, L and n independently, for example `4, 8, 3`. At fixed anchors, changing L preserves frame contents, rewards and sampling weights. |
| Priorities | Sample and update at the anchor. Write unweighted errors only where learning produced a signal. By default combine duplicates by maximum absolute error in this batch. | Enumerate probabilities and weights. Reordering duplicates changes nothing. An old priority signal of 9 followed by −2 and 3 yields 3. Moving the last step of a return cannot redirect the priority update. |

The requested history is checked even for a feedforward model. Use `history_len=1` to require only the anchor. For a custom return, call `at = buffer.check(batch)` and follow `buffer.next(ids, at=at)` from `batch.buffer_indices`. Do not write to the buffer during the calculation.

The default is [proportional PER](https://arxiv.org/abs/1511.05952). For combined absolute error e, mass `m = (e + ε)^α`, with `ε > 0` and `α ≥ 0`. Sample with `P(i) = mᵢ / Σⱼ mⱼ`. Compute importance weights `wᵢ = (minⱼ P(j) / P(i))^β` over the live pool, with `β ≥ 0`. New rows inherit the current maximum mass, or 1 for an empty pool. Setting α to zero gives uniform sampling. Setting β to zero gives unit weights. Set statistical tolerances for empirical frequencies before drawing samples.

## 4. Networks, actions and memory

| Component | Observable behavior | Verification |
| --- | --- | --- |
| Network | Provide a three-layer MLP and an Atari CNN. The [GRU and LSTM example](../../examples/recurrent.py) uses the same single-step interface. Users can call their own feedforward or recurrent models independently. Respect the public model computation, including multiple output heads. | Give a model a forward pass that swaps two scores. Compare standalone, collection and training calls. Swap models in independent and shared actor/critic setups without changing the algorithm or trainer. A second prediction head is distinct from hidden state. |
| Inputs and devices | The model defines input semantics. Apply preprocessing once. Preserve ordinary nested observations. Metadata can stay off the device. | Mix images, integer categories and nested information and inspect network inputs. Preserve class IDs as such. After device migration or restoration, compare outputs and one update with an equivalent model on the destination. |
| Action selection | A policy can act independently. Respect the applicable mask during random, exploratory, greedy and target selection. | Match direct decisions to a collector trace given the same choices. If only action 0 is legal, it must win even for scores `[−2×10⁹, 5]`. Changing an illegal score has no effect. An empty decision mask needs an explicit environment fallback or an error. Check continuous bounds and transformed log densities. |
| Live state | `policy(batch, state=h)` uses the explicit memory for this decision. Its result holds the next memory in `state`. Replay stores pre-action `state` when learning requires it. Resets affect only the corresponding stream. Global environment state is separate from policy memory. | Interleave two histories with identical final observations and compare actions and memory to independent runs. Reset one and compare it to a fresh stream while the other continues. A training round boundary alone cannot end an episode. |
| Recurrent training | Unroll valid history from the chosen initial state. Truncate gradients outside the window and keep them connected inside it. The default loss and priority apply at the anchor. | Compare batched outputs, states and gradients with an independent step-by-step calculation. Vary padding and row order and undo the permutation. Use a model that genuinely depends on an earlier input. |
| Multiple models | Each stateful model keeps its own temporal state. Trying several action candidates during a decision advances time only once. | Use different online and target parameters and compare each to its own serial unroll. Changing candidate order or count while choosing the same action must preserve next-step memory. |

**[Case 24](requirements.md#swapping-networks-and-devices) changes only network construction.** For [every algorithm](algorithms.md), run the same script with a feedforward model, GRU and LSTM. Retain task inputs and outputs. Use `y, state = net(obs, state)`, with `None` allowed initially. A feedforward model returns `(y, None)`. Action-conditioned critics retain their action input. A network that accepts only single-step observations must work without packed sequences, a second sequence interface, manual memory transfer, a recurrent switch or a network-declared history length.

- **Keep calls fixed.** Use identical policy, collector, replay and trainer arguments and call order. First omit `history_len`, then repeat with an explicit window held fixed across models. Check GRU states and both LSTM tensors per stream. Resetting one environment must leave the others unchanged.
- **Check learning.** With continuous data, the default finite recurrent window includes available predecessors. Compare outputs, input gradients and parameter gradients with a serial model that depends on earlier inputs. Reading more history must preserve feedforward results. Check that identifying model behavior consumes no extra random numbers and updates no extra running statistics. Resolve the default or explicit length at sampling time. The implementation can defer or skip reads while respecting the chosen length.
- **Respect data boundaries.** An explicit length wins. A one-step window or an anchor with no visible predecessor permits single-step learning. Unordered BC pairs carry no implied chronology.

For `hₜ = 2hₜ₋₁ + xₜ`, zero initial state and inputs `[1, 3]`, the final output is 5. Its input derivatives are 2 and 1. Restarting from a stored state at every step could produce 5 while losing the first gradient. Also check that gradients stop at the beginning of the window.

By default, on-policy training starts from the behavior state immediately before the first step of the window. Long-lived replay and offline training recompute the visible window from the model's initial state. For a bootstrap at step k, extend the corresponding model from the same start to the true final observation. Describe changes to this convention because initial states affect targets. Implementations choose how to store states and batch sequences.

## 5. Policy updates

`ReplayBuffer` determines temporal adjacency. Policies decide how to use it. TD methods share n-step returns. Policy gradients share return and advantage calculations. A new algorithm can specialize its action distribution, estimate, target or loss through shared functions or inheritance. `update` samples once and calls `learn`. The TD family computes returns before its loss and writes priorities once after a successful step. Policy gradients prepare a rollout before optimizing minibatches. Override a loss to reuse these steps.

### Returns and advantages

From an anchor take at most n consecutive actions, including the first boundary step. Let k be the number of steps used and j the final step, with `1 ≤ k ≤ n`. Both γ and λ are in `[0, 1]`. **Stopping reward accumulation and suppressing a bootstrap are independent decisions.** The [time-limit convention](https://arxiv.org/abs/1712.00378) assumes the limit is external to the task.

| Boundary | Later rewards or advantages | Bootstrap |
| --- | --- | --- |
| True termination, including both flags set | Stop | Suppress |
| External time limit only | Stop | Use the actual final observation and information |
| End of visible data or current rollout | Stop | Use the actual final observation and information |
| n-step horizon alone | End this return. GAE has its own boundary. | Use the actual final observation and information |

- **n-step returns.** The accumulated reward is $R=\sum_{i=0}^{k-1}\gamma^i r_i$. A scalar target is `R + D × V(nextⱼ)`. Set D to 0 when the bootstrap is suppressed and to γᵏ otherwise. A discrete Q target with no legal final action suppresses the bootstrap by default. Distributional methods apply the corresponding transformation to the return distribution.
- **[GAE](https://arxiv.org/abs/1506.02438).** Use `δᵢ = rᵢ + γ V(nextᵢ) − V(i)` and omit the next value at a true termination. Use `Aᵢ = δᵢ` at a segment end and `Aᵢ = δᵢ + γλ Aᵢ₊₁` elsewhere. The value target is `Aᵢ + V(i)`. Baseline-free PG using complete episodic returns must wait for the episode to end.

| Component | Independent check | Cases to distinguish |
| --- | --- | --- |
| n-step | Sum a list per stream and compare reward, discount and final observation for each anchor. | With γ = 0.5, rewards `[1, 2]`, n = 3 and last value 8, the target is 2 at termination and 4 at truncation or the data boundary. Another stream or episode cannot affect it. A suppressed NaN value cannot contaminate the result. |
| GAE | Sum discounted residuals separately for each anchor. | At λ = 0 only the current residual remains. With λ = 1 and consistent adjacent values, adding the current value gives the bootstrapped segment return. Huge values and NaNs in the next segment must stay there. |
| [HER](https://arxiv.org/abs/1707.01495) | Fix the relabelled goal and compute rewards and terminations by hand along the learning path. | Future goals must be reachable within the same player episode. Use the goal for history, current and final observations. A new termination can shorten the path but cannot extend it past a real boundary. Preserve original data and unrelated fields. |
| [ICM](https://arxiv.org/abs/1705.05363) | Fix the auxiliary model, compute each bonus, and check valid rows and environment statistics. | An HER termination removes the suffix from intrinsic rewards. Reusing the same batch must never accumulate the bonus on top of an earlier bonus. Keep environment returns and replay rewards intact. |
| Learning and feedback | Fix anchors, optimizer state, randomness and minibatch order. Calculate one update independently. | Compare losses, gradients, parameters, targets and priorities. Stop target gradients where required. Leave priorities alone without a learning signal. Only the sampled source receives feedback. |

[Cases 34 and 35](requirements.md#choosing-and-extending-algorithms) share the offline loop, sampling, temporal semantics, return calculation and priority handling. Check candidate generation, estimates and losses separately for each action space in [the algorithm checks](algorithms.md#imitation-and-offline-learning).

## 6. Three training loops

One policy `update` can include several optimizer steps. Count environment steps, episodes, sampled rows, policy updates and optimizer steps separately. Splitting `run` calls preserves results when the same events are consumed and updates occur in the same order.

| Component | Observable behavior | Verification |
| --- | --- | --- |
| OnpolicyTrainer | Collect one behavior version per round. Settle its outstanding actions before updating once on the whole round. Do not silently overwrite unconsumed data. Isolate a successfully consumed round from the next. | Mark actions by version. With five environments returning two at a time, check for missing and mixed rows. An undersized buffer cannot overwrite pending data. Inject a learning failure. Retain the data for inspection, with no silent retry or false success. |
| OffpolicyTrainer | Reuse past data and allow outstanding actions between rounds. Resample for every update. With nonnegative fixed rate r and S completed, eligible steps from zero, schedule `floor(S × r)` updates. | Repartition the same steps, including overshoot and several calls. A decimal rate of 0.29 over 100,000 steps must yield 29,000 updates. Compare the counts and carry into future steps. Different update times may change parameters. |
| OfflineTrainer | Learn from supplied data for a given update budget without a training environment. Sampling metadata can change. Preserve demonstrations. | Compare counts and updates to a hand-written loop over fixed data. Check the original records and avoid fabricating feedback or an environment. |
| Evaluation and statistics | Evaluation can skip storage entirely. Isolate its data, state and counts from training. | Insert an evaluation and compare training replay, unfinished episodes, optimizer, memory and counters. Holding training randomness fixed must preserve the next training result. |

## 7. Extensions and composition

| Component | Observable behavior | Verification |
| --- | --- | --- |
| Multi-agent | Route by player to shared, independent or frozen policies and restore player order. Global state belongs to the environment. Update each shared policy on the combined rows. Policies may carry different kinds and sizes of memory. | Permute player and environment rows and compare by ID with independent decisions. Three simultaneous players produce three rows and one step. Compare shared learning to a manual combined batch. Preserve frozen parameters and isolate priority updates. |
| Model planning | A model can evaluate multiple candidate actions. Only the selected action reaches the environment. | Fix the model and candidates. A permutation preserves a unique optimum. Additional imagined steps cannot advance live state, environment counts or real replay. |
| Model-generated data | Start [short rollouts](https://arxiv.org/abs/1906.08253) from real observations. Preserve source and boundaries. A predicted termination suppresses the bootstrap. A simulation budget alone can retain it. | Reuse local row numbers in real and simulated replay. After joint learning, check neighbors, weights, feedback and real step counts. Logical isolation suffices. Never connect the two trajectories. |
| Experiment tools | Logging, normalization, data import/export and resumption can live outside the core. Preserve the meaning of data and training progress. | Logging preserves updates. Freeze training statistics in evaluation. Check boundaries, frames, metadata and priorities after a round trip. With a restorable environment, save randomness and compare the next update. Otherwise start a new segment and discard pending actions. |

### Acceptance procedure

1. Follow the changed call path and its immediate inputs and outputs. Start with a small case that fails on an incorrect implementation. Then vary capacities, permutations, boundaries and batch sizes. Save reproducible failing inputs.
2. Check at least three combined paths against manual loops. [Case 20](requirements.md#replay-and-history) combines Atari DQN, frame stacking, recurrent history, n-step and PER. [Cases 04 and 05](requirements.md#running-an-experiment) combine asynchronous collection, shared recurrent PPO, GAE and an incomplete final minibatch. [Case 31](requirements.md#choosing-and-extending-algorithms) trains BC on pairs alone.
3. Compare identities, counts, masks and boundaries exactly. Choose numeric tolerances by dtype and operation before running. Freeze random samples for deterministic checks and test distributions separately. Two implementations can agree on the same mistake.
4. After behavioral checks pass, compare maintenance cost, end-to-end throughput and line count at matched workload. Treat about ten lines as a tie and favor the design that localizes routine changes. Learning quality requires separate multi-seed evaluation.
