# Use cases and requirements

[中文 · 使用场景与功能需求](../zh/requirements.md)

The [use cases](#use-cases) give each user goal a stable number. Use the checkboxes to review scope. The [requirements](#requirements) define the minimum behavior. The [core specification](README.md) and [algorithm checks](algorithms.md) also document current defaults and give examples for testing them. A supported option need not be enabled by default. Cases 26–35 list the algorithms. The [test requirements](README.md#routine-tests) apply across cases. See the [plan](../../PLAN.md) for commands.

## Use cases

### Running an experiment

- [ ] **01** Give a trained policy observations and obtain actions and optional next states without constructing an environment, replay or trainer.
- [ ] **02** Collect by hand, update from replay or learn from rows chosen explicitly. Pause at any step to inspect the data. Replace the loop with an equivalent trainer.
- [ ] **03** Run off-policy training such as SAC across separate calls, reuse earlier experience and schedule updates by completed environment steps.
- [ ] **04** Train an on-policy method with asynchronous environments. Finish all actions issued under the current policy before updating. Episodes need not end together.
- [ ] **05** Train PPO with a shared recurrent network. Compute GAE along each trajectory before shuffling minibatches for multiple epochs.
- [ ] **06** Load a fixed dataset on a machine without a training environment and perform a specified number of offline updates.
- [ ] **07** Evaluate exactly the requested number of episodes during training. Leave the training buffer and unfinished training episodes alone.

### Connecting and collecting environments

- [ ] **08** Collect a full EnvPool batch or receive the environments that finish first. Keep the collector and training loop unchanged.
- [ ] **09** Run custom Python environments in parallel with `SubprocVectorEnv` and see the cause of worker errors.
- [ ] **10** Collect at least the requested steps or episodes across calls. Inspect actual counts, episode lengths and returns. Saving transitions must leave the counting rule unchanged.
- [ ] **11** Optionally prefill replay with random legal actions before off-policy learning to avoid repeatedly sampling the first few transitions. Skip this with sufficient data.
- [ ] **12** Use numeric observations nested in dictionaries or tuples and recover the original values of regular, copyable `info` fields, including strings, tuples, records and mutable objects.
- [ ] **13** Change the legal discrete actions at every step. Apply the right mask to random choices, exploration, greedy selection and target estimates.
- [ ] **14** Train in bounded continuous action spaces. Store actions and compute log probabilities in normalized coordinates. Send actions scaled to the environment bounds.
- [ ] **15** Distinguish true termination from time limits under automatic reset. Use the actual final observation and information for learning.

### Replay and history

- [ ] **16** Share bounded replay across interleaved trajectories. Draw random rows or read whole trajectories in order, with the replay indices returned separately. Pass `env_id=` to `add` for consecutive steps and omit it for independent rows.
- [ ] **17** Use one-step TD returns by default. Choose a longer horizon or change the discount on existing data. Stop at the last available step of each segment.
- [ ] **18** Choose uniform replay or PER. Adjust the importance weights during training. Update the correct anchors after duplication, shuffling or grouping by player.
- [ ] **19** Train Atari agents under a memory budget. Store single-frame increments and reconstruct complete current and next stacks.
- [ ] **20** Combine Atari frame stacking, recurrent training, multi-step returns and PER. Choose the training window independently of stack depth and reward horizon.

### Swapping networks and devices

- [ ] **21** Start with a three-layer MLP for vectors and an Atari CNN for images.
- [ ] **22** Choose and encode observation fields in a custom PyTorch model, with one or more prediction heads. Check its outputs independently of a policy.
- [ ] **23** Use separate actor and critic networks or share an encoder.
- [ ] **24** Swap only the network in a training script. Keep policy, collection, sampling and training calls and arguments fixed across feedforward, GRU and LSTM models. Collection carries recurrent state across steps. Training defaults to `history_len=1`. Request a longer window when sampling for gradients through earlier steps. A critic can use the executed actions in that window.
- [ ] **25** Move a model between CPU and GPU and continue inference and learning. Preserve image, category and metadata semantics.

### Choosing and extending algorithms

- [ ] **26** Try Double targets and a Dueling network independently or together with DQN.
- [ ] **27** Use Branching DQN for multiple discrete branches, each with its own legal actions.
- [ ] **28** Compare C51, QR-DQN, IQN, FQF and Rainbow on a discrete task with the same collection and replay workflow.
- [ ] **29** Compare PG, A2C, PPO, NPG and TRPO on the same collection task. Tune the PPO clip, loss weights, gradient norm and advantage handling without editing a loss.
- [ ] **30** Compare DDPG, TD3, SAC and REDQ for continuous control. Use Discrete SAC for discrete actions. Choose fixed or learned entropy temperature. Control REDQ ensemble sampling and the critic-to-actor update ratio.
- [ ] **31** Train unmasked BC directly from equally weighted observation/action pairs, including with a GRU or LSTM. Each pair can be used independently.
- [ ] **32** Draw demonstrations from online replay and use the same BC learning logic.
- [ ] **33** Train GAIL on fixed expert demonstrations and current policy trajectories. Evaluate with actual environment returns.
- [ ] **34** Compare BCQ, CQL and TD3+BC on offline continuous-action data. Vary candidate counts, perturbation, conservative penalty and imitation trade-off.
- [ ] **35** Compare Discrete BCQ, Discrete CQL and Discrete CRR on offline discrete-action data. Use quantile regression for Discrete CQL and control its conservative weight.
- [ ] **36** Use HER to learn from achieved goals in unsuccessful episodes. Preserve the original trajectory.
- [ ] **37** Choose an observation encoder for ICM and add its exploration bonus alone or with HER. Inspect the return without training ICM. Reusing the batch must never accumulate bonuses.
- [ ] **38** Add a TD loss or policy-gradient objective while reusing n-step, GAE or priority updates in the same family. Keep collection and scheduling unchanged.

### Multiple agents and models

- [ ] **39** Share policies between simultaneous players, learn independently or play against frozen opponents. Keep actions, memory and returns per player and count steps per environment.
- [ ] **40** Plan with an existing dynamics model, compare candidates and send only the selected action to the real environment.
- [ ] **41** Simulate a few steps from a real observation. Learn from real and simulated experience together while tracking sources and boundaries separately.

### Managing experiments

- [ ] **42** Log training and evaluation separately. Track environment steps, episodes, sampled rows and policy updates.
- [ ] **43** Normalize observations and value targets as needed. Freeze training statistics for evaluation.
- [ ] **44** Export and reload experience with its trajectory boundaries, stacked frames, priorities and serializable metadata.
- [ ] **45** Save after a successful update and resume learning. Start new trajectories if the environment restarts.

## Requirements

### Training and evaluation

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 01, 02 | Act, collect, sample and update independently. | Match a direct decision and memory with a collector call given the same inputs and random choices. Given identical samples in the same order, compare `update(64, buffer)`, `learn(batch, buffer=buffer, indices=ids)` and a trainer step. Check one draw and one priority write for a TD update. Direct learning must not resample. | [Usage](README.md#1-scope-and-usage) · [Actions](README.md#4-networks-actions-and-memory) |
| 10, 11 | Collect by step or episode and optionally prefill replay. | Resume policy decisions after random legal actions. Carry unfinished episodes across calls. By default, report all completions in the final batch with or without replay. Count steps once per environment and exclude resets. | [Collection](README.md#2-environments-collection-and-batches) |
| 03 | Reuse data in `OffpolicyTrainer`. | Draw fresh rows for each update. Splitting the same completed steps across calls preserves the update count and the fractional remainder. | [Off-policy scheduling](README.md#6-three-training-loops) |
| 04 | Use each policy version's data in a separate `OnpolicyTrainer` round. | Account for all feedback from the behavior policy, even with partial batches. Do not mix policy versions, silently overwrite unconsumed rows or report a failed update as successful. | [On-policy scheduling](README.md#6-three-training-loops) |
| 05 | Use GAE and multiple PPO epochs. | Compute advantages before shuffling. Never continue a trace into another segment. Keep actions, behavior log probabilities, advantages and value targets aligned through each epoch. | [GAE](README.md#returns-and-advantages) · [PPO](algorithms.md#policy-gradients) |

### Environments and data

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 08, 09 | Use one collector for EnvPool and Python `SubprocVectorEnv`. | Check full Python batches and full or reordered partial EnvPool results. Pair actions and results per environment. Surface worker exceptions and stop collection after close. | [Environments](README.md#2-environments-collection-and-batches) |
| 12 | Preserve nested observations and regular, copyable metadata. | `batch[rows]` must align strings, structured records and objects with `batch.obs[rows]`. Iteration yields `len(batch)` rows in order. `batch.keys()` gives column names. Construct two rows from lists and merge columns with `batch.update(batch=y)`. An integer selects one row and removes the batch axis. A one-element list or slice keeps it. Check repeated indices and empty masks. Mutate a nested input after `Batch(data, copy=True)` and check that the copy stays unchanged. Reuse environment buffers without corrupting history. Convert every observation leaf to a tensor and keep diagnostics in `info` on the host. | [Batches](README.md#2-environments-collection-and-batches) · [Inputs](README.md#4-networks-actions-and-memory) |
| 15 | Distinguish termination, external time limits and reset. | Switch each flag between booleans and integer `0/1`. Episode counts, hidden state resets, n-step targets and GAE must stay the same. Use different current and final masks. A true termination needs no final value. A time limit uses the real final observation. If a target needs a next action and none is legal, report the error. | [Counterexample](README.md#2-environments-collection-and-batches) · [Boundaries](README.md#returns-and-advantages) |

### Replay and multi-step learning

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 16 | Learn from interleaved trajectories or independent rows. | Without `env_id=` on `add`, rows are independent even if `info` includes environment IDs. With it, follow each player within its environment. A full read covers every live row once. After wraparound, compare `batch[rows]` from `batch, ids = buffer.sample()` with `buffer[ids[rows]]` and verify both directions of each link. Complete learning and priority feedback on the original buffer before adding or resetting. Draw fresh samples after a write. | [Replay](README.md#3-replay-history-and-sampling) |
| 19, 20 | Store stacked observations incrementally. | After boundary frames, each additional continuous step costs about one frame. Recover both stacks pixel by pixel across life loss, resets and wraparound. | [Frames](README.md#3-replay-history-and-sampling) |
| 17, 20 | Vary stack depth, training history and return horizon independently. | `sample` chooses the history length. The policy sets `estimation_step`. Both default to 1. At fixed anchors, varying history preserves raw frames, rewards and sampling weights. | [History](README.md#3-replay-history-and-sampling) · [Returns](README.md#returns-and-advantages) |
| 18, 20 | Choose uniform sampling or PER. | Changing β affects subsequent weights and leaves sampling probabilities alone. Combine duplicate signals independently of order. Feed back unweighted errors at the sampled anchors even when returns end elsewhere. | [Priorities](README.md#3-replay-history-and-sampling) · [Feedback](README.md#5-policy-updates) |

### Offline data and demonstrations

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 31, 32 | Train BC from direct pairs or online replay. | Without masks or unequal weights, `obs` and `act` suffice. Match losses and gradients from pairs and replay under the same initial conditions with an MLP, GRU and LSTM. | [Inputs](README.md#2-environments-collection-and-batches) · [BC](algorithms.md#imitation-and-offline-learning) |
| 06, 34, 35 | Use `OfflineTrainer` for both action spaces. | Train all six methods on fixed data without environment calls or edits to source records. Reuse returns and PER where applicable. Check each objective separately. Zero CQL weight recovers the corresponding SAC or QR-DQN loss and gradient. | [Scheduling](README.md#6-three-training-loops) · [Offline methods](algorithms.md#imitation-and-offline-learning) |
| 33 | Keep GAIL expert data and current trajectories distinct. | Separate sources with identical local row numbers. Apply discriminator rewards only to the relevant learning samples. | [GAIL](algorithms.md#imitation-and-offline-learning) |

### Networks and actions

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 05, 21, 22, 23 | Start with an MLP or Atari CNN, then substitute a custom model. | Run the model independently. Support separate or shared actor/critic encoders. Interpret multiple predictions separately from memory. | [Networks](README.md#4-networks-actions-and-memory) |
| 05, 20, 24 | Swap the model while retaining every other call. | For each of the 25 algorithms, omitting `history_len` must match setting it to 1. Support networks that accept one observation at a time. Check memory for each player and reset by environment. With an explicit longer window, check gradients through earlier inputs of the same episode. Unroll an action-dependent critic on recorded actions and vary the final candidate. Check both the current Q and the n-step bootstrap against a serial calculation. | [State and gradients](README.md#4-networks-actions-and-memory) |
| 25 | Infer, learn and change device with the same model. | Preserve category IDs, including multidimensional byte arrays. Normalize byte images once in the image encoder. Keep model parameters, running statistics and optimizer state usable after migration. | [Devices](README.md#4-networks-actions-and-memory) |
| 13, 14 | Choose legal discrete and bounded continuous actions. | Respect masks in random, exploratory and greedy decisions. Even a very negative sole legal score must win. Check the log density after squashing and the action sent after scaling to the environment bounds. Equivalent floating-point lists and `float32` or `float64` action arrays must produce matching losses and gradients without altering replay. | [Actions](README.md#4-networks-actions-and-memory) |

### Algorithms and rewards

[Algorithm checks](algorithms.md) lists all 25 methods. Double and Dueling can be selected independently or combined in applicable discrete Q methods.

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 26, 27, 28 | Compare DQN variants and handle branching actions. | Vary action selection, target evaluation, architecture or distribution representation independently. Check predictions and targets on a small fixed batch. Separate targets keep their running statistics between synchronizations. | [Discrete Q-learning](algorithms.md#discrete-q-learning) |
| 29 | Compare policy gradients under a common collection loop. | Use episodic returns, advantages with a baseline, clipping or trust regions, preserving the required behavior data. Vary the PPO clip and advantage normalization. Optionally recompute GAE between epochs. Keep the original action log probabilities and value clipping reference fixed. | [Policy gradients](algorithms.md#policy-gradients) |
| 30 | Compare deterministic and stochastic policies and vary the number of critics. | Check targets, policy gradients, entropy and critic aggregation for the chosen algorithm. Exercise both directions of temperature adaptation and check the configured update schedule. | [Actor-critic](algorithms.md#off-policy-actor-critic) |
| 38 | Add a loss or value estimate. | Reuse family-specific n-step, GAE and priority handling. Changing a target formula with the same inputs requires no recollection or replay format change. | [Updates](README.md#5-policy-updates) |
| 36, 37 | Use HER, ICM or both on a trajectory. | Relabel goals, rewards and terminations together. With boolean flags in replay, switching the HER callback to equivalent integer flags must leave n-step targets unchanged. Give the ICM encoder the relabelled observations. Add bonuses on surviving steps only, once per use of the original data. Inspect returns without updating ICM, then fit it once per `learn`. | [Returns](README.md#returns-and-advantages) |

### Agents and dynamics

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 39 | Select shared, independent or frozen policies per player. | Assign one policy to two positions in the list. Reorder players and environments. Check action, reward, memory and priority feedback by player ID. Count a simultaneous move once per environment. With `int64` player IDs and `int32` environment IDs, send the correct `int32` environment ID with each action. Preserve frozen parameters and keep global state separate from player memory. | [Multi-agent](README.md#7-extensions-and-composition) |
| 40 | Compare candidate actions with an external model. | Only the chosen action reaches the environment. More candidate evaluations cannot advance the environment or live memory. | [Planning](README.md#7-extensions-and-composition) |
| 41 | Learn from real observations and short simulated continuations. | Trace temporal relationships, weights and priority writes separately for each source. Distinguish model-predicted termination from an exhausted simulation budget. | [Rollouts](README.md#7-extensions-and-composition) |

### Experiment management

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 07, 42, 43 | Evaluate, log and normalize independently. | `exact=True` scores the requested number of episodes with or without replay. Keep all completed steps. Preserve unfinished training episodes and freeze observation and value statistics. Count steps, episodes, rows and policy updates separately. | [Evaluation](README.md#6-three-training-loops) · [Tools](README.md#7-extensions-and-composition) |
| 44, 45 | Export, reload, save and resume. | Round-trip trajectory boundaries, stacks, priorities and supported metadata. Resume after an update with the required model, optimizer and scheduling state. Reset environments must never inherit earlier pending actions or replay links. | [Tools](README.md#7-extensions-and-composition) |

## Scope and trade-offs

- **Public interface.** Provide the three trainers and one independent collector. Use EnvPool send and receive semantics. Call examples, internal fields, caching and inheritance can evolve.
- **Out of scope.** PSRL, high-level configuration, environment hooks, a separate asynchronous collector and full world-model training. Only simultaneous players with stable IDs are required.
- **Comparisons.** First check observable behavior. Then compare how many modules a common change touches, throughput at fixed work and total lines including examples. For differences of about ten lines, prefer the easier design to maintain.
