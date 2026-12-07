# Use cases and requirements

[中文 · 使用场景与功能需求](../zh/requirements.md)

The [use cases](#use-cases) give each user goal a stable number. The [requirements](#requirements) link these numbers to minimum checks in the [core specification](README.md) and [algorithm checks](algorithms.md). Checkboxes are for reviewing scope. Environment counts and window lengths are examples. Cases 26–35 define the algorithms in scope. The [plan](../../PLAN.md) covers implementation and remaining validation.

## Use cases

### Running an experiment

- [ ] **01** Give a trained policy observations and obtain actions and optional next states without constructing an environment, replay or trainer.
- [ ] **02** Collect by hand, update from replay or learn from rows chosen explicitly. Pause at any step to inspect the data. Replace the loop with an equivalent trainer.
- [ ] **03** Run off-policy training such as SAC across separate calls, reuse earlier experience and schedule updates by completed environment steps.
- [ ] **04** Train an on-policy method with asynchronous environments. Finish all actions issued under the current policy before updating. Episodes need not end together.
- [ ] **05** Train PPO with a shared recurrent network. Compute GAE in trajectory order, shuffle for multiple epochs and include the final partial minibatch.
- [ ] **06** Load a fixed dataset on a machine without a training environment and perform a specified number of offline updates.
- [ ] **07** Evaluate exactly the requested number of episodes during training. Leave the training buffer and unfinished training episodes alone.

### Connecting and collecting environments

- [ ] **08** Collect a full EnvPool batch or receive the environments that finish first. Keep the collector and training loop unchanged.
- [ ] **09** Run custom Python environments in parallel with `SubprocVectorEnv` and see the cause of worker errors.
- [ ] **10** Collect at least the requested steps or episodes across calls. Inspect actual counts, episode lengths and returns. Saving transitions must leave the counting rule unchanged.
- [ ] **11** Optionally prefill replay with random legal actions before off-policy learning to avoid repeatedly sampling the first few transitions. Skip this with sufficient data.
- [ ] **12** Use nested dictionary observations and recover regular strings, tuples, structured records and mutable objects from `info` as they were when collected.
- [ ] **13** Change the legal discrete actions at every step. Apply the right mask to random choices, exploration, greedy selection and target estimates.
- [ ] **14** Train in bounded continuous action spaces. Send legal actions and account for the same transformation in log probabilities when needed.
- [ ] **15** Distinguish true termination from time limits under automatic reset. Use the actual final observation and information for learning.

### Replay and history

- [ ] **16** Interleave experience from multiple environments in bounded replay. Draw random rows or inspect all remaining data in trajectory order. After more writes, reuse rows whose sampled history is still available.
- [ ] **17** Switch between one-step and multi-step returns or change the discount on existing data. Use only valid steps if a trajectory ends early.
- [ ] **18** Choose uniform replay or PER. Update the correct anchors after duplication, shuffling or grouping by player.
- [ ] **19** Train Atari agents under a memory budget. Store single-frame increments and reconstruct complete current and next stacks.
- [ ] **20** Combine four-frame observations, an eight-step recurrent window, three-step returns and PER on the same Atari replay. Changing the history length requires no new network or collection.

### Swapping networks and devices

- [ ] **21** Start with a three-layer MLP for vectors and an Atari CNN for images.
- [ ] **22** Use a custom PyTorch model, including multiple prediction heads. Check its outputs independently of a policy.
- [ ] **23** Use separate actor and critic networks or share an encoder.
- [ ] **24** Swap only the network in a training script. Keep policy, collection, sampling and training calls and arguments fixed across feedforward, GRU and LSTM models. Available history must work even when `history_len` is omitted.
- [ ] **25** Move a model between CPU and GPU and continue inference and learning. Preserve image, category and metadata semantics.

### Choosing and extending algorithms

- [ ] **26** Try Double targets and a Dueling network independently or together with DQN.
- [ ] **27** Use Branching DQN for multiple discrete branches, each with its own legal actions.
- [ ] **28** Compare C51, QR-DQN, IQN, FQF and Rainbow on a discrete task with the same collection and replay workflow.
- [ ] **29** Compare PG, A2C, PPO, NPG and TRPO on the same collection task. Tune the PPO clip, loss weights, gradient norm and advantage handling without editing a loss.
- [ ] **30** Compare DDPG, TD3, SAC and REDQ for continuous control. Use Discrete SAC for discrete actions. Choose fixed or learned entropy temperature. Control REDQ ensemble sampling and the critic-to-actor update ratio.
- [ ] **31** Train unmasked feedforward BC directly on observation/action pairs. Omit rewards, next observations, empty `info` and weights.
- [ ] **32** Draw demonstrations from online replay and use the same BC learning logic.
- [ ] **33** Train GAIL on fixed expert demonstrations and current policy trajectories. Evaluate with actual environment returns.
- [ ] **34** Compare BCQ, CQL and TD3+BC on offline continuous-action data. Vary candidate counts, perturbation, conservative penalty and imitation trade-off.
- [ ] **35** Compare Discrete BCQ, Discrete CQL and Discrete CRR on offline discrete-action data. Use quantile regression for Discrete CQL and control its conservative weight.
- [ ] **36** Use HER to learn from achieved goals in unsuccessful episodes. Preserve the original trajectory.
- [ ] **37** Add an ICM exploration bonus alone or with HER. Reusing a batch must never accumulate bonuses on top of earlier bonuses.
- [ ] **38** Add a TD loss or policy-gradient objective while reusing n-step, GAE or priority updates in the same family. Keep collection and scheduling unchanged.

### Multiple agents and models

- [ ] **39** Share policies between simultaneous players, learn independently or play against frozen opponents. Keep actions, memory and returns per player and count steps per environment.
- [ ] **40** Plan with an existing dynamics model, compare candidates and send only the selected action to the real environment.
- [ ] **41** Simulate a few steps from a real observation. Learn from real and simulated experience together while tracking sources and boundaries separately.

### Managing experiments

- [ ] **42** Log training and evaluation metrics. Separate environment steps, episodes, policy updates and optimizer steps.
- [ ] **43** Use normalization during training. Reuse the frozen training statistics during evaluation.
- [ ] **44** Export and reload experience while preserving trajectory boundaries, stacked frames, metadata and priorities.
- [ ] **45** Save progress and resume. If the environment is restorable, continue from that point. Otherwise start new trajectories and discard old pending actions.

## Requirements

### Training and evaluation

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 01, 02 | Act, collect, sample and update independently. | Match a direct decision and memory with a collector call given the same inputs and random choices. Given identical samples in the same order, compare `update(64, buffer)`, `learn(batch, buffer=buffer)` and a trainer step. Check one draw and one priority write for a TD update. Direct learning must not resample. | [Usage](README.md#1-scope-and-usage) · [Actions](README.md#4-networks-actions-and-memory) |
| 10, 11 | Collect by step or episode and optionally prefill replay. | Use `random=True` on the same collector, then resume the bound policy. Warm-up steps generate data and no update credit. Count actual steps across batches, resets and players. With or without replay, `collect(n_episode=10)` reports all twelve completions from four simultaneous one-step environments. Carry unfinished episodes between calls. | [Collection](README.md#2-environments-collection-and-batches) |
| 03 | Reuse data in `OffpolicyTrainer`. | Resample for each update and carry fractional credit across rounds. Exactly 100,000 eligible steps at rate 0.29 schedule 29,000 updates under any partition. | [Off-policy scheduling](README.md#6-three-training-loops) |
| 04 | Use each policy version's data in a separate `OnpolicyTrainer` round. | Drain outstanding actions for five environments with two results per receive. Prevent silent overwrites when short of capacity. A learning failure must leave the round unconsumed. | [On-policy scheduling](README.md#6-three-training-loops) |
| 05 | Use GAE and multiple PPO epochs. | Compute advantages within trajectories and stop at gaps in a selected rollout. In a full epoch, use each anchor once including a partial last batch. Keep old probabilities, actions, advantages and value targets aligned. | [GAE](README.md#returns-and-advantages) · [PPO](algorithms.md#policy-gradients) |

### Environments and data

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 08, 09 | Use one collector for EnvPool and Python `SubprocVectorEnv`. | Check full Python batches and full or reordered partial EnvPool results. Pair actions and results per environment. Surface worker exceptions and stop collection after close. | [Environments](README.md#2-environments-collection-and-batches) |
| 12 | Preserve nested observations and regular, copyable metadata. | `batch[rows]` must align strings, structured records and objects with `batch.obs` and `batch.buffer_indices`. `len(batch)` counts rows. An integer selects one row and removes the batch axis. A one-element list or slice keeps it. Check repeated indices and empty masks. Reuse environment buffers without corrupting history. Convert only numerical inputs required by the model. | [Batches](README.md#2-environments-collection-and-batches) · [Inputs](README.md#4-networks-actions-and-memory) |
| 15 | Distinguish termination, external time limits and reset. | Use different current and final action masks. Suppress terminal estimates, bootstrap at time limits and never substitute a reset observation. | [Counterexample](README.md#2-environments-collection-and-batches) · [Boundaries](README.md#returns-and-advantages) |

### Replay and multi-step learning

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 16 | Write interleaved trajectories and learn from earlier samples. | A full read covers each row once. Random draws may repeat rows. Append data and verify that unaffected selections keep their original trajectory boundaries. Reject a selection before learning if a row or part of its sampled history was evicted. Reject samples from another buffer or from before a reset. | [Replay](README.md#3-replay-history-and-sampling) |
| 19, 20 | Store stacked observations incrementally. | After boundary frames, each additional step costs about one frame. Reconstruct both stacks pixel by pixel across life loss, wraparound and capacity below the stack depth. | [Frames](README.md#3-replay-history-and-sampling) |
| 17, 20 | Vary stack depth, training history and return horizon independently. | Sampling chooses the history length. The policy chooses how many rewards to accumulate. At fixed anchors a window change preserves raw frames, rewards and weights. | [History](README.md#3-replay-history-and-sampling) · [Returns](README.md#returns-and-advantages) |
| 18, 20 | Choose uniform sampling or PER. | Check probabilities, importance weights and updated priorities. Combine duplicate signals by the specified rule. Update the anchor even when the return ends elsewhere. | [Priorities](README.md#3-replay-history-and-sampling) · [Feedback](README.md#5-policy-updates) |

### Offline data and demonstrations

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 31, 32 | Train BC from direct pairs or online replay. | Unmasked, equally weighted feedforward BC requires only `obs` and `act`. Identical examples give matching losses and gradients through both paths. | [Inputs](README.md#2-environments-collection-and-batches) · [BC](algorithms.md#imitation-and-offline-learning) |
| 06, 34, 35 | Share `OfflineTrainer` and data handling across action spaces. | All six offline methods train on a fixed dataset without environment calls or changes to source records. Share sampling, boundary, return and PER rules. Verify each objective for its own action space. Setting the conservative weight to zero recovers the chosen SAC or QR-DQN loss and gradient. | [Scheduling](README.md#6-three-training-loops) · [Offline methods](algorithms.md#imitation-and-offline-learning) |
| 33 | Keep GAIL expert data and current trajectories distinct. | Separate sources with identical local row numbers. Apply discriminator rewards only to the relevant learning samples. | [GAIL](algorithms.md#imitation-and-offline-learning) |

### Networks and actions

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 05, 21, 22, 23 | Start with an MLP or Atari CNN, then substitute a custom model. | Run the model independently. Support separate or shared actor/critic encoders. Interpret multiple predictions separately from memory. | [Networks](README.md#4-networks-actions-and-memory) |
| 05, 20, 24 | Swap the model while retaining every other call. | Run all 25 algorithms with default and explicit history lengths. Support single-step-only networks. Check state per stream including independent reset. On continuous data check gradients with an example that depends on earlier inputs. | [State and gradients](README.md#4-networks-actions-and-memory) |
| 25 | Infer, learn and change device with the same model. | Distinguish images from integer categories. After migration, compare outputs and one update to a fresh equivalent model on that device within numeric tolerances. | [Devices](README.md#4-networks-actions-and-memory) |
| 13, 14 | Choose legal discrete and bounded continuous actions. | Respect masks in random, exploratory and greedy decisions. Even a very negative sole legal score must win. Scale continuous actions to the bounds and account for the transform in log probabilities. | [Actions](README.md#4-networks-actions-and-memory) |

### Algorithms and rewards

[Algorithm checks](algorithms.md) lists all 25 methods. Double and Dueling can be selected independently or combined in applicable discrete Q methods.

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 26, 27, 28 | Compare DQN variants and handle branching actions. | Vary action selection, target evaluation, architecture or distribution representation independently. Check predictions and targets on a small fixed batch. | [Discrete Q-learning](algorithms.md#discrete-q-learning) |
| 29 | Compare policy gradients under a common collection loop. | Use episodic returns, advantages with a baseline, clipping or trust regions, preserving the required behavior data. Change the PPO clip and recompute advantages between epochs. Keep the original action log probabilities and value clipping reference fixed. | [Policy gradients](algorithms.md#policy-gradients) |
| 30 | Compare deterministic and stochastic policies and vary the number of critics. | Check policy gradients, targets, entropy terms and critic aggregation separately in the applicable action space. Check both directions of temperature adaptation. Count target, critic, actor and temperature updates separately. | [Actor-critic](algorithms.md#off-policy-actor-critic) |
| 38 | Add a loss or value estimate. | Reuse family-specific n-step, GAE and priority handling. Changing a target formula with the same inputs requires no recollection or replay format change. | [Updates](README.md#5-policy-updates) |
| 36, 37 | Use HER, ICM or both on a trajectory. | Relabel goals, rewards and terminations together. Add bonuses on surviving steps only, once per use of the original data. | [Returns](README.md#returns-and-advantages) |

### Agents and dynamics

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 39 | Select shared, independent or frozen policies per player. | Group stable simultaneous players and restore action order. Three players take one environment step. Compare a shared policy to a manual combined update. Preserve frozen parameters and separate global state from player memory. Mix a feedforward policy with a GRU and a GRU with an LSTM. | [Multi-agent](README.md#7-extensions-and-composition) |
| 40 | Compare candidate actions with an external model. | Only the chosen action reaches the environment. More candidate evaluations cannot advance the environment or live memory. | [Planning](README.md#7-extensions-and-composition) |
| 41 | Learn from real observations and short simulated continuations. | Trace temporal relationships, weights and priority writes separately for each source. Distinguish model-predicted termination from an exhausted simulation budget. | [Rollouts](README.md#7-extensions-and-composition) |

### Experiment management

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 07, 42, 43 | Evaluate independently, log metrics and normalize inputs. | `collect(n_episode=10, exact=True)` scores exactly ten episodes with or without replay. A separate evaluation buffer can record every transition. Verify fixed per-environment quotas with different episode lengths and reordered partial batches. Freeze training statistics and preserve unfinished episodes. Separate steps, episodes, updates and optimizer steps. | [Evaluation](README.md#6-three-training-loops) · [Tools](README.md#7-extensions-and-composition) |
| 44, 45 | Export, reload, save and resume. | Preserve boundaries, stacks, metadata and priorities across a round trip. With restorable environments, match the next uninterrupted update. Otherwise start a new segment without pairing old actions with fresh observations. | [Tools](README.md#7-extensions-and-composition) |

## Scope and trade-offs

- **Public interface.** Provide the three trainers and one independent collector. Use EnvPool send and receive semantics. Call examples, internal fields, caching and inheritance can evolve.
- **Out of scope.** PSRL, high-level configuration, environment hooks, a separate asynchronous collector and full world-model training. Only simultaneous players with stable IDs are required.
- **Comparisons.** First check observable behavior. Then compare how many modules a common change touches, throughput at fixed work and total lines including examples. For differences of about ten lines, prefer the easier design to maintain.
