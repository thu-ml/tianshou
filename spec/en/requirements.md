# Use cases and requirements

[中文 · 使用场景与功能需求](../zh/requirements.md)

The [use cases](#use-cases) give each user goal a stable number. Use the checkboxes to review scope. The [requirements](#requirements) define the minimum behavior. See the [core specification](README.md) for interfaces and [algorithm checks](algorithms.md) for cases 26–35. The [routine tests](README.md#routine-tests) and [release checks](README.md#acceptance-procedure) have different scopes. The [sources and derivations](../references.md) explain what makes a learning step correct.

## Use cases

### Running an experiment

- [ ] **01** Load a trained policy on its own. Get actions and optional next states without constructing an algorithm, optimizer, environment, replay or trainer.
- [ ] **02** Collect by hand, update from replay or learn from rows chosen explicitly. Pause at any step to inspect the data. Replace the loop with an equivalent trainer.
- [ ] **03** Run off-policy training such as SAC across separate calls, reuse earlier experience and schedule updates by completed environment steps.
- [ ] **04** Train on-policy with asynchronously arriving feedback. Settle the actions issued by the current policy before updating. Algorithms with a value estimate can learn from unfinished episodes.
- [ ] **05** Train PPO with a shared recurrent network. Compute GAE along each trajectory before shuffling minibatches for multiple epochs.
- [ ] **06** Load a fixed dataset on a machine without a training environment and perform a specified number of offline updates.
- [ ] **07** Evaluate one policy version from reset for exactly the requested number of episodes, leaving training replay and unfinished training episodes alone.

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

- [ ] **16** Share bounded replay across interleaved trajectories. Read each trajectory in order or draw random rows with their replay indices. Keep unordered examples independent.
- [ ] **17** Use one-step TD returns by default. Choose a longer horizon or change the discount on existing data. Stop at the last available step of each segment.
- [ ] **18** Choose uniform replay or PER. Adjust the importance weights during training. Update the correct anchors after duplication, shuffling or grouping by player.
- [ ] **19** Train Atari agents under a memory budget. Store single-frame increments and reconstruct complete current and next stacks.
- [ ] **20** Combine Atari frame stacking, recurrent training, multi-step returns and PER. Choose the training window independently of stack depth and reward horizon.

### Swapping networks and devices

- [ ] **21** Start with a three-layer MLP for vectors and an Atari CNN for images.
- [ ] **22** Choose and encode observation fields in a custom PyTorch model, with one or more prediction heads. Check its outputs independently of a policy.
- [ ] **23** Use separate actor and critic networks, or try a shared encoder with a method such as PPO.
- [ ] **24** Swap a feedforward model for a GRU or LSTM with the same task inputs and outputs. Keep the policy, collection, sampling and training calls unchanged. Carry memory across decisions. By default, backpropagate only through the sampled step. For gradients through earlier steps, select a longer window when sampling. Critics can use the executed actions in that window.
- [ ] **25** Move a model between CPU and GPU and continue inference and learning. Preserve image, category and metadata semantics.

### Choosing and extending algorithms

In cases 26–38, users need to know when an option takes effect. If the chosen algorithm never uses it, report the error at construction.

- [ ] **26** Try Double targets and a Dueling network independently or together with DQN.
- [ ] **27** Use Branching DQN for multiple discrete branches, each with its own legal actions.
- [ ] **28** Compare C51, QR-DQN, IQN, FQF and Rainbow on a discrete task with the same collection and replay workflow.
- [ ] **29** Compare PG, A2C, PPO, NPG and TRPO on the same collection task. Tune the PPO clip, loss weights, gradient norm and advantage handling without editing a loss.
- [ ] **30** Compare DDPG, TD3, SAC and REDQ for continuous control. Use Discrete SAC for discrete actions. Choose fixed or learned entropy temperature. Control REDQ ensemble sampling and the critic-to-actor update ratio.
- [ ] **31** Train unmasked BC directly from equally weighted observation/action pairs, including with a GRU or LSTM. Each pair can be used independently.
- [ ] **32** Draw demonstrations from online replay and use the same BC learning logic.
- [ ] **33** Train GAIL on fixed expert demonstrations and current policy trajectories. Evaluate with actual environment returns. Choose TRPO as in the paper or supply another on-policy learner.
- [ ] **34** Compare BCQ, CQL and TD3+BC on offline continuous-action data. Vary candidate counts, perturbation, conservative penalty and imitation trade-off.
- [ ] **35** Compare Discrete BCQ, Discrete CQL and Discrete CRR on offline discrete-action data. Use quantile regression for Discrete CQL and control its conservative weight. CRR can fit a scalar Q or a distribution over returns.
- [ ] **36** Use HER to learn from achieved goals in unsuccessful episodes. Preserve the original trajectory.
- [ ] **37** Choose an observation encoder for ICM and add its exploration bonus alone or with HER. Inspect the return without training ICM. Reusing the batch must never accumulate bonuses.
- [ ] **38** Use the same action selection rule with different learning objectives. Change a TD or actor loss in one place while reusing the applicable return calculation, optimizer schedule and priority feedback.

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
| 01 | Load and run the policy independently. | Given the same inputs and random draws in evaluation mode, compare the policy's next memory and actions before scaling, directly and through the collector. Repeat after loading the policy alone. PPO skips a separate critic. Continuous BCQ retains its first critic. | [Planned interfaces](README.md#planned-policy-and-algorithm-interfaces) · [Actions](README.md#4-networks-actions-and-memory) |
| 02 | Collect, sample and learn independently. | Compare one manual update to one trainer update with the same rows and randomness. Count one sample from the training buffer, none when supplying rows directly, and one priority write per successful TD update. | [Usage](README.md#1-scope-and-usage) |
| 10, 11 | Collect by step or episode and optionally prefill replay. | Resume policy decisions after random legal actions. Carry unfinished episodes across calls. By default, report all completions in the final batch with or without replay. Count steps once per environment and exclude resets. | [Collection](README.md#2-environments-collection-and-batches) |
| 03 | Reuse data in `OffpolicyTrainer`. | Draw fresh rows for each update. Splitting the same completed steps across calls preserves the update count and the fractional remainder. | [Off-policy scheduling](README.md#6-three-training-loops) |
| 04 | Use each policy version's data in a separate `OnpolicyTrainer` round. | Account for all feedback even with partial batches. Do not mix policy versions, overwrite unconsumed rows or discard a rollout on failure. Count only successful updates. Draining outstanding actions can leave episodes unfinished. | [On-policy scheduling](README.md#6-three-training-loops) |
| 05 | Use GAE and multiple PPO epochs. | Compare bootstrap values from recorded memory and from the same complete history. Compute advantages before shuffling and stop at gaps. Keep actions, old log probabilities, advantages and value targets aligned through each epoch. | [GAE](README.md#returns-and-advantages) · [PPO](algorithms.md#policy-gradients) |

### Environments and data

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 08, 09 | Use one collector for EnvPool and Python `SubprocVectorEnv`. | Check full Python batches and full or reordered partial EnvPool results. Pair actions and results per environment. Surface worker exceptions and stop collection after close. | [Environments](README.md#2-environments-collection-and-batches) |
| 12 | Preserve nested observations and regular, copyable metadata. | Iterate by row and read column names with `batch.keys()`. Reorder or repeat rows and check alignment, including nested metadata. A deep copy and a replay record must survive later edits to the source. Convert observation leaves to tensors and keep diagnostics on the host. | [Batches](README.md#2-environments-collection-and-batches) · [Inputs](README.md#4-networks-actions-and-memory) |
| 15 | Distinguish termination, external time limits and reset. | Switch each flag between booleans and integer `0/1`. Episode counts, hidden state resets, n-step targets and GAE must stay the same. Use different current and final masks. A true termination needs no final value. A time limit uses the real final observation. If a target needs a next action and none is legal, report the error. | [Counterexample](README.md#2-environments-collection-and-batches) · [Boundaries](README.md#returns-and-advantages) |

### Replay and multi-step learning

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 16 | Learn from interleaved trajectories or independent rows. | With identical environment IDs in the metadata, distinguish independent rows from ordered trajectories. After wraparound, check the predecessors and successors per player and a complete read without duplicates. Reorder samples and slot indices together. Finish learning and feedback before writing to the source again. | [Replay](README.md#3-replay-history-and-sampling) |
| 19, 20 | Store stacked observations incrementally. | After boundary frames, each additional continuous step costs about one frame. Recover both stacks pixel by pixel across life loss, resets and wraparound. | [Frames](README.md#3-replay-history-and-sampling) |
| 17, 20 | Vary stack depth, training history and return horizon independently. | `sample` chooses the history length. The algorithm sets `estimation_step`. Both default to 1. At fixed anchors, varying history preserves raw frames, rewards and sampling weights. | [History](README.md#3-replay-history-and-sampling) · [Returns](README.md#returns-and-advantages) |
| 18, 20 | Choose uniform sampling or PER. | Changing β affects subsequent weights and leaves sampling probabilities alone. Combine duplicate signals independently of order. Feed back unweighted errors at the sampled anchors even when returns end elsewhere. | [Priorities](README.md#3-replay-history-and-sampling) · [Feedback](README.md#5-policy-updates) |

### Offline data and demonstrations

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 31, 32 | Train BC from direct pairs or online replay. | Without masks or unequal weights, `obs` and `act` suffice. Match losses and gradients from pairs and replay under the same initial conditions with an MLP, GRU and LSTM. | [Inputs](README.md#inputs-to-learning) · [BC](algorithms.md#imitation-and-offline-learning) |
| 06, 34, 35 | Use `OfflineTrainer` for both action spaces. | Train all six methods on fixed data without environment calls or edits to source records. Reuse returns and PER where applicable. Check each objective separately. With zero conservative weight, compare continuous CQL to SAC using `soft_backup=True` and the same fixed α. Compare discrete CQL to QR-DQN with the same `is_double`. | [Scheduling](README.md#6-three-training-loops) · [Offline methods](algorithms.md#imitation-and-offline-learning) |
| 33 | Keep GAIL expert data and current trajectories distinct. | Separate sources with identical local row numbers. Update the discriminator before the policy. Keep replacement rewards local to the rollout. Verify the policy update with TRPO and the optional PPO variant. | [GAIL](algorithms.md#imitation-and-offline-learning) |

### Networks and actions

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 05, 21, 22, 23 | Start with an MLP or Atari CNN, then substitute a custom model. | Call the model independently. Test shared and separate encoders in PPO. In TRPO, the critic update must preserve the actor's KL bound and rollback. Keep prediction heads distinct from memory. | [Networks](README.md#4-networks-actions-and-memory) |
| 05, 20, 24 | Swap the model while retaining every other call. | Hold the single-step interface fixed. Omitting `history_len` must match setting it to 1. Check memory and reset per player. With a longer window, compare gradients on earlier inputs and an action-dependent critic's current and bootstrap values against a serial calculation. | [State and gradients](README.md#4-networks-actions-and-memory) |
| 25 | Infer, learn and change device with the same model. | Preserve category IDs, including multidimensional byte arrays. Normalize byte images once in the image encoder. Keep model parameters, running statistics and optimizer state usable after migration. | [Devices](README.md#4-networks-actions-and-memory) |
| 13, 14 | Choose legal discrete and bounded continuous actions. | Respect masks in all decisions. Match each action to its own target even when single discrete actions arrive as a column. Check the scaled environment actions. Even when `tanh` rounds a coordinate to ±1, verify the log density and its gradient using the original sample. Equivalent lists and `float32` or `float64` action arrays give matching losses and gradients without changing replay. | [Shapes](README.md#inputs-to-learning) · [Actions](README.md#4-networks-actions-and-memory) |

### Algorithms and rewards

[Algorithm checks](algorithms.md) cover all 25 methods. For cases 26–38, verify [supported arguments](algorithms.md#constructor-arguments) in plain Python and check the effect of each changed option on fixed data. Double and Dueling can be selected independently or combined in applicable discrete Q methods.

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 26, 27, 28 | Compare DQN variants and handle branching actions. | Vary action selection, target evaluation, architecture or distribution representation independently. Check predictions and targets on a small fixed batch. Separate targets keep their running statistics between synchronizations. | [Discrete Q-learning](algorithms.md#discrete-q-learning) |
| 29 | Compare policy gradients under a common collection loop. | Reject incomplete episode returns for baseline-free PG before optimizing. In PPO, vary clipping and advantage normalization. Recomputing GAE must preserve the behavior references. Check TRPO's KL and rollback after the entire update. | [Policy gradients](algorithms.md#policy-gradients) |
| 30 | Compare deterministic and stochastic policies and vary the number of critics. | Check targets, policy gradients, entropy and critic aggregation for the chosen algorithm. Check the temperature gradient above and below the entropy target, the optimizer state and the update order. | [Actor-critic](algorithms.md#off-policy-actor-critic) |
| 38 | Reuse decision and learning rules independently. | With unchanged inputs, a new target needs no new data or replay format. Change just the loss and preserve n-step or GAE, optimizer scheduling and priority feedback. Compare TD3 and TD3+BC critic gradients before their actors diverge. Check a custom SAC actor gradient with fixed and learned temperature. | [Updates](README.md#5-policy-updates) · [TD3+BC](algorithms.md#imitation-and-offline-learning) |
| 36, 37 | Use HER, ICM or both on a trajectory. | Relabel goals, rewards and terminations together. With boolean flags in replay, switching the HER callback to equivalent integer flags must leave n-step targets unchanged. Give the ICM encoder the relabelled observations. Add bonuses on surviving steps only, once per use of the original data. Inspect returns without updating ICM, then fit it once per `learn`. | [Returns](README.md#returns-and-advantages) |

### Agents and dynamics

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 39 | Select shared, independent or frozen policies per player. | Reorder players and environments. Check actions, rewards, memory and priority feedback per player. Count one step per environment. Preserve the environment ID and dtype on send. Keep shared players' memories separate and a frozen opponent's chosen evaluation mode intact when resuming team training. | [Multi-agent](README.md#7-extensions-and-composition) |
| 40 | Compare candidate actions with an external model. | Only the chosen action reaches the environment. More candidate evaluations cannot advance the environment or live memory. | [Planning](README.md#7-extensions-and-composition) |
| 41 | Learn from real observations and short simulated continuations. | Trace temporal relationships, weights and priority writes separately for each source. Distinguish model-predicted termination from an exhausted simulation budget. | [Rollouts](README.md#7-extensions-and-composition) |

### Experiment management

| Cases | Requirement | Minimum check | Specification |
| --- | --- | --- | --- |
| 07, 42, 43 | Evaluate, log and normalize independently. | Score exactly the requested episodes with `exact=True`, with or without replay. Count all completed steps. Start fresh evaluation episodes when the policy changes. Preserve training episodes and freeze statistics. Track environment steps, episodes, sampled rows and updates separately. | [Evaluation](README.md#6-three-training-loops) · [Tools](README.md#7-extensions-and-composition) |
| 44, 45 | Export, reload, save and resume. | Round-trip trajectory boundaries, stacks, priorities and supported metadata. Resume after an update with the required model, optimizer and scheduling state. Reset environments must never inherit earlier pending actions or replay links. | [Tools](README.md#7-extensions-and-composition) |

## Scope and trade-offs

- **Public interface.** Provide the three trainers and one independent collector. Use EnvPool send and receive semantics. Call examples, internal fields, caching and inheritance can evolve.
- **Out of scope.** PSRL, high-level configuration, environment hooks, a separate asynchronous collector and full world-model training. Multi-agent support covers players with stable IDs who act together and share episode boundaries.
- **Comparisons.** First check observable behavior. Then compare how many modules a common change touches, throughput at fixed work and total lines including examples. For differences of about ten lines, prefer the easier design to maintain.
