# Unreleased

## Algorithms and training

* `C51Policy`, and thus `RainbowDQN`, now uses the noise of `NoisyLinear` layers when collecting
  training data. The collector computes actions in eval mode, in which these layers only use their
  mean weights, so noisy networks never explored: with `eps_training=0`, training data was collected
  by the greedy policy of the mean network. Test collection still uses the mean weights.
* `DiscreteCRR` now weights each sampled action's log probability by its own advantage
  coefficient in `binary` and `exp` modes. Previously, every action received the batch's
  mean weight, so even actions with negative advantage affected the binary policy update.
  The actor loss no longer backpropagates through the exponential weights.
* `Algorithm.state_dict()` now includes the state of the learning rate schedulers, and
  `Algorithm.load_state_dict()` restores it. Resuming from a checkpoint used to restart the
  schedule: with `LRSchedulerFactoryLinear` over 10 updates, a run resumed after 3 updates
  had a learning rate of 0.7 times the initial one after 6 updates instead of 0.4.
  State dicts without scheduler states still load. The new `_lr_schedulers` key is only
  written for algorithms with schedulers; older Tianshou versions reject it unless
  `strict=False` is passed. `LRSchedulerFactoryLinear` now
  computes the learning rate as a Python float rather than a NumPy scalar, so checkpoints of
  runs with linear decay load with `torch.load(..., weights_only=True)`, the default since
  PyTorch 2.6.
* `Algorithm.load_state_dict()` now restores nested optimizers and learning rate schedules in
  wrappers and multi-agent algorithms. Previously, strict loading failed on their keys and
  non-strict loading silently skipped them. A missing optimizer is reported as a missing key,
  and its scheduler is left untouched. Older checkpoints can still omit scheduler state.
  Loading leaves the checkpoint keys intact so the same dictionary can be reused.
* `Algorithm.state_dict()` now includes the running mean and variance of the returns for
  algorithms that normalize returns, and `Algorithm.load_state_dict()` restores them. This applies
  to `A2C`, `PPO`, `GAIL`, `NPG` and `TRPO` with `return_scaling=True` and to `Reinforce` with
  `return_standardization=True`. A resumed run used to start with mean 0 and variance 1, while the
  restored critic still predicted returns in units of the previous standard deviation. This gave
  advantages and critic targets on the wrong scale
  ([#846](https://github.com/thu-ml/tianshou/issues/846)).
  State dicts without these statistics, as in older checkpoints, still load. A missing key leaves
  the current mean, variance and count untouched, so a new instance keeps mean 0 and variance 1.
  The new `_return_statistics` key is only written if returns are normalized; older Tianshou
  versions reject it unless `strict=False` is passed.
* `BDQN` now sets the prioritized replay priority of a transition to the sum of its absolute
  per-branch TD errors, as in eq. 8 of the BDQ paper (arXiv:1711.08946). It used to take the
  absolute value of the signed sum, so errors of opposite sign in different branches cancelled:
  a transition with branch errors `(2, -2)` got priority `eps` instead of `4` and was almost
  never replayed.
* `ExperimentBuilder.with_score_function` lets on-policy and off-policy experiments
  select the best model and stop training using a custom score. Each experiment
  keeps the callbacks configured when it was built.
* High-level off-policy experiments now save checkpoints when the logger has a
  `save_interval`, e.g. `LoggerFactoryDefault(save_interval=1)`. It was silently ignored.
* Checkpoints of high-level experiments no longer overwrite the observation statistics of the
  best policy in `env_obs_rms.pkl`. The statistics of `policy_epoch_<n>.pt` are stored in
  `policy_epoch_<n>/env_obs_rms.pkl`.

  To restore a checkpoint, copy `policy_epoch_<n>.pt` to a new directory as `policy.pt`, along with
  the files in `policy_epoch_<n>/` (if any). With `PolicyPersistence.Mode.POLICY_STATE_DICT`, the
  names start with `policy_state_dict` instead of `policy`. Then load the experiment:

  ```python
  experiment = Experiment.from_directory(run_directory)
  experiment.config.persistence_enabled = False
  experiment.config.policy_restore_directory = new_directory
  world = experiment.create_experiment_world()
  ```

  When collecting with `world.test_collector` directly, pass `reset_before_collect=True` to the first
  call, as its first observation was normalized before the statistics were restored.

  The trainer's counters start over. Keep the local directories `policy_epoch_<n>/` when using
  W&B: the uploaded artifacts only contain the policy file.
* `Persistence.persist_checkpoint` is called when a checkpoint is saved. By default, it calls
  `persist`, as before. If your own `Persistence` writes to a fixed filename, override the new
  method to write into the directory named after the checkpoint, e.g.
  `policy_epoch_1/action_map.json`, or checkpoints will replace the best policy's data. This now also
  concerns off-policy experiments with a `save_interval`. Subclasses of
  `MujocoEnvObsRmsPersistence` and `PersistenceGroup` that override `persist` must override it too.
* `PrioritizedReplayBuffer` and `PrioritizedVectorReplayBuffer` now respect `sample_avail=True`
  when stacking frames. Only transitions with a complete stack determine sampling
  probabilities and importance weights, even after circular overwrites. Requesting a
  positive batch size raises `ValueError` if no such transition is available.
* N-step returns, generalized advantage estimation, Monte Carlo returns and `SegmentTree`
  now accept `float16` inputs. These are promoted to `float32` before calling Numba.
  N-step targets retain the model output's dtype and device. Prioritized replay also
  promotes half-precision TD errors before exponentiation to avoid overflow.
* `PPO` and `GAIL` skip advantage normalization for one-sample policy minibatches.
  Keeping the raw advantage prevents a NaN actor loss and preserves the policy gradient.
* `BranchingNet` passes flattened observations to its heads when `common_hidden_sizes`
  is omitted or empty. It defaults to one branch and rejects nonpositive values of
  `num_branches` and `action_per_branch` at construction.
* `ContinuousActorProbabilistic` now passes on the hidden state of its preprocess network,
  like `ContinuousActorDeterministic`. A recurrent preprocess network such as `Recurrent`
  used to start from a zero state at every collection step.
* `Collector.collect(n_episode=...)` skips a redundant reset of finished workers.
  Seeded trajectories and training results can change, even when only evaluation
  uses `n_episode`.
* `Collector` and `AsyncCollector` now reset the hidden state of exactly the environments whose
  episode ended, and no longer change the hidden state returned by the policy.
* `Collector` now reports the full episode length even if the replay buffer wraps or is cleared
  between on-policy updates.
* `Collector` now passes the complete episode to hooks when it exactly fills a replay
  subbuffer, wraps back to its starting slot and remains intact. Previously, the empty slice caused
  `EpisodeRolloutHookMCReturn` to raise an `IndexError`.
* `Collector.collect()` now raises a `ValueError` when both `n_step` and `n_episode` are given,
  as documented. Previously collection stopped at whichever was reached first and reset every
  environment, but kept the observations from before that reset, so the next step-based
  collection recorded a transition that never happened or raised an `IndexError`.
* `AsyncCollector` no longer raises an `IndexError` on the first step of random collection or
  with a stateless policy such as `DiscreteQLearningPolicy` with an MLP. Policy and hidden-state
  fields can first appear on later steps, even when only one environment is ready. Action
  storage uses the first batch's shape and dtype, preserving vector actions and large integer IDs.
  Calling `reset_env()` directly now waits for all pending steps and clears each environment's
  hidden state.
* `QRDQN`, `IQN`, `FQF` and `DiscreteCQL` skip bootstrapping when no next action is legal.
  This also prevents NaN returns when all terminal quantiles are `-inf`.
  `IQN` and `FQF` now prefer legal actions even when their scores tie the mask's fill value.
* `Trainer.execute_epoch()` now returns the statistics of the epoch's last training
  collection in `EpochStats.train_collect_stat`. It used to be `None` for online trainers.
* `MultiAgentPolicy` now collects training data with each agent's training settings.
  DQN agents use `eps_training`, and agents with `deterministic_eval` can still sample actions.
  Custom loops can use `with policy.within_training_step():`. The existing
  `policy_within_training_step(policy)` call has the same behavior.
* `TensorboardLogger` and `WandbLogger` now count `training_interval` and `test_interval` from
  the restored env step after `restore_data()`. When resuming with `resume_from_log=True`, they
  used to log the first training collection and the first test regardless of these intervals.
* If you start your own W&B run, pass `sync_tensorboard=True` to `wandb.init()` before opening
  the writer. For an active run with sync off, the `WandbLogger` constructor now tells you
  how to enable it on that run ([#1222](https://github.com/thu-ml/tianshou/issues/1222)).
* `ReplayBuffer.add` and `ReplayBufferManager.add` now raise `ValueError` listing missing
  fields. Update handlers that caught `AttributeError` or `AssertionError` for these errors.
  Pass both `terminated` and `truncated`. The buffer derives `done` from them
  ([#1219](https://github.com/thu-ml/tianshou/issues/1219)).
* `ReplayBuffer.add` now raises `ValueError` for invalid `buffer_ids` such as `[1]` or `[0, 0]`.
  These calls used to write to buffer 0. `None` (the default) and `[0]` still work.
* `PSRL` keeps the reward prior for state-action pairs without observed rewards, and the
  posterior mean of the other pairs depends only on their observed rewards, as its
  docstring says. Before, untried pairs' reward standard deviation dropped from 1 to
  0.0035 after the first update (with `rew_mean_prior=0` and the default `epsilon`), and a
  nonzero `rew_mean_prior` or `epsilon=0` could make it NaN, which made value iteration
  loop forever. The reward prior and statistics are now float64, so float16 priors no
  longer overflow, and integer priors work.
* `PSRL` now squares rewards in `float64`. For buffers loaded via `ReplayBuffer.from_data`,
  this prevents overflow for `float16` rewards of magnitude 256 or more, wraparound for
  integer rewards and precision loss for large `float32` rewards.
* `PSRL(add_done_loop=True)` adds the terminal self-loop only when an episode terminates.
  Truncated episodes used to get it too, which added a self-transition and a zero reward
  for every action at the state where the episode was cut off.
* `HERReplayBuffer` and `HERVectorReplayBuffer` created with `ignore_obs_next=True` now
  compute relabeled rewards for the new goal. They used the original goal, so the rewards
  of relabeled transitions never reflected the goals they were relabeled with.
  These buffers now also keep the `achieved_goal` of `obs_next`, and use it for relabeled
  goals and rewards. At the end of an episode and at the newest transition, they used the
  transition's own achieved goal instead of its successor's, so for an episode `0 -> 1 -> 2`
  the last transition was relabeled with goal `1` and rewarded for reaching it.
  An episode whose last transition was added without `obs_next` keeps its original goal
  and rewards, since the goal achieved after it is unknown.
* `HERReplayBuffer` and `HERVectorReplayBuffer` with `stack_num > 1` now relabel
  transitions. They read frame-stacked observations and failed to write them back.
  All stacked frames of a relabeled observation get the new goal, including frames from
  rows before the first sampled transition of the episode.
* `HERReplayBuffer` and `HERVectorReplayBuffer` no longer call `compute_reward_fn` with
  empty arrays when no sampled episode is selected for relabeling.
* `HERReplayBuffer` and `HERVectorReplayBuffer` now rewrite only the episodes they
  relabel, and store relabeled rewards in the dtype of the stored rewards. All sampled
  episodes used to be rewritten with their rewards cast to `float32`, so `float64` rewards
  were rounded while sampled, including those of episodes that were not relabeled.
* `BCQ` now perturbs the VAE's candidate next actions with the target perturbation model
  when computing critic targets, as in the paper. It used to bootstrap from the
  unperturbed VAE samples and never used `actor_perturbation_target`.
* `Perturbation` now perturbs each candidate action with its own output when the
  preprocess network returns a plain tensor (such as `MLP`). It used to take the first
  row and apply that one perturbation to every candidate.
* `CQL` now tunes its Lagrange multiplier when constructed with a policy already on the GPU
  (`with_lagrange=True`, the default). Previously `cql_alpha` stayed at 1.0.
* `BCQ`, `CQL` and `DiscreteCRR` now bootstrap critic targets through truncated transitions
  and stop only at `terminated`, like the n-step targets of the online algorithms. They used
  `done` and treated time limits as terminal states, e.g. at every episode end of Pendulum
  datasets collected with `Collector`. Bootstrapping through a time limit needs the actual
  final `obs_next` recorded in the dataset. When building a dataset by hand, store it for
  truncated transitions: a transition added without `obs_next` to a buffer that has this key
  gets a zero-filled observation, which is used as if it were real. Buffers created with
  `ignore_obs_next=True` do not keep the final observation, so these targets, like that of
  the newest unfinished transition, use only the reward. Next-state values that are not
  bootstrapped are zeroed rather than multiplied by zero, so a non-finite value such as
  `-inf` no longer turns the target into NaN.
* With `calibrated=True` (the default), `CQL` now uses each transition's own Monte Carlo
  return after a circular overwrite. Partially filled vector buffers no longer raise
  `IndexError` during training. You can also recalibrate a replay for a second run.

  If you saved a partially filled replay after calibrating it with an older version,
  discard the cached returns once before training. Load the original, unprocessed
  replay or run `buffer._meta.pop("calibration_returns", None)` on the loaded copy.
* `Algorithm.value_mask` negates `terminated` logically instead of bitwise. Numeric 0/1
  flags, e.g. `uint8` or `float32` HDF5 datasets loaded with `ReplayBuffer.from_data`,
  used to give integer masks such as 254 for terminal transitions or raise `TypeError`.
* `SACPolicy` clips noisy actions to `[-1, 1]` before scaling them to the environment's
  bounds, avoiding an assertion in `map_action`. `action_scaling=False` leaves them unchanged.
* `OUNoise` continues the process between calls when `size` is a list such as `[3]` and
  the shape is unchanged. It used to compare the stored shape, a tuple, with the list, so
  the process restarted from zero on every call.
* `tianshou.highlevel.experiment` can be imported without the extra `eval`. A plain
  `pip install tianshou` failed with `No module named 'joblib'` for every high-level experiment.
  `joblib` is now only needed for the joblib launcher, and `rliable` for the analysis of
  multiple experiments in `ExperimentBuilder.build_and_run`.
* Adding two `Batch` objects with `+` or `+=` now matches fields by name at each level.
  Different key orders used to silently mix up values. Unmatched names raise `ValueError`.
  At a matching key, `Batch()` on the left stays empty. Adding a number is unchanged.
* `LRSchedulerFactoryLinear` now keeps the learning rate at zero once the scheduler has been
  stepped more often than its parameters imply. Off-policy trainers step it once per gradient
  step, so with more than one gradient step per collection step the rate used to turn negative
  and make the optimizer ascend the loss. If you're resuming the same linear schedule from an
  older checkpoint, check its optimizer's parameter groups after loading. Set any negative
  learning rate to zero before the first update.

## Replay and data collection

* `ReplayBuffer.update` now updates the start index, length and return of the running episode from
  the copied transitions in copy order. Copied transitions continue the running episode until a
  `done` transition is encountered; a following episode previously reported the start index from
  before the copy.
* `PrioritizedReplayBuffer` now uses its own RNG, including for vector and frame-stack
  sampling. Pass `random_seed` when creating a buffer to choose its sampling sequence.
  Training traces may change. Older vector checkpoints retain the manager's saved RNG,
  which may still be at the default seed (42).

## Documentation

* The network API reference now matches the constructor signatures and explains how
  `MLP`, `Net` and `BranchingNet` apply normalization and activation to hidden layers.
* The documentation for `OnlineTrainingConfig.test_in_training` now links to
  `ExperimentBuilder.with_epoch_stop_callback`.
* The quick start examples in the README, the user guide and `examples/discrete` run again.
  They passed the removed seed parameters to `EnvFactoryRegistered`, lacked imports and did not
  reset the collector used for watching the agent. `mujoco_trpo_hl.py` now uses `return_scaling`
  instead of a parameter that `TRPOParams` does not have.

## Development environment

* `poetry.lock` updates fonttools, idna, jinja2, markdown, pyasn1, pyasn1-modules, requests,
  urllib3 and werkzeug to releases with security fixes. Only the pinned development
  environment changes; the package's dependency ranges are unchanged.

# Release 2.1.0 (2026-12-03)

## Upgrading from 2.0.x

* On-policy and off-policy wrappers, including ICM, now step each layer's learning-rate
  schedulers once per `update()`. If you used the [workaround in #1304](https://github.com/thu-ml/tianshou/issues/1304),
  remove `algorithm.lr_schedulers.extend(algorithm.wrapped_algorithm.lr_schedulers)`
  to avoid stepping the wrapped algorithm's schedulers twice.
* `VectorEnvNormObs` now accepts `clip_max` with the same default of `10.0` as `RunningMeanStd`.
  A value of `0` clips normalized observations to zero. If you used `0` to disable clipping,
  set `clip_max=None` in your configuration and saved `obs_rms` objects.
* `RunningMeanStd` now squares the initial standard deviation. If you supplied a variance
  `v`, pass `std=np.sqrt(v)`. The first `update()` replaces the initial mean and variance.
  Statistics saved after an update already contain a variance and need no conversion.
* Discrete Q-learning algorithms and their high-level parameters now default to
  `target_update_freq=None`. DQN variants, `DiscreteCQL` and `DiscreteCRR` resolve this to `0`.
  `DiscreteBCQ` uses the policy's interval, falling back to 8,000 gradient steps.
  An explicit `0` disables the target network and now works for `DiscreteBCQ` too.

## Algorithms and training

* `DQN` applies importance weights to both Huber and MSE losses and updates replay priorities
  from unweighted TD errors ([#1329](https://github.com/thu-ml/tianshou/issues/1329)).
* `DQN` and `BDQN` respect action masks in greedy and epsilon-greedy selection and in
  standard and Double Q-learning targets, even with large or `-inf` masked Q-values.
  The bootstrap value is zero when no next action is legal. `BDQN` applies this per branch.
* `BDQN` uses the configured `gamma` and averages branch values even for a single sample.
  Truncated and unfinished transitions bootstrap only when the next observation is available.
  With `ignore_obs_next=True`, a transition without a successor uses only its immediate reward.
* `C51` and `RainbowDQN` use the same n-step successor for action selection, categorical
  probabilities and returns, even when an episode or the replay buffer ends early.
* Continuous `CQL` samples actions uniformly and pools all importance-corrected samples
  per state. Use finite bounds and replay actions in the critic's coordinates
  (`[-1, 1]` before SAC scales actions for the environment).
* Multi-agent training steps each updated algorithm's schedulers once per batch, even when
  agents share an algorithm. `MultiAgentPolicy` accepts unmasked observations without
  `obs_next` during inference.
* `PolicyPersistence.Mode.POLICY` restores full policies on PyTorch 2.6 and later
  ([#1297](https://github.com/thu-ml/tianshou/issues/1297)). Only load pickled policies from trusted sources.

## Replay and data collection

* `PrioritizedReplayBuffer` and `PrioritizedVectorReplayBuffer` clear stale priorities on reset
  and normalize importance weights using the lowest sampling probability currently in the buffer.
  Updating or overwriting a transition can raise that minimum. Vector buffers now honor
  `set_beta()` and skip per-batch normalization when `weight_norm=False`.
* `Batch.stack` and `Batch.stack_` keep empty rows aligned ([#1089](https://github.com/thu-ml/tianshou/issues/1089))
  and preserve large integer IDs. Present values determine shape and dtype. Missing fields
  get zero for numbers and tensors, and `None` otherwise. Padding zeros are indistinguishable
  from real zeros. `stack_` includes a nonempty `self` as the first row and writes back only
  after all fields succeed.
* `Batch.cat` and `Batch.cat_` preserve gradients for non-leaf tensors. Tensors stacked with
  an explicit `None` retain their gradients through shallow copies and subsequent stacks.
* `EpisodeRolloutHookMerged` accepts hooks with disjoint output keys.
* Collectors use a monotonic clock so clock adjustments no longer distort reported throughput.
* `MovAvg` ignores NaNs and infinities in Python, NumPy and PyTorch inputs.

## Environments and examples

* MuJoCo helpers such as `make_mujoco_env` now ship in `tianshou.env.mujoco`
  ([#988](https://github.com/thu-ml/tianshou/issues/988)). The source tree still supports
  `examples.mujoco.mujoco_env` and the short `mujoco_env` import from `examples/mujoco/`.
* Import Atari networks and wrappers directly from `tianshou.env.atari` or keep using
  the `atari_network` and `atari_wrapper` submodules.
* `ShmemVectorEnv` and `SubprocVectorEnv(share_memory=True)` preserve earlier observations
  across steps and resets, including nested arrays and shapes that differ across workers
  ([#1281](https://github.com/thu-ml/tianshou/issues/1281)).
* Atari and VizDoom examples preserve the channel dimension when `frames_stack=1` during
  training and replay export ([#1006](https://github.com/thu-ml/tianshou/issues/1006)).
  Atari wrappers retain concrete dtypes on NumPy 2.5 and return scaled frames as `float32`.

## Documentation

* The benchmark notebook provides an interactive Altair chart that works offline
  ([#1136](https://github.com/thu-ml/tianshou/issues/1136)).
* The TD3 and TD3+BC docs explain how `policy_noise` and `noise_clip` smooth target actions
  and how collectors apply exploration noise ([#1301](https://github.com/thu-ml/tianshou/issues/1301)).
* The constructor docs for `ContinuousDeterministicPolicy`, `FQF` and `CQL` match their signatures.

# Release 2.0.1 (2026-04-02)

This is a maintenance release.

**Dependencies:**
* `pandas` compatibility was adjusted to require version `< 3` (incompatibility detected) #1289 

**Fixes:**
* `algorithm`:
  * `TRPO`: Fix original policy parameters not being restored upon line search failure #1287
* `highlevel.experiment`:
  * Fix `Experiment.run` returning `ExperimentResult` with `trainer_result` unset (None) #1288 

# Release 2.0.0 (2025-12-01)

This major release of Tianshou is a big step towards cleaner design and improved usability.

Given the large extent of the changes, it was not possible to maintain compatibility with the previous version.
  * Persisted agents that were created with earlier versions cannot be loaded in v2.
  * Source code from v1 can, however, be migrated to v2 with minimal effort.  
    See migration information below. For concrete examples, you may use git to diff individual 
    example scripts with the corresponding ones in `v1.2.0`.

This release is brought to you by [Applied AI Institute gGmbH](https://www.appliedai-institute.de).  

Developers:
  * Dr. Dominik Jain (@opcode81)
  * Michael Panchenko (@MischaPanch)  

## Runtime Environment Compatibility

Tianshou v2 is now compatible with 
  * Python 3.12 and Python 3.13 #1274
  * newer versions of gymnasium (v1+) and numpy (v2+)

Our main test environment remains Python 3.11-based for the time being (see `poetry.lock`).

## Trainer Abstraction

* The trainer logic and configuration is now properly separated between the three cases of on-policy, off-policy
  and offline learning: The base class is no longer a "God" class (formerly `BaseTrainer`) which does it all; logic and functionality has moved
  to the respective subclasses (`OnPolicyTrainer`, `OffPolicyTrainer` and `OfflineTrainer`, with `OnlineTrainer`
  being introduced as a base class for the two former specialisations).

* The trainers now use configuration objects with central documentation (which has been greatly improved to enhance
  clarity and usability in general); every type of trainer now has a dedicated configuration class which provides
  precisely the options that are applicable.

* The interface has been streamlined with improved naming of functions/parameters and limiting the public interface to purely
  the methods and attributes a user should reasonably access.

* Further changes potentially affecting usage:
    * We dropped the iterator semantics: Method `__next__` has been replaced by `execute_epoch`. #913
    * We no longer report outdated statistics (e.g. on rewards/returns when a training step does not collect any full
      episodes)
    * See also "Issues resolved" below (as issue resolution can result in usage changes) 
    * The default value for `test_in_train` was changed from True to False (updating all usage sites to explicitly
      set the parameter), because False is the more natural default, which does not make assumptions about
      returns/score values computed for the data from a collection step being at all meaningful for early stopping
    * The management of epsilon-greedy exploration for discrete Q-learning algorithms has been simplified:
        * All respective Policy implementations (e.g. `DQNPolicy`, `C51Policy`, etc.) now accept two parameters
          `eps_training` and `eps_inference`, which allows the training and test collection cases to be sufficiently
          differentiated and makes the use of callback functions (`train_fn`, `test_fn`) unnecessary if only
          constants are to be set.
        * The setter method `set_eps` has been replaced with `set_eps_training` and `set_eps_inference` accordingly.
      
* Further internal changes unlikely to affect usage:
    * Module `trainer.utils` was removed and the functions therein where moved to class `Trainer`
    * The two places that collected and evaluated test episodes (`_test_in_train` and `_reset`) in addition to 
      `_test_step` were unified to use `_test_step` (with some minor parametrisation) and now log the results 
      of the test step accordingly.

* Issues resolved:
    * Methods `run` and `reset`: Parameter `reset_prior_to_run` of `run` was never respected if it was set to `False`,
      because the implementation of `__iter__` (now removed) would call `reset` regardless - and calling `reset`
      is indeed necessary, because it initializes the training. The parameter was removed and replaced by
      `reset_collectors` (such that `run` now replicates the parameters of `reset`).
    * Inconsistent configuration options now raise exceptions rather than silently ignoring the issue in the 
      hope that default behaviour will achieve what the user intended.
      One condition where `test_in_train` was silently set to `False` was removed and replaced by a warning.
    * The stop criterion `stop_fn` did not consider scores as computed by `compute_score_fn` but instead always used
      mean returns (i.e. it was assumed that the default implementation of `compute_score_fn` applies).
      This is an inconsistency which has been resolved.
    * The `gradient_step` counter was flawed (as it made assumptions about the underlying algorithms, which were 
      not valid). It has been replaced with an update step counter.
      Members of `InfoStats` and parameters of `Logger` (and subclasses) were changed accordingly.

* Migration information at a glance:
    * Training parameters are now passed via instances of configuration objects instead of directly as keyword arguments:
      `OnPolicyTrainerParams`, `OffPolicyTrainerParams`, `OfflineTrainerParams`.
        * Changed parameter default: Default for `test_in_train` was changed from True to False.
        * Changed parameter names to improve clarity:
            * `max_epoch` (`num_epochs` in high-level API) -> `max_epochs`
            * `step_per_epoch` -> `epoch_num_steps`
            * `episode_per_test` (`num_test_episodes` in high-level API) -> `test_step_num_episodes`
            * `step_per_collect` -> `collection_step_num_env_steps`
            * `episode_per_collect` ->  collection_step_num_episodes`
            * `update_per_step` -> `update_step_num_gradient_steps_per_sample`
            * `repeat_per_collect` -> `update_step_num_repetitions`
    * Trainer classes have been renamed:
        * `OnpolicyTrainer` -> `OnPolicyTrainer`
        * `OffpolicyTrainer` -> `OffPolicyTrainer`
    * Method `run`: The parameter `reset_prior_to_run` was removed and replaced by `reset_collectors` (see above).
    * Methods `run` and `reset`: The parameter `reset_buffer` was renamed to `reset_collector_buffers` for clarity
    * Trainers are no longer iterators; manual usage (not using `run`) should simply call `reset` followed by
      calls of `execute_epoch`.

## Algorithms and Policies

* We now conceptually differentiate between the learning algorithm and the policy being optimised:

  * The abstraction `BasePolicy` is thus replaced by `Algorithm` and `Policy`, and the package was renamed 
    from `tianshou.policy` to `tianshou.algorithm`.

  * Migration information: The instantiation of a policy is replaced by the instantiation of an `Algorithm`,
    which is passed a `Policy`. In most cases, the former policy class name `<Name>Policy` is replaced by algorithm
    class `<Name>`; exceptions are noted below.
  
      * `ImitationPolicy` -> `OffPolicyImitationLearning`, `OfflineImitationLearning` 
      * `PGPolicy` -> `Reinforce` 
      * `MultiAgentPolicyManager` -> `MultiAgentOnPolicyAlgorithm`, `MultiAgentOffPolicyAlgorithm` 
      * `MARLRandomPolicy` -> `MARLRandomDiscreteMaskedOffPolicyAlgorithm`

    For the respective subtype of `Policy` to use, see the respective algorithm class' constructor.
  
* Interface changes/improvements:
    * Core methods have been renamed (and removed from the public interface; #898):
        * `process_fn` -> `_preprocess_batch`
        * `post_process_fn` -> `_postprocess_batch`
        * `learn` -> `_update_with_batch`
    * The updating interface has been cleaned up (#949):
        * Functions `update` and `_update_with_batch` (formerly `learn`) no longer have `*args` and `**kwargs`.
        * Instead, the interfaces for the offline, off-policy and on-policy cases are properly differentiated.
    * New method `run_training`: The `Algorithm` abstraction can now directly initiate the learning process via this method.
    * `Algorithms` no longer require `torch.optim.Optimizer` instances and instead require `OptimizerFactory` 
      instances, which create the actual optimizers internally. #959
      The new `OptimizerFactory` abstraction simultaneously handles the creation of learning rate schedulers
      for the optimizers created (via method `with_lr_scheduler_factory` and accompanying factory abstraction 
      `LRSchedulerFactory`).
      The parameter `lr_scheduler` has thus been removed from all algorithm constructors.
    * The flag `updating` has been removed (no internal usage, general usefulness questionable).
    * Removed `max_action_num`, instead read it off from `action_space`
    * Parameter changes:
        * `actor_step_size` -> `trust_region_size` in NP
        * `discount_factor` -> `gamma` (was already used internally almost everywhere) 
        * `reward_normalization` -> `return_standardization` or `return_scaling` (more precise naming) or removed (was actually unsupported by Q-learning algorithms)
            * `return_standardization` in `Reinforce` and `DiscreteCRR` (as it applies standardization of returns)
            * `return_scaling` in actor-critic on-policy algorithms (A2C, PPO, GAIL, NPG, TRPO)
            * removed from Q-learning algorithms, where it was actually unsupported (DQN, C561, etc.)
        * `clip_grad` -> `max_grad_norm` (for consistency)
        * `clip_loss_grad` -> `huber_loss_delta` (allowing to control not only the use of the Huber loss but also its essential parameter)
        * `estimation_step` -> `n_step_return_horizon` (more precise naming)
  
* Internal design improvements:

    * Introduced an abstraction for the alpha parameter (coefficient of the entropy term) 
      in `SAC`, `DiscreteSAC` and other algorithms.
        * Class hierarchy:
            * Abstract base class `Alpha` base class with value property and update method
            * `FixedAlpha` for constant entropy coefficients
            * `AutoAlpha` for automatic entropy tuning (replaces the old tuple-based representation)
        * The (auto-)updating logic is now completely encapsulated, reducing the complexity of the algorithms.
        * Implementations for continuous and discrete cases now share the same abstraction,
          making the codebase more consistent while preserving the original functionality.
      
    * Introduced a policy base class `ContinuousPolicyWithExplorationNoise` which encapsulates noise generation 
      for continuous action spaces (e.g. relevant to `DDPG`, `SAC` and `REDQ`).
  
    * Multi-agent RL methods are now differentiated by the type of the sub-algorithms being employed
      (`MultiAgentOnPolicyAlgorithm`, `MultiAgentOffPolicyAlgorithm`), which renders all interfaces clean.
      Helper class `MARLDispatcher` has been factored out to manage the dispatching of data to the respective agents.
  
    * Algorithms now internally use a wrapper (`Algorithm.Optimizer`) around the optimizers; creation is handled
      by method `_create_optimizer`. 
        * This facilitates backpropagation steps with gradient clipping.  
        * The optimizers of an Algorithm instance are now centrally tracked, such that we can ensure that the 
          optimizers' states are handled alongside the model parameters when calling `state_dict` or `load_state_dict` 
          on the `Algorithm` instance.
          Special handling of the restoration of optimizers' state dicts was thus removed from examples and tests.
      
    * Lagged networks (target networks) are now conveniently handled via the new algorithm mixins 
      `LaggedNetworkPolyakUpdateAlgorithmMixin` and `LaggedNetworkFullUpdateAlgorithmMixin`. 
      Using these mixins, 
  
        * a lagged network can simply be added by calling `_add_lagged_network`
        * the torch method `train` must no longer be overridden to ensure that the target networks
          are never set to train mode/remain in eval mode (which was prone to errors),
        * a method which updates all target networks with their source networks is automatically
          provided and does not need to be implemented specifically for every algorithm 
          (`_update_lagged_network_weights`).    

      All classes which make use of lagged networks were updated to use these mixins, simplifying
      the implementations and reducing the potential for implementation errors.
      (In the BCQ implementation, the VAE network was not correctly handled, but due to the way 
      in which examples were structured, it did not result in an error.)

* Fixed issues in the class hierarchy (particularly critical violations of the Liskov substitution principle): 
    * Introduced base classes (to retain factorization without abusive inheritance):
        * `ActorCriticOnPolicyAlgorithm`
        * `ActorCriticOffPolicyAlgorithm`
        * `ActorDualCriticsOffPolicyAlgorithm` (extends `ActorCriticOffPolicyAlgorithm`)
        * `QLearningOffPolicyAlgorithm`
    * `A2C`: Inherit from `ActorCriticOnPolicyAlgorithm` instead of `Reinforce`
    * `BDQN`:
        * Inherit from `QLearningOffPolicyAlgorithm` instead of `DQN`
        * Remove parameter `clip_loss_grad` (unused; only passed on to former base class)
        * Remove parameter `estimation_step`, for which only one option was valid 
    * `C51`:
        * Inherit from `QLearningOffPolicyAlgorithm` instead of `DQN`
        * Remove parameters `clip_loss_grad` and `is_double` (unused; only passed on to former base class)
    * `CQL`:
        * Inherit directly from `OfflineAlgorithm` instead of `SAC` (off-policy).
        * Remove parameter `estimation_step` (now `n_step_return_horizon`), which was not actually used (it was only passed it on to its
          superclass).
    * `DiscreteBCQ`: 
        * Inherit directly from `OfflineAlgorithm` instead of `DQN`
        * Remove unused parameters `clip_loss_grad` and `is_double`, which were only passed on to
          former the base class but actually unused. 
    * `DiscreteCQL`: Remove unused parameters `clip_loss_grad` and `is_double`, which were only passed on to
      base class `QRDQN` (and unused by it).
    * `DiscreteCRR`: Inherit directly from `OfflineAlgorithm` instead of `Reinforce` (on-policy)
    * `FQF`: Remove unused parameters `clip_loss_grad` and `is_double`, which were only passed on to
      base class `QRDQN` (and unused by it).
    * `IQN`: Remove unused parameters `clip_loss_grad` and `is_double`, which were only passed on to 
      base class `QRDQN` (and unused by it).
    * `NPG`: Inherit from `ActorCriticOnPolicyAlgorithm` instead of `A2C`
    * `QRDQN`: 
        * Inherit from `QLearningOffPolicyAlgorithm` instead of `DQN`
        * Remove parameters `clip_loss_grad` and `is_double` (unused; only passed on to former base class) 
    * `REDQ`: Inherit from `ActorCriticOffPolicyAlgorithm` instead of `DDPG`
    * `SAC`: Inherit from `ActorDualCriticsOffPolicyAlgorithm` instead of `DDPG`
    * `TD3`: Inherit from `ActorDualCriticsOffPolicyAlgorithm` instead of `DDPG`

## High-Level API

* Detailed optimizer configuration (analogous to the procedural API) is now possible:
    * All optimizers can be configured in the respective algorithm-specific `Params` object by using
      `OptimizerFactoryFactory` instances as parameter values (e.g. `optim`, `actor_optim`, `critic_optim`, etc.).
    * Learning rate schedulers remain separate parameters and now use `LRSchedulerFactoryFactory` 
      instances. The respective parameter names now use the suffix `lr_scheduler` instead of `lr_scheduler_factory`
      (as the precise nature need not be reflected in the name; brevity is preferable).
  
* `SamplingConfig` is replaced by `TrainingConfig` and subclasses differentiating off-policy and on-policy cases 
  appropriately (`OnPolicyTrainingConfig`, `OffPolicyTrainingConfig`).
    * The `test_in_train` parameter is now exposed (default False).
    * Inapplicable arguments can no longer be set in the respective subclass (e.g. `OffPolicyTrainingConfig` does not
      contain parameter `repeat_per_collect`). 
    * All parameter names have been aligned with the new names used by `TrainerParams` (see above).

* Add option to customize the factory for the collector (`ExperimentBuilder.with_collector_factory`),
  adding the abstraction `CollectorFactory`. #1256

## Peripheral Changes

* The `Actor` classes have been renamed for clarity (#1091):
    * `BaseActor` -> `Actor` 
    * `continuous.ActorProb` -> `ContinuousActorProbabilistic`
    * `coninuous.Actor` -> `ContinuousActorDeterministic`
    * `discrete.Actor` -> `DiscreteActor`
* The `Critic` classes have been renamed for clarity (#1091):
    * `continuous.Critic` -> `ContinuousCritic`
    * `discrete.Critic` -> `DiscreteCritic`
* Moved Atari helper modules `atari_network` and `atari_wrapper` to the library under `tianshou.env.atari`.
* Fix issues pertaining to the torch device assignment of network components (#810):
    * Remove 'device' member (and the corresponding constructor argument) from the following classes:
      `BranchingNet`, `C51Net`, `ContinuousActorDeterministic`, `ContinuousActorProbabilistic`, `ContinuousCritic`, 
      `DiscreteActor`, `DiscreteCritic`, `DQNet`, `FullQuantileFunction`, `ImplicitQuantileNetwork`, 
      `IntrinsicCuriosityModule`, `MLPActor`, `MLP`, `Perturbation`, `QRDQNet`, `Rainbow`, `Recurrent`, 
      `RecurrentActorProb`, `RecurrentCritic`, `VAE`
    * (Peripheral change:) Require the use of keyword arguments for the constructors of all of these classes 
* Clean up handling of modules that define attribute `output_dim`, introducing the explicit base class 
  `ModuleWithVectorOutput`
    * Interfaces where one could specify either a module with `output_dim` or additionally provide the output 
      dimension as an argument were changed to use `ModuleWithVectorOutput`.
    * The high-level API class `IntermediateModule` can now provide a `ModuleWithVectorOutput` instance 
      (via adaptation if necessary).
* The class hierarchy of supporting `nn.Module` implementations was cleaned up (#1091):
    * With the fundamental base classes `ActionReprNet` and `ActionReprNetWithVectorOutput`, we etablished a 
      well-defined interface for the most commonly used `forward` interface in Tianshou's algorithms & policies. #948
    * Some network classes were renamed:
        * `ScaledObsInputModule` -> `ScaledObsInputActionReprNet` 
        * `Rainbow` -> `RainbowNet` 
* All modules containing base classes were renamed from `base` to a more descriptive name, rendering
  file names unique.

# Release 1.2.0 (2025-06-23)

This is the final release in the 1.x series before Tianshou v2.0.0.
It resolves performance regressions introduced in v1.1.0 and resolves several issues, 
partly by backporting improvements from the upcoming v2.0.0 release.

This release is brought to you by [Applied AI Institute gGmbH](https://www.appliedai-institute.de).

Core developers:
* Dr. Dominik Jain (@opcode81)
* Michael Panchenko (@MischaPanch)

## Changes/Improvements

- `trainer`:
    - Custom scoring now supported for selecting the best model. #1202
- `highlevel`:
    - `DiscreteSACExperimentBuilder`: Expose method `with_actor_factory_default` #1248 #1250
    - `ActorFactoryDefault`: Fix parameters for hidden sizes and activation not being 
      passed on in the discrete case (affects `with_actor_factory_default` method of experiment builders)
    - `ExperimentConfig`: Do not inherit from other classes, as this breaks automatic handling by
      `jsonargparse` when the class is used to define interfaces (as in high-level API examples)
    - `AutoAlphaFactoryDefault`: Differentiate discrete and continuous action spaces
      and allow coefficient to be modified, adding an informative docstring
      (previous implementation was reasonable only for continuous action spaces)
        - Adjust usage in `atari_sac_hl` example accordingly.
    - `NPGAgentFactory`, `TRPOAgentFactory`: Fix optimizer instantiation including the actor parameters
      (which was misleadingly suggested in the docstring in the respective policy classes; docstrings were fixed),
      as the actor parameters are intended to be handled via natural gradients internally
- `data`:
    - `ReplayBuffer`: Fix collection of empty episodes being disallowed 
    - Collection was slow due to `isinstance` checks on Protocols and due to Buffer integrity validation. This was solved
      by no longer performing `isinstance` on Protocols and by making the integrity validation disabled by default.
- Tests:
    - We have introduced extensive **determinism tests** which allow to validate whether
      training processes deterministically compute the same results across different development branches.
      This is an important step towards ensuring reproducibility and consistency, which will be 
      instrumental in supporting Tianshou developers in their work, especially in the context of
      algorithm development and evaluation. 
  
## Breaking Changes

- `trainer`:
    - `BaseTrainer.run` and `__iter__`: Resetting was never optional prior to running the trainer,
      yet the recently introduced parameter `reset_prior_to_run` of `run` suggested that it _was_ optional.
      Yet the parameter was ultimately not respected, because `__iter__` would always call `reset(reset_collectors=True, reset_buffer=False)`
      regardless. The parameter was removed; instead, the parameters of `run` now mirror the parameters of `reset`,
      and the implicit `reset` call in `__iter__` was removed.     
      This aligns with upcoming changes in Tianshou v2.0.0.  
        * NOTE: If you have been using a trainer without calling `run` but by directly iterating over it, you
          will need to call `reset` on the trainer explicitly before iterating over the trainer.
        * Using a trainer as an iterator is considered deprecated and support for this will be removed in Tianshou v2.0.0.
- `data`:
    - `InfoStats` has a new non-optional field `best_score` which is used
      for selecting the best model. #1202
- `highlevel`:
    - Change the way in which seeding is handled: The mechanism introduced in v1.1.0 
      was completely revised:
        - The `training_seed` and `test_seed` attributes were removed from `SamplingConfig`.
          Instead, the seeds are derived from the seed defined in `ExperimentConfig`.
        - Seed attributes of `EnvFactory` classes were removed. 
          Instead, seeds are passed to methods of `EnvFactory`.

# Release 1.1.0 (2024-08-10)

**NOTE**: This release introduced (potentially severe) performance regressions in data collection, please switch to a newer release for better performance.

## Highlights

### Evaluation Package

This release introduces a new package `evaluation` that integrates best
practices for running experiments (seeding test and train environmets) and for
evaluating them using the [rliable](https://github.com/google-research/rliable)
library. This should be especially useful for algorithm developers for comparing
performances and creating meaningful visualizations. **This functionality is
currently in alpha state** and will be further improved in the next releases.
You will need to install tianshou with the extra `eval` to use it.

The creation of multiple experiments with varying random seeds has been greatly
facilitated. Moreover, the `ExpLauncher` interface has been introduced and
implemented with several backends to support the execution of multiple
experiments in parallel.

An example for this using the high-level interfaces can be found
[here](examples/mujoco/mujoco_ppo_hl_multi.py), examples that use low-level
interfaces will follow soon.

### Improvements in Batch

Apart from that, several important
extensions have been added to internal data structures, most notably to `Batch`.
Batches now implement `__eq__` and can be meaningfully compared. Applying
operations in a nested fashion has been significantly simplified, and checking
for NaNs and dropping them is now possible.

One more notable change is that torch `Distribution` objects are now sliced when
slicing a batch. Previously, when a Batch with say 10 actions and a dist
corresponding to them was sliced to `[:3]`, the `dist` in the result would still
correspond to all 10 actions. Now, the dist is also "sliced" to be the
distribution of the first 3 actions.

A detailed list of changes can be found below.

## Changes/Improvements

- `evaluation`: New package for repeating the same experiment with multiple
  seeds and aggregating the results. #1074 #1141 #1183
- `data`:
    - `Batch`:
        - Add methods `to_dict` and `to_list_of_dicts`. #1063 #1098
        - Add methods `to_numpy_` and `to_torch_`. #1098, #1117
        - Add `__eq__` (semantic equality check). #1098
        - `keys()` deprecated in favor of `get_keys()` (needed to make iteration
          consistent with naming) #1105.
        - Major: new methods for applying functions to values, to check for NaNs
          and drop them, and to set values. #1181
        - Slicing a batch with a torch distribution now also slices the
          distribution. #1181
    - `data.collector`:
        - `Collector`:
            - Introduced `BaseCollector` as a base class for all collectors.
              #1123
            - Add method `close` #1063
            - Method `reset` is now more granular (new flags controlling
              behavior). #1063
        - `CollectStats`: Add convenience
          constructor `with_autogenerated_stats`. #1063
- `trainer`:
    - Trainers can now control whether collectors should be reset prior to
      training. #1063
- `policy`:
    - introduced attribute `in_training_step` that is controlled by the trainer.
      #1123
    - policy automatically set to `eval` mode when collecting and to `train`
      mode when updating. #1123
    - Extended interface of `compute_action` to also support array-like inputs
      #1169
- `highlevel`:
    - `SamplingConfig`:
        - Add support for `batch_size=None`. #1077
        - Add `training_seed` for explicit seeding of training and test
          environments, the `test_seed` is inferred from `training_seed`. #1074
    - `experiment`:
        - `Experiment` now has a `name` attribute, which can be set
          using `ExperimentBuilder.with_name` and
          which determines the default run name and therefore the persistence
          subdirectory.
          It can still be overridden in `Experiment.run()`, the new parameter
          name being `run_name` rather than
          `experiment_name` (although the latter will still be interpreted
          correctly). #1074 #1131
        - Add class `ExperimentCollection` for the convenient execution of
          multiple experiment runs #1131
        - The `World` object, containing all low-level objects needed for
          experimentation,
          can now be extracted from an `Experiment` instance. This enables
          customizing
          the experiment prior to its execution, bridging the low and high-level
          interfaces. #1187
        - `ExperimentBuilder`:
            - Add method `build_seeded_collection` for the sound creation of
              multiple
              experiments with varying random seeds #1131
            - Add method `copy` to facilitate the creation of multiple
              experiments from a single builder #1131
    - `env`:
        - Added new `VectorEnvType` called `SUBPROC_SHARED_MEM_AUTO` and used in
          for Atari and Mujoco venv creation. #1141
- `utils`:
    - `logger`:
        - Loggers can now restore the logged data into python by using the
          new `restore_logged_data` method. #1074
        - Wandb logger extended #1183
    - `net.continuous.Critic`:
        - Add flag `apply_preprocess_net_to_obs_only` to allow the
          preprocessing network to be applied to the observations only (without
          the actions concatenated), which is essential for the case where we
          want
          to reuse the actor's preprocessing network #1128
    - `torch_utils` (new module)
        - Added context managers `torch_train_mode`
          and `policy_within_training_step` #1123
    - `print`
        - `DataclassPPrintMixin` now supports outputting a string, not just
          printing the pretty repr. #1141

## Fixes

- `highlevel`:
    - `CriticFactoryReuseActor`: Enable the Critic
      flag `apply_preprocess_net_to_obs_only` for continuous critics,
      fixing the case where we want to reuse an actor's preprocessing network
      for the critic (affects usages
      of the experiment builder method `with_critic_factory_use_actor` with
      continuous environments) #1128
    - Policy parameter `action_scaling` value `"default"` was not correctly
      transformed to a Boolean value for
      algorithms SAC, DDPG, TD3 and REDQ. The value `"default"` being truthy
      caused action scaling to be enabled
      even for discrete action spaces. #1191
- `atari_network.DQN`:
    - Fix constructor input validation #1128
    - Fix `output_dim` not being set if `features_only`=True
      and `output_dim_added_layer` is not None #1128
- `PPOPolicy`:
    - Fix `max_batchsize` not being used in `logp_old` computation
      inside `process_fn` #1168
- Fix `Batch.__eq__` to allow comparing Batches with scalar array values #1185

## Internal Improvements

- `Collector`s rely less on state, the few stateful things are stored explicitly
  instead of through a `.data` attribute. #1063
- Introduced a first iteration of a naming convention for vars in `Collector`s.
  #1063
- Generally improved readability of Collector code and associated tests (still
  quite some way to go). #1063
- Improved typing for `exploration_noise` and within Collector. #1063
- Better variable names related to model outputs (logits, dist input etc.).
  #1032
- Improved typing for actors and critics, using Tianshou classes
  like `Actor`, `ActorProb`, etc.,
  instead of just `nn.Module`. #1032
- Added interfaces for most `Actor` and `Critic` classes to enforce the presence
  of `forward` methods. #1032
- Simplified `PGPolicy` forward by unifying the `dist_fn` interface (see
  associated breaking change). #1032
- Use `.mode` of distribution instead of relying on knowledge of the
  distribution type. #1032
- Exception no longer raised on `len` of empty `Batch`. #1084
- tests and examples are covered by `mypy`. #1077
- `Actor` is more used, stricter typing by making it generic. #1077
- Use explicit multiprocessing context for creating `Pipe` in `subproc.py`.
  #1102

## Breaking Changes

- `data`:
    - `Collector`:
        - Removed `.data` attribute. #1063
        - Collectors no longer reset the environment on initialization.
          Instead, the user might have to call `reset` expicitly or
          pass `reset_before_collect=True` . #1063
        - Removed `no_grad` argument from `collect` method (was unused in
          tianshou). #1123
    - `Batch`:
        - Fixed `iter(Batch(...)` which now behaves the same way
          as `Batch(...).__iter__()`.
          Can be considered a bugfix. #1063
        - The methods `to_numpy` and `to_torch` in are not in-place anymore
          (use `to_numpy_` or `to_torch_` instead). #1098, #1117
        - The method `Batch.is_empty` has been removed. Instead, the user can
          simply check for emptiness of Batch by using `len` on dicts. #1144
        - Stricter `cat_`, only concatenation of batches with the same structure
          is allowed. #1181
        - `to_torch` and `to_numpy` are no longer static methods.
          So `Batch.to_numpy(batch)` should be replaced by `batch.to_numpy()`.
          #1200
- `utils`:
    - `logger`:
        - `BaseLogger.prepare_dict_for_logging` is now abstract. #1074
        - Removed deprecated and unused `BasicLogger` (only affects users who
          subclassed it). #1074
    - `utils.net`:
        - `Recurrent` now receives and returns
          a `RecurrentStateBatch` instead of a dict. #1077
    - Modules with code that was copied from sensAI have been replaced by
      imports from new dependency sensAI-utils:
        - `tianshou.utils.logging` is replaced with `sensai.util.logging`
        - `tianshou.utils.string` is replaced with `sensai.util.string`
        - `tianshou.utils.pickle` is replaced with `sensai.util.pickle`
- `env`:
    - All VectorEnvs now return a numpy array of info-dicts on reset instead of
      a list. #1063
- `policy`:
    - Changed interface of `dist_fn` in `PGPolicy` and all subclasses to take a
      single argument in both
      continuous and discrete cases. #1032
- `AtariEnvFactory` constructor (in examples, so not really breaking) now
  requires explicit train and test seeds. #1074
- `EnvFactoryRegistered` now requires an explicit `test_seed` in the
  constructor. #1074
- `highlevel`:
    - `params`: The parameter `dist_fn` has been removed from the parameter
      objects (`PGParams`, `A2CParams`, `PPOParams`, `NPGParams`, `TRPOParams`).
      The correct distribution is now determined automatically based on the
      actor factory being used, avoiding the possibility of
      misspecification. Persisted configurations/policies continue to work as
      expected, but code must not specify the `dist_fn` parameter.
      #1194 #1195
    - `env`:
        - `EnvFactoryRegistered`: parameter `seed` has been replaced by the pair
          of parameters `training_seed` and `test_seed`
          Persisted instances will continue to work correctly.
          Subclasses such as `AtariEnvFactory` are also affected requires
          explicit train and test seeds. #1074
        - `VectorEnvType`: `SUBPROC_SHARED_MEM` has been replaced
          by `SUBPROC_SHARED_MEM_DEFAULT`. It is recommended to
          use `SUBPROC_SHARED_MEM_AUTO` instead. However, persisted configs will
          continue working. #1141

## Tests

- Fixed env seeding it `test_sac_with_il.py` so that the test doesn't fail
  randomly. #1081
- Improved CI triggers and added telemetry (if requested by user) #1177
- Improved environment used in tests.
- Improved tests bach equality to check with scalar values #1185

## Dependencies

- [DeepDiff](https://github.com/seperman/deepdiff) added to help with diffs of
  batches in tests. #1098
- Bumped black, idna, pillow
- New extra "eval"
- Bumped numba to >=60.0.0, permitting installation on python 3.12 # 1177
- New dependency sensai-utils


# Release 1.0.0 (2024-03-20)

This release focuses on updating and improving Tianshou internals (in particular, code quality) while creating relatively few breaking changes (apart from things like the python and dependencies' versions).

We view it as a significant step for transforming Tianshou into the go-to place both for RL researchers, as well as for RL practitioners working on industry projects. 
 
This is the first release after the [appliedAI Institute](https://www.appliedai-institute.de/en/) (the [TransferLab](https://transferlab.ai/) division) has decided to further develop Tianshou and provide long-term support. 

## Breaking Changes
- dropped support of python<3.11
- dropped support of gym, from now on only Gymnasium envs are supported
- removed functions like `offpolicy_trainer` in favor of `OffpolicyTrainer(...).run()` (this affects all example scripts)
- several breaking changes related to removing `**kwargs` from signatures, renamings of internal attributes (like `critic1` -> `critic`)
- Outputs of training methods are now dataclasses instead of dicts

## Functionality Extensions
### Major
- High level interfaces for experiments, demonstrated by the new example scripts with names ending in `_hl.py`
### Minor
- Method to compute action directly from a policy's observation, can be used for unrolling
- Support for custom keys in ReplayBuffer
- Support for CalQL as part of CQL
- Support for explicit setting of multiprocessing context for SubprocEnvWorker
- `critic2` no longer has to be explicitly constructed and passed if it is supposed to be the same network as `critic` (formerly `critic1`)

## Internal Improvements
### Build and Docs
- Completely changed the build pipeline. Tianshou now uses poetry, black, ruff, poethepoet, nbqa and other niceties.
- Notebook tutorials are now part of the repository (previously they were in a drive). They were fixed and are executed during the build as integration tests, in addition to serving as documentation. Parts of the content have been improved.
- Documentation is now built with jupyter book. JavaScript code has been slightly improved, JS dependencies are included as part of the repository.
- Many improvements in docstrings
### Typing
- Adding `BatchPrototypes` to cover the fields needed and returned by methods relying on batches in a backwards compatible way
- Removing `**kwargs` from policies' constructors
- Overall, much stricter and more correct typing. Removing `kwargs` and replacing dicts by dataclasses in several places.
- Making use of `Generic`  to express different kinds of stats that can be returned by `learn` and `update`
- Improved typing in `tests` and `examples`, close to passing mypy
### General
- Reduced duplication, improved readability and simplified code in several places
- Use `dist.mode` instead of inferring `loc` or `argmax` from the `dist_fn` input

## Contributions
### The OG creators
- @Trinkle23897 participated in almost all aspects of the coordination and reviewed most of the merged PRs
- @nuance1979 participated in several discussions
### From appliedAI
The team working on this release of Tianshou consisted of @opcode81 @MischaPanch @maxhuettenrauch @carlocagnetta @bordeauxred
### External contributions
- @BFAnas participated in several discussions and contributed the CalQL implementation, extending the pre-processing logic.
- @dantp-ai fixed many mypy issues and improved the tests
- @arnaujc91 improved the logic of computing deterministic actions
- Many other contributors, among them many new ones participated in this release. The Tianshou team is very grateful for your contributions!


# Older Releases

See [releases on GitHub](https://github.com/thu-ml/tianshou/releases)
