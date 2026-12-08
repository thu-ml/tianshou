# Algorithm checks

[中文 · 算法验收](../zh/algorithms.md)

The [core specification](README.md) covers data, scheduling and shared return calculations. The [algorithm use cases](requirements.md#choosing-and-extending-algorithms) explain when each method is needed. These checks distinguish 25 algorithms by errors that can survive a successful training run. Double and Dueling are composable options. PSRL is outside the scope.

Exercise the real policy. Fix initial parameters, data, samples, noise and optimizer state. Calculate expectations independently with small arrays or exhaustive enumeration. Vary only the factor under test. Specify where gradients stop. These checks complement the exact losses, hyperparameters and training recipes for the chosen variant.

## Discrete Q-learning

| Algorithm | Setup | Expected result |
| --- | --- | --- |
| [DQN](https://arxiv.org/abs/1312.5602) | Two actions. Fix the selected action, reward, final values and target network. | Changing the independent output of the unselected current action preserves the selected TD error. Its output gradient is zero. |
| [Branching DQN](https://arxiv.org/abs/1711.08946) | Two branches with different legal sets. Change an illegal score in one branch while holding the others fixed. | Compare each greedy action with a hand calculation. This implementation uses equal branch widths and averages the selected next values. If any branch has no legal choice at a required bootstrap, reject the target. |
| [C51](https://arxiv.org/abs/1707.06887) | Set `num_atoms=3, v_min=0, v_max=2`. Project unit masses at 1, 1.25 and 3. | Obtain `[0,1,0]`, `[0,0.75,0.25]` and `[0,0,1]`. A mass exactly on a support point must be preserved. |
| [Rainbow](https://arxiv.org/abs/1710.02298) | Choose `estimation_step=3` explicitly. Fix the noise and samples. Make the online and target greedy actions disagree. Give the first and last steps different priorities. | Check online selection, target distribution, multi-step shift and scaling, and projection. Apply importance weights to per-sample losses only. Update only the anchor. |
| [QR-DQN](https://arxiv.org/pdf/1710.10044) | Use two predicted and two target quantiles with both positive and negative residuals. | Enumerate all four pairwise quantile losses in two loops. Permuting equally weighted targets preserves the loss and prediction gradients. |
| [IQN](https://arxiv.org/abs/1806.06923) | Fix the quantile fractions for training and evaluation separately. Keep each fraction paired with its prediction. | Permuting the fractions permutes predictions in the same way. Equally weighted action means and loss stay fixed. |
| [FQF](https://arxiv.org/abs/1911.02140) | Set `num_fractions=2` on `QuantileHead`. Two intervals of widths 0.25 and 0.75 have midpoint predictions 2 and 6. | Expect 5. Widths are nonnegative and sum to one. Check fraction and value loss gradients on their respective independent parameters. Reject a second count passed to `FQFPolicy`. |

- **Exploration.** `DQNPolicy` defaults to `eps=0.1` in training. With fixed Q values, `policy.set_eps(0)` selects the best legal action and `policy.set_eps(1)` samples uniformly among legal actions. Evaluation uses the greedy action.
- **Loss reporting.** Compare `metrics["loss"]` to the mean of the per-row losses, including any importance weights. Discrete BCQ reports `loss/q` and `loss/bc` separately. The latter includes any imitation logit penalty.
- **[Double](https://arxiv.org/abs/1509.06461).** With both actions legal, online next values `[8, 1]` and target values `[2, 7]`, Double bootstraps with 2. The ordinary maximum gives 7.
- **[Dueling](https://arxiv.org/abs/1511.06581).** Under mean centering, a uniform shift of all advantages at a state leaves Q values unchanged. Their average equals the state value.

## Policy gradients

| Algorithm | Setup | Expected result |
| --- | --- | --- |
| [PG / REINFORCE](https://doi.org/10.1007/BF00992696) | Use a complete short episode with rewards only in the second half, no baseline and no extra regularization. | Compute each discounted return and log-probability gradient by hand. Rewards from the next episode cannot affect these results. |
| A2C | Use separate actor and critic networks. Fix both positive and negative advantages and the returns. | Check the policy and value losses separately. Backpropagating the policy term alone sends no gradient through advantage weights to the independent critic. |
| [PPO](https://arxiv.org/abs/1707.06347) | To check clipping alone, set `advantage_normalization=False`. Use ratios 1.5 and 0.5, advantages ±1 and clip widths 0.2 and 0.05. Include an actor with dropout. | Compare the gains to `min(rA, clip(r, 1−ε, 1+ε) A)`. Recover the actual behavior log probability. A full epoch visits each anchor once, including the last partial batch. |
| [NPG](https://papers.neurips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html) | Construct a positive definite Fisher matrix for a tiny model using the configured damping. | Compare the unscaled natural gradient with a direct linear solve and inspect the residual. A nonidentity diagonal separates it from an ordinary gradient. |
| [TRPO](https://arxiv.org/pdf/1502.05477) | Make the full step violate the KL bound but a shorter one acceptable. Then make all candidates fail. | Require the configured KL and improvement tests for acceptance. If all fail, restore the original policy parameters. Check an independent value function separately. |

## Off-policy actor-critic

| Algorithm | Setup | Expected result |
| --- | --- | --- |
| [DDPG](https://arxiv.org/abs/1509.02971) | Make the target actor and critic differ clearly from the online pair. | Use the target branch for the TD target. Pass the online Q derivative with respect to the action into the actor. Check the configured target synchronization. |
| [TD3](https://arxiv.org/abs/1802.09477) | Set target Q values to 2 and 7, force target noise to reach the bounds and use delay 2. | Apply noise and action clipping and use the lower target. Over two critic updates, update the actor only on its scheduled step. |
| [SAC](https://arxiv.org/abs/1812.05905) | Fix reparameterization noise and temperature for a tractable continuous distribution. | Verify the squashed-action log density and entropy sign. At zero temperature the entropy term disappears for fixed actions and estimates. |
| [Discrete SAC](https://arxiv.org/abs/1910.07207) | Give two legal actions distinct probabilities and values. Add an illegal action. | Enumerate `Σ π(a) [Q(a) − α log π(a)]` over legal actions. Zero-probability terms contribute zero. Illegal values cannot affect the result or gradients. |
| [REDQ](https://arxiv.org/pdf/2101.05982#page=3) | Hold a random subset fixed. Give an excluded target critic a lower Q. Count critic, target, actor and temperature updates. | Only the sampled critics influence the target. The actor uses the mean of all online critics. Synchronize target critics after every critic step, including steps without an actor update. |

## Imitation and offline learning

[Cases 34 and 35](requirements.md#choosing-and-extending-algorithms) share one offline loop. Continuous BCQ generates and perturbs candidate actions. Discrete BCQ filters them by behavior probability. Continuous CQL uses sampled actions with density correction. Discrete CQL can enumerate legal actions directly. Verify the actor objectives of TD3+BC and Discrete CRR separately.

| Algorithm | Setup | Expected result |
| --- | --- | --- |
| BC | `ImitationPolicy(model)` uses discrete actions. Pass `continuous=True` or an optimizer factory via `optim=` by keyword. Test unmasked, equally weighted pairs with two zero logits. | Reject a second positional argument. The mean cross entropy is `log 2`. Empty metadata or unit weights leave the gradients unchanged. Match direct and replayed pairs with feedforward and single-step recurrent models. |
| [GAIL](https://arxiv.org/abs/1606.03476) | Expert and policy rows share local indices but differ in observations. Fix the discriminator and label convention. | Use the same action encoding throughout each discriminator history, including one-hot encoding for discrete actions. Check both discriminator losses and the substitute reward for policy samples. Train on this reward and report environment rewards during collection. |
| [BCQ](https://arxiv.org/abs/1812.02900) | Fix generated actions, perturbation limits and candidate estimates. | Use the online actor to perturb candidates for action selection and the target actor for bootstrapping. Choose the highest allowed score within the constraints. Permuting candidates preserves a unique optimum. A recurrent actor and critic advance from their previous states with the selected action. |
| [CQL](https://arxiv.org/abs/2006.04779) | Fix candidate actions, sampling densities and the data action. Raise only one non-data candidate's Q. | A log-sum-exp conservative term increases. Compare its density correction and data term to an itemized calculation. Disabling it recovers the configured base loss. |
| [TD3+BC](https://arxiv.org/abs/2106.06860) | Hold the actor and Q values fixed and vary the demonstration action. Check the actor objective independently. | The imitation term tracks mean squared action error. Q and its normalization stay fixed. Compare separately from the critic's data-action update. |
| [Discrete BCQ](https://arxiv.org/pdf/1910.01708) | Behavior probabilities `[0.9, 0.1]`, relative threshold 0.5 and larger Q for action 2. | With both actions legal, the behavior constraint still removes the second action. At threshold zero both are available. |
| [Discrete CQL](https://arxiv.org/pdf/2006.04779#page=29) | Start with QR-DQN. Average each action's quantiles and enumerate legal actions. Shift all legal means by the same constant. | The isolated `logsumexp(Q) − Q(data)` is unchanged. Add the scaled penalty to the pairwise quantile loss. At weight zero recover QR-DQN gradients. |
| [Discrete CRR](https://arxiv.org/abs/2006.15134) | Fix critic, baseline and action probabilities with a positive and a negative advantage. | Binary weighting keeps only positive advantages. For exponential weighting, check the weighted log likelihood with the specified temperature and cap. |

In continuous BCQ, a recurrent decoder updates its memory from the observation and previous memory alone. For each past step, call `_, h = decoder(obs, h)`. The decoder can skip its output head and return `(None, h)`. At the current step, `y, h = decoder(obs, h, action=z)` uses a posterior sample for reconstruction or a fresh latent for each candidate. During action selection, call the decoder once for all candidates and carry its returned memory into the next decision. Replay needs no latent draws. With the observation and previous memory fixed, omitting the latents or changing their values, order or count must leave the next memory unchanged.

These examples set the conditions for individual checks. When a loss variant, synchronization rule or normalization differs, document the difference and provide an input that distinguishes the choices.

## Changing algorithm settings

Each check below specifies a supported variant. Select settings at construction and reject invalid ranges there. TD policies use `estimation_step=1` unless a longer return is requested. In each comparison hold the samples and random draws fixed.

| Setting | Discriminating check |
| --- | --- |
| DQN targets and exploration | By default Double selects the action online and the target parameters move toward the online parameters by `tau=0.05` after each update. Positive `target_update_freq=k` copies every k updates. Zero uses one network for both selection and evaluation. Reject specifying both options. Check squared and Huber scalar TD losses. A fresh `NoisyLinear` with `noisy_std=0` gives the same output in both modes. |
| C51 and Rainbow | The default support has 51 points from −10 to 10. Set `v_min=0, v_max=100` and check for points at 0, 2, …, 100. Both bounds must be finite with `v_min < v_max`. At the working precision, the support must contain at least two points, all finite and strictly increasing. |
| HER and ICM | The current HER strategy samples an achieved goal from `obs_next` in the visible remainder of the same episode, starting at the anchor. At `her_ratio=0` keep all goals. At 1 relabel every anchor. Keep rewards and boundaries on untouched rows. Test `reward_scale=0` and both endpoints of `forward_loss_weight`. |
| PPO clipping | For negative A only, dual clipping floors the gain at `dual_clip × A`, with a coefficient greater than 1. For value clipping use the larger squared error of the current prediction and the prediction clipped around the original value by ±ε. Freeze both behavior references even when recomputing GAE. Saving the same old values in `float64` must preserve the value target and its gradient with a `float32` critic. |
| PPO optimization | PPO and GAIL default to `advantage_normalization=True`. In the policy loss, standardize each minibatch using its population standard deviation. Advantages `[2, 6]` become `[-1, 1]`, equal values become zero and a singleton stays unchanged. Value targets are unaffected. With `recompute_advantage=True`, recompute GAE before shuffling each later epoch. Test independent value and entropy weights and joint gradient clipping. |
| Return normalization | `reward_normalization` defaults to `False`. When enabled, PG without a baseline standardizes its return weights using the previous mean and standard deviation. With a value function, unscale values for GAE. Divide raw return targets by the same previous running standard deviation, without centering. Update the running moments once per successful rollout from the initial raw returns. Repeating an epoch must not count rows again. |
| NPG and TRPO | NPG and TRPO default to `advantage_normalization=False`. Vary damping, conjugate-gradient iterations and critic steps independently. Compare a fixed natural step with a KL constraint and a geometric line search. Reject every candidate once and verify full rollback. |
| DDPG and TD3 | Zero exploration noise removes the perturbation during collection. Independently vary target smoothing, its bound, the delay and `tau`. At a delay of three, TD3 updates its actor and both target branches on steps 3 and 6. |
| [SAC temperature](https://arxiv.org/abs/1812.05905) | A fixed `alpha` can be zero. Supplying `target_entropy` starts a separate optimizer from positive α. Minimize `−log(α) × stop_gradient(mean(log π) + target_entropy)`. Entropy below the target increases α. Above the target it decreases. Use the actor's draw or the exact legal-action expectation. Detach α in the actor loss. |
| REDQ schedule | For the paper's example use ten independent critics, a subset of two drawn without replacement, one-step targets, 20 updates per completed transition and an actor delay of 20. Four steps yield 80 fresh draws from replay, 80 ensemble updates and 80 target synchronizations. Update the actor and optional temperature four times. Test subset mean separately from the default minimum. |
| BCQ and TD3+BC | Vary the candidate counts used for action selection and bootstrap independently, the perturbation radius, the min/max mixture, the latent range and KL weight. For discrete BCQ, vary the behavior threshold and the legal-logit penalty. For TD3+BC, setting `alpha=0` leaves only imitation in the actor loss. Encoding a zero action as `0` or `0.0` must give the same actor gradient. |
| [Continuous CQL](https://github.com/aviralkumar2907/CQL/blob/master/d4rl/rlkit/torch/sac/cql.py) | Draw candidates from the current and next policy inputs and a uniform distribution on normalized actions. Evaluate all at the current input. For candidate density p, use `T logsumexp((Q − log p) / T) − Q(data)` and the selected weight. An optional bounded Lagrange multiplier rises above the specified gap threshold and falls below it. Its optimizer is independent of SAC temperature. |
| Discrete CQL and CRR | Check quantile loss, conservative penalty and gradients against independent enumeration. Give an illegal action a large value and check its zero gradient. V3 weights the entire per-row objective for PER and uses the unweighted QR-DQN residual for feedback. For CRR compare positive-advantage, capped exponential and unweighted imitation. |
