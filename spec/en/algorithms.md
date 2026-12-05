# Algorithm checks

[中文 · 算法验收](../zh/algorithms.md)

The [core specification](README.md) covers data, scheduling and shared return calculations. The [algorithm use cases](requirements.md#choosing-and-extending-algorithms) explain when each method is needed. These checks distinguish 25 algorithms by errors that can survive a successful training run. Double and Dueling are composable options. PSRL is outside the scope.

Exercise the real policy. Fix initial parameters, data, samples, noise and optimizer state. Calculate expectations independently with small arrays or exhaustive enumeration. Vary only the factor under test. Specify where gradients stop. These checks complement the exact losses, hyperparameters and training recipes for the chosen variant.

## Discrete Q-learning

| Algorithm | Setup | Expected result |
| --- | --- | --- |
| [DQN](https://arxiv.org/abs/1312.5602) | Two actions. Fix the selected action, reward, final values and target network. | Changing the independent output of the unselected current action preserves the selected TD error. Its output gradient is zero. |
| [Branching DQN](https://arxiv.org/abs/1711.08946) | Two branches with different legal sets. Change an illegal score in one branch while holding the others fixed. | Greedy actions match a hand calculation in each branch. An illegal action cannot win. Check the specified aggregation in the target. |
| [C51](https://arxiv.org/abs/1707.06887) | On support `[0, 1, 2]`, project unit masses at 1, 1.25 and 3. | Obtain `[0,1,0]`, `[0,0.75,0.25]` and `[0,0,1]`. A mass exactly on a support point must be preserved. |
| [Rainbow](https://arxiv.org/abs/1710.02298) | Fix noise and samples. Make the online and target greedy actions disagree. Assign distinct anchor and final priorities. | Check online selection, target distribution, multi-step shift and scaling, and projection. Apply importance weights to per-sample losses only. Update only the anchor. |
| [QR-DQN](https://arxiv.org/pdf/1710.10044) | Use two predicted and two target quantiles with both positive and negative residuals. | Enumerate all four pairwise quantile losses in two loops. Permuting equally weighted targets preserves the loss and prediction gradients. |
| [IQN](https://arxiv.org/abs/1806.06923) | Fix the quantile fractions for training and evaluation separately. Keep each fraction paired with its prediction. | Permuting the fractions permutes predictions in the same way. Equally weighted action means and loss stay fixed. |
| [FQF](https://arxiv.org/abs/1911.02140) | Two intervals of widths 0.25 and 0.75 have midpoint predictions 2 and 6. | Expect 5. Widths are nonnegative and sum to one. Check fraction and value loss gradients on their respective independent parameters. |

- **Exploration.** With fixed Q values, call `policy.set_eps(0)` and then `policy.set_eps(1)` on the same DQN policy. In training mode the first setting selects the best legal action and the second samples uniformly among legal actions. In evaluation mode both settings select the best legal action.
- **[Double](https://arxiv.org/abs/1509.06461).** With both actions legal, online next values `[8, 1]` and target values `[2, 7]`, Double bootstraps with 2. The ordinary maximum gives 7.
- **[Dueling](https://arxiv.org/abs/1511.06581).** Under mean centering, a uniform shift of all advantages at a state leaves Q values unchanged. Their average equals the state value.

## Policy gradients

| Algorithm | Setup | Expected result |
| --- | --- | --- |
| [PG / REINFORCE](https://doi.org/10.1007/BF00992696) | Use a complete short episode with rewards only in the second half, no baseline and no extra regularization. | Compute each discounted return and log-probability gradient by hand. Rewards from the next episode cannot affect these results. |
| A2C | Use separate actor and critic networks. Fix both positive and negative advantages and the returns. | Check the policy and value losses separately. Backpropagating the policy term alone sends no gradient through advantage weights to the independent critic. |
| [PPO](https://arxiv.org/abs/1707.06347) | Fix behavior log probabilities and clip at 0.2. Use ratios 1.5 and 0.5 with advantages ±1. | Check all four values of `min(rA, clip(r, 0.8, 1.2) A)`. Old log probabilities stay fixed across epochs. A full epoch uses each anchor exactly once, including the final short batch. |
| [NPG](https://papers.neurips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html) | Construct a positive definite Fisher matrix for a tiny model using the configured damping. | Compare the unscaled natural gradient with a direct linear solve and inspect the residual. A nonidentity diagonal separates it from an ordinary gradient. |
| [TRPO](https://arxiv.org/pdf/1502.05477) | Make the full step violate the KL bound but a shorter one acceptable. Then make all candidates fail. | Require the configured KL and improvement tests for acceptance. If all fail, restore the original policy parameters. Check an independent value function separately. |

## Off-policy actor-critic

| Algorithm | Setup | Expected result |
| --- | --- | --- |
| [DDPG](https://arxiv.org/abs/1509.02971) | Make the target actor and critic differ clearly from the online pair. | Use the target branch for the TD target. Pass the online Q derivative with respect to the action into the actor. Check the configured target synchronization. |
| [TD3](https://arxiv.org/abs/1802.09477) | Set target Q values to 2 and 7, force target noise to reach the bounds and use delay 2. | Apply noise and action clipping and use the lower target. Over two critic updates, update the actor only on its scheduled step. |
| [SAC](https://arxiv.org/abs/1812.05905) | Fix reparameterization noise and temperature for a tractable continuous distribution. | Verify the squashed-action log density and entropy sign. At zero temperature the entropy term disappears for fixed actions and estimates. |
| [Discrete SAC](https://arxiv.org/abs/1910.07207) | Give two legal actions distinct probabilities and values. Add an illegal action. | Enumerate `Σ π(a) [Q(a) − α log π(a)]` over legal actions. Zero-probability terms contribute zero. Illegal values cannot affect the result or gradients. |
| [REDQ](https://arxiv.org/pdf/2101.05982) | Fix the target critic subset and give an excluded critic a lower Q. | Use only the subset minimum. Changing the excluded critic must leave the TD target fixed. Check actor aggregation independently. |

## Imitation and offline learning

[Cases 34 and 35](requirements.md#choosing-and-extending-algorithms) share one offline loop. Continuous BCQ generates and perturbs candidate actions. Discrete BCQ filters them by behavior probability. Continuous CQL uses sampled actions with density correction. Discrete CQL can enumerate legal actions directly. Verify the actor objectives of TD3+BC and Discrete CRR separately.

| Algorithm | Setup | Expected result |
| --- | --- | --- |
| BC | Use unmasked, equally weighted observation/action pairs with two zero logits. | The mean cross entropy is `log 2`. Empty metadata and unit weights preserve the loss and gradients. The same online and offline demonstrations give the same update. |
| [GAIL](https://arxiv.org/abs/1606.03476) | Expert and policy rows share local indices but differ in observations. Fix the discriminator and label convention. | Check both discriminator losses and the substitute reward for policy samples. Train on this reward and report environment rewards during collection. |
| [BCQ](https://arxiv.org/abs/1812.02900) | Fix generated actions, perturbation limits and candidate estimates. | Enumerate perturbed legal actions. Choose the highest allowed score within the constraints. Permuting candidates preserves a unique optimum. |
| [CQL](https://arxiv.org/abs/2006.04779) | Fix candidate actions, sampling densities and the data action. Raise only one non-data candidate's Q. | A log-sum-exp conservative term increases. Compare its density correction and data term to an itemized calculation. Disabling it recovers the configured base loss. |
| [TD3+BC](https://arxiv.org/abs/2106.06860) | Hold the actor and Q values fixed and vary the demonstration action. Check the actor objective independently. | The imitation term tracks mean squared action error. Q and its normalization stay fixed. Compare separately from the critic's data-action update. |
| [Discrete BCQ](https://arxiv.org/pdf/1910.01708) | Behavior probabilities `[0.9, 0.1]`, relative threshold 0.5 and larger Q for action 2. | With both actions legal, the behavior constraint still removes the second action. At threshold zero both are available. |
| [Discrete CQL](https://arxiv.org/abs/2006.04779) | Enumerate legal actions, fix the data action and shift all legal Q values by a constant. | The isolated `logsumexp(Q) − Q(data)` stays fixed. Compute the TD and conservative terms from the same current values. Compare total loss, gradients and TD-only priority feedback. |
| [Discrete CRR](https://arxiv.org/abs/2006.15134) | Fix critic, baseline and action probabilities with a positive and a negative advantage. | Binary weighting keeps only positive advantages. For exponential weighting, check the weighted log likelihood with the specified temperature and cap. |

These examples set the conditions for individual checks. When a loss variant, synchronization rule or normalization differs, document the difference and provide an input that distinguishes the choices.
