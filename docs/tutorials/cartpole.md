# Train and evaluate DQN

CartPole has four observation values and two possible actions. Start by
training a policy to balance the pole. Then follow one round of training
from the observation to the update.

## Run the experiment

From the root of the `tianshou-v3.0` checkout, activate a Python 3.12+
environment and run

```sh
python -m pip install numpy optree torch "typing-extensions>=4.10" "gymnasium>=1.1"
python -m examples.cartpole
```

The script prints the training counts and then the mean return over
100 fresh episodes. The target for the default MLP is **475 out of
500**. Add `--rounds 2` to check that the workers start and learning
runs. Use the full 100 rounds to measure performance.

## Follow one round

Here is the training function from [the CartPole script](../../examples/cartpole.py).
Run the script from a file and keep worker startup inside the
`if __name__ == "__main__"` guard.

```{literalinclude} ../../examples/cartpole.py
:pyobject: train
```

1. **Predict.** `MLP(4, 2)` produces two Q-values per observation.
   `DQNPolicy` usually chooses the larger legal value. In training
   mode it explores with probability `eps`.
2. **Collect.** The collector keeps one outstanding action per active
   environment and stores the result when it arrives. The warm-up fills
   replay with random actions before the trainer starts counting updates.
3. **Learn.** For every four completed steps, the trainer draws 128
   rows and calls the policy. With exactly 320 steps in a round, that
   makes 80 updates and 10,240 sampled rows. A row can be drawn repeatedly.
4. **Evaluate.** `policy.eval()` switches DQN to greedy decisions.
   A fresh collector on separate workers ensures each score belongs to
   the final policy. Call `policy.train()` before resuming training.

The example sets the reward horizon, exploration, target update rate
and Huber loss explicitly. For the library defaults, see
[DQNPolicy](../api/dqn.rst). For the three-seed acceptance test, see
[CartPole convergence](../../PLAN.md#cartpole-dqn-convergence).

## Count what actually happened

`collect(n_step=10)` finishes the receive batch that reaches the budget.
If four workers each finish a one-step episode together, three batches
of transitions produce 12 steps. Reset observations add no steps.
`collect(n_episode=10)` also scores all 12 episodes.

`collect(n_episode=10, exact=True)` scores 10 in the same example.
It assigns quotas of 3, 3, 2 and 2, then rotates the extra two places on
the next call. All 12 steps count and all 12 transitions go to replay
if a buffer is attached. The quotas keep fast workers from dominating
evaluation.

Next, [inspect the data and update by hand](replay.md).
