# Train PPO on continuous actions

In MuJoCo InvertedPendulum, the policy sees four numbers and chooses
one force. PPO needs both a probability for that choice and an estimate
of the value of the state.

## Give the actor two outputs

For `A` continuous coordinates the actor outputs `2 * A` numbers per
row, all means followed by all log standard deviations. The critic
predicts one state value. Try a decision with three rows.

```{doctest}
>>> import numpy as np
>>> from tianshou.data import Batch
>>> from tianshou.policy import PPOPolicy
>>> from tianshou.utils.net import MLP
>>> policy = PPOPolicy(MLP(4, 2), MLP(4, 1), continuous=True)
>>> decision = policy(Batch(obs=np.zeros((3, 4), dtype=np.float32)))
>>> decision.act.shape, decision.logp.shape, decision.value_old.shape
((3, 1), (3,), (3,))
>>> np.testing.assert_allclose(decision.act, np.tanh(decision.act_raw), atol=1e-6)
```

For this task the collector scales `act` from [−1, 1] to [−3, 3] for
the environment. Replay keeps `act` in normalized coordinates and
preserves the Gaussian draw `act_raw`. Near the bounds, different draws
can round to the same action. Keeping the draw lets PPO evaluate its
log probability again. Keep the final axis even for a single coordinate.

## Collect one rollout per update

This excerpt comes from the [EnvPool training test](../../tests/test_envpool.py).
Its `mean_return` helper evaluates a fresh collector for each policy version.

```{literalinclude} ../../tests/test_envpool.py
:pyobject: test_ppo_solves_inverted_pendulum
:start-at: policy = PPOPolicy(
:dedent: 4
```

Each round of `trainer.run(rounds)` does the following.

1. Collect at least 1,024 environment steps. EnvPool returns eight of
   the sixteen workers at a time. Drain the outstanding actions before
   changing policy parameters. Leave room in replay for the extra steps.
2. Read the rollout in trajectory order. Use the stored action log
   probabilities and values, then estimate advantages within each segment.
3. Shuffle the prepared rows and make four passes in minibatches of
   at most 128. `TrainStats.updates` counts the whole rollout once.
4. Clear the consumed rows after a successful update. The collector
   continues unfinished episodes on the next round.

For a manual loop the matching calls are
`collect(n_step=1024, drain=True, overwrite=False)`,
`policy.update(None, buffer)` and `buffer.reset()`.

## Check convergence

After the [core setup](cartpole.md), install EnvPool with
`InvertedPendulum-v5` and run the test from the repository root.

```sh
python -m pip install envpool pytest
OMP_NUM_THREADS=1 python -m pytest -qs -m convergence tests/test_envpool.py
```

Each of three seeds starts below the task threshold. The test requires
a mean return of at least **950** over 100 fresh episodes after both
40 and 50 rounds. Read the [PPO options](../api/pg.rst) and
[policy gradient checks](../../spec/en/algorithms.md#policy-gradients)
before changing the recipe.

## Use previous experience with SAC

For SAC, each critic evaluates a state **and an action**. On Gymnasium
Pendulum, the observation has width three and the action width one.
Use an actor `MLP(3, 2)` and two distinct critics
`[MLP(3, 1, cond=1) for _ in range(2)]`. Set `target_entropy=-1.0`
to tune the temperature, or omit it to keep `alpha` fixed.

Run `python -m examples.pendulum` to compare the
[DDPG, TD3, SAC and REDQ setup](../../examples/pendulum.py). This
example uses an off-policy trainer and retains replay between rounds.
