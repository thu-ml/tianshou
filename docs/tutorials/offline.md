# Learn from a fixed dataset

Behavior cloning fits the observed actions directly. Start with the
observation and action columns from [five recorded FrozenLake steps](../../tests/lake.csv).
They are enough to run an update without an environment. This tiny trace
is useful for checking the data format. It includes a time limit and
does not represent an optimal policy.

## Fit the action labels

FrozenLake has four cells on this map and four actions. Encode each cell
with a one-hot vector, and let the network produce four logits. Run
from the repository root.

```{doctest}
>>> import numpy as np
>>> from tianshou.data import Batch, ReplayBuffer
>>> from tianshou.policy import ImitationPolicy
>>> from tianshou.trainer import OfflineTrainer
>>> from tianshou.utils.net import MLP
>>> cell, action = np.loadtxt("tests/lake.csv", dtype=int, delimiter=",", usecols=(0, 1)).T
>>> pairs = Batch(obs=np.eye(4, dtype=np.float32)[cell], act=action)
>>> policy = ImitationPolicy(MLP(4, 4))
>>> sorted(policy.learn(pairs))
['bc']
```

For a fixed update budget, load the same pairs into replay. Here they
are independent, so omit `env_id`.

```{doctest}
>>> buffer = ReplayBuffer(size=len(pairs))
>>> buffer.add(pairs)
>>> result = OfflineTrainer(policy, buffer, batch_size=4).run(rounds=3)
>>> result.steps, result.updates, result.samples, len(buffer)
(0, 3, 12, 5)
```

The trainer sampled with replacement. All five records remain available.

## Include transitions when learning Q-values

BCQ, CQL, CRR and TD3+BC also need a reward, the actual next
observation and a termination flag. For ordered data add `truncated`
and pass `env_id=` on every write. For continuous actions, convert the
recorded actions to [−1, 1] and keep shape `[batch, action_dim]`.

Run `python -m examples.offline` to [train on CartPole and Pendulum](../../examples/offline.py).
For TD3+BC the script computes observation statistics once on the
training data and applies the same transform to `obs` and `obs_next`.
Reuse those statistics at evaluation.

## Resume a run

Run `python -m examples.checkpoint`. The [checkpoint script](../../examples/checkpoint.py)
saves the policy and optimizer state, the update count and the replay
buffer. The normalization statistics live in the model. The script
restores them, continues training and calls `eval()` before scoring.
Only unpickle trusted files.

For adversarial imitation, `python -m examples.imitation` keeps a
fixed expert buffer and trains GAIL on fresh rollouts. See the
[offline policy API](../api/offline.rst) and
[algorithm checks](../../spec/en/algorithms.md#imitation-and-offline-learning).
