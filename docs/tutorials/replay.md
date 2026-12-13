# Follow a transition through replay

Take two steps in each of two environments. The results arrive
interleaved. One episode ends at the goal and the other hits a time
limit. Work out which rewards belong in each target before updating a
network.

## Keep rows aligned

Each column has four rows. `env_id` identifies where a transition came
from. A slot in replay identifies where it is stored.

```{doctest}
>>> from tianshou.data import Batch, ReplayBuffer
>>> rows = Batch(
...     obs=[[0.0], [5.0], [1.0], [6.0]],
...     act=[0, 1, 0, 1],
...     rew=[1, 10, 2, 20],
...     obs_next=[[1.0], [6.0], [2.0], [7.0]],
...     terminated=[0, 0, 1, 0],
...     truncated=[False, False, False, True],
... )
>>> buffer = ReplayBuffer(size=4)
>>> buffer.add(rows, env_id=[0, 1, 0, 1])
>>> batch, ids = buffer.sample()
>>> ids.tolist()
[0, 2, 1, 3]
>>> [int(row.rew) for row in batch]
[1, 2, 10, 20]
```

A full read groups each environment's rows in time order. `batch[0]`
drops the row dimension and `batch[:1]` keeps it. Use `batch.keys()`
to list columns. `buffer[ids]` reads slots in the order you supply.
For independent records, omit `env_id` on every write. Even identical
IDs inside `info` then leave the rows independent.

## Inspect the target

Select the first step of each episode. Apply the same selection to
the rows and the slot indices.

```{doctest}
>>> from tianshou.policy import DQNPolicy
>>> from tianshou.utils.net import MLP
>>> policy = DQNPolicy(MLP(1, 2), estimation_step=2, discount_factor=0.5)
>>> start = [0, 2]
>>> first, slots = batch[start], ids[start]
>>> target, _ = policy.compute_nstep_return(first, buffer, slots)
>>> target.reward.tolist(), target.discount.tolist()
([2.0, 20.0], [0.0, 0.25])
```

| Environment | Accumulated reward | Value still to add |
| --- | --- | --- |
| 0, task ended | 1 + 0.5 × 2 = 2 | Zero |
| 1, time limit | 10 + 0.5 × 20 = 20 | 0.25 × value at observation 7 |

Both flags stop the path. Only termination removes the final value.
When the data run out, bootstrap from the last real successor.
A TD update reads rewards and successors from replay, so editing
`first.rew` alone cannot replace a trajectory's rewards.

## Update by hand

```{doctest}
>>> import math
>>> metrics = policy.learn(first, buffer=buffer, indices=slots)
>>> math.isfinite(metrics["loss"])
True
```

For a fresh sample, `policy.update(32, buffer)` draws 32 rows with
replacement and calls `learn`. To learn from every live row in order,
use `policy.update(None, buffer)`.

**Finish learning before adding to or resetting that buffer.** A write
can reuse a slot or extend a trajectory. Keep each batch with its
original buffer and indices until all priority updates finish.

## Turn on prioritized replay

```{doctest}
>>> per = ReplayBuffer(4, alpha=0.6)
>>> per.add(rows, env_id=[0, 1, 0, 1])
>>> draws, indices = per.sample(8)
>>> draws.weight.shape
(8,)
>>> _ = policy.learn(draws, buffer=per, indices=indices)
```

The policy weights the TD loss and sends **unweighted** errors back to
the corresponding slots. The buffer takes the largest absolute signal
for duplicate slots in that update. Use `per.set_beta(...)` to change
the importance-weight exponent. Omitting `alpha` gives uniform replay.

See the [replay API](../api/data.rst), [field requirements](../../spec/en/README.md#inputs-to-learning)
and [return and priority calculations](../../spec/references.md#replay).
