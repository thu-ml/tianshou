# Change a loss or a reward

Choose the smallest part of the update that needs to change. Replay
keeps the original transitions. The policy decides what to learn from
them.

## Change the scalar DQN loss

For example, use the absolute TD error as a loss. Return one loss per
row so the policy can still apply importance weights.

```{doctest}
>>> import torch
>>> from tianshou.policy import DQNPolicy
>>> from tianshou.utils.net import MLP
>>> class AbsoluteErrorDQN(DQNPolicy):
...     def td_loss(self, q, chosen, error):
...         return error.abs()
```

Check the full update on the first [recorded FrozenLake episode](../../tests/lake.csv).
The rewards are 0 and 1, followed by termination. With a discount of
0.5, both two-step targets are known. Start with zero Q-values.
The mean absolute error should be (0.5 + 1) / 2 = 0.75.

```{doctest}
>>> from tests.helpers import lake
>>> from tianshou.data import ReplayBuffer
>>> rows = lake()[:2]
>>> buffer = ReplayBuffer(2, alpha=0.6)
>>> buffer.add(rows, env_id=rows.info["env_id"])
>>> model = MLP(4, 4, hidden_sizes=())
>>> for param in model.parameters():
...     _ = torch.nn.init.zeros_(param)
>>> policy = AbsoluteErrorDQN(model, estimation_step=2, discount_factor=0.5)
>>> policy.update(None, buffer)["loss"]
0.75
```

The policy computes returns, updates the networks and sends the
original errors to replay. The full read above visits each slot once.
Use a positive sample size to draw by priority. This extension applies
to scalar DQN. Categorical and quantile policies have their own objectives.

For SAC, override `actor_loss(q, logp)` to return a **scalar**. The
policy still handles the critic and temperature updates. See the
[custom loss checks](../../spec/en/algorithms.md#off-policy-actor-critic).

## Relabel a missed goal

A walker tries to reach position four but only visits positions zero
through three. The original task gives no reward. Hindsight experience
replay (HER) substitutes a goal the walker achieved later on the same
trajectory. Supply a function of the relabeled transitions.

```{literalinclude} ../../examples/goals.py
:pyobject: reward
```

Return one reward and one termination flag per row. Flags can be
booleans or 0/1. This walk ends at success. If a collision also ends
your task, keep that condition when the goal changes. Relabeling assumes
that the same dynamics and actions remain possible for the new goal.

The model selects fields after relabeling. Here the observation
already encodes the achieved position.

```{literalinclude} ../../examples/goals.py
:pyobject: GoalNet
```

To add curiosity for a discrete action, pass `icm=` to the policy.
Its feature encoder returns a tensor directly. Run
`python -m examples.goals` and inspect both losses and the original
zero rewards in replay. The [script](../../examples/goals.py) and
[derivation](../../spec/references.md#replay) show which steps
contribute to the target.

## Compose policies

* **Multiple players.** Use `MultiAgentPolicyManager([shared, shared, other])`.
  Players 0 and 1 train the same policy in one update. Their memories
  and replay paths remain separate. See the [three-player example](../../examples/multiagent.py).
* **Model-based RL.** The [planning example](../../examples/modelbased.py)
  predicts the next observation, reward and termination from an
  observation and action. One policy looks ahead two steps before
  choosing an action. Another generates short trajectories and keeps
  them in separate replay so each priority update reaches its source.
  Run both with `python -m examples.discrete`.
