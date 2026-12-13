# Replace the network

A policy calls `prediction, next_state = net(obs, state=None)` on
one batch of observations. A feedforward model returns `None` for
memory. A recurrent model returns the memory it wants on the next
step. Keep the shape and meaning of the prediction the same when
changing models.

## Try a recurrent DQN

Run `python -m examples.cartpole --model gru --rounds 2`. The collector,
buffer and trainer make the same calls as with the MLP. Here is what
happens for two environments over two decisions.

```{doctest}
>>> import torch
>>> from examples.recurrent import Recurrent
>>> from tianshou.policy import DQNPolicy
>>> model = Recurrent(torch.nn.GRU(4, 16), torch.nn.Linear(16, 2))
>>> policy = DQNPolicy(model).eval()
>>> first = policy({"obs": torch.zeros(2, 4)})
>>> second = policy({"obs": torch.ones(2, 4)}, state=first.state)
>>> second.act.shape, second.state.shape
((2,), (2, 1, 16))
```

The [GRU and LSTM example](../../examples/recurrent.py) puts the batch
axis first in every memory tensor, including both LSTM tensors. The
collector can then clear individual rows at episode boundaries.
A zero row must behave like `state=None`.

## Choose a learning window

| Setting | Where it belongs | What it counts |
| --- | --- | --- |
| `n_step` | `collector.collect` | Completed environment steps |
| `stack_num` | `ReplayBuffer` | Overlapping frames per observation |
| `history_len` | `buffer.sample`, `policy.update` or a trainer | Steps up to and including the sampled step |
| `estimation_step` | TD policy | Rewards starting at the sampled step |

The default learning window is one step, even with an RNN. The collector
still carries memory across decisions. To backpropagate through up to
eight consecutive observations, use `buffer.sample(32, history_len=8)`
or set `history_len=8` on the trainer. The network still sees one step
per call.

* On-policy collection saves the memory **before** the action. Learning
  starts each window with the memory at its first row.
* Off-policy learning reconstructs each network's memory from the
  available history, starting at zero. With only one step, weights that
  multiply the initial memory can have zero gradient.
* An action-conditioned critic takes `net(obs, state, action=a)`.
  Earlier steps receive the actions in replay. Only the last call
  receives the action being evaluated. A BCQ decoder advances memory
  from observations alone and uses the latent sample for its output.

## Use image observations

The [Pong example](../../examples/atari.py) replaces the last linear
layer of the Atari network with a GRU cell and an action head.

```{literalinclude} ../../examples/atari.py
:pyobject: PongGRU
```

The environment supplies stacks of four `84 × 84` byte frames.
`Atari.encoder` scales bytes and produces 512 features per row.
Setting the same `stack_num` on replay saves one new frame per step
and keeps boundary frames for reconstruction. Enable this only when
successive stacks overlap.

```sh
python -m pip install envpool
python -m examples.atari --gru
```

## Choose fields for a structured observation

The environment can return numeric or boolean arrays nested in
dictionaries and tuples. The policy converts the leaves to tensors on
its device, preserving the structure. Floats become `float32`. Encode
text or other nonnumeric observations before collection. Diagnostic
objects in `info` can stay on the host. A discrete legal-action mask
belongs in `info["action_mask"]`.

Choose which fields to combine in your model. The [goal example](extend.md)
keeps the achieved goal in replay and encodes the desired goal after
relabeling. Move all the policy's models with `policy.to(device)`.

See [networks and heads](../api/networks.rst) and the
[contracts for observations and memory](../../spec/en/README.md#4-networks-actions-and-memory).
