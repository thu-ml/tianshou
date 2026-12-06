# Tianshou 3.0 implementation plan

[English specification](spec/en/README.md) · [中文规范](spec/zh/README.md) · [45 use cases](spec/en/requirements.md) · [45 个用例](spec/zh/requirements.md) · [Algorithm checks](spec/en/algorithms.md) · [算法验收](spec/zh/algorithms.md)

The first milestone is a small training library that can be read from the manual loop down. The behavior specification defines the acceptance criteria. This branch starts a new source tree and API. Packaging, the previous test suite, CI and published documentation are outside this change.

Import classes from their Tianshou submodules, as in 0.4.x. With `import tianshou as ts`, use `ts.data.ReplayBuffer` and `ts.policy.DQNPolicy`. Sampling belongs to the caller, and `policy.update(batch, buffer=buffer)` consumes the selected rows.

## Run the core

Use Python 3.12 or later in an isolated environment. Run from the root of this checkout. The core needs NumPy, optree, PyTorch and typing-extensions. The Python subprocess example below also uses Gymnasium. EnvPool can be used directly on supported platforms.

```sh
python -m pip install numpy optree torch 'typing-extensions>=4.10' 'gymnasium>=1.1'
python -B -c "import tianshou as ts; print(ts.__file__)"
```

To check the checkout, install the development tools in the same environment as the dependencies above. The `--group` option requires pip 25.1 or later.

```sh
python -m pip install --group dev
ruff check .
ruff format --check .
ty check
```

Run the following as a script with a main guard so that subprocesses can import it safely.

```python
import gymnasium as gym
from tianshou.data import Collector, ReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.policy import DQNPolicy
from tianshou.trainer import OffpolicyTrainer
from tianshou.utils.net.common import MLP


def cartpole():
    return gym.make("CartPole-v1")


def train(q):
    env = SubprocVectorEnv([cartpole] * 4, seed=7)
    try:
        policy = DQNPolicy(model=q, estimation_step=3)
        buffer = ReplayBuffer(size=4096, alpha=0.6)
        collector = Collector(policy, env, buffer)
        collector.collect(n_step=128)
        batch = buffer.sample(batch_size=32)
        print(policy.update(batch, buffer=buffer))

        trainer = OffpolicyTrainer(
            train_collector=collector,
            batch_size=32,
            step_per_collect=64,
            update_per_step=0.125,
        )
        print(trainer.run(2))
    finally:
        env.close()


if __name__ == "__main__":
    train(MLP(input_dim=4, output_dim=2))
```

Both online trainers use the policy and buffer of their training collector. For random warm-up, start with `collector.collect(n_step=128, random=True)`. For evaluation, call `policy.eval()` and use `Collector(policy, test_env).collect(n_episode=10)` on a separate environment. Call `policy.train()` before resuming training.

For partial batches, substitute `envpool.make("CartPole-v1", env_type="gym", num_envs=5, batch_size=2)` after installing and importing EnvPool.

To check case 24, change only the network passed to `train`. The state has a leading batch dimension. The same convention works for a pair of LSTM tensors.

```python
from torch import nn


class CartPoleGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(4, 64)
        self.head = nn.Linear(64, 2)

    def forward(self, obs, state=None):
        h = self.cell(obs, state)
        return self.head(h), h


if __name__ == "__main__":
    train(CartPoleGRU())
```

## Implementation milestones

| Area | Implementation in this branch | How to check it |
| --- | --- | --- |
| Collection · 01–02, 07–15 | [Collector](tianshou/data/collector.py) stores one pending decision per stream. [SubprocVectorEnv](tianshou/env.py) adapts Gymnasium workers to the same send and receive protocol as EnvPool. | Replay a serial trace with interleaved arrivals. Alternate terminal and reset results. Compare counts, masks, state and final observations. |
| Experience · 16–20 | [ReplayBuffer](tianshou/data/buffer.py) is a global FIFO with per-stream links. Optional frame storage reconstructs stacks. PER weights use the minimum probability in the live pool. | Compare a wrapped ring against the last C rows of an append-only log. Check both stacks, segment boundaries, duplicate feedback and stale samples. |
| Networks · 21–25 | [MLP](tianshou/utils/net/common.py) and [Atari](tianshou/utils/net/discrete.py) implement the same single-step interface as a user model. [BasePolicy](tianshou/policy/base.py) runs finite histories and keeps devices aligned. | Swap the network in the script above. Compare outputs, both LSTM states and gradients with a serial calculation. Check a feedforward model with dropout and running statistics. |
| Algorithms · 26–38 | [N-step and HER](tianshou/policy/returns.py) and the [intrinsic curiosity module](tianshou/utils/net/discrete.py) serve [discrete Q](tianshou/policy/dqn.py) and [actor-critic](tianshou/policy/actor_critic.py) methods. [Policy gradients](tianshou/policy/pg.py) share GAE. [Offline methods](tianshou/policy/imitation.py) reuse these families where appropriate. | Run the [25 algorithm checks](spec/en/algorithms.md) with fixed samples. Independently calculate a target, loss and gradient before evaluating learning curves. |
| Scheduling · 03–06 | [Three trainers](tianshou/trainer.py) consume a rollout, reuse past experience or sample a fixed dataset. | Compare updates to a manual loop. Split runs at awkward boundaries. Inject on-policy overflow and learning failures. |
| Composition · 39–41 | [MultiAgentPolicyManager](tianshou/policy/multiagent.py) groups simultaneous players by policy. [Planning and short rollouts](tianshou/policy/modelbased.py) exercise a dynamics model through ordinary policy calls. | Compare shared updates with a combined batch. Freeze an opponent. Verify that simulated rows and priorities remain separate from real experience. |

## Decisions that affect results

- **Time.** `ReplayBuffer(size=4096, stack_num=4)` stores four-frame observations incrementally. `buffer.sample(32, history_len=8)` requests up to eight observations ending at each anchor. The default window is four for ordered data. The policy may skip unused history. `DQNPolicy(q, estimation_step=3)` takes up to three rewards starting at the anchor. The collection budget `n_step` counts environment steps independently of this horizon.
- **Ownership.** Pass the sampled batch and its source to `policy.update(batch, buffer=buffer)`. Complete the update before adding or clearing rows. Use `take(batch, indices)` from `tianshou.data` to reorder aligned fields together. Give disconnected trajectories distinct stream IDs or close the preceding segment. An `ImitationPolicy` can learn from unordered pairs via `bc.update({"obs": x, "act": a})`.
- **Updates.** A family can share a prepared learning step internally. Trainers invoke only `update`. For instance, overriding `DQNPolicy.td_loss` preserves sampling, return construction and priority feedback. On-policy data is cleared after a successful update. Size the rollout for actual completions, including overshoot while draining.
- **Models.** Use `(prediction, None)` for feedforward models. Separate recurrent models keep separate states. Move the assembled policy with `policy.to(device)` so target networks and optimizer state move too. The built-in vector model concatenates observation and desired goal for goal tasks. Batched byte images are scaled to `[0, 1]`. Metadata stays in the batch.
- **Continuous control.** Critics accept `action=` alongside the observation and optional state. The policy computes actions and log densities in normalized coordinates. The buffer retains these actions. The collector maps `[-1, 1]` to the environment's finite action bounds when sending a command.
- **Composition.** Rainbow uses a categorical policy with Double selection, dueling noisy heads, multi-step targets and PER. Import `C51Policy` from `tianshou.policy` and `Dueling` and `NoisyLinear` from `tianshou.utils.net`. Use `q = MLP(4, 64, head=lambda: Dueling(64, 2, 51, NoisyLinear))` with `C51Policy(q, eps=0, is_double=True, estimation_step=3)`. For simultaneous players, pass the same policy object twice to share weights. A frozen opponent can use `requires_grad_(False).eval()`.

## Validation and follow-up

The initial checks exercised 25 algorithms with MLP, GRU and LSTM networks at the default window and explicit lengths 1, 4 and 8. Separate checks compared replay, returns, advantages, PER and recurrent gradients to direct calculations. Short environment runs included Python CartPole, asynchronous EnvPool CartPole, Pendulum and GPU Pong with frame stacking, recurrent history, n-step and PER.

1. **Finish independent algorithm checks.** A finite loss and a changed parameter show that a path runs. Verify every numerical example in both specifications, including distributional gradients, constrained optimization and continuous-action transformations. Supply complete trajectories when using PG for episodic Monte Carlo returns.
2. **Exercise experiment management · 42–45.** Keep logging, normalization and checkpoint selection in the experiment. Count optimizer steps separately from trainer updates. Check replay round trips and match the next update after restoring parameters, optimizers, scheduler credit, random generators and a restorable environment. Start new streams if the environment cannot resume.
3. **Measure learning quality.** Compare multiple seeds and throughput with fixed workloads on control, Atari and offline tasks. Record completed steps, sampled rows, policy updates, optimizer steps and hardware. Check maintenance cost with a new loss and a network swap before considering smaller implementations.
