# Tianshou 3.0 implementation plan

[English specification](spec/en/README.md) · [中文规范](spec/zh/README.md) · [45 use cases](spec/en/requirements.md) · [45 个用例](spec/zh/requirements.md) · [Algorithm checks](spec/en/algorithms.md) · [算法验收](spec/zh/algorithms.md)

The first milestone is a small training library that can be read from the manual loop down. The behavior specification defines the acceptance criteria. This branch starts a new source tree and API. Packaging, the previous test suite, CI and published documentation are outside this change.

## Run the core

Use Python 3.10 or later in an isolated environment. Run from the root of this checkout. The core needs NumPy, optree and PyTorch. The Python subprocess example below also uses Gymnasium. EnvPool can be used directly on supported platforms.

```sh
python -m pip install numpy optree torch 'gymnasium>=1.1'
python -B -c "import tianshou as ts; print(ts.__file__)"
```

Run the following as a script with a main guard so that subprocesses can import it safely.

```python
import gymnasium as gym
import tianshou as ts


def cartpole():
    return gym.make("CartPole-v1")


def train(q):
    env = ts.SubprocVecEnv([cartpole] * 4, seed=7)
    try:
        policy = ts.DQN(q, n_step=3)
        replay = ts.Replay(4096, alpha=0.6)
        collector = ts.Collector(env)
        collector.collect(policy, steps=128, store=replay.add)
        batch = replay.sample(32)
        print(policy.update(batch, replay=replay))

        trainer = ts.OffPolicyTrainer(
            policy, replay, 32, collector, steps=64, updates_per_step=0.125
        )
        print(trainer.run(2))
    finally:
        env.close()


if __name__ == "__main__":
    train(ts.MLP(4, 2))
```

For partial batches, substitute `envpool.make("CartPole-v1", env_type="gym", num_envs=5, batch_size=2)` after installing and importing EnvPool. A separate collector can evaluate an `eval()` policy by episode without a storage callback.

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
| Collection · 01–02, 07–15 | [Collector](tianshou/collector.py) stores one pending decision per stream. [SubprocVecEnv](tianshou/env.py) adapts Gymnasium workers to the same send and receive protocol as EnvPool. | Replay a serial trace with interleaved arrivals. Alternate terminal and reset results. Compare counts, masks, state and final observations. |
| Experience · 16–20 | [Replay](tianshou/data.py) is a global FIFO with per-stream links. Optional frame storage reconstructs stacks. PER weights use the minimum probability in the live pool. | Compare a wrapped ring against the last C rows of an append-only log. Check both stacks, segment boundaries, duplicate feedback and stale samples. |
| Networks · 21–25 | [MLP and Atari](tianshou/net.py) implement the same single-step interface as a user model. [Policy](tianshou/policy.py) runs finite histories and keeps devices aligned. | Swap the network in the script above. Compare outputs, both LSTM states and gradients with a serial calculation. Check a feedforward model with dropout and running statistics. |
| Algorithms · 26–38 | [N-step, HER and ICM](tianshou/returns.py) serve [discrete Q](tianshou/dqn.py) and [actor-critic](tianshou/actor_critic.py) methods. [Policy gradients](tianshou/pg.py) share GAE. [Offline methods](tianshou/offline.py) reuse these families where appropriate. | Run the [25 algorithm checks](spec/en/algorithms.md) with fixed samples. Independently calculate a target, loss and gradient before evaluating learning curves. |
| Scheduling · 03–06 | [Three trainers](tianshou/trainer.py) consume a rollout, reuse past experience or sample a fixed dataset. | Compare updates to a manual loop. Split runs at awkward boundaries. Inject on-policy overflow and learning failures. |
| Composition · 39–41 | [MultiAgentPolicy](tianshou/multiagent.py) groups simultaneous players by policy. [Planning and short rollouts](tianshou/model_based.py) exercise a dynamics model through ordinary policy calls. | Compare shared updates with a combined batch. Freeze an opponent. Verify that simulated rows and priorities remain separate from real experience. |

## Decisions that affect results

- **Time.** `Replay(frames=4)` stores four-frame observations incrementally. `replay.sample(32, history_len=8)` requests up to eight observations ending at each anchor. The default window is four for ordered data. The policy may skip unused history. `DQN(q, n_step=3)` takes up to three rewards starting at the anchor. Only the policy computes returns.
- **Ownership.** Pass the sampled batch and its source to `policy.update(batch, replay=replay)`. Complete the update before adding or clearing rows. Use `ts.take(batch, indices)` to reorder aligned fields together. Give disconnected trajectories distinct stream IDs or close the preceding segment. Unordered BC pairs can go directly to `bc.update({"obs": x, "act": a})`.
- **Updates.** A family can share a prepared learning step internally. Trainers invoke only `update`. For instance, overriding `DQN.td_loss` preserves sampling, return construction and priority feedback. On-policy data is cleared after a successful update. Size the rollout for actual completions, including overshoot while draining.
- **Models.** Use `(prediction, None)` for feedforward models. Separate recurrent models keep separate states. Move the assembled policy with `policy.to(device)` so target networks and optimizer state move too. The built-in vector model concatenates observation and desired goal for goal tasks. Batched byte images are scaled to `[0, 1]`. Metadata stays in the batch.
- **Continuous control.** Critics accept `action=` alongside the observation and optional state. The policy computes actions and log densities in normalized coordinates. Replay retains these actions. The collector maps `[-1, 1]` to the environment's finite action bounds when sending a command.
- **Composition.** Rainbow uses a categorical policy with Double selection, dueling noisy heads, multi-step targets and PER. In the script, use `ts.C51(q, eps=0, double=True, n_step=3)` with `q = ts.MLP(4, 64, head=lambda: ts.Dueling(64, 2, 51, ts.NoisyLinear))`. For simultaneous players, pass the same policy object twice to share weights. A frozen opponent can use `requires_grad_(False).eval()`.

## Validation and follow-up

The initial checks exercised 25 algorithms with MLP, GRU and LSTM networks at the default window and explicit lengths 1, 4 and 8. Separate checks compared replay, returns, advantages, PER and recurrent gradients to direct calculations. Short environment runs included Python CartPole, asynchronous EnvPool CartPole, Pendulum and GPU Pong with frame stacking, recurrent history, n-step and PER.

1. **Finish independent algorithm checks.** A finite loss and a changed parameter show that a path runs. Verify every numerical example in both specifications, including distributional gradients, constrained optimization and continuous-action transformations. Supply complete trajectories when using PG for episodic Monte Carlo returns.
2. **Exercise experiment management · 42–45.** Keep logging, normalization and checkpoint selection in the experiment. Count optimizer steps separately from trainer updates. Check replay round trips and match the next update after restoring parameters, optimizers, scheduler credit, random generators and a restorable environment. Start new streams if the environment cannot resume.
3. **Measure learning quality.** Compare multiple seeds and throughput with fixed workloads on control, Atari and offline tasks. Record completed steps, sampled rows, policy updates, optimizer steps and hardware. Check maintenance cost with a new loss and a network swap before considering smaller implementations.
