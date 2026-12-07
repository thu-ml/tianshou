# Working on Tianshou 3.0

Read the [plan](PLAN.md) and the relevant use cases in [English](spec/en/requirements.md) or [中文](spec/zh/requirements.md). The two versions describe the same behavior. When changing a requirement, keep its case number, examples and acceptance criteria in sync.

## Design

- Separate required behavior from current defaults and numerical examples. A supported option need not be enabled by default.
- Use established Tianshou 0.4.x names for equivalent public concepts. Keep one name per concept and make examples use the same imports and keywords as the implementation.
- Keep the manual loop usable. A collector pairs actions and feedback. `ReplayBuffer` owns storage, sample identity and chronology. A policy chooses targets and losses. The three trainers schedule collection and updates.
- Resolve configuration where it belongs. Keep live state separate. A model accepts one observation batch and optional memory and returns predictions and optional memory. Changing the network should leave policy, sampling and trainer calls intact.
- Share work in the algorithm family that needs it. A new TD loss should reuse n-step targets and priority feedback. A new training schedule should leave replay and learning math alone.
- Prefer changes that keep the next edit local. Compare throughput at equal work and count all code required by each alternative. Treat a difference of roughly ten lines as a tie.

## Verification

1. Run the relevant example from [the plan](PLAN.md) against this checkout. Exercise changes through the public call path. Use small, independent calculations from the [core](spec/en/README.md) and [algorithm](spec/en/algorithms.md) specifications.
2. Check the boundaries affected by the change. Examples include partial environment batches, a time limit, a wrapped replay, duplicate samples or a recurrent gradient through the first visible input.
3. For performance changes, fix seeds, batch sizes and update counts. Measure collection and learning together, warm up first and synchronize devices at timing boundaries. Keep one-step correctness and multi-seed learning quality separate.
4. Review the complete diff and related callers. Report what ran and what remains unverified. Keep local traces, caches and benchmark outputs outside the source tree.
