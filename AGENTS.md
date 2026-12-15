# Working on Tianshou 3.0

Read the [plan](PLAN.md) and the relevant use cases in [English](spec/en/requirements.md) or [中文](spec/zh/requirements.md). The two versions describe the same behavior. When changing a requirement, keep its case number, examples and acceptance criteria in sync.

## Design

- Separate required behavior from current defaults and numerical examples. A supported option need not be enabled by default.
- For each learning step, cite the paper’s equation or pseudocode in [the specification](spec/references.md). Resolve gaps with the authors’ code at a pinned commit, then an explicit derivation if needed. Record conflicts, assumptions and an independent check that distinguishes the alternatives. Label v3 extensions and training recipes separately.
- Use established Tianshou 0.4.x names for equivalent public concepts. Keep one name per concept and make examples use the same imports and keywords as the implementation.
- Use Noam notation where axis order matters. Suffix local tensors and arrays with their axes in order, as in `q_CBK` (critic, batch, candidate) or `logits_BAZ` (batch, action, atom). Use `1` for an explicit singleton axis. Explain less familiar axes near use. Keep public names, scalars and values of varying rank unsuffixed.
- Keep public API explanations in Google-style docstrings. Use `literalinclude` to show code from working scripts. Run the [HTML and doctest checks](PLAN.md#build-the-documentation) after changes to docs, examples or public calls.
- Keep the manual loop usable. A collector pairs actions and feedback. `ReplayBuffer` owns storage, sample identity and chronology. The policy acts, the learning algorithm chooses targets and losses, and the three trainers schedule collection and updates. See the [planned API](PLAN.md#next-api-changes) for separating the two roles in today’s policy classes.
- Resolve configuration where it belongs. Keep live state separate. A model accepts one observation batch and optional memory and returns predictions and optional memory. Changing the network should leave policy, sampling and trainer calls intact.
- Share work in the algorithm family that needs it. A new TD loss should reuse n-step targets and priority feedback. A new training schedule should leave replay and learning math alone.
- Prefer changes that keep the next edit local. Compare throughput at equal work and count all code required by each alternative. Treat a difference of roughly ten lines as a tie.

## Verification

1. Run the relevant [CPU tests](PLAN.md#cpu-tests) and check both coverage totals before delivery. Exercise the public call path and use independent calculations from the [core](spec/en/README.md) and [algorithm](spec/en/algorithms.md) specifications. Run relevant examples separately.
2. Check the boundaries affected by the change. Examples include partial environment batches, a time limit, a wrapped replay, duplicate samples or a recurrent gradient through the first visible input.
3. After online training changes, run the separate [EnvPool convergence test](PLAN.md#envpool-convergence). For performance changes, fix seeds, batch sizes and update counts. Measure collection and learning together, warm up first and synchronize devices at timing boundaries.
4. Review the complete diff and related callers. Report what ran and what remains unverified. Keep local traces, caches and benchmark outputs outside the source tree.
