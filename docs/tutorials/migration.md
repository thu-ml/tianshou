# Migrate a 0.4.11 training loop

The policy still chooses actions, the collector matches them to
transitions, and replay samples rows and indices together. Keep
`Collector(policy, env, buffer)`, `collect(n_step=...)`,
`policy.set_eps(...)` and `batch, ids = buffer.sample(64)`.

## Calls to revisit

| Task | 0.4.11 | 3.0 |
| --- | --- | --- |
| Full rollout | `buffer.sample(0)` or `policy.update(0, buffer)` | `buffer.sample()` or `policy.update(None, buffer)` |
| Parallel replay | `VectorReplayBuffer(size, buffer_num)` | `ReplayBuffer(size)` shares capacity. The collector supplies `env_id` on every write. |
| Priorities | `PrioritizedReplayBuffer` and its vector counterpart | Set `alpha` and `beta` on `ReplayBuffer`. |
| Manual update | Call `process_fn`, `learn` and `post_process_fn`. | Pass the same rows and slots to `policy.learn(batch, buffer=buffer, indices=ids)`. |
| DQN optimizer | Pass an optimizer instance. | Pass a factory, for example `optim=partial(Adam, lr=1e-4)`. |
| DQN exploration | Enable `exploration_noise` on the collector and set epsilon on the policy. | Set `eps` or call `set_eps`. Use `policy.eval()` for greedy decisions. |
| Environment | Use a Tianshou vector environment with `reset` and `step`. | Use EnvPool or `SubprocVectorEnv` with `async_reset`, `recv` and `send`. |
| Evaluation | Read `result["rews"]` or `result["n/st"]`. | Request `exact=True` with `n_episode`. Read `result.returns` and `result.n_collected_steps`. |
| Training | Pass the policy, collectors and epoch budgets to a trainer. | Bind the training collector and a per-round budget. Call `trainer.run(rounds)` and evaluate separately. |

Compare the 0.4.11 [collector](https://github.com/thu-ml/tianshou/blob/1037627a5b1cda7f29e8582ee27dafd169d9d6c2/tianshou/data/collector.py),
[replay](https://github.com/thu-ml/tianshou/blob/1037627a5b1cda7f29e8582ee27dafd169d9d6c2/tianshou/data/buffer/base.py),
[policy update](https://github.com/thu-ml/tianshou/blob/1037627a5b1cda7f29e8582ee27dafd169d9d6c2/tianshou/policy/base.py#L245-L283),
[DQN](https://github.com/thu-ml/tianshou/blob/1037627a5b1cda7f29e8582ee27dafd169d9d6c2/tianshou/policy/modelfree/dqn.py)
and [trainer](https://github.com/thu-ml/tianshou/blob/1037627a5b1cda7f29e8582ee27dafd169d9d6c2/tianshou/trainer/offpolicy.py).

## Preserve the intended behavior

* Import `partial` from `functools` and `Adam` from `torch.optim`.
  To match 0.4.11's initial DQN exploration and target settings, pass
  `eps=0` and `target_update_freq=0` explicitly. The current defaults
  explore in training mode and update target parameters gradually.
* Keep observation preprocessing identical at collection and learning.
  Choose numeric fields inside the [network](networks.md). Put
  diagnostics and legal-action masks in `info`.
* Replace custom loss hooks with the [method for the algorithm family](extend.md).
  The public `learn` call includes target preparation and priority
  feedback. The [manual loop](replay.md) shows how to select rows.
* When importing trajectories, supply both termination and truncation.
  A single `done` flag loses the distinction needed for bootstrapping.
