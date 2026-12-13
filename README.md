<p align="center">
  <img src="docs/_static/images/tianshou-logo.png" width="300" alt="Tianshou">
</p>

# Tianshou 3.0

[Tutorials](docs/tutorials/cartpole.md) · [中文入门](docs/tutorials/zh.md) · [Examples · 示例](examples/README.md) · [Build the API reference](PLAN.md#build-the-documentation) · [JMLR paper](https://jmlr.org/papers/v23/21-1127.html)

Tianshou (天授) is a PyTorch library for online and offline reinforcement learning. You can collect experience, inspect a batch and update a policy by hand. When you want to automate the loop, a trainer schedules the same operations.

## Run DQN on CartPole

Version 3.0 is under development. Activate a virtual environment with Python 3.12 or later and run the commands below. The examples import Tianshou directly from the source checkout.

```sh
git clone --depth 1 --branch tianshou-v3.0 https://github.com/thu-ml/tianshou.git
cd tianshou
python -m pip install numpy optree torch "typing-extensions>=4.10" "gymnasium>=1.1"
python -m examples.cartpole
```

The [example](examples/cartpole.py) trains an MLP on **CartPole-v1** for 100 rounds, then evaluates the final greedy policy over 100 episodes in fresh environments. The target is a **mean return of at least 475 out of 500**.

The default seed is 7. Try `--seed 2` for another run or `--rounds 2` for a quick setup check. To swap the MLP for a recurrent network, use `--model gru` or `--model lstm`.

## Collect, train and evaluate

Save this as `train.py` in the repository root and run `python train.py`. CartPole has four observation values and two actions.

```python
from contextlib import closing
from functools import partial

import gymnasium as gym
import numpy as np
import torch

from tianshou.data import Collector, ReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.policy import DQNPolicy
from tianshou.trainer import OffpolicyTrainer
from tianshou.utils.net import MLP

if __name__ == "__main__":
    seed = 7
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = MLP(4, 2)
    policy = DQNPolicy(model, estimation_step=10, eps=0.5, tau=0.01, clip_loss_grad=True)
    buffer = ReplayBuffer(size=4096)
    make_env = partial(gym.make, "CartPole-v1")
    with closing(SubprocVectorEnv([make_env] * 4, seed=seed)) as env:
        env.action_space.seed(seed)
        collector = Collector(policy, env, buffer)
        collector.collect(n_step=512, random=True)
        trainer = OffpolicyTrainer(
            collector, batch_size=128, step_per_collect=320, update_per_step=0.25
        )
        print(trainer.run(rounds=100))

    with closing(SubprocVectorEnv([make_env] * 4, seed=10_000 + seed)) as test_env:
        result = Collector(policy.eval(), test_env).collect(n_episode=100, exact=True)
        print("Mean return", np.mean(result.returns))
```

The collector starts with at least 512 random steps across four environments. The trainer then collects at least 320 steps per round and runs one update per four steps.

Replay sampling is uniform. Each target uses up to 10 rewards with the default discount factor of 0.99. The policy uses Huber loss (`clip_loss_grad=True`). After each update, `tau=0.01` moves the target network's weights 1% of the way toward the online network's weights. During training, `eps=0.5` sets the probability of choosing a random action. `policy.eval()` turns exploration off.

A custom DQN network implements `forward(self, obs, state=None)` and returns `(q_values, next_state)`. For a feedforward model, `next_state` is `None`. With a [GRU or LSTM](examples/recurrent.py), the collector carries the state between decisions. During training, `history_len` defaults to one. Increase it in `buffer.sample` or on the trainer to backpropagate through several steps.

## Update by hand

After collecting experience, call `policy.update(32, buffer)` to sample and learn in one call. If you have been evaluating, call `policy.train()` before resuming training. To select rows yourself, use `buffer.sample` and `policy.learn`.

```python
batch, ids = buffer.sample(64, history_len=8)
print(policy.learn(batch[:32], buffer=buffer, indices=ids[:32]))
```

`ids[i]` is the replay slot for `batch[i]`. Apply the same selection to both and finish learning before adding to or resetting that buffer.

## Choose a trainer

| Training data | Trainer | Examples |
| --- | --- | --- |
| Fresh rollouts from the current policy | `OnpolicyTrainer` | [PG, A2C, PPO, NPG and TRPO](examples/onpolicy.py) · [GAIL](examples/imitation.py) |
| New transitions mixed with earlier experience | `OffpolicyTrainer` | [DQN variants and discrete SAC](examples/discrete.py) · [DDPG, TD3, SAC and REDQ](examples/pendulum.py) |
| A fixed dataset | `OfflineTrainer` | [Behavior cloning](examples/imitation.py) · [BCQ, CQL, TD3+BC and discrete CRR](examples/offline.py) |

The [Atari example](examples/atari.py) requires EnvPool. It uses the same collector and stores one new frame per step for four-frame stacks. Other examples cover [goal relabeling and curiosity](examples/goals.py), [shared policies for multiple agents](examples/multiagent.py) and [planning with a learned dynamics model](examples/modelbased.py).

## Development

[Specification](spec/en/README.md) · [中文规范](spec/zh/README.md) · [Sources and derivations · 依据与推导](spec/references.md) · [Migrating from 0.4.11](docs/tutorials/migration.md)

See the [use cases](spec/en/requirements.md) and [algorithm checks](spec/en/algorithms.md) for expected behavior. The [development guide](PLAN.md#run-the-core) covers setup, Ruff, ty and [CPU tests](PLAN.md#cpu-tests). Separate convergence tests train [DQN on Gymnasium CartPole](PLAN.md#cartpole-dqn-convergence) and [continuous PPO on MuJoCo InvertedPendulum with EnvPool](PLAN.md#envpool-convergence).

## Citation

If you use Tianshou in your research, please cite the [Tianshou paper](https://jmlr.org/papers/v23/21-1127.html).

```bibtex
@article{tianshou,
  author  = {Jiayi Weng and Huayu Chen and Dong Yan and Kaichao You and Alexis Duburcq and Minghao Zhang and Yi Su and Hang Su and Jun Zhu},
  title   = {Tianshou: A Highly Modularized Deep Reinforcement Learning Library},
  journal = {Journal of Machine Learning Research},
  year    = {2022},
  volume  = {23},
  number  = {267},
  pages   = {1--6},
  url     = {https://jmlr.org/papers/v23/21-1127.html}
}
```
