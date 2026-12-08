<p align="center">
  <img src="docs/_static/images/tianshou-logo.png" width="300" alt="Tianshou">
</p>

# Tianshou 3.0

[Examples · 示例](examples/README.md) · [API and design](spec/en/README.md) · [中文规范](spec/zh/README.md) · [JMLR paper](https://jmlr.org/papers/v23/21-1127.html)

Tianshou (天授) is a PyTorch library for online and offline reinforcement learning. You can collect experience, inspect a batch and update a policy by hand. When you want to automate the loop, a trainer schedules the same operations.

## Run DQN on CartPole

Version 3.0 is under development. Activate a virtual environment with Python 3.12 or later and run the commands below. The examples import Tianshou directly from the source checkout.

```sh
git clone --depth 1 --branch tianshou-v3.0 https://github.com/thu-ml/tianshou.git
cd tianshou
python -m pip install numpy optree torch "typing-extensions>=4.10" "gymnasium>=1.1"
python -m examples.cartpole
```

The [CartPole example](examples/cartpole.py) prints the losses from two manual updates, runs the trainer and reports the mean return over 10 episodes in fresh environments. Add `--rounds 2` for a quick setup check. To swap the MLP for a recurrent network, use `--model gru` or `--model lstm`.

## From one update to a training loop

Save this as `train.py` in the repository root and run `python train.py`. CartPole has four observation values and two actions.

```python
from contextlib import closing
from functools import partial

import gymnasium as gym

from tianshou.data import Collector, ReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.policy import DQNPolicy
from tianshou.trainer import OffpolicyTrainer
from tianshou.utils.net import MLP

if __name__ == "__main__":
    policy = DQNPolicy(MLP(4, 2), estimation_step=3)
    buffer = ReplayBuffer(size=4096, alpha=0.6)
    make_env = partial(gym.make, "CartPole-v1")
    with closing(SubprocVectorEnv([make_env] * 4, seed=7)) as env:
        collector = Collector(policy, env, buffer)
        collector.collect(n_step=128, random=True)
        print(policy.update(32, buffer))

        trainer = OffpolicyTrainer(collector, batch_size=32, step_per_collect=4)
        print(trainer.run(rounds=10))
```

The collector gathers at least 128 steps across four environments. The buffer uses prioritized replay (`alpha=0.6`). The policy uses up to three rewards per target (`estimation_step=3`). The trainer continues with the same policy, environments and buffer.

`policy.update(32, buffer)` draws 32 samples and learns from them. To inspect the samples first, call `batch = buffer.sample(32)` and then `policy.learn(batch, buffer=buffer)`.

A custom DQN network implements `forward(self, obs, state=None)` and returns `(q_values, next_state)`. For a feedforward model, `next_state` is `None`. With a [GRU or LSTM](examples/recurrent.py), the collector carries the state between decisions. During training, `history_len` defaults to one. Increase it in `buffer.sample` or on the trainer to backpropagate through several steps.

## Choose a trainer

| Training data | Trainer | Examples |
| --- | --- | --- |
| Fresh rollouts from the current policy | `OnpolicyTrainer` | [PG, A2C, PPO, NPG and TRPO](examples/onpolicy.py) · [GAIL](examples/imitation.py) |
| New transitions mixed with earlier experience | `OffpolicyTrainer` | [DQN variants and discrete SAC](examples/discrete.py) · [DDPG, TD3, SAC and REDQ](examples/pendulum.py) |
| A fixed dataset | `OfflineTrainer` | [Behavior cloning](examples/imitation.py) · [BCQ, CQL, TD3+BC and discrete CRR](examples/offline.py) |

The [Atari example](examples/atari.py) requires EnvPool. It uses the same collector and stores one new frame per step for four-frame stacks. Other examples cover [goal relabeling and curiosity](examples/goals.py), [shared policies for multiple agents](examples/multiagent.py) and [planning with a learned dynamics model](examples/modelbased.py).

## Development

See the [use cases](spec/en/requirements.md) and [algorithm checks](spec/en/algorithms.md) for expected behavior. The [development guide](PLAN.md#run-the-core) covers setup, Ruff, ty and [CPU tests](PLAN.md#cpu-tests). The [EnvPool convergence test](PLAN.md#envpool-convergence) trains PPO on CartPole separately from the routine suite.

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
