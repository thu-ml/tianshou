# Tianshou 3.0 examples · 运行示例

Use Python 3.12 or later. Run these commands at the repository root.

使用 Python 3.12 或更高版本，在仓库根目录运行以下命令。

```sh
python -m pip install numpy optree torch 'typing-extensions>=4.10' 'gymnasium>=1.1'
python -m examples.cartpole
```

[CartPole](cartpole.py) collects random experience, then trains DQN for 100 rounds with uniform replay. The default MLP should average at least 475 out of 500 on CartPole-v1. The final policy is evaluated without exploration in fresh environments using `collect(n_episode=100, exact=True)`. Use `--seed 2` to change the seed from 7 or `--rounds 2` for a quick check.

[CartPole](cartpole.py) 先用随机动作采集经验，再从回放池均匀采样，训练 DQN 100 轮。训练结束后关闭探索，在独立环境用 `collect(n_episode=100, exact=True)` 评估 100 局。CartPole-v1 满分 500，默认 MLP 的目标是均分至少 475。种子默认为 7，可用 `--seed 2` 换一个种子，或用 `--rounds 2` 快速检查调用流程。

| Command · 运行命令 | What to look for | 观察重点 |
| --- | --- | --- |
| [`python -m examples.cartpole --model gru --rounds 2`](cartpole.py) | Use an MLP, [GRU or LSTM](recurrent.py) with the same policy, replay and trainer. | 在 MLP、[GRU 和 LSTM](recurrent.py) 之间切换，策略、采样和训练的代码保持不变。 |
| [`python -m examples.discrete`](discrete.py) | Double and dueling DQN, C51, three-step Rainbow, QR-DQN, IQN, FQF, discrete SAC and two [model-based examples](modelbased.py). | TD 默认用一步回报，Rainbow 显式用三步。[规划和短程模拟](modelbased.py)也沿用同一采集循环。 |
| [`python -m examples.onpolicy`](onpolicy.py) | PG, A2C, PPO, NPG and TRPO. Try PPO with normalized value targets or a shared LSTM. | 每轮采集三局完整轨迹。PPO 分别演示价值目标归一化和策略与价值网络共享 LSTM。 |
| [`python -m examples.pendulum`](pendulum.py) | DDPG, TD3, SAC and REDQ. Watch the actor delay, temperature and update count. | 先随机采集 256 步。REDQ 每步更新 20 次，两轮共更新 40 次。 |
| [`python -m examples.imitation`](imitation.py) | Clone expert actions from pairs or replay. Train GAIL with TRPO and a separate expert buffer. | 用示范对或回放做 BC。GAIL 使用 TRPO，专家数据单独存放。 |
| [`python -m examples.checkpoint`](checkpoint.py) | Save and reload a local replay, resume BC from 10 updates and evaluate with frozen observation statistics. Only unpickle trusted files. | 保存并读回本地回放，恢复 BC 模型和优化器，从第 10 次更新继续训练。评估时冻结观测统计量。只用 pickle 读取可信文件。 |
| [`python -m examples.offline`](offline.py) | Train BCQ and CQL in both action spaces, categorical CRR on CartPole and TD3+BC on normalized Pendulum data. | 两类动作都运行 BCQ 和 CQL。在 CartPole 上用 CRR 估计回报分布，在 Pendulum 上用 TD3+BC 和标准化的观测。 |
| [`python -m examples.goals`](goals.py) | Choose input fields for the Q network and ICM encoder after HER relabels a five-step walk. The original rewards stay zero. | 在五步轨迹上用 HER 重标目标，由 Q 网络和 ICM 编码器选择输入字段。回放里的奖励仍为零。 |
| [`python -m examples.multiagent`](multiagent.py) | Map names to player IDs. Red and blue share a Branching DQN policy. Each game is one turn, so use `buffer.add(batch)`. | 把玩家名字映射到策略编号。红方和蓝方共享策略。各局都是独立的单步经验，直接用 `buffer.add(batch)`。 |
| [`python -m examples.atari`](atari.py) | Pong with partial EnvPool batches, four-frame stacks, three-step returns and PER. | 每次接收四个环境中的两个结果。加 `--gru` 使用自定义网络，采样时最多回看八步。 |

Only Pong requires EnvPool. It uses CUDA when available and otherwise runs on CPU.

只有 Pong 需要额外安装 EnvPool。它会优先使用 CUDA，也支持 CPU。

```sh
python -m pip install envpool
python -m examples.atari --gru
```

Use these short runs to check the [algorithm APIs](../spec/en/algorithms.md). To assess learning quality, train for longer and compare several seeds.

短示例用于核对[算法调用](../spec/zh/algorithms.md)。评估学习效果还需要延长训练时间并比较多个随机种子。
