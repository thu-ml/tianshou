# 中文入门

从一个能衡量训练效果的实验开始。然后把训练循环拆开，看看每次更新用了哪些经验，再试着换网络或换算法。

## 跑通第一个实验

在 `tianshou-v3.0` 仓库根目录，激活 Python 3.12 或更高版本的虚拟环境。

```sh
python -m pip install numpy optree torch "typing-extensions>=4.10" "gymnasium>=1.1"
python -m examples.cartpole
```

[CartPole 示例](../../examples/cartpole.py)用 DQN 训练 100 轮，再让最终策略在独立环境里跑 100 局。看最后一行平均回报，默认 MLP 的目标是至少 475 分，满分 500。加 `--rounds 2` 可以先检查环境和训练流程。

## 一轮训练做了什么

```{literalinclude} ../../examples/cartpole.py
:pyobject: train
```

1. `Collector(policy, env, buffer)` 绑定策略、环境和回放池。四个环境先用随机动作合计走至少 512 步。这些经验放进回放池，预热不计入 Trainer 的更新次数。
2. `OffpolicyTrainer` 每轮至少收集 320 步，收完再按每 4 步一次的比例更新。如果刚好走了 320 步，就更新 80 次。每次有放回地抽 128 条经验。
3. `policy.eval()` 关闭 DQN 探索。用新的 Collector 从头评估。`exact=True` 给各环境分配计分局数，合起来恰好 100 局。多走的步数照常计数，有回放池也照常写入。

## 自己选一批数据来学

`policy.update(64, buffer)` 会抽样再学习。想自己选行，可以在已有数据的回放池上这样写。

```python
policy.train()
batch, ids = buffer.sample(64, history_len=8)
metrics = policy.learn(batch[:32], buffer=buffer, indices=ids[:32])
```

`ids[i]` 是第 `i` 行在回放池里的位置。切片或打乱顺序时，两边一起改。学完这批数据再调用 `add` 或 `reset`。手动写连续轨迹时，给 `add` 传每行的 `env_id`。不传就按独立样本处理。

[两条轨迹的例子](replay.md)展示了一个关键区别。任务终止和超时都会切断轨迹。只有任务终止会把末状态的价值清零。

## 接下来改哪一层

| 想做的事 | 从哪里入手 |
| --- | --- |
| 换成 GRU 或 LSTM | 跑 `python -m examples.cartpole --model gru --rounds 2`。[网络](networks.md)每次接收一步，返回预测和新状态。采集时会传递状态，训练时默认只对当前步反传。 |
| 训练连续动作 PPO | 看 [MuJoCo 教程](continuous.md)。一个连续动作对应两个输出，分别是均值和对数标准差。用 `OnpolicyTrainer` 学完一次采集的数据再清空回放池。 |
| 从离线数据训练 | [行为克隆](offline.md)只需要 `obs` 和 `act`。固定数据集用 `OfflineTrainer`，训练时不需要环境。 |
| 改损失、做 HER 或加 ICM | 看[策略扩展示例](extend.md)。保留原始经验，在策略里计算学习目标。 |
| 从旧代码迁移 | 查看 [0.4.11 对照表](migration.md)，尤其留意全量抽样、优化器和评估局数。 |

查输入形状和边界条件用[核心规范](../../spec/zh/README.md)。核对学习步骤时，先看[算法验收](../../spec/zh/algorithms.md)，再查[论文、原作者实现和推导](../../spec/references.md)。
