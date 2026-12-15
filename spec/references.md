# Sources and derivations · 依据与推导

[Core](en/README.md) · [核心规范](zh/README.md) · [Algorithm checks](en/algorithms.md) · [算法验收](zh/algorithms.md)

**What counts as correct?** Use the published objective and algorithm. If the code contradicts an explicit equation, follow the equation and record the conflict. Where they leave a step open, consult the authors’ code at the linked commit. Where neither specifies it, derive the step under explicit assumptions. If several choices remain, identify the v3 choice. An experiment setting in a paper describes that experiment. It need not be a library default.

**怎样判定正确？** 先看论文的目标函数和伪代码。代码与论文明确的公式冲突时，按公式实现，记录差异。有歧义就查原作者代码，链接固定到提交。两者都没说明时，写明前提并推导。仍有多种合理做法，就标明 v3 选了哪种。论文的实验配置适用于那组实验，和库的默认值分开列。

For each update, fix the inputs, parameters, optimizer state and random draws. Work out the target, reduction, gradient paths, order of steps and replay writes independently. A useful test distinguishes the selected rule from a plausible alternative. The [DQN](../PLAN.md#cartpole-dqn-convergence) and [PPO](../PLAN.md#envpool-convergence) training checks measure performance on their specified tasks only.

验算一次更新时，固定输入、参数、优化器状态和随机选择，独立算出目标、求和或平均的维度、梯度路径、更新顺序和回写位置。测试应能区分两种看似合理的写法。[DQN](../PLAN.md#cartpole-dqn-convergence) 和 [PPO](../PLAN.md#envpool-convergence) 的收敛测试只说明指定任务的训练效果。

## Scope · 适用范围

| Cases · 用例 | Basis · 依据 | What to verify · 验收 |
| --- | --- | --- |
| 01–07, 16–20, 38 | [Tianshou §2, Fig. 2](https://jmlr.org/papers/volume23/21-1127/21-1127.pdf#page=3) · [API design discussion](https://github.com/thu-ml/tianshou/pull/1338#issuecomment-7742046689) | The paper combines acting and learning in the policy. The [planned split](en/README.md#planned-policy-and-algorithm-interfaces) is a v3 choice. Preserve the data flow and let trainers schedule the work. 论文中的策略兼顾决策和学习。[分开两个接口](zh/README.md#待实现的策略与算法接口)是 v3 的设计选择。数据流不变，Trainer 只负责调度。 |
| 08–15, 39 | [EnvPool](https://envpool.readthedocs.io/en/latest/content/python_interface.html) · [player layout](https://github.com/sail-sg/envpool/blob/4886c7489732d61b31b503465d51c8877b10f127/docs/env/pettingzoo.rst#L16-L47) | Match each decision to its feedback by environment and player. Quotas, simultaneous players and the Python backend are [v3 contracts](zh/README.md#2-环境采集和批次). 按环境和玩家配对。精确计数、多人同时行动及 Python 后端的范围由 v3 约定。[Tests](../tests/test_collector.py) |
| 21–25 | [Atari architecture](https://github.com/google-deepmind/dqn/blob/9d9b1d13a2b491d6ebd4d046740c511c662bbe0f/dqn/convnet_atari3.lua#L8-L15) · [network contract](en/README.md#4-networks-actions-and-memory) | Apply the same one-step function along the visible history. Backpropagate only inside the window. By the chain rule, an input’s gradient includes the intervening state Jacobians. 逐步展开，按链式法则累乘中间各步的记忆导数。窗口外停止反传。默认窗口 1 是 v3 的选择。[Tests](../tests/test_networks.py) |
| 26–38 | [English](en/algorithms.md) · [中文](zh/algorithms.md) | The learning rules below apply to the stated variant. 下文逐项列出采用的算法变体。 |
| 40–41 | [MBPO Alg. 2](https://arxiv.org/pdf/1906.08253#page=6) · [planning example](../examples/modelbased.py) | Short rollouts start from real data. The example planner maximizes `r₁+γP(survive)max r₂` assuming all second actions are available. Model fitting and separate pools are experiment choices. 从真实观测出发做短模拟。示例按存活概率折算第二步最大收益，假定第二步动作均可选。模型和分池由实验决定。 |
| 42–45 | [v3 cases](zh/requirements.md#管理实验) · [recovery example](../examples/checkpoint.py) | Distinguish counts, freeze evaluation statistics and restore replay, optimizer and model state. These are v3 requirements. 分类计数、评估时冻结统计量、恢复回放和训练进度都是 v3 的要求。 |

The 0.4.11 [collector](https://github.com/thu-ml/tianshou/blob/1037627a5b1cda7f29e8582ee27dafd169d9d6c2/tianshou/data/collector.py#L58-L65) binds policy, environment and replay. [Sampling](https://github.com/thu-ml/tianshou/blob/1037627a5b1cda7f29e8582ee27dafd169d9d6c2/tianshou/data/buffer/base.py#L307-L315) returns a batch and its indices. [Policy updates](https://github.com/thu-ml/tianshou/blob/1037627a5b1cda7f29e8582ee27dafd169d9d6c2/tianshou/policy/base.py#L245-L283) run preparation, learning and feedback. In v3, `learn(batch, buffer=buffer, indices=ids)` runs all three steps. `update` samples first. Signatures, collection budgets, storage and sample lifetime are v3 choices.

0.4.11 的 Collector 在创建时接收策略、环境和回放池。回放池抽样时返回样本和对应的索引。`process_fn`、`learn`、`post_process_fn` 分别准备目标、优化、回写。v3 的 `learn(batch, buffer=buffer, indices=ids)` 覆盖这三步，`update` 会先抽样。签名、采集预算、存储和样本有效期由 v3 用例决定。

In the formulas, `sg(x)` treats x as a constant in backpropagation. `Q′, π′` are target networks. `R, D` are the accumulated reward and final discount. Losses are minimized. Unless indicated otherwise, average over the sampled rows and stop gradients through TD targets. When an actor differentiates through Q, its optimizer steps only actor parameters.

下文 `sg(x)` 表示反传时把 x 当常数。`Q′, π′` 表示目标网络，`R, D` 是累计奖励和末步折扣。损失取最小，默认在样本维求均值，TD 目标停止梯度。actor 通过 Q 对动作求导时，actor 优化器只更新自身的参数。

## Replay

[Implementation · 实现](../tianshou/policy/returns.py) · [Return checks · 回报](../tests/test_returns.py) · [Sampling checks · 抽样](../tests/test_data.py) · [Weights by loss · 各项权重](zh/algorithms.md#回放权重与优先级)

| Rule · 规则 | Source and calculation · 依据与计算 |
| --- | --- |
| n-step | [Rainbow](https://arxiv.org/pdf/1710.02298#page=3) · [Time Limits §3](https://arxiv.org/pdf/1712.00378#page=5). Unroll `r+γV′` k times. Use `D=0` at task termination and `D=γᵏ` otherwise. Stop at a missing link, either episode boundary or k=n. 展开 k 次。真终止取消末值，超时、缺步或取满 n 步保留真实末值。 |
| PER | [Alg. 1](https://arxiv.org/pdf/1511.05952#page=5). With priority mass `mᵢ=(abs(eᵢ)+ε)^α`, `Pᵢ=mᵢ/Σm` and `wᵢ=(Pmin/Pᵢ)^β`. At β=1, `Pᵢwᵢ=Pmin` for every live row. v3 combines repeated slots by the largest new absolute signal, allowing decreases on later updates. β=1 时加权项在期望中各行等权，整体仍带一个比例因子。重复槽位在同次更新取最大绝对值，下次可以降低。 |
| HER | [§3.3](https://arxiv.org/pdf/1707.01495#page=4) · [future](https://arxiv.org/pdf/1707.01495#page=9) · [author sampler](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/her/her_sampler.py#L32-L44). Of m visible successor observations starting with the anchor’s own successor, keep candidate j with probability `1/j`. Its survival probability is `(1/j)∏ᵢ₌ⱼ₊₁ᵐ(1−1/i)=1/m`. 未来目标均匀抽样。假定换目标后环境动力学和合法动作仍适用，替换整段的目标，重算奖励和与目标有关的终止条件。保留物理边界。 The dynamics and legal actions must permit the new goal. Keep goal-independent terminations. |
| ICM | [Eqs. 3–7](https://arxiv.org/pdf/1705.05363#page=4) · [shared encoder, forward loss](https://github.com/pathak22/noreward-rl/blob/3e220c2177fc253916f12d980957fc40579d577a/src/model.py#L245-L285). `F=½Σⱼ(predⱼ−φ(next)ⱼ)²`. Add `η sg(F)` to each reward. Minimize `(1−β)CE(inverse,action)+β mean(F)` through both encoder calls. 只在奖励路径停止梯度。v3 顺序为重标、截取有效轨迹、计算奖励、训练 ICM 一次、更新策略。 v3 uses separate optimizer steps, also when the policy shares the encoder. With shared parameters this can differ from one step on the joint objective in Eq. 7. 共用编码器时，分两次优化和对联合目标更新一次可能得到不同参数。 |

For a shared FIFO, summing all completed transitions gives the step budget only in a single-player task. Count an environment once per step even when it returns several player rows. With a fixed update rate r the number due after S eligible steps is `floor(rS)`. Differencing successive totals makes the count independent of collection batch size. The same schedule can still expose different data to an update.

多人任务按环境计步，每步可以产生多行经验。固定更新率 r、累计 S 个有效步，应更新 `floor(rS)` 次。相邻两次累计值作差，次数与采集分批方式无关。各次更新看到的数据仍可能不同。

## Discrete Q · 离散 Q 学习

[Policy · 策略](../tianshou/policy/dqn.py) · [Heads · 网络](../tianshou/utils/net/discrete.py) · [Loss and gradient checks · 损失和梯度](../tests/test_dqn.py)

| Method · 算法 | Source and update · 依据与更新 |
| --- | --- |
| DQN, Double | [Nature DQN, Methods, Alg. 1](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf#page=7) · [clipped error](https://github.com/google-deepmind/dqn/blob/9d9b1d13a2b491d6ebd4d046740c511c662bbe0f/dqn/NeuralQLearner.lua#L196-L226) · [Double DQN](https://arxiv.org/pdf/1509.06461#page=4). `δ=Q(s,a)−[R+D Q′(s′,argmax Qsel(s′,·))]`. Use `Qsel=Q′` for DQN and `Qsel=Q` for Double. Fit squared or unit Huber loss. DQN 用目标网络选动作，Double 用在线网络选，均用目标网络估值。周期硬同步和 Huber 损失需显式开启。 |
| Dueling, NoisyNet | [Dueling Eq. 9](https://arxiv.org/pdf/1511.06581#page=5) · [NoisyNet Eqs. 10–11](https://arxiv.org/pdf/1706.10295#page=5) · [§3.2](https://arxiv.org/pdf/1706.10295#page=6) · [DeepMind implementation](https://github.com/google-deepmind/dqn_zoo/blob/45061f4bbbcfa87d11bbba3cfc2305a650a41c26/dqn_zoo/networks.py#L137-L175). Center advantages across actions, per atom. For independent Gaussian vectors transformed by `f(x)=sign(x)√abs(x)`, weight noise is `v uᵀ` and bias noise v. Initialize both scales by input width. 优势逐支撑点减去动作均值。权重和偏置共用输出噪声，初始尺度都除以输入宽度的平方根。 |
| Branching DQN | [Eqs. 1, 6–7, Gradient Rescaling](https://arxiv.org/pdf/1711.08946#page=4) · [Eq. 8](https://arxiv.org/pdf/1711.08946#page=5). Compute `V+A−mean(A)` within each branch. The common bootstrap is the mean over selected branches. Minimize mean `δ²` and prioritize by `Σabs(δ)`. The [example](../examples/multiagent.py) rescales gradients into the shared trunk by `1/(N+1)`. 分支内中心化。N 个分支的目标取均值，损失取均方，优先级取绝对值之和。共享层梯度由网络缩放。 |
| C51, Rainbow | [C51 Alg. 1](https://arxiv.org/pdf/1707.06887#page=6) · [Rainbow, Integrated Agent](https://arxiv.org/pdf/1710.02298#page=3). Clip `x=R+D zⱼ` to the support. Split mass between adjacent stored atoms with fractions `(zₕ−x)/(zₕ−zₗ)` and `(x−zₗ)/(zₕ−zₗ)`. They sum to one even at an endpoint. Minimize categorical cross entropy. Rainbow adds multi-step Double, dueling noisy layers and KL priorities. 裁剪后在相邻实际支撑点之间按距离分配概率，落在端点时保留全部质量。 |
| QR-DQN | [Eqs. 9–10, Alg. 1](https://arxiv.org/pdf/1710.10044#page=5). For `δᵢⱼ=R+D Z′ⱼ−Zᵢ`, minimize `Σᵢ meanⱼ abs(τᵢ−1[δᵢⱼ<0]) Huber₁(δᵢⱼ)`. Fixed `τᵢ=(i+½)/N`, starting at i=0. 固定等宽区间的中点。对目标分位值取均值，对预测分位值求和。 |
| IQN | [Eq. 4](https://proceedings.mlr.press/v80/dabney18a/dabney18a.pdf#page=5) · [Alg. 1](https://arxiv.org/pdf/1806.06923#page=11) · [Dopamine](https://github.com/google/dopamine/blob/1cba1f9ada33d018e6e0b24793a2095b6da8a0f6/dopamine/tf/agents/implicit_quantile/implicit_quantile_agent.py#L145-L175). Independent uniform fractions for prediction, action selection and bootstrapping. v3 uses the same count in all three draws and the risk-neutral mean. 预测、选动作和估值各抽一组，三组数量相同，按期望选动作。 |
| FQF | [Alg. 1 and §3.4](https://proceedings.neurips.cc/paper_files/paper/2019/file/f471223d1a1614b58a7dc45c9d01df19-Paper.pdf#page=6) · [initialization](https://proceedings.neurips.cc/paper_files/paper/2019/file/f471223d1a1614b58a7dc45c9d01df19-Paper.pdf#page=7) · [Appendix, Table 2](https://arxiv.org/pdf/1911.02140#page=12) · [optimizers](https://github.com/microsoft/FQF/blob/0980bde05da4a541731737d9ef1709b9558dab84/dopamine/agents/fqf/fqf_agent.py#L84-L96) · [value optimizer](https://github.com/microsoft/FQF/blob/0980bde05da4a541731737d9ef1709b9558dab84/dopamine/agents/fqf/configs/fqf.gin#L26-L31). Cumulative softmax widths define boundaries. One state-dependent grid serves all actions ([proposal](https://github.com/microsoft/FQF/blob/0980bde05da4a541731737d9ef1709b9558dab84/dopamine/discrete_domains/atari_lib.py#L251-L261)). Use the next widths for greedy selection and the current midpoints for both sides of the regression. Initially use equal widths. 同一状态的动作共用分位区间。选动作使用下一状态的区间，配对回归共用当前中点。初始等宽。 |

**DQN settings.** Nature DQN uses periodic target copies, no Double and a clipped error. Select `target_update_freq=k`, `is_double=False` and `clip_loss_grad=True` for those rules. The default v3 scalar update uses Double, soft updates and squared error. The [examples](../examples/discrete.py) identify each variant. Noise uses an untruncated Gaussian as in NoisyNet. The DQN Zoo reference truncates the draws.

**DQN 配置。** 周期硬同步、目标网络选动作和裁剪误差可按上面的参数组合使用。v3 默认开启 Double、软同步和平方损失。NoisyNet 按论文抽普通高斯噪声，DQN Zoo 限制了采样范围。

**Why KL matters.** For projected mass m and prediction p, `CE(m,p)=KL(m‖p)+H(m)`. The logits gradient is `p−m`. CE and KL give the same training gradient but can rank replay rows differently. For numerical stability sum `m(exp(d)−1−d)` with `d=log p−log m`, using `expm1`. At `m=0` the term is p. The extra `Σ(p−m)` vanishes for normalized distributions.

**为什么优先级用 KL？** 交叉熵多出目标自身的熵，对预测求导时这项消失，按误差排序时却有影响。上式逐项加上 `p−m`，总和不变，避免在预测接近目标时相减两个很接近的熵。

**FQF action selection.** Algorithm 1 prints the successor widths next to an unprimed midpoint. [§3.2](https://proceedings.neurips.cc/paper_files/paper/2019/file/f471223d1a1614b58a7dc45c9d01df19-Paper.pdf#page=5) defines a state's Q as the sum of its own widths times the values at their midpoints. The [weighted selection in the code](https://github.com/microsoft/FQF/blob/0980bde05da4a541731737d9ef1709b9558dab84/dopamine/agents/fqf/fqf_agent.py#L202-L225) agrees. 算法 1 选动作那一行的中点没标撇号。按第 3.2 节和作者代码，下一状态用自己的区间宽度和中点算期望。回归时按第 3.3 节，两边共用当前中点。

**FQF gradients.** For a continuous nondecreasing quantile function, [Proposition 1](https://proceedings.neurips.cc/paper_files/paper/2019/file/f471223d1a1614b58a7dc45c9d01df19-Paper.pdf#page=5) gives the gradient at an interior boundary t with adjacent midpoints l and r as `g=2Z(t)−Z(l)−Z(r)`. Add `(t−sg(t))sg(g)` to inject g without changing the reported loss. Learned quantile values can cross. v3 still uses this gradient estimate. The proposal sees detached encoder features. `optim` fits the values and encoder. `fraction_optim` fits the boundaries. Table 2 sets the learning rates to 5e−5 (Adam) and 2.5e−9 (RMSprop). v3 uses the PyTorch optimizers at these rates and omits the optional entropy penalty in §3.4. The [authors’ target code](https://github.com/microsoft/FQF/blob/0980bde05da4a541731737d9ef1709b9558dab84/dopamine/agents/fqf/fqf_agent.py#L193-L268) uses the successor’s own fractions, in conflict with Algorithm 1. v3 follows the algorithm.

**FQF 梯度。** 论文的推导以连续单调的分位数函数为前提。网络预测可能交叉，更新仍采用上式。分位点梯度不传回编码器。反传项的数值为零，所以报告的损失仍是分位数回归损失。v3 按表 2 用 Adam 和 RMSprop 分别优化分位值和分位点，没有额外加熵正则。作者代码用下一状态的分位点计算目标，这里按算法 1 共用当前中点。

**FQF example.** For `Z(τ)=τ`, current midpoints `[1/8,5/8]`, next midpoints `[3/8,7/8]`, `r=0` and `γ=0.9`, the derivative with respect to a common prediction bias is `0.0859375`. Using the next midpoints in the regression gives `−0.0515625`. 这里两种写法的更新方向相反，可用 [test_quantile_fractions_for_bellman_targets](../tests/test_dqn.py) 逐对验算。

**Cosine features.** Follow IQN Eq. 4 and [FQF §3.4](https://proceedings.neurips.cc/paper_files/paper/2019/file/f471223d1a1614b58a7dc45c9d01df19-Paper.pdf#page=6) for `cos(π i τ)` with `0 ≤ i < num_cosines`, default 64. [IQN’s appendix](https://proceedings.mlr.press/v80/dabney18a/dabney18a-supp.pdf#page=1), [Dopamine](https://github.com/google/dopamine/blob/1cba1f9ada33d018e6e0b24793a2095b6da8a0f6/dopamine/discrete_domains/legacy_networks.py#L321-L330) and the [FQF code](https://github.com/microsoft/FQF/blob/0980bde05da4a541731737d9ef1709b9558dab84/dopamine/discrete_domains/atari_lib.py#L270-L275) also describe or implement indices starting at 1. To migrate a head trained on 1…32, use 33 cosines and prepend a zero column to its embedding weights. Recreate the optimizers for FQF’s two groups.

**余弦特征。** 两篇论文的正文公式都从 0 开始，前述附录或代码从 1 开始。v3 按正文计算，默认 64 项。旧权重若使用 1…32，设 `num_cosines=33`，在嵌入矩阵最前面补一列零，才能保持同一映射。FQF 还需要为两组参数重新创建优化器。

## Policy gradients · 策略梯度

[Policy · 策略](../tianshou/policy/pg.py) · [Gradient checks · 梯度](../tests/test_pg.py) · [Shared networks · 共享网络](../tests/test_composition.py)

| Method · 算法 | Source and update · 依据与更新 |
| --- | --- |
| PG / REINFORCE | [Williams](https://doi.org/10.1007/BF00992696) · [GAE Eq. 6](https://arxiv.org/pdf/1506.02438#page=3). Minimize `−mean(sg(Gₜ) log π(aₜ∣sₜ))` using observed reward-to-go. Like the discounted gradient approximation in Eq. 6, this uses no outer `γᵗ`. 各行等权，γ 用于折算未来奖励。对起始状态的折扣目标，一般不能声称此估计无偏。 |
| GAE | [Eq. 16](https://arxiv.org/pdf/1506.02438#page=5) · [PPO Eqs. 10–12](https://arxiv.org/pdf/1707.06347#page=5) · [PPO2 runner](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/ppo2/runner.py#L50-L65). Within a segment, `δₜ=rₜ+γVₜ₊₁−Vₜ` and `Aₜ=δₜ+γλAₜ₊₁`. Adjacent residuals use the same intermediate V. Omit the next advantage at a cut. 真终止还省略末值。λ=1 时前后两项的中间 V 抵消，`Aₜ+Vₜ` 等于这一段的回报加折扣后的末值。 |
| A2C | [A3C §4](https://arxiv.org/pdf/1602.01783#page=4) · [synchronous A2C](https://openai.com/index/openai-baselines-acktr-a2c/) · [loss](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/a2c/a2c.py#L54-L68). Minimize `−sg(A)log π + vf_coef (V−sg(A+Vold))² − ent_coef H(π)`. Use `gae_lambda=1` for segment returns. v3 also supports GAE and defaults to `0.95`. 优势和价值目标停止梯度，联合更新策略和价值。λ 取 1 时使用整段回报。v3 默认取 0.95。 |
| PPO | [Eq. 7](https://arxiv.org/pdf/1707.06347#page=3) · [Eq. 9 and Alg. 1](https://arxiv.org/pdf/1707.06347#page=5) · [PPO2 clipping](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/ppo2/model.py#L66-L85) · [normalization](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/ppo2/model.py#L134-L139) · [dual clip Eq. 5](https://arxiv.org/pdf/1912.09729#page=5). Use `ρ=exp(log π−log πold)` and maximize `min(ρA,clip(ρ)A)`. Use the paper’s full value MSE. PPO2 scales it by ½. 冻结旧概率和裁剪参照。价值项采用论文的均方误差，复用 PPO2 的可选裁剪及小批次标准化。单行保留原优势是 v3 约定。 |
| NPG, TRPO | [Kakade §2](https://papers.neurips.cc/paper_files/paper/2001/file/4b86abe48d358ecf194c56c69108433e-Paper.pdf#page=2) · [TRPO Appendix C](https://arxiv.org/pdf/1502.05477#page=14) · [KL direction](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/trpo_mpi/trpo_mpi.py#L188-L196) · [step and line search](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/trpo_mpi/trpo_mpi.py#L310-L352). For surrogate gradient g and mean `KL(old‖new)` Hessian F, solve `(F+dI)v=g` by conjugate gradients. NPG takes a fixed multiple of v. TRPO starts at `v√(2δ/[vᵀ(F+dI)v])` and backtracks. 自然梯度求解含阻尼 d 的方程。TRPO 只接受有改进且实际 KL≤δ 的步长，否则回滚。遵循论文上限，参考代码放宽到 1.5δ。 |

**TRPO step.** For a positive definite `M=F+dI`, maximize `gᵀs` subject to `sᵀMs/2≤δ`. Stationarity gives `s∝M⁻¹g`. For nonzero g the active constraint fixes the scale in the table. The constraint approximates KL locally, so the line search rechecks both KL and gain after each trial. If `g=0`, keep the policy. 用线性近似估计收益，二次近似约束 KL。最优方向由 `Ms∝g` 给出，步长由约束等号求得。回溯时验算真实的收益和 KL。

**Normalization.** v3 optionally stores return moments from completed updates. If group B comprises a fraction f of the combined rows, the merged mean is `(1−f)μA+fμB` and the variance is `(1−f)vA+fvB+f(1−f)(μA−μB)²` by total variance. Freeze the old statistics for the full rollout. Recomputing GAE between PPO epochs is optional and leaves the behavior references fixed.

**归一化。** v3 可选用历史回报均值和方差。按全方差公式合并两组样本，f 是新样本占比。同一轮使用更新前的统计，重复优化只计数一次。PPO 各轮之间可选择重算 GAE，旧动作概率和价值裁剪参照保持不变。

**Bounded actions.** [SAC Appendix C, Eq. 21](https://arxiv.org/pdf/1801.01290#page=12). Let `u=μ+σε`, `a=tanh(u)` and `J=Σ log(1−tanh²u)`. Then `log π(a)=log p(u)−J` and `H(a)=H(u)+E[J]`. Estimate `E[J]` with a fresh differentiable draw. In likelihood ratios and KL the common Jacobian cancels. In entropy it contributes `∂H/∂μ=−2 E[tanh(u)]`. Use the stored u for behavior likelihoods at machine-rounded endpoints. PPO2 uses an [unsquashed Gaussian](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/common/distributions.py#L227-L248). v3 applies PPO to the bounded actions it executes.

**有界动作。** 同一个可逆变换在概率比和 KL 中抵消，在熵中要加上雅可比行列式的对数。行为动作算密度用采集时的 u，估计当前策略的熵时另抽可反传的样本。动作缩放到环境范围会给微分熵加常数，v3 的目标熵定义在归一化坐标。PPO2 用未经过 tanh 的高斯分布，v3 对有界动作计算 PPO 的目标。对数标准差范围 `[−5,2]` 沿用 [CQL](https://github.com/aviralkumar2907/CQL/blob/d67dbe9cf5d2b96e3b462b6146f249b3d6569796/d4rl/rlkit/torch/sac/policies.py#L10-L11)。v3 uses this bound and normalized coordinates across squashed Gaussian policies. [REDQ](https://github.com/watchernyu/REDQ/blob/7b5d1bff39291a57325a2836bd397a55728960bb/redq/algos/core.py#L7-L8) uses a wider range.

## Actor-critic

[Policy · 策略](../tianshou/policy/actor_critic.py) · [Density, gradient and schedule checks · 密度、梯度和调度](../tests/test_actor_critic.py)

| Method · 算法 | Source and update · 依据与更新 |
| --- | --- |
| DDPG | [Alg. 1](https://arxiv.org/pdf/1509.02971#page=5). Regress Q on `R+D Q′(s′,π′(s′))` with MSE. Minimize `−Q₁(s,π(s))`, then interpolate both targets. 先更新 critic，actor 沿 Q 对动作的导数更新，再同步两个目标。v3 的探索噪声为独立高斯。 |
| TD3 | [Alg. 1](https://arxiv.org/pdf/1802.09477#page=6) · [authors](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/TD3.py#L111-L154). Add clipped Gaussian noise to the target action, bound the result, take the lower target Q and sum both MSEs. Only on a scheduled step, fit the actor using Q₁ and sync both targets. 目标动作加裁剪后的噪声，再限制到动作范围。取两个目标 Q 的较小值。actor 和两条目标分支同时延迟更新。 |
| SAC | [Eqs. 5, 9–10](https://arxiv.org/pdf/1812.05905#page=6) · [§6, Alg. 1](https://arxiv.org/pdf/1812.05905#page=8). Use `min Q′−α log π` at the endpoint with a fresh current-policy action. Each critic minimizes half MSE. The actor minimizes `α log π−min Q` through a reparameterized draw. [Softlearning](https://github.com/rail-berkeley/softlearning/blob/13cf187cc93d90f7c217ea2845067491c3c65464/softlearning/algorithms/sac.py#L225-L228) uses the mean for the actor. 论文明确规定两处都取较小值，v3 照此实现。然后调温并同步目标 critic。 |
| Discrete SAC | [Eq. 4](https://arxiv.org/pdf/1910.07207#page=2) · [Eqs. 10–12](https://arxiv.org/pdf/1910.07207#page=3) · [author](https://github.com/p-christ/Deep-Reinforcement-Learning-Algorithms-with-PyTorch/blob/4835bac8557fdacff1735eca004e35ea5a4b7443/agents/actor_critic_agents/SAC_Discrete.py#L64-L90). Sum the SAC terms exactly over legal actions weighted by their policy probabilities. The actor treats both critics as fixed. Each critic uses half MSE as in Eq. 4. 对合法动作精确求和，零概率项及其梯度为零。作者代码的 critic 损失省略了 ½，这里保留。 |
| REDQ | [Alg. 1](https://arxiv.org/pdf/2101.05982#page=3) · [authors](https://github.com/watchernyu/REDQ/blob/7b5d1bff39291a57325a2836bd397a55728960bb/redq/algos/redq_sac.py#L200-L245). Draw a fresh subset without replacement, take its target minimum, minimize a full MSE per critic and synchronize all critics each step. After G updates fit the actor with the mean of all updated Qs. 论文是先更新 G 次 critic 再更新 actor。示例用 `N=10, M=2, G=20`，配合单环境每步采集。子集的均值模式是另一个选项。 |

**Critic scaling and order.** Summing the per-critic losses preserves each independent critic’s gradient when the ensemble size changes. REDQ’s code computes the last actor gradient before applying that critic step. v3 follows Algorithm 1 and uses the updated critics. This distinction also applies to [CQL Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2020/file/0d2b2061826a5df3221116a5085a6052-Paper.pdf#page=6) and its [implementation](https://github.com/aviralkumar2907/CQL/blob/d67dbe9cf5d2b96e3b462b6146f249b3d6569796/d4rl/rlkit/torch/sac/cql.py#L174-L182).

**多 critic 的更新。** 每个 critic 单独取样本均值，再对各项求和。这样各自的梯度不会因 critic 数量改变。REDQ 和 CQL 的代码在最后一次 critic 更新前计算 actor 的目标，v3 按伪代码用更新后的 Q。

**Temperature.** For `z=log α` and `h=sg(H−H*)`, [SAC Eq. 18](https://arxiv.org/pdf/1812.05905#page=8) and [discrete SAC Eq. 11](https://arxiv.org/pdf/1910.07207#page=3) give `L=eᶻh`, hence `∂L/∂z=αh`. The alternative `L=zh` gives gradient h. They have the same interior root and different step magnitudes. [Adam, Alg. 1](https://arxiv.org/pdf/1412.6980#page=2) uses previous gradients, so neither formula guarantees the direction of every parameter step.

**温度。** α 只在对偶目标中求导，h 是停止梯度后的熵与目标熵之差。两个目标的驻点相同，梯度相差 α 倍。为区分它们，测试检查 `log_alpha.grad` 和 actor 使用的 α。Adam 带动量，当前梯度的符号不能决定每次参数变化的方向。

| Method · 算法 | Entropy estimate and timing · 熵的估计与更新顺序 |
| --- | --- |
| [SAC](https://github.com/rail-berkeley/softlearning/blob/13cf187cc93d90f7c217ea2845067491c3c65464/softlearning/algorithms/sac.py#L245-L281) | Update the actor, draw from it again and differentiate `eᶻh`. 更新 actor 后重新采样。 |
| [Discrete SAC](https://github.com/p-christ/Deep-Reinforcement-Learning-Algorithms-with-PyTorch/blob/4835bac8557fdacff1735eca004e35ea5a4b7443/agents/actor_critic_agents/SAC.py#L145-L155) | Reuse the exact pre-update entropy. Equation 11 takes precedence over the author’s [log surrogate](https://github.com/p-christ/Deep-Reinforcement-Learning-Algorithms-with-PyTorch/blob/4835bac8557fdacff1735eca004e35ea5a4b7443/agents/actor_critic_agents/SAC.py#L181-L185). 复用更新前的精确熵，按论文对 `eᶻh` 求导。 |
| [REDQ](https://github.com/watchernyu/REDQ/blob/7b5d1bff39291a57325a2836bd397a55728960bb/redq/algos/redq_sac.py#L214-L245) | Actor uses the old α. Reuse its sample for `zh`. actor 用旧 α，调温复用该次采样。 |
| [Continuous CQL](https://github.com/aviralkumar2907/CQL/blob/d67dbe9cf5d2b96e3b462b6146f249b3d6569796/d4rl/rlkit/torch/sac/cql.py#L160-L182) | Differentiate `zh` before weighting the actor draw with the new α. 先调温，同一次动作样本用新 α 算策略损失。 |

## Soft returns

[Soft Bellman equations](https://arxiv.org/pdf/1812.05905#page=5) · [SACn Eq. 8 and off-policy bias](https://arxiv.org/pdf/2512.13165#page=4) · [Tests](../tests/test_actor_critic.py)

With `V(s)=Eπ Q(s,a)+αH(π(·∣s))`, substitute `Q=r+γE V(next)` successively. Condition on the initial action. Stop after k decisions and use the same D as in ordinary TD.

$$
Y_0=\sum_{j=0}^{k-1}\gamma^j r_j
   +\alpha\sum_{j=1}^{k-1}\gamma^j H(\pi(\cdot\mid s_j))
   +D\,V(s_k).
$$

No initial entropy enters Q. A decision leading to termination still contributes its own entropy if j>0. Only the final bootstrap disappears. For rewards `[0,0]`, two equiprobable legal choices at the second step, termination, `γ=.5` and `α=.2`, the target is `.1 log 2`. A hard backup drops all entropy terms.

给定初始动作，从第二次决策起加熵。中间步使用该步的合法动作、同一个目标和从同一起点展开的历史。最后一步导致终止，取消的是末状态估值。上例的目标约为 0.0693147。动作只有一个合法选项时，该步的离散熵为零。

This expansion estimates the current policy’s return when the intermediate actions follow it. v3 uses the recorded path without a behavior likelihood correction. This can bias ordinary and soft multi-step targets, even with PER. The default horizon is one. v3 does not implement the extra corrections of SACn.

上述展开要求中间动作服从待估策略。v3 使用记录的轨迹，没有对行为策略做重要性校正。旧数据上的普通多步目标和带熵的多步目标都可能有偏，PER 的起点权重不能消除这种偏差。默认用一步。SACn 另外引入的校正不在本实现中。

## Imitation and offline learning · 模仿与离线学习

[Policies · 策略](../tianshou/policy/imitation.py) · [GAIL](../tianshou/policy/pg.py) · [Examples · 示例](../examples/offline.py) · [Tests · 验收](en/algorithms.md#imitation-and-offline-learning)

| Method · 算法 | Source and update · 依据与更新 |
| --- | --- |
| BC | [Supervised imitation, §2](https://arxiv.org/pdf/1606.03476#page=2). Discrete negative log likelihood gives cross entropy over legal actions. For actions with independent Gaussian errors of the same fixed variance, negative log likelihood is squared error up to a constant and a positive scale. v3 averages over coordinates. 离散动作拟合示范动作的概率。连续动作按各维误差独立、同方差的假设取均方误差。 |
| GAIL | [Alg. 1, Eqs. 16–18](https://arxiv.org/pdf/1606.03476#page=7) · [Lemma A.1](https://arxiv.org/pdf/1606.03476#page=12). Fit the discriminator, then form a reward for the policy step. The example uses TRPO. PPO is an optional substitution. 先训练判别器，再用新分数生成奖励。示例用 TRPO 更新策略，换 PPO 属于变体。 |
| TD3+BC | [§5, Eqs. 3–5](https://proceedings.neurips.cc/paper/2021/file/a8166da05c5a094f7dc03724b41886e5-Paper.pdf#page=6) · [authors](https://github.com/sfujim/TD3_BC/blob/8791ad7d7656cb8396f1b3ac8c37f170b2a2dd5f/TD3_BC.py#L136-L143). Minimize `MSE(π(s),a)−α mean Q₁(s,π(s))/sg(mean abs(Q₁(s,a)))`. The paper uses data actions in the denominator. The code uses actor actions. v3 follows the paper, estimates the mean on the minibatch and floors it at `1e−6`. 分母使用示范动作，停止梯度。示例按数据集计算 `(s−μ)/(σ+1e−3)`，部署时沿用同一组统计量。 |
| BCQ | [Supplement, Eqs. 26–31](https://arxiv.org/pdf/1812.02900#page=22) · [VAE](https://github.com/sfujim/BCQ/blob/4876f7e5afa9eb2981feec5daf67202514477518/continuous_BCQ/BCQ.py#L77-L95) · [update](https://github.com/sfujim/BCQ/blob/4876f7e5afa9eb2981feec5daf67202514477518/continuous_BCQ/BCQ.py#L120-L181). Fit the VAE first. Minimize coordinate MSE plus `KL/(2J)` for J latent coordinates. Clamp the posterior log standard deviation to `[−4,15]` as in the code. Clip prior samples to ±0.5. Bound each action perturbation by φ. Over candidates maximize `λ min Q′+(1−λ)max Q′`. Fit both critics with MSE, then improve the perturbation using Q₁. 先训练 VAE。按作者代码将后验的对数标准差限制在 `[−4,15]`，按论文将 KL 除以潜变量维数的两倍。目标取候选中的最大混合估值，决策用在线 Q₁。循环 decoder 的记忆只随观测推进，潜变量只影响输出，这是 v3 的扩展。 |
| Discrete BCQ | [Eqs. 17–19, Alg. 1](https://arxiv.org/pdf/1910.01708#page=6) · [authors](https://github.com/sfujim/BCQ/blob/4876f7e5afa9eb2981feec5daf67202514477518/discrete_BCQ/discrete_BCQ.py#L114-L148). Keep legal actions with `log p(a)−max log p > log τ`. Use the current imitator for TD selection, fit Q with Huber, fit the imitator by likelihood, then synchronize. The authors use a joint loss with a logits penalty. v3 follows the sequential steps and makes that penalty optional. 两次更新后再同步，这在共用编码器时很重要。严格阈值只用于区间内部。τ=0 允许全部合法动作，τ=1 保留概率最大的动作，包括并列项。 |
| Discrete CRR | [§3, Alg. 1, Table 1](https://arxiv.org/pdf/2006.15134#page=4) · [D4PG, App. B](https://arxiv.org/pdf/1804.08617#page=12) · [Acme losses](https://github.com/google-deepmind/acme/blob/59d9a6769d9b082c636186e14fa27a557eca0703/acme/agents/jax/crr/learning.py#L96-L137) · [cap](https://arxiv.org/pdf/2006.15134#page=7) · [support](https://arxiv.org/pdf/2006.15134#page=16). Minimize `−sg(f(A))log π(a∣s)` with `A=Q(s,a)−Σᵦπ(b∣s)Q(s,b)`. Choose `1[A>0]` or `min(exp(A/β),20)`. Compute the weight before the critic step. 两个目标网络按周期同步。示例用论文的分类分布 critic，另支持标量 critic。指数上限可调，权重恒为 1 时退化为模仿学习。 |
| Continuous CQL | [Eq. 4](https://proceedings.neurips.cc/paper_files/paper/2020/file/0d2b2061826a5df3221116a5085a6052-Paper.pdf#page=4) · [Alg. 1](https://proceedings.neurips.cc/paper_files/paper/2020/file/0d2b2061826a5df3221116a5085a6052-Paper.pdf#page=6) · [App. F, Eq. 28](https://proceedings.neurips.cc/paper_files/paper/2020/file/0d2b2061826a5df3221116a5085a6052-Supplemental.pdf#page=16) · [author settings](https://github.com/aviralkumar2907/CQL/blob/d67dbe9cf5d2b96e3b462b6146f249b3d6569796/d4rl/examples/cql_mujoco_new.py#L154-L174). Use a hard TD backup by default. For each critic, add the conservative penalty below to half MSE. The actor is entropy regularized. 默认末值不加熵，actor 仍用熵正则。可显式启用 `soft_backup`。 |
| Discrete CQL | [CQL(H) Eq. 4](https://proceedings.neurips.cc/paper_files/paper/2020/file/0d2b2061826a5df3221116a5085a6052-Paper.pdf#page=4) · [Atari implementation](https://github.com/aviralkumar2907/CQL/blob/d67dbe9cf5d2b96e3b462b6146f249b3d6569796/atari/batch_rl/multi_head/quantile_agent.py#L138-L243). Use the target network for both selection and quantiles. For mean quantile values q, `log Σexp(q)−q(a)=CE(q,a)` over legal actions. Add this after importance weighting the QR loss. 默认用目标网络选动作、估值。只对回归项加 PER 权重，保守项按行取普通均值。 |

**GAIL reward.** Let `σ(f)` be the probability of expert data. This reverses the paper’s label. The discriminator loss is `Eexpert softplus(−f)+Eπ softplus(f)`. Negating the paper’s cost gives `−log(1−σ(f))=softplus(f)`. For the causal entropy bonus add `−λ sg(log πold(a∣s))` to the reward before computing returns. At the behavior parameters, the direct derivative integrates to zero because `Eπ ∇ log π = ∇∫π = 0`.

**GAIL 奖励。** 判别器正类是专家，标签方向与论文相反。对上一式取回报再算策略梯度，包含未来动作的熵。选择 TRPO 和单次策略更新可按算法 1 训练。若打开 GAIL 的熵奖励，底层 PPO 的 `ent_coef` 设为 0 可避免重复加熵。

**CRR target.** On a shared support, the law of total probability gives `pⱼ=Σₐπ′(a∣s′)p′ⱼ(s′,a)`. Project this distribution with the C51 operator. In the scalar version use `Σₐπ′(a∣s′)Q′(s′,a)`. Taking the smallest of several scalar critics per action is a v3 extension. Evaluation uses the actor’s mode. The paper’s optional critic-weighted resampling at deployment is outside this variant.

**CRR 目标。** 用全概率公式得到目标策略下的回报分布，再做 C51 投影。标量版本只取期望值，多个标量 critic 时逐动作取最小值是 v3 的选择。评估取 actor 概率最高的动作，未采用论文里可选的按 Q 值重采样。

**Continuous CQL integral.** Let `aᵢ∼pᵢ` with positive density almost everywhere in the normalized action box. Use N draws from the current policy and N uniform draws. For temperature T, the gap `T log ∫exp(Q(a)/T) da − Q(data)` is estimated as

$$
g=T\log\left[\frac1{2N}\sum_{i=1}^{2N}
       \frac{\exp((Q(a_i)-Q(\mathrm{data}))/T)}{p_i(a_i)}\right].
$$

The expectation of each term is `exp(−Q(data)/T) ∫exp(Q(a)/T) da`. The log introduces finite-sample bias. At T=1 this uses the two proposals in Appendix F. The [author code](https://github.com/aviralkumar2907/CQL/blob/d67dbe9cf5d2b96e3b462b6146f249b3d6569796/d4rl/rlkit/torch/sac/cql.py#L229-L286) also draws from the successor policy, scales the density correction by `1/T` and omits the divisor. For K draws, omitting `1/K` shifts g by `T log K`. That constant changes a learned multiplier’s gradient.

**连续 CQL 的积分。** 附录 F 在 T=1 时对两种分布做重要性采样。推广到任意 T，上式的对数权重为 `Q/T−log p`。取对数后，有限样本估计仍有偏。作者代码还从下一状态的策略抽样，对密度项也除以 T，并求和。v3 按积分公式取均值。整组候选重复一次，差值不变。

**CQL multiplier.** Eq. 28 of the conference supplement ([Eq. 30 on arXiv](https://arxiv.org/pdf/2006.04779#page=29)) uses unit weight. With the optional weight c from the authors’ code, gap g, budget b and multiplier `eᶻ`, add `eᶻ(cg−b)` per critic. Maximize over z and project it onto the configured bounds. Averaging over critics and rows gives the descent gradient `−eᶻ mean[w(cg−b)]`. Use the same sampling weights on both terms. The actor temperature and the conservative multiplier have independent optimizers.

**CQL 乘子。** 会议附录的式 28 对应 arXiv 的式 30，其中 c=1。可调的 c 沿用作者代码。预算和差值对应同一个状态分布，都乘以采样权重 w。critic 和对偶目标共用本轮更新前的乘子，后者更新后限制在配置范围内。策略温度单独优化。关闭保守项并启用软目标时，固定 α 的连续 CQL 退化为 SAC。

**Discrete CQL sampling.** The [Atari code](https://github.com/aviralkumar2907/CQL/blob/d67dbe9cf5d2b96e3b462b6146f249b3d6569796/atari/batch_rl/multi_head/quantile_agent.py#L192-L234) uses a square root of the raw QR loss plus an offset as priority and normalizes weights within the sample. v3 writes the raw loss and leaves the exponent, offset and global weight normalization to the replay buffer.

**离散 CQL 抽样。** 原实现对优先级开平方，在小批次内归一化。v3 的回放池统一处理指数、偏移量和全池归一化。设 `alpha=0.5` 可得到平方根指数，完整抽样配方仍有差别。
