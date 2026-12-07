# Sheet 4 · Side 7 (正面)｜神经金融预测 · 训练工程 · 学习率/早停 · Kaiming初始化与BatchNorm

> **配色图例**：黑色=基础概念/通俗解释 ｜ **加粗**=核心术语与英文词 ｜ <b style="color:#0052CC">蓝色=公式 / 手算步骤 / 代码</b> ｜ <b style="color:#C81E1E">红色=高频考点 / 易错坑 / 避雷</b>

## 1. 金融预测目标、输出层与损失函数匹配 (L7)
- **核心设计原则**：神经网络的隐藏层骨架可以完全复用，但**输出激活函数 (Output Activation) 与损失函数 (Training Loss) 必须严格匹配预测目标 `y` 的数学值域**！

| 金融预测任务 | 目标值域 | 输出头激活 | 训练损失 Loss | 评估指标 |
|---|---|---|---|---|
| 涨跌概率 / 欺诈 (Binary) | `y ∈ {0, 1}` | **Sigmoid** `σ(z) ∈ (0,1)` | **Binary Cross-Entropy (Log Loss)** | Precision / Recall / F1 / Log Loss |
| 未来5日有符号收益 (Signed Return) | `y ∈ (−∞, +∞)` | **Linear (无激活)** `ŷ = z` | **MSE** `(1/n)∑(ŷ−y)^2` | RMSE / MAE (百分点 pp) |
| 未来5日波动率 (Future Volatility RMS) | `v > 0` (严格正数) | **Softplus** <span style="color:#0052CC">v̂ = ln(1 + e<sup>z</sup>)</span> | **MSE** `(1/n)∑(v̂−v)^2` | RMSE (日收益百分点 pp) |

- **为什么预测波动率用 Softplus 而不用 ReLU 或 Linear？**
  - Linear 可能吐出荒谬的**负波动率**；ReLU 在 `z < 0` 处输出恒为 0 且导数为 0（无法回传梯度修正）；**Softplus `ln(1+e^z)` 永远严格 > 0，光滑可微且导数 `σ(z)` 永不为 0**！
- **Training-Only 序列标准化 (L7 Slide 9)**：<span style="color:#0052CC">x̃<sub>j</sub> = (x<sub>j</sub> − μ<sub>train</sub>) / σ<sub>train</sub></span>。L7 中仅用 2017–22 训练集算出日收益标量均值 `0.041` 与标准差 `1.285`，对20日窗口中**每一个时间步都套用这同一对常数**，并在2023验证与2024–25测试冻结不变！
- **重要评估陷阱：跨时期难度不同 (Calendar Period Difficulty, L7 Slide 22 必考!)**：
  - L7 常数基准 RMSE：训练期 2017–22(含2020疫情与2022熊市)为 `0.841`；验证期 2023(平静低波动)仅 **`0.326`**；测试期 2024–25为 `0.607`。
  - <b style="color:#C81E1E">英文高频简答：A lower validation RMSE than training RMSE does NOT mean no overfitting — the validation period may simply be easier / calmer! Always compare models against baselines on identical origins within the SAME period.</b>

## 2. 优化器、学习率诊断与 LR Range Test (L7)
- **Plain SGD vs Adam**：
  - **SGD**：<span style="color:#0052CC">θ ← θ − η ∇L<sub>B</sub>(θ)</span>，对所有参数一视同仁用同一个步长 `η`，易受特征/梯度尺度影响。
  - **Adam (Adaptive Moment Estimation)**：维护梯度的一阶指数滑动平均(**Momentum 动量**)与二阶平方平均(**自适应缩放**)，为每个参数自动调节有效步长，收敛快且稳（L7主实验：**Adam, lr=0.01, batch_size=64**）。<b style="color:#C81E1E">注意：即使 Adam 能自适应缩放，全局学习率 `lr` 仍必须认真选！</b>
- **学习率 `η` 三种典型表现 (L7 Slide 11 读图题必考!)**：
  - **过小 (Too small, 如 SGD `1e-5`)**：损失曲线几乎是平的，在有限步数内纹丝不动（欠拟合）；
  - **适中 (Well-chosen, 如 SGD `0.03`)**：损失平滑快速下降至低谷；
  - **过大 (Too large, 如 SGD `1.0`)**：每步跨过谷底，损失剧烈锯齿震荡甚至发散爆炸 (`NaN`)！
- **Learning-Rate Range Test (学习率范围测试, L7 Slide 13–14)**：
  1. 在一次短试跑（如 1,000 次 mini-batch 更新）里，把学习率从极小(`10^-5`)按指数一路增大到很大(`10`)，画出 `Training Loss vs log10(lr)`；
  2. 找到损失**快速下降并贴近谷底**的区域（如 SGD 选 `~0.1`，Adam 选 `~0.01`）；
  3. <b style="color:#C81E1E">关键步骤：试跑结束后必须重置模型权重与优化器状态 (Restart weights & optimizer)，固定选出的学习率从头正式训练，并在 Validation 上比较！</b>

## 3. 早停 (Early Stopping)、正则化与多种子评估 (L7)
- **Early Stopping (早停机制) 完整 4 步流程 (必考!)**：
  - **通俗理解**：训练太久模型会开始背诵训练噪声，表现为“Train loss 继续跌，但 Val loss 触底反弹”。早停就像在验证集最低点拍照存档，连续多轮没破纪录就刹车并**倒带恢复最佳照片**！
  1. 每跑完 1 个 Epoch，切 `model.eval()` + `with torch.no_grad():` 算 Validation loss；
  2. 只要 Val loss **严格创历史新低**，立刻用 `deepcopy(model.state_dict())` 独立深拷贝保存当前最佳权重；
  3. 若连续 **Patience** 个 Epoch（如 `20` 轮）没有新低，提前停止（或达到最大上限 `max_epochs = 160`）；
  4. **测试前必须 `model.load_state_dict(best_weights)` 恢复最佳验证 Checkpoint！** <b style="color:#C81E1E">绝对不能拿停下来那一刻(过拟合的最后Epoch)的权重去做测试！</b>
  - L7 实证 (Seed 11)：Epoch 1 val RMSE=0.3390 → **Epoch 8 创最优 0.3084** → 连续20轮无改善，Epoch 28 停止 → **恢复 Epoch 8**。
- **神经网络四大正则化 (Regularization)**：
  1. **控制容量**：减少隐藏单元/层数（L7比较 8单元 25参 vs 64,64单元 4,353参，验证偏爱后者正则版 0.2802）；
  2. **L2 权重衰减 (Weight Decay)**：<b style="color:#0052CC">L = MSE(v̂, v) + λ ∑ W<sub>ij</sub><sup>2</sup></b>（<b style="color:#C81E1E">仅惩罚权重矩阵 W，不对偏置 b 加 L2 惩罚！</b> L7 比较 `λ=0` vs `0.001`）；
  3. **Early Stopping**：隐式限制有效优化步数；
  4. **Dropout**：训练时随机按概率置零部分隐藏单元迫使网络不依赖单个神经元，评估时自动关闭。
- **随机种子波动 (Random Seeds, L7 Slide 21)**：因损失非凸、随机初始化与小批打乱，同一超参换5个种子最优 Epoch 可从 1 到 15、Val RMSE 从 0.2733 到 0.3096。**正确做法**：报告多种子均值与范围；<b style="color:#C81E1E">严禁在 Test 集上挑运气最好的那个种子(Test Seed Leakage)！</b>

## 4. 深层网络退化、Kaiming 初始化与 BatchNorm (L7 重难点!)
- **反直觉现象 (L7 Slide 23–25)**：把无 BatchNorm 的默认初始化 MLP 加深到 **8层×宽度8**，最低**训练**RMSE 竟恶化到 `0.8078`（4/5个种子完全停滞，预测变成一条常数直线）！这不是过拟合，而是**优化失败 (Optimization Failure)**！
- **根因诊断**：① 前向信号方差逐层指数衰减；② 大量神经元落入 ReLU 负半轴恒输出 0（**Inactive / Dying ReLU**）或所有样本输出恒定常数 → 梯度死寂，深层网络学不到输入变化！
- **Xavier vs Kaiming (He) 初始化原理 (He et al. 2015, 必背!)**：
  - **为什么 Xavier 在深层 ReLU 网络会失效？** ReLU 把负半轴全部砍成 0，导致激活均值变正且**把输出均方值/方差减半 (Halves variance)**！
  - 用 **Xavier** (`Var(W) = 1/n_in`, 原为线性/tanh设计)：每过一层 ReLU 方差乘 `0.5`，逐层按 **`1 → 0.5 → 0.25 → 0.5^(L-1)`** 指数坍塌，30层网络彻底停滞！
  - 用 **Kaiming (He)** (`Var(W) = 2/n_in`, 专为 ReLU 设计)：多乘的 **因子 2** 恰好抵消 ReLU 的方差减半，使前向方差逐层稳稳保持 **`1 → 1 → 1`**！
- **Batch Normalization (批归一化, BatchNorm, Ioffe & Szegedy 2015)**：
  - **插入顺序**：<b style="color:#0052CC">x → Linear → BatchNorm → ReLU → Linear → BatchNorm → ReLU → …</b>（输入标准化只管原始特征 `x`，BatchNorm 专门把**每一层隐藏线性输出 `z`** 重新拉回稳定分布！）。
  - **公式**：<b style="color:#0052CC">u = γ · (z − μ) / √(σ<sup>2</sup> + ε) + β</b>（`γ, β` 为可学习缩放与平移参数，让网络自己决定最佳分布尺度，不丧失表达力；`ε` 防除零）。
  - <b style="color:#C81E1E">Train vs Eval 必考区别</b>：
    - **训练阶段 (`model.train()`)**：用**当前 mini-batch** 的均值 `μ_B` 和方差 `σ_B^2` 归一化，同时更新全局指数滑动平均 (**Running Mean / Running Variance**)；
    - **验证/测试阶段 (`model.eval()`)**：**改用冻结的 Running Mean / Running Variance**（不依赖测试批大小，哪怕每次只预测1条股票数据也能给出确定性结果！）。
  - **效果与警示**：加 BN 后 8×8 深层 MLP 立刻恢复正常训练(Train RMSE 0.6788)，但**验证最优的深层 BN MLP (8×64, test 0.565) 仍略逊于简单的 Random Forest (0.545)**——模型更深更复杂绝不自动等于测试误差更低！

### 训练异常速查诊断表 (基础薄弱急救卡)
| 观察现象 | 最可能根因 | 正确处理措施 |
|---|---|---|
| Train loss 剧烈震荡甚至 `NaN` | **学习率过大** 或 **RNN 梯度爆炸** | LR Range Test 降学习率；加梯度裁剪 `clip_grad_norm_` |
| Train loss 几乎不降 / 卡在均值基准 | **学习率过小** 或 **深层方差坍塌 / 死亡 ReLU** | 调大学习率 / 换 Adam；改 **Kaiming 初始化** 或加 **BatchNorm** |
| Train loss 持续降，Val loss 反弹 | **过拟合 (Overfitting)** | **Early Stopping**、加大 L2 `λ`、减小深度/宽度、Dropout |

## 5. L7 超参数总表、英文必背词库与简答模板 (Side 7 Exam Pack)
| 类别 (Category) | 关键超参数 (Hyperparameters) | L7 教学默认设置 |
|---|---|---|
| **Inputs** | 特征、窗口长、缩放 | 最新1天或20日收益；Training-only标准化 |
| **Architecture** | 网络族、深度、宽度 | MLP(8或64,64)；RNN/LSTM(8–64) |
| **Activations/Loss** | 隐藏/输出激活、损失 | ReLU/tanh、Softplus、MSE |
| **Optimization** | 优化器、学习率、批大小 | Adam, `lr=0.01`, `batch_size=64` |
| **Regularization** | L2、Dropout、梯度裁剪 | `λ∈{0,0.001}`(不含bias)、`clip≤1.0` |
| **Duration** | 最大轮数、耐心值 | Cap=160, Patience=20, 存最优Val权重 |

| 英文考点词 (L7 Session 1) | 中文含义与考点提示 |
|---|---|
| **Softplus output head** | `ln(1+e^z)`，保证波动率严格>0且导数≠0 |
| **LR range test** | 学习率指数扫描测试(选谷底后**重启重训**) |
| **Early stopping / Patience** | 早停 / 容忍无改进轮数(测试前**恢复最优**) |
| **Checkpoint restoration** | `load_state_dict(best_w)` 恢复最佳验证权重 |
| **Kaiming (He) vs Xavier init** | ReLU专用初始化(`2/n_in`保方差) vs 线性/tanh |
| **BatchNorm (Running stats)** | 隐藏层批归一化(训练用批统计、评估用滑动统计) |
| **Seed variation** | 随机种子波动(报告均值与范围，**禁Test挑种**) |

- **英文答题模板① (为什么 Kaiming 初始化对深层 ReLU 关键)**: `ReLU zeroes out negative pre-activations, halving signal variance at each layer. Xavier initialization causes variance to decay exponentially (1 → 0.5 → 0.25) and stalls deep networks; Kaiming scales weight variance by 2/n_in to preserve signal scale across depth.`
- **英文答题模板② (BatchNorm 训练与测试的区别)**: `During training (model.train()), BatchNorm normalizes using the current mini-batch mean and variance and updates running statistics. During evaluation (model.eval()), it uses the frozen running mean and variance so predictions are deterministic and independent of batch size.`
- **英文答题模板③ (Early Stopping 为何防过拟合)**: `Early stopping monitors validation loss each epoch, deep-copies the weights at every strict improvement, halts training after patience epochs without improvement, and restores the best validation checkpoint before testing.`
## 小白急救包 G｜训练工程：损失下降不等于模型可用 (L7)
- **目标-输出-损失三匹配**：涨跌方向→Sigmoid+BCE；收益回归→线性+MSE；波动>0→Softplus+MSE。配错会训不动或语义错。
- **SGD vs Adam**：SGD(+momentum)泛化有时更好但调参难；Adam 自适应学习率，收敛快、金融小数据常用。仍要配合 LR 扫描。
- **LR Range Test 读图**：loss 随 log(LR) 先降后炸；选下降最快且未爆炸的区间。太小=蜗牛；太大=NaN/发散。
- **早停流程**：监控 Val loss；若干 epoch 不提升→停；回滚到最佳权重。<b style="color:#C81E1E">早停用的是 Val，不是 Test！Test 只最终报告。</b>
- **Dropout**：训练随机掐神经元；评估时关闭(`model.eval()`)。防共适应过拟合。
- **Kaiming vs Xavier**：ReLU 系用 Kaiming/He；Tanh/Sigmoid 常用 Xavier。目的：让激活与梯度方差在层间稳定。
- **BatchNorm**：训练用 batch 统计；推理用运行均值(`eval`)。可减内部协变量偏移、允许更大 LR。与 Dropout 同用要小心顺序。
- **多种子**：换 seed 重训看方差；只报最好种子=选择偏差。
- **排错速查**：Loss=NaN→LR过大/未裁剪梯度/标签尺度怪；Train↓Val↑→过拟合→加正则/早停/减容量；两者都高→欠拟合→加容量/降正则/查特征泄露假象。

| 超参 | 初值直觉 |
|---|---|
| lr | 1e-3 (Adam) 起，配合 range test |
| batch | 32/64/128 视样本数 |
| weight decay | 1e-4 量级试 |
| patience | 5–20 epoch |
| dropout | 0.1–0.5 |

- **英文模板④ (train/eval)**: `BatchNorm and Dropout behave differently in train vs eval; forgetting model.eval() before validation contaminates metrics with training-time noise.`
## 考前默写卡 G｜训练诊断流程图
- **流程图**：开训 → 看 Train loss。若不降：查 LR/bug/标签。若 Train 降 Val 不降：过拟合→早停/Dropout/减层。若双降但 Test 差：分布漂移/泄露假象。若 NaN：降 LR、clip、查输入 Inf。
- **种子实验**：至少 3 个 seed 报均值±标准差，不报“最佳一次”。
- **BN+Dropout 顺序常见**：Conv/Linear → BN → 激活 → Dropout（以课设/框架默认为准，考试写清你采用的顺序）。
- **金融小样本提醒**：深度过大易背噪声；优先强特征+浅网+强验证。
- **英文加餐**：`learning-rate finder`；`weight decay`；`gradient clipping`；`distribution shift`；`early-stopping patience`。
- **默写句**：`A lower training loss with rising validation loss indicates overfitting; stop at the best validation checkpoint and report a sealed test score once.`
## 小白加餐 G2｜L7 训练参数速查墙
- **目标匹配墙**：方向分类→Sigmoid+BCE；收益→Linear+MSE/MAE；波动→Softplus+MSE；多类状态→Softmax+CE。
- **Adam 默认常考**：β1≈0.9, β2≈0.999, ε≈1e-8；仍要调 lr。
- **Early stopping 伪代码**：best=∞; wait=0; for epoch: train; v=val_loss; if v<best: save; wait=0; else wait+=1; if wait>=patience: break; load best.
- **正则全家桶**：L2 weight decay；Dropout；数据增强(金融慎用)；早停；减小隐藏维。
- **BatchNorm 公式**：`x̂=(x−μ)/√(σ²+ε)`；再 `γx̂+β`。Train 用 batch μσ；Eval 用 running。
- **Kaiming 一句**：ReLU 大约一半神经元激活，初始化方差按扇入修正，避免层层缩小/放大。
- **多种子报告格式**：RMSE 1.23±0.04 (n=5 seeds)。只报最好=作弊感。
- **英文 5 词**：`non-stationarity`；`overconfidence`；`checkpoint`；`running mean`；`fan-in`。
- **坑**：Test 当 Val 早停；忘记 inverse_transform；用未来标准化参数。
## 小白加餐 G3｜L7 工程题答题卡（填满训练页）
- **出题偏好**：给一张 loss-vs-lr 图让你选 lr；给 Train/Val 曲线判断早停点；给 NaN 场景找原因；给 BN train/eval 行为差异。
- **选 lr 口令**：找 loss 下降最陡且尚未发散的数量级，再略保守(如峰值的 1/10~1/3)。
- **早停点口令**：Val loss 最低的 epoch 对应 checkpoint，不是最后一轮！
- **NaN 决策树**：输入有 NaN/Inf？→清洗；LR 太大？→降；梯度爆炸？→clip；标签越界(BCE 需要概率)？→检查激活。
- **正则怎么写进答案**：`We add weight decay λ‖θ‖² and Dropout p to reduce co-adaptation; early stopping acts as implicit regularization by limiting effective training time.`
- **金融标签噪声**：涨跌标签受随机游走影响大 → 更要强验证与成本/交易视角，不能只看准确率。
- **评估指标墙**：分类：Precision/Recall/F1/Cost；回归：MAE/RMSE/MAPE；交易：净夏普/MDD。指标必须服务决策。
- **小表格默写**：

| 现象 | 可能原因 | 动作 |
|---|---|---|
| Train/Val 双高 | 欠拟合/特征弱 | 加容量或特征 |
| Train低 Val高 | 过拟合/泄露假象需排查 | 正则/早停/查泄露 |
| 震荡不收敛 | LR大/batch小 | 降LR或调batch |
| 一跑就 NaN | 爆炸/坏输入 | clip+查数据 |

- **英文词**：`co-adaptation`；`implicit regularization`；`checkpointing`；`scorecard`；`label noise`。
- **Ass/L7 一句串**：正确目标与损失 → 稳健优化与早停 → 无泄露验证 → 多种子报告 → 才能谈“神经预测有没有用”。
- **补充代码意识**：`scheduler.step()` 别忘；`torch.manual_seed`；保存 `state_dict` 不只是模型对象。
## 终章补强 G｜训练页留白歼灭（L7）
- **曲线诊断图例（文字）**：①理想：Train/Val 同降后 Val 平台；②过拟合：Train 继续降 Val 掉头；③欠拟合：双高平底；④LR过大：尖刺/发散。
- **早停与模型选择**：patience 内无提升→停；保存最佳 Val；最后用 Test 一次。
- **Dropout 直觉**：强迫冗余表征，减少“必须某神经元在场”的共适应。
- **WD vs L2**：权重衰减与 L2 罚在常见实现近似，但和 Adam 耦合细节有别；考试写“限制权重大小防过拟合”即可。
- **BN 口头定义**：层内标准化+可学习缩放平移，加速并稳训练；推理用滑动统计。
- **初始化口头定义**：让信号方差层间大致守恒。
- **金融落地**：预测波动用 Softplus；评估用 RMSE+交易/风控指标；防泄露同 L3。
- **英文段**：`Learning-rate range tests plot loss against exponentially increasing lr; choose a rate in the steep descent region before the loss explodes.`
- **补表**：

| 组件 | 训练 | 推理 |
|---|---|---|
| Dropout | 开启随机 | 关闭 |
| BN | batch 统计 | running 统计 |
| DataAug | 可选 | 关 |

---

# Sheet 4 · Side 8 (反面)｜序列预测 · RNN 展开与 BPTT · 梯度消失/爆炸 · LSTM 四门手算与实证

## 5. 金融序列窗口与架构对比 (Sequence Inputs, L7 & Tut2)
- **基本面 vs 技术面 (Tut2)**：**Fundamental Analysis (基本面)** 看宏观经济、财报、行业竞争；**Technical Analysis (技术面)** 通过历史量价数据做统计/ML预测。
- **为什么序列数据顺序重要 (Order Matters)**：传统欺诈分类假设样本独立、顺序无关(可随机划分)；但股票价格/收益率有强烈时间依赖，必须按时间顺序组织成滑动窗口 <span style="color:#0052CC">X<sub>t</sub> = (r<sub>t−19</sub>, r<sub>t−18</sub>, …, r<sub>t</sub>)</span>！
  - **防泄露时间对齐 (L7 Slide 35)**：预测起点 `2 Jan 2024 收盘后` → 输入窗口是 `4 Dec 2023 – 2 Jan 2024` 的20个已观测日收益 → 标签是未来5个交易日 `3, 4, 5, 8, 9 Jan 2024` 的波动率（到 9 Jan 收盘后才揭晓）。
- **4种模型如何处理同一段 20 日历史？**
  1. **Snapshot MLP** (shape `1`)：只看最新1天 `r_t`，扔掉历史路径；
  2. **Window Ridge / Forest** (shape `20`)：把20天当作20个并列的滞后特征列；
  3. **Window MLP** (shape `20`)：把20天直接展平(Flatten)连到全连接层，**每个日期位置有独立权重**（窗口拉长参数暴增）；
  4. **RNN / LSTM** (shape `20 × 1`)：按时间顺序一步步读入，**所有时间步共享同一套循环权重**，把历史压缩进隐藏状态 `h_t` 再输出预测！

## 6. 循环神经网络 (RNN)：公式、时间展开、手算与 BPTT (L7 必考!)
- **通俗理解**：RNN 就像边读小说边记笔记的人——每读入一天新收益 `x_s`，结合昨天的笔记 `h_{s-1}`，更新成今天的新笔记 `h_s`；读完20天后，用最后那页笔记 `h_t` 来预测未来波动率！
- **核心递归状态更新方程 (必背!)**：
  <b style="color:#0052CC">h<sub>s</sub> = tanh(U x<sub>s</sub> + W h<sub>s−1</sub> + b)</b>（通常初始化 <span style="color:#0052CC">h<sub>0</sub> = 0</span>；最后一步送输出头 `v̂_t = Softplus(V h_t + c)`）
- **RNN 按时间展开 (Unrolling Over Time)**：
  - 把折叠的循环单元按 `s = t−19 → t−18 → … → t` 展开成一条长为 `T=20` 的深层链；
  - **Weight Sharing (权重共享)**：每一步都复用**完全相同的矩阵 `U, W`** → **拉长序列窗口 `T` 只增加计算时间，不增加循环权重参数量！**
- **3步 RNN 傻瓜手算例题 (L7 Slide 39 必会!)**：
  已知标量 RNN：<span style="color:#0052CC">h<sub>s</sub> = tanh(0.5 h<sub>s−1</sub> + x<sub>s</sub>)，h<sub>0</sub> = 0</span>，输入序列 `x = (1, 0, −1)`：
  - Step 1 (`x_1 = 1`)：预激活 `0.5(0) + 1 = 1.0000` → <span style="color:#0052CC">h<sub>1</sub> = tanh(1.0) = 0.7616</span>
  - Step 2 (`x_2 = 0`)：预激活 `0.5(0.7616) + 0 = 0.3808` → <span style="color:#0052CC">h<sub>2</sub> = tanh(0.3808) = 0.3634</span>（<b style="color:#C81E1E">关键理解：第2天输入为0，但状态依然非0，这就是循环记忆!</b>）
  - Step 3 (`x_3 = −1`)：预激活 `0.5(0.3634) − 1 = −0.8183` → <span style="color:#0052CC">h<sub>3</sub> = tanh(−0.8183) = −0.6741</span>
- **随时间反向传播 (BPTT, Backpropagation Through Time)**：
  - 梯度沿展开链逆向递推：<b style="color:#0052CC">∂L/∂h<sub>s</sub> = (∂h<sub>s+1</sub>/∂h<sub>s</sub>)<sup>T</sup> (∂L/∂h<sub>s+1</sub>)</b>；
  - 共享权重 `W, U` 的总梯度 = **所有时间步贡献之和**：<span style="color:#0052CC">∂L/∂W = ∑<sub>s</sub> (∂L/∂h<sub>s</sub>)(∂h<sub>s</sub>/∂W)</span>。
- **长程依赖的两大死敌 (Vanishing vs Exploding Gradients, 必背定量例!)**：
  因为跨 `T` 步反向传播要连续相乘 `T` 个导数因子 `∏ (∂h_{k+1}/∂h_k) ∝ W^T`（且 `tanh' ≤ 1`）：
  1. **梯度消失 (Vanishing Gradients)**：若每步乘子 `< 1`，例如 <b style="color:#0052CC">0.5<sup>20</sup> ≈ 0.000001</b> → 传回20步前梯度几乎归零，**早期输入收不到任何学习信号，RNN 变成“金鱼脑”**！→ **解法：LSTM 门控记忆通道**。
  2. **梯度爆炸 (Exploding Gradients)**：若每步乘子 `> 1`，例如 <b style="color:#0052CC">1.5<sup>20</sup> ≈ 3,325</b> → 梯度暴涨导致权重剧烈飞出或 `NaN`！→ **解法：Gradient Clipping (梯度裁剪)**（如 L7 把循环层梯度范数上限裁在 `1.0`：`nn.utils.clip_grad_norm_(model.parameters(), 1.0)`）。

## 7. 长短期记忆网络 (LSTM) 四门结构、手算与原理 (L7 核心必考!)
- **通俗理解**：LSTM 在普通隐藏态 `h_s` 之外，专门修了一条贯穿时间的**“记忆高速公路”——细胞记忆态 (Cell State `c_s`)**，并配了 **3扇门 (Sigmoid ∈ (0,1), 像水龙头开关)** + **1个新信息候选生成器 (tanh ∈ (−1,1))**（内部相当于 4 个小型 MLP，所以参数量约是同宽度 RNN 的 **4 倍**！）：

| LSTM 内部组件 | 精确公式 | 值域 | 通俗作用 (一句话记住!) |
|---|---|---|---|
| **Forget Gate 遗忘门 `f_s`** | <span style="color:#0052CC">σ(W<sub>f</sub>x<sub>s</sub> + U<sub>f</sub>h<sub>s−1</sub> + b<sub>f</sub>)</span> | (0, 1) | 决定**保留多少旧记忆 `c_{s-1}`**（`1`=全保留，`0`=彻底清零，防记忆无限膨胀） |
| **Input Gate 输入门 `i_s`** | <span style="color:#0052CC">σ(W<sub>i</sub>x<sub>s</sub> + U<sub>i</sub>h<sub>s−1</sub> + b<sub>i</sub>)</span> | (0, 1) | 决定**把多少新候选内容 `g_s` 写进记忆** |
| **Candidate 候选值 `g_s`** | <span style="color:#0052CC">tanh(W<sub>g</sub>x<sub>s</sub> + U<sub>g</sub>h<sub>s−1</sub> + b<sub>g</sub>)</span> | (−1, 1) | 根据当前输入与上步隐藏态生成的**待写入新记忆内容**（也记 `c̃_s`） |
| **Output Gate 输出门 `o_s`** | <span style="color:#0052CC">σ(W<sub>o</sub>x<sub>s</sub> + U<sub>o</sub>h<sub>s−1</sub> + b<sub>o</sub>)</span> | (0, 1) | 决定**把细胞记忆 `c_s` 中的多少暴露出去作为当前隐藏状态 `h_s`** |

- **LSTM 两大核心状态更新公式 (必背!)**：
  1. **细胞记忆态 (加法高速公路!)**：<b style="color:#0052CC">c<sub>s</sub> = f<sub>s</sub> ⊙ c<sub>s−1</sub> + i<sub>s</sub> ⊙ g<sub>s</sub></b>
  2. **隐藏状态 (对外暴露输出)**：<b style="color:#0052CC">h<sub>s</sub> = o<sub>s</sub> ⊙ tanh(c<sub>s</sub>)</b>
- **为什么 LSTM 能克服梯度消失？(高频英文简答!)**：
  - 细胞态采用**加性线性递推 (Additive memory path)** `c_s = f_s ⊙ c_{s-1} + i_s ⊙ g_s`，因此梯度沿细胞态回传的局部导数是 <b style="color:#0052CC">∂c<sub>s</sub>/∂c<sub>s−1</sub> = f<sub>s</sub></b>（既不乘权重矩阵 `W`，也不反复过 `tanh'` 挤压！）。只要网络学到在重要信息上把遗忘门保持 **`f_s ≈ 1`**，梯度就能几乎无衰减地直通几十步之前的早期输入！
- **单维 LSTM 傻瓜手算例题 (L7 Slide 46–47 必会!)**：
  已知旧记忆 `c_{s-1} = 0.8`，遗忘门 `f_s = 0.9`，输入门 `i_s = 0.2`，候选值 `g_s = −0.5`，输出门 `o_s = 0.8`：
  - Step 1 算新细胞记忆：<span style="color:#0052CC">c<sub>s</sub> = 0.9×0.8 + 0.2×(−0.5) = 0.72 − 0.10 = 0.62</span>（保留 0.72，新写入 −0.10）
  - Step 2 算新隐藏状态：<span style="color:#0052CC">h<sub>s</sub> = 0.8 × tanh(0.62) ≈ 0.8 × 0.5511 ≈ 0.441</span>
  - **课堂变式练习**：若遗忘门 `f_s` 降为 **0.2** → <span style="color:#0052CC">c<sub>s</sub> = 0.2×0.8 + 0.2×(−0.5) = 0.16 − 0.10 = 0.06 ⇒ h<sub>s</sub> = 0.8 × tanh(0.06) ≈ 0.048</span>（几乎全忘了旧记忆！）。

## 8. 参数量公式、PyTorch 张量维度、残差 LSTM 与实证结论 (L7, Tut2, Ass2)
- **单层序列模型参数量精确公式 (输入维 `d`, 隐藏维 `H`, 1维回归头)**：
  - **Snapshot MLP** (`d=1, H=8`)：`(1×8+8) + (8+1) = 25`；
  - **Window MLP** (`T=20, d=1, H=8`)：`(20×8+8) + (8+1) = 177`；
  - **Vanilla RNN** (`d=1, H=8`, PyTorch双bias)：<span style="color:#0052CC">H(d + H + 2) + (H + 1) = 8(1+8+2)+9 = 97</span>（单bias为89）；
  - **LSTM** (`d=1, H=8`, 4套门+PyTorch双bias)：<b style="color:#0052CC">4H(d + H + 2) + (H + 1) = 32(1+8+2)+9 = 361</b>（与 L7 Slide 40 丝毫不差！）。
- **PyTorch `nn.LSTM(input_size=F, hidden_size=H, num_layers=L, batch_first=True)` 维度速查**：
  - 输入 `x`: <span style="color:#0052CC">(B, T, F)</span> ｜ 输出 `output`: <span style="color:#0052CC">(B, T, H)</span>（顶层所有时间步隐藏态）｜ 终态 `hn, cn`: <span style="color:#0052CC">(L, B, H)</span>；
  - 单向 LSTM 恒等式：<b style="color:#0052CC">output[:, -1, :] == hn[-1]</b>（取最后一天特征送线性层 `fc`，然后必须 `.squeeze(-1)` 从 `(B,1)` 变 `(B,)` 匹配标签 `y` 形状！）。
- **Assignment 2 残差修正 LSTM (Correction LSTM) 核心思想**：
  - 直接预测股价容易大幅偏离/滞后；改为预测**相对窗口最后一天收盘价的修正量**：<b style="color:#0052CC">ŷ<sub>t+1</sub> = x<sub>t</sub> + Linear(h<sub>t</sub>)</b>，并把 `Linear` 的权重和偏置全部**零初始化 (`nn.init.zeros_`)** → 训练第0步就精准对齐强大的 **Persistence Baseline (`ŷ_{t+1} = x_t`)**，再在此基础上微调！
  - 训练批间可 `shuffle=True`，<b style="color:#C81E1E">但绝不能打乱每个窗口内部的20天时间顺序！</b>评估时必须 `scaler.inverse_transform` 还原成真实美元单位再算 RMSE。
- **L7 神经金融预测四大实证结论 (Slide 50–56 必背!)**：
  1. 同样只给20日原始日收益，验证选出的 **LSTM(2×64, 50,497参, test 0.478) 优于 Window MLP(0.491)、RNN(0.502)、Window Forest(0.525)、Window Ridge(0.532)**；
  2. **过深反伤**：4层 LSTM 在默认初始化无 BN 下训练退化，停留在均值基准附近(`test ~0.59`)；
  3. **人工特征工程依然极强**：5个领域特征(`lag1/mom5/mom20/vol5/vol20`)的极简 Ridge(`test 0.475`) 与5万参数 LSTM(`0.478`) 打平；加入额外信息 **VIX** 后 Ridge 进一步降至 **`0.460`** 夺冠！
  4. **高频微结构场景 LSTM 统治级优势**：FI-2010 限价订单簿(40维买卖十档快照)预测中价方向，LSTM F1 达 **66.33%**，碾压 MLP(48.27%) 与 SVM(35.88%)！

## 9. 序列模型横向对比、英文必背词库与简答模板 (Side 8 Exam Pack)
| 模型家族 | 输入格式 | 时间顺序与参数共享 | 2023 Val / 24–25 Test RMSE | 适用场景 |
|---|---|---|---|---|
| **Window Ridge** | 20滞后特征 | 无共享，线性组合 | 0.296 / 0.532 | 强线性基准 |
| **Window Forest** | 20滞后特征 | 轴平行分裂 | 0.267 / 0.525 | 中小样本非线性 |
| **Window MLP (2×64)** | 展平20维 | **位置独立权重** | 0.254 / 0.491 | 固定短窗口 |
| **RNN (2×32)** | `(B, 20, 1)` | 跨步共享权重，易梯度消失 | 0.245 / 0.502 | 较短序列依赖 |
| **LSTM (2×64)** | `(B, 20, 1)` | 共享权重 + 门控细胞记忆 | **0.239 / 0.478** | 长序列 / 高频订单簿 |
| **Ridge + 人工特征(+VIX)** | 5特征(+VIX) | 领域先验压缩 | 0.241 / **0.459** | 小样本金融日频强基准 |

| 英文考点词 (L7 Session 2) | 中文含义与快速识别 |
|---|---|
| **Fundamental vs Technical analysis** | 基本面分析(财报/宏观) vs 技术面(历史量价) |
| **Unrolling over time** | 将循环单元按时间步展开成前馈链 |
| **Weight sharing** | 权重共享(拉长窗口T不增加循环参数量!) |
| **BPTT (Backprop Through Time)** | 随时间反向传播(共享权重梯度跨步相加) |
| **Vanishing / Exploding gradients** | 梯度消失(`0.5^20≈0`) / 梯度爆炸(`1.5^20≈3325`) |
| **Gradient clipping** | 梯度裁剪(限制梯度范数上限如 `≤1.0` 防爆炸) |
| **Cell state / Hidden state** | 细胞记忆态 `c_s`(长程高速路) / 隐藏态 `h_s` |
| **Forget / Input / Output gate** | 遗忘门 `f_s` / 输入门 `i_s` / 输出门 `o_s` |
| **Persistence baseline** | 持续性基准(预测明日=今日；Ass2残差起点) |

- **英文答题模板① (解释 LSTM 如何缓解梯度消失)**: `Vanilla RNNs repeatedly multiply gradients by recurrent weights and tanh derivatives across steps, causing exponential decay (e.g., 0.5^20). An LSTM introduces an additive cell-state path c_s = f_s ⊙ c_{s-1} + i_s ⊙ g_s whose local derivative ∂c_s/∂c_{s-1} = f_s allows gradients to flow across long horizons when the forget gate f_s stays near 1.`
- **英文答题模板② (RNN 权重共享的好处与参数量)**: `Because an RNN reuses the same input and recurrent weight matrices (U, W) at every time step, lengthening the sequence window increases computation steps without increasing the number of recurrent parameters.`
- **英文答题模板③ (为何 Ass2 预测修正量而非直接预测价格)**: `Stock prices follow a strong near-random walk. Predicting a correction added to the latest close (ŷ_{t+1} = x_t + Linear(h_t)) with zero-initialized output weights starts the network at the strong persistence baseline and focuses capacity on learning incremental adjustments.`
## 小白急救包 H｜RNN/LSTM：序列不是把表格拍扁 (L7/Tut2/Ass2)
- **窗口样本**：用过去 L 步特征预测未来 h 步。形状常 `(batch, L, features)`。标签对齐要 shift，防泄露。
- **MLP vs RNN**：MLP 把窗口展平，不显式共享时间权重；RNN 逐步吃入并更新隐状态 `h_t`，参数跨时间共享。
- **RNN 公式**：`h_t = tanh(W_h h_{t-1} + W_x x_t + b)`；输出 `y_t=W_y h_t+...`。BPTT=沿时间反向传播。
- **梯度消失/爆炸**：长依赖时乘很多雅可比→梯度→0或→∞。爆炸用 clip；消失靠门控(LSTM/GRU)。
- **LSTM 四门人话**：Forget=丢多少旧记忆；Input=写多少新信息；Cell=长期记忆本；Output=读出多少到 h_t。考试按题给数值逐步算 f,i,g,o,c,h。
- **参数量**：LSTM 约 `4×((d+h)h + h)`(含偏置时再加 4h)。比简单 RNN 大约×4。
- **残差/深层**：堆多层 LSTM 可加残差缓解退化；仍要早停与正则。
- **实证读法**：比 Baseline RMSE/MAE；看不同 horizon；确认 walk-forward 而非随机拆。

| 张量口诀 | |
|---|---|
| `x[:, -1, :]` | 取最后时间步隐状态 |
| `pack/pad` | 变长序列填充与打包 |
| `clip_grad_norm_` | 防爆炸 |
| `teacher forcing` | 训练喂真值下一步(推理无) |

- **英文模板③ (为何 LSTM)**: `Vanilla RNNs struggle with long-term dependencies due to vanishing gradients; LSTM gating maintains a cell state that can carry information across many steps.`
- **英文模板④ (序列泄露)**: `If the label uses future returns inside the input window or scaling is fit on the full series, forecasts look strong only because of leakage.`
## 考前默写卡 H｜LSTM 门控填空 + 维度警察
- **门控填空口令**：f 忘、i 写、g 候选、c 更新、o 读、h 输出。数值题逐步算 sigmoid/tanh，保留 3–4 位小数。
- **维度警察**：输入 `(B,L,F)`；LSTM 出 `(B,L,H)` 或 `(B,H)`；Linear 期望最后一维=H。错把 `(B,F,L)` 喂入会“能跑但义错”。
- **BPTT 提醒**：序列越长计算图越深；截断 BPTT 限长度换稳定。
- **Ass2/Tut2 对照**：窗口构造→标准化(仅 train)→MLP/RNN/LSTM 比 RMSE→残差/深层可选→walk-forward 报告。
- **英文加餐**：`sequence length`；`hidden state`；`cell state`；`truncated BPTT`；`teacher forcing`。
- **默写句**：`LSTM cell state acts as a highway for long-term memory; gates learn what to forget, write, and read so gradients can flow across many timesteps.`
## 小白加餐 H2｜RNN 展开示意 + LSTM 数值微例
- **展开示意**：x1→h1→x2→h2→x3→h3→y。参数 W 共享；损失可在最后一步或每步累计。
- **梯度路径**：∂L/∂W 含经 h3←h2←h1 的乘积链 → 长序列易消失/爆炸。
- **LSTM 微例（概念）**：若 forget≈1 且 input≈0 → 细胞状态几乎原样传递（长期记忆）；若 forget≈0 → 清空旧记忆。
- **GRU 对比一句**：合并门控、无独立 cell，参数更少，常差不多强。
- **窗口泄露微例**：用 t..t+L−1 预测 t+L−1 当日收益=泄露；应预测 t+L 或更远，且特征止于 t+L−1 可知信息。
- **维度口算**：B=32,L=20,F=8,H=16 → LSTM出(32,20,16)；取最后 (32,16)→Linear到(32,1)。
- **英文模板**：`Shared weights across time let RNNs generalize patterns regardless of absolute position in the window, unlike a naive flattened MLP.`
- **Ass2 得分点**：正确窗口、无泄露缩放、公平 Baseline、多模型表、残差分析。
## 终章补强 H｜序列页留白歼灭（RNN/LSTM）
- **RNN 手算骨架**：给定 x1,x2 与 W_h,W_x,b，逐步算 h1,h2；再算 y。反传至少写 ∂L/∂h2 与经 W_h 传回 h1 的路径。
- **LSTM 门控取值直觉表**：f≈1 保持记忆；f≈0 清空；i≈1 写入强；o≈1 对外可读。
- **爆炸处理**：`clip_grad_norm_`；降 LR；短序列；LayerNorm/残差。
- **消失处理**：换 LSTM/GRU；残差；谨慎激活。
- **MLP vs RNN vs LSTM 答辩**：MLP 无时间共享；RNN 有共享但长依赖弱；LSTM 门控长依赖更强、参数更多。
- **窗口构造伪代码**：for t in range(L, N-h): X=series[t-L:t]; y=target[t+h-1]。
- **英文段**：`BPTT unfolds the recurrent net into a deep feedforward graph across time; gradient products along that path cause vanishing or exploding signals.`
- **Ass2 检查表**：形状对、无泄露、Baseline、多模型、图与表、局限讨论。
## 终章补强 H2｜序列页栏底再填
- **维度警察加餐**：Linear 前必须把 `(B,L,H)` 变成 `(B,H)` 或展平；错维是最常见 runtime error。
- **残差直觉**：`y = F(x)+x` 让优化走“改动量”，深层更稳。
- **英文**：`sequence packing`；`masking`；`stateful rnn`（考试少见，知道即可）。
- **小白**：RNN 像写日记连续更新心情；LSTM 多了“长期账本”细胞态。
