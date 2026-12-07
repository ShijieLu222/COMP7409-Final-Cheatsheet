# Sheet 5 · Side 9 (正面)｜强化学习理论 · MDP/Bellman · Model-Based & Model-Free 算法全套

> **配色图例**：黑色=基础概念/通俗解释 ｜ **加粗**=核心术语与英文词 ｜ <b style="color:#0052CC">蓝色=公式 / 手算步骤 / 代码</b> ｜ <b style="color:#C81E1E">红色=高频考点 / 易错坑 / 避雷</b>

## 1. RL 核心概念与 MDP 马尔可夫决策过程 (RL Model, 考纲必背!)
- **通俗理解**：强化学习 (Reinforcement Learning) 就像训小狗或打游戏——没有老师直接告诉你每一步的“标准答案”，智能体 (**Agent**) 观察环境 (**Environment**) 的当前状态 (**State `s_t`**)，做出动作 (**Action `a_t`**)，环境吐出一个即时得分 (**Reward `r_{t+1}`**) 并跳到新状态 **`s_{t+1}`**，智能体的目标是通过长期试错学出一套最优决策规则 (**Policy `π`**) 最大化**长期累计折扣回报**！
- **MDP 五元组 (Markov Decision Process)**：<b style="color:#0052CC">(S, A, P, R, γ)</b>
  - `S` 状态空间、`A` 动作空间；
  - **状态转移概率 (Transition Probability)**：<span style="color:#0052CC">P(s'|s,a) = P(S<sub>t+1</sub>=s' | S<sub>t</sub>=s, A<sub>t</sub>=a)</span>；
  - **即时奖励函数 (Reward Function)**：<span style="color:#0052CC">R(s,a,s') = E[R<sub>t+1</sub> | S<sub>t</sub>=s, A<sub>t</sub>=a, S<sub>t+1</sub>=s']</span>（或简写 `R(s,a)`）；
  - **折扣因子 (Discount Factor)**：`γ ∈ [0, 1]`。
- **马尔可夫性质 (Markov Property, 必背英文定义!)**：未来状态与奖励只取决于**当前状态与动作**，与更早的历史无关（即“当前状态已浓缩了决策所需的全部历史信息”）：
  <b style="color:#0052CC">P(S<sub>t+1</sub>, R<sub>t+1</sub> | S<sub>t</sub>, A<sub>t</sub>, S<sub>t−1</sub>, A<sub>t−1</sub>, …) = P(S<sub>t+1</sub>, R<sub>t+1</sub> | S<sub>t</sub>, A<sub>t</sub>)</b>
  - <b style="color:#C81E1E">交易考点：若交易成本依赖上一步仓位 `p_t`、或清仓依赖剩余时间 `T−t`，却没把它们放进 `s_t`，就破坏了马尔可夫性质！</b>
- **策略 (Policy `π`)**：确定性 <span style="color:#0052CC">a = π(s)</span>；随机性 <span style="color:#0052CC">π(a|s) = P(A<sub>t</sub>=a | S<sub>t</sub>=s)</span>（`∑_a π(a|s) = 1`）。
- **折扣回报 (Discounted Return `G_t`)**：从时刻 `t` 开始往后所有未来奖励的折现总和：
  <b style="color:#0052CC">G<sub>t</sub> = R<sub>t+1</sub> + γ R<sub>t+2</sub> + γ<sup>2</sup> R<sub>t+3</sub> + ⋯ = ∑<sub>k=0</sub><sup>∞</sup> γ<sup>k</sup> R<sub>t+k+1</sub> = R<sub>t+1</sub> + γ G<sub>t+1</sub></b>
  - **`γ` 的直观作用**：`γ = 0` 极度短视(只看下一秒即时奖励)；`γ → 1` 极有远见(重视长远回报)；无限期任务中 `γ < 1` 保证级数收敛，并反映资金时间价值与未来不确定性。
- **两大价值函数 (State Value & Action Value)**：
  - **状态价值** <b style="color:#0052CC">V<sup>π</sup>(s) = E<sub>π</sub>[G<sub>t</sub> | S<sub>t</sub>=s]</b>：站在状态 `s`，以后一直按策略 `π` 走，平均总共能拿多少分？
  - **动作价值** <b style="color:#0052CC">Q<sup>π</sup>(s,a) = E<sub>π</sub>[G<sub>t</sub> | S<sub>t</sub>=s, A<sub>t</sub>=a]</b>：站在 `s`，**先强行做动作 `a`**，之后再按 `π` 走，平均总共能拿多少分？
  - **互相转化**：<span style="color:#0052CC">V<sup>π</sup>(s) = ∑<sub>a</sub> π(a|s) Q<sup>π</sup>(s,a)</span>；最优价值 <span style="color:#0052CC">V<sup>*</sup>(s) = max<sub>a</sub> Q<sup>*</sup>(s,a)</span>；最优确定策略 <span style="color:#0052CC">π<sup>*</sup>(s) = argmax<sub>a</sub> Q<sup>*</sup>(s,a)</span>。

### 贝尔曼方程四条核心公式 (Bellman Equations 必背!)
直觉：“今天的价值 = 下一秒马上赚到的即时奖励 + `γ ×` 明天所处新状态的未来期望价值”。
1. **Bellman 期望方程 (Expectation, 评估固定策略 `π`)**：
   - <b style="color:#0052CC">V<sup>π</sup>(s) = ∑<sub>a</sub> π(a|s) ∑<sub>s'</sub> P(s'|s,a) [ R(s,a,s') + γ V<sup>π</sup>(s') ]</b>
   - <b style="color:#0052CC">Q<sup>π</sup>(s,a) = ∑<sub>s'</sub> P(s'|s,a) [ R(s,a,s') + γ ∑<sub>a'</sub> π(a'|s') Q<sup>π</sup>(s',a') ]</b>
2. **Bellman 最优方程 (Optimality, 找最优价值 `V*, Q*`, 用 `max` 替代 `∑π`)**：
   - <b style="color:#0052CC">V<sup>*</sup>(s) = max<sub>a</sub> ∑<sub>s'</sub> P(s'|s,a) [ R(s,a,s') + γ V<sup>*</sup>(s') ]</b>
   - <b style="color:#0052CC">Q<sup>*</sup>(s,a) = ∑<sub>s'</sub> P(s'|s,a) [ R(s,a,s') + γ max<sub>a'</sub> Q<sup>*</sup>(s',a') ]</b>

### 学习率、探索策略与终止态处理 (高频细节必考!)
- **学习率 `α ∈ (0,1]`**：新经验覆盖旧估计的步长；太大震荡、太小龟速。
- **探索 vs 利用 (Exploration vs Exploitation)**：只选当前看起来最好的动作(**Exploitation**)可能错失隐藏大奖；一直瞎试(**Exploration**)又会持续亏钱。标准折中为 **ε-greedy**：以概率 `ε` 随机选动作探索，以概率 `1−ε` 选 `argmax_a Q(s,a)` 利用；通常随训练轮数做 **ε-decay 衰减**（如 `max(0.03, 0.6*exp(-ep/450))`）。
- **终止态处理 (Terminal-State Handling, 必考!)**：
  - 真实终止态 **`terminated = True`**（如 CartPole 杆倒了、卖股截止期结束）：后续再无任何未来收益，**必须把自举项置 0 (Zero Bootstrap)**：
    <b style="color:#0052CC">TD Target = r + γ · (1 − 𝟙<sub>terminated</sub>) · V(s')</b>（当 `terminated=True` 时 `Target = r`！）
  - <b style="color:#C81E1E">Terminated vs Truncated 区别 (Gymnasium 必考!)</b>：`terminated` 是任务自然结束/失败(**绝不 bootstrap**)；`truncated` 是人为设的最大步数时间截断(如500步上限)，环境本身并未死掉(理论上仍可 bootstrap)，但主循环 `if terminated or truncated: break` 二者都会结束本回合！

## 2. Model-Based RL 算法 (已知 `P` 和 `R` 的动态规划 DP)
| 算法 | 核心更新公式与步骤 | 核心特点与收敛性 |
|---|---|---|
| **Policy Evaluation 策略评估** | 给定固定策略 `π`，不断迭代更新所有状态：<br><b style="color:#0052CC">V<sub>k+1</sub>(s) ← ∑<sub>a</sub> π(a\|s) ∑<sub>s'</sub> P(s'\|s,a)[R + γ V<sub>k</sub>(s')]</b> | 用来算 `V^π`；本质是解线性方程组，`γ<1` 压缩映射必收敛到唯一 `V^π` |
| **Policy Iteration 策略迭代** | 两步交替直到 `π` 不再变化：<br>① **Evaluation**：算当前 `π` 的 `V^π`；<br>② **Improvement (贪心改进)**：<br><b style="color:#0052CC">π'(s) ← argmax<sub>a</sub> ∑<sub>s'</sub> P(s'\|s,a)[R + γ V<sup>π</sup>(s')]</b> | 由策略改进定理保证每轮严格不降；外层通常只需**很少几步就精确收敛**，但每轮要完整评估 |
| **Value Iteration 价值迭代** | 直接把 Bellman 最优算子当更新规则：<br><b style="color:#0052CC">V<sub>k+1</sub>(s) ← max<sub>a</sub> ∑<sub>s'</sub> P(s'\|s,a)[R + γ V<sub>k</sub>(s')]</b><br>收敛后提取 <span style="color:#0052CC">π<sup>*</sup>(s)=argmax<sub>a</sub> ∑ P[R+γV<sup>*</sup>(s')]</span> | 把“1步评估+贪心改进”合二为一，**无需显式存中间策略**；每轮扫描极快，`γ<1` 必收敛到 `V*` |

- **傻瓜手算例 (Value Iteration 1步)**：设 `γ=0.9`，当前 `V_k(s_1)=4, V_k(s_2)=2, V_k(term)=0`。在状态 `s`：
  - 动作 `a_1`：确定得 `r=2` 跳到 `s_1` → <span style="color:#0052CC">Q(s, a<sub>1</sub>) = 2 + 0.9×4 = 5.6</span>；
  - 动作 `a_2`：50%得 `r=5` 进终止态 + 50%得 `r=0` 跳 `s_2` → <span style="color:#0052CC">Q(s, a<sub>2</sub>) = 0.5(5 + 0.9×0) + 0.5(0 + 0.9×2) = 2.5 + 0.9 = 3.4</span>；
  - 更新：<b style="color:#0052CC">V<sub>k+1</sub>(s) = max(5.6, 3.4) = 5.6</b>，贪心最优动作 `a_1`！

## 3. Model-Free RL 算法 (未知 `P` 和 `R`，纯靠交互采样学习!)
### (1) Tabular Q-Learning (Off-Policy TD Control 必考手算!)
- 收到一条交互样本 `(s, a, r, s', terminated)`：
  <b style="color:#0052CC">TD Target: y = r + γ(1 − 𝟙<sub>term</sub>) max<sub>a'</sub> Q(s', a')</b>
  <b style="color:#0052CC">Q(s, a) ← Q(s, a) + α [ y − Q(s, a) ]</b>（`δ = y − Q(s,a)` 叫 **TD Error 时序差分误差**）
- **为什么是 Off-Policy (异策略)?** 采样交互时用 **ε-greedy**（会随机探索），但算更新目标 `y` 时强行用 **greedy 的 `max_{a'} Q(s',a')`**！因此哪怕边探索边学，依然直接收敛到最优 `Q*`！
- **手算例**：`Q(s,a)=1.0, α=0.1, γ=0.9, r=2.0`, `s'` 非终止且 `max Q(s',a')=3.0` → <span style="color:#0052CC">y = 2.0 + 0.9×3.0 = 4.7；δ = 4.7 − 1.0 = 3.7；Q<sub>new</sub>(s,a) = 1.0 + 0.1×3.7 = 1.37</span>。
- **局限**：连续/高维状态建不了 Q 表（CartPole 只能取2个特征硬离散成 `6×12×2` 分箱表 `KBinsDiscretizer`，维度一高就遭 **Curse of Dimensionality 维度灾难**）。

### (2) Deep Q-Network (DQN, 神经网络逼近 Q<sub>θ</sub>(s,a))
- 用 MLP 输入连续状态向量 `s`，一次性输出每个离散动作的 `Q_θ(s, a)`。
- **直接用神经网络套 Q-learning 为什么会训崩？** ① 连续轨迹采样高度**时间自相关**(违背 SGD 的 i.i.d. 假设)；② 目标值 `y` 里自己用不断更新的 `θ`，形成追着自己尾巴跑的 **Moving Target (移动靶心)**！
- **DQN 两大核心稳定器 (必背英文术语!)**：
  1. **Experience Replay (经验回放池 `D`)**：把过往转移 `(s, a, r, s', term)` 存进缓冲区，训练时**随机均匀抽 mini-batch** → **打破样本时间相关性 + 重复利用历史样本提高效率**！
  2. **Target Network (独立目标网络 `θ⁻`)**：用**冻结的旧参数 `θ⁻`** 计算 TD 目标，每隔 `C` 步（如500步）才把最新 `θ` 复制给 `θ⁻` → **固定回归靶心，极大稳定训练**！
- **DQN 均方 TD 损失**：<b style="color:#0052CC">L(θ) = E<sub>(s,a,r,s')~D</sub> [ ( r + γ(1−𝟙<sub>term</sub>) max<sub>a'</sub> Q<sub>θ⁻</sub>(s',a') − Q<sub>θ</sub>(s,a) )<sup>2</sup> ]</b>

### (3) REINFORCE (蒙特卡洛策略梯度 Policy Gradient 必考!)
- **通俗理解**：不学 Q 值表，直接训练一个神经网络输出动作概率分布 `π_θ(a|s)`（如 Softmax），跑完一整局游戏后，**把整局赚了大钱的动作概率调高，亏钱的动作概率压低**！
- **目标**：最大化期望回报 `J(θ) = E_{τ~π_θ}[G_0]`。由 **Policy Gradient Theorem**：
  <b style="color:#0052CC">∇<sub>θ</sub> J(θ) = E<sub>π<sub>θ</sub></sub> [ ∑<sub>t=0</sub><sup>T−1</sup> G<sub>t</sub> ∇<sub>θ</sub> ln π<sub>θ</sub>(a<sub>t</sub> | s<sub>t</sub>) ]</b>
- **REINFORCE 更新规则 (注意是梯度上升 + 号!)**：
  <b style="color:#0052CC">θ ← θ + α · G<sub>t</sub> · ∇<sub>θ</sub> ln π<sub>θ</sub>(a<sub>t</sub> | s<sub>t</sub>)</b>（对整条轨迹各步累加/平均更新）
- **为什么乘 `∇ ln π` 有效？** 因为 `∇ ln π = (∇π)/π`：当 `G_t > 0` 沿 `+∇ ln π` 走会**直接提高该动作的概率 `π(a_t|s_t)`**；若 `G_t < 0` 则降低其概率！
- **优缺点与 Baseline 减方差**：优点是支持随机策略、自然扩展到连续动作、无需 `max_a`；缺点是 **On-policy (旧数据不能复用)**、必须等整局结束算完整 `G_t`、**梯度方差极大**！
  - **减方差妙招 (Baseline `b(s_t)`)**：用 `G_t − b(s_t)` 替代 `G_t`（常取状态价值估计 `V(s_t)`），**完全不引入偏差**（因 `E[b(s)∇ln π]=0`），但大幅降低梯度方差：<span style="color:#0052CC">θ ← θ + α (G<sub>t</sub> − b(s<sub>t</sub>)) ∇<sub>θ</sub> ln π<sub>θ</sub>(a<sub>t</sub>|s<sub>t</sub>)</span>！
- **Actor-Critic / A2C (Advantage Actor-Critic, Ass3 & RL Tut)**：Actor 学策略 `π_θ`，Critic 学价值 `V_φ(s)`，用单步 **TD Advantage (优势函数)** 代替整局 `G_t`：
  <b style="color:#0052CC">A<sub>t</sub> = r<sub>t</sub> + γ(1 − 𝟙<sub>term</sub>) V(s<sub>t+1</sub>) − V(s<sub>t</sub>)</b>
  （`A_t > 0` 表示该动作表现好于当前状态平均预期 → 提高其选择概率！解决稀疏奖励/长回合难题，方差远低于 REINFORCE！SB3 中 `DummyVecEnv` 可单进程同步封装多环境。）

## 4. RL 全部算法总对比 & 英文必背词库 (Side 9 Exam Pack)
| 算法 | 需知 P,R? | 学什么? | On/Off-Policy | 核心适用与缺点 |
|---|---|---|---|---|
| **Policy Eval** | 是 (DP) | `V^π(s)` | — | 只评估给定策略，不改进 |
| **Policy Iter** | 是 (DP) | `V^π → π*` | — | 外层迭代极少，每轮需完整评估 |
| **Value Iter** | 是 (DP) | `V* → π*` | — | 每轮扫描快，γ<1压缩映射收敛 |
| **Q-Learning** | 否 (无模型) | Q表 `Q(s,a)` | **Off-Policy** | 离散小状态，连续态需分箱(维度灾难) |
| **DQN** | 否 (无模型) | 神经网络 `Q_θ` | **Off-Policy** | 连续状态+离散动作；靠Replay+Target稳训 |
| **REINFORCE** | 否 (无模型) | 策略 `π_θ(a\|s)` | **On-Policy** | 支持连续/随机动作；等整局结束、**方差极大** |
| **A2C** | 否 (无模型) | `π_θ + V_φ` | **On-Policy** | 单步TD Advantage降方差，无需等回合结束 |

| 英文考点词 (RL) | 中文含义与考点提示 |
|---|---|
| **Markov property / MDP** | 马尔可夫性质(未来只依赖当前s,a) / 5元组 |
| **Discounted return / Value** | 折扣回报 `G_t` / 状态价值 `V` & 动作价值 `Q` |
| **Bellman expectation / optimality** | 贝尔曼期望方程(固定π) / 最优方程(`max_a`) |
| **Bootstrapping / TD error** | 自举(用下一态估计值更新当前) / TD误差 `y−Q` |
| **Off-policy vs On-policy** | 异策略(行为与目标策略不同) vs 同策略 |
| **Experience replay / Target net** | DQN 经验回放(破相关性) / 目标网络(稳靶心) |
| **Policy gradient / Baseline** | 策略梯度(梯度上升) / 减方差无偏基准 `b(s)` |
| **Terminated vs Truncated** | 真实结束(置零bootstrap!) vs 超时截断 |

- **英文答题模板① (为什么 Q-learning 是 Off-Policy)**: `Tabular Q-learning is off-policy because it collects experience using an exploratory behavior policy (e.g., ε-greedy), while updating Q(s,a) toward the greedy target r + γ max_{a'} Q(s',a'), learning Q* directly despite exploration.`
- **英文答题模板② (DQN 为何需要 Replay Buffer 和 Target Network)**: `Experience replay breaks temporal correlation between consecutive transitions and reuses data efficiently. A separate periodically updated target network θ⁻ stabilizes the TD target so the network does not chase a moving target.`
- **英文答题模板③ (Terminated vs Truncated 处理)**: `When terminated=True, the episode genuinely ended and no future rewards exist, so the bootstrap term γ V(s') must be zeroed (target = r). Truncated only marks an artificial time limit.`
## 小白急救包 I｜强化学习地图：先分清“有模型/无模型” (考纲)
- **RL 与监督差别**：监督立刻给正确标签；RL 只有奖励，且可能延迟、稀疏，还要探索。
- **MDP 五元组**：`(S,A,P,R,γ)`。Markov：下一步只依赖当前状态(所以状态要装够信息！)。
- **价值函数**：`V(s)`=从 s 出发期望回报；`Q(s,a)`=在 s 做 a 再最优走下去的期望。`γ` 越大越重视未来。
- **Bellman**：最优满足自洽方程。Model-based 用 P,R 做 DP；Model-free 用采样近似。
- **策略迭代 vs 价值迭代**：前者策略评估+改进循环；后者直接备份价值。都需已知模型。
- **MC vs TD**：MC 等回合结束用完整回报；TD(如 Q-learning)用自举目标 `r+γ max Q(s',·)`，可在线、不等结束。
- **Q-learning**：off-policy，目标用 max；SARSA：on-policy，目标用实际下一步动作。
- **DQN**：用神经网络逼近 Q；经验回放+目标网络稳训练。动作空间通常离散。
- **策略梯度 REINFORCE**：直接优化 `π_θ`；高方差。A2C：Actor-Critic，用优势函数降方差。
- **探索**：ε-greedy / 熵正则。金融里探索=真金白银或模拟器偏差风险。

| 算法 | 要模型? | 输出 | 一句话 |
|---|---|---|---|
| Value/Policy Iteration | 要 | V/π | 经典 DP |
| MC Control | 否 | Q/π | 完整回合 |
| Q-learning | 否 | Q | off-policy TD |
| SARSA | 否 | Q | on-policy TD |
| DQN | 否 | Q_θ | 深度+回放 |
| REINFORCE | 否 | π_θ | 纯策略梯度 |
| A2C | 否 | π_θ & V_θ | 演员-评论家 |

- **英文模板③ (Bellman)**: `Bellman optimality states that the value of a state equals the max over actions of expected immediate reward plus discounted next-state value under the transition model.`
## 考前默写卡 I｜算法选择决策树（文字版）
- **有转移模型 P,R？** → Value/Policy Iteration。没有？→ Model-free。
- **要学 Q 还是 π？** 离散动作小→Q-learning/DQN；连续动作→策略梯度/A2C。
- **能 offline 用别人数据？** Q-learning/DQN(off-policy)更合适；SARSA/纯 on-policy 需交互一致。
- **奖励稀疏？** 考虑塑形(reward shaping)但防扭曲最优；或课程学习。
- **γ 直觉**：γ=0 只顾眼前；γ→1 重视长期但估值更难、方差更大。
- **英文加餐**：`bellman backup`；`target network`；`experience replay`；`advantage`；`entropy bonus`。
- **默写句**：`Q-learning is off-policy because the TD target uses a max over actions, which may differ from the behavior policy that collected the transition.`
## 小白加餐 I2｜Bellman 手算 + 算法对照填空
- **Bellman 手算**：两状态 s0,s1；动作唯一；r(s0)=0,r(s1)=1；P(s0→s1)=1；γ=0.9。则 V(s1)=1+0.9V(s1)→V(s1)=10；V(s0)=0+0.9×10=9。
- **Q 与 V**：`V(s)=max_a Q(s,a)`；`Q(s,a)=R(s,a)+γ Σ_{s'} P(s'|s,a)V(s')`。
- **ε-greedy**：以 ε 随机探索，以 1−ε 选当前最优；ε 可随时间衰减。
- **DQN 稳定两件套**：Replay 打散相关样本；Target network 缓更新目标。
- **A2C 一句**：Actor 改策略，Critic 打分降方差；优势 A=Q−V 或 n-step 回报 −V。
- **填空**：on-policy=用当前策略数据；off-policy=可用行为策略数据。MC=完整回报；TD=自举。
- **英文模板**：`Discount factor γ trades off myopic profit against long-horizon value; too large γ slows learning and amplifies estimation noise.`
- **金融提醒**：交易 MDP 若状态不含持仓，则成本依赖历史动作 → 非 Markov → 理论崩溃。
## 终章补强 I2｜RL 理论页栏底
- **策略评估 vs 控制**：评估=给定 π 算 V/Q；控制=找更好 π。
- **探索价值**：信息可能值真金白银；模拟器里便宜，实盘贵。
- **英文**：`bellman residual`；`greedy policy`；`soft update`。
- **小白**：Q 表=每个处境做每个动作的“预估总分板”。

---

# Sheet 5 · Side 10 (反面)｜RL 金融交易建模深度分析 · 全课程 Python 基础/模板/排错全清单

## 4. RL 在金融交易中的建模与三大核心分析 (RL in Trading 必考大题!)
### 标准交易 MDP 建模 (紧扣考纲 4 要素!)
1. **状态 State `s_t`**：除了市场观测/预测信号 `x_t`（近期收益、波动率、价格窗口），**必须显式包含两个账户变量**：
   - **当前持仓 (Current Position `p_t`)**：调仓费用取决于 `|a_t − p_t|`，不告诉智能体当下手握多少仓位，就无法预判换手成本，**破坏马尔可夫性质**！
   - **剩余时间 (Remaining Time `τ = T − t`)**：有截止期限(Deadline)时，同样行情下“还剩10天”和“明天必须清仓”的最优仓位完全不同（如 L1 三轮卖6股游戏）！
2. **动作 Action `a_t`**：定义为**目标仓位 (Target Position)**（如 `a_t ∈ {0, 1}` 空仓/满仓，或 `{-1, 0, +1}` 做空/空仓/做多，或连续目标权重），清楚区分“想持有多少 `a_t`”和“需要交易多少 `Δq = a_t − p_t`”。
3. **成本调整奖励 (Cost-Adjusted Reward `r_t`)**：
   <b style="color:#0052CC">r<sub>t</sub> = a<sub>t</sub> · r<sub>mkt, t+1</sub> − c · |a<sub>t</sub> − p<sub>t</sub>|</b>（或净对数财富增量 <span style="color:#0052CC">ln[(1 − c\|a<sub>t</sub>−p<sub>t</sub>\|)(1 + a<sub>t</sub> q<sub>t</sub>)]</span>，因对数相加 = 复利相乘！）。
   - <b style="color:#C81E1E">Reward ≠ Profit 经典反例 (Ass3 Q4 & `gym-anytrading` 必考!)</b>：`StocksEnv` 内部奖励算的是**不含手续费的毛价差 `exit − entry`**，而真实财富算的是**双边费率复利 `(1−f_buy)(1−f_sell)(exit/entry)`**！
   - **手算反例**：入场 `100`、出场 `100.2`、买费 `0.5% (0.005)`、卖费 `1.0% (0.01)` → <span style="color:#0052CC">毛价差 Reward = +0.2 > 0，但净财富乘数 = 0.995 × 0.99 × 1.002 = 0.98702 (净亏 −1.30%!)</span>！若奖励不扣成本，Agent 会学会高频乱买卖刷虚假高分、实盘亏光！

### 三大交易 RL 深度机制分析 (考纲必考英文简答!)
1. **信号持续性 (Signal Persistence)**：
   - **高持续性信号**（趋势/低频自相关强）：建仓后可持有较长时间，单次换手费 `c|a_t − p_t|` 摊薄到多期收益中，RL 策略敢于建仓并稳稳拿住；
   - **低持续性/高噪声信号**（频繁翻转）：若跟着信号天天倒腾，交易成本会吃光全部毛收益 → 优秀的 RL 策略会自动学出**无交易缓冲带 (No-Trade Zone / Hysteresis)**：只有当信号强度远超换手成本时才调仓，否则死守原仓位不动！
2. **截止期效应 (Deadlines)**：
   - 在大单执行(如3轮内必须卖完6股)或有限期清仓约束下，最优策略随剩余时间 `τ = T − t` **非平稳变化 (Non-stationary)**：越临近截止期，等待“更好价格”的选择权时间价值迅速归零，被迫加速成交；若拖到最后一刻一次性砸盘会导致巨大市场冲击，因此最优 RL 策略会结合当前价格、剩余库存与剩余时间动态拆分下单（Nevmyvaka et al. 2006 NASDAQ 降执行成本 27–36%）。
3. **探索成本 (Exploration Costs)**：
   - **实盘在线探索 (Online Exploration)**：随机 `ε-greedy` 下错单直接亏真金白银 + 付真实价差/手续费/滑点，代价不可承受；
   - **历史模拟器离线训练隐患 (Simulator Limitations)**：① `gym-anytrading` 等历史回放模拟器中，**不同动作看到的市场价格序列完全相同**(Ass3 Q7 验证 `sell_path == buy_path`)，意味着**完全忽略了 Market Impact (市场冲击) 与对手盘反馈**；② 历史数据有限，RL 极易**过拟合训练期行情且对随机种子极敏感**(RL Notebook 实测 A2C 验证选出的 Seed 43 在测试期赚 41.45%，但其实只是退化成一直 Buy-and-Hold，并未产生额外超额收益；20次随机策略因高频换手+费率财富跌到 `0.487`！)。因此 RL 同样必须**按时间切分 Train/Val/Test、在 Val 选种、冻结 Test 对比基准**！

## 5. 全课程 Python 基础、必考代码模板与 12 大排错清单 (Python Fundamentals)
基础薄弱必背语法速查（考试“读代码/解释作用/改Bug”直接照着查！）：
- **索引切片**：`df.iloc[0:5]` 按整数行号(右开不含5)；`df.loc[mask, 'col']` 按标签/布尔条件；三维张量 `x[:, -1, :]` 表示“全部 batch(`:`)、**最后1个时间步(`-1`)**、全部特征(`:`)”；`~terminated` 把布尔数组 `True/False` 取反！
- **时序移位**：`P.shift(1)` 把序列**往后错1天**(今日拿到昨日价，安全！)；`P.shift(-5)` 把序列**往前拉5天**(今日拿到5天后价，**只能做未来标签 y，严禁当特征 x！**)。

```python
# === 1. Pandas 清洗、时序特征 & Sklearn 防泄露 Pipeline (Tut1, L2-L4, Ass1) ===
df.isna().mean()                                      # 每列缺失比例
df['Amount'] = np.log1p(np.clip(df['Amount'], 0, None)) # 右偏金额 log(1+x)
ret  = 100 * (P / P.shift(1) - 1)                     # 日收益 r_t
y5   = 100 * (P.shift(-5) / P - 1)                    # 未来5日收益标签
vol5 = ret.rolling(5).std()                           # 向后窗口! 严禁 center=True

num_pipe = Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())])
cat_pipe = Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                     ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
prep = ColumnTransformer([('num', num_pipe, NUM_COL), ('cat', cat_pipe, CAT_COL)])
X_tr = prep.fit_transform(df_tr[FEAT]); X_val = prep.transform(df_val[FEAT]) # 严禁对val fit!

probs = model.predict_proba(X_val)[:, 1]              # 必取[:,1]才是正类y=1概率!
preds = (probs >= threshold).astype(int)              # 改阈值无需重新fit模型
```

```python
# === 2. PyTorch 窗口构造、残差修正 LSTM & 5步训练/早停恢复 (Tut2, L7, Ass2) ===
for i in range(len(data) - L):                        # 窗口X[i:i+L]严格在目标y[i+L]前!
    X.append(data[i : i+L, :]); y.append(data[i+L, 0])

class CloseLSTM(nn.Module):
    def __init__(self, hidden_size=4):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.fc.weight); nn.init.zeros_(self.fc.bias) # 零初始化=Persistence起点
    def forward(self, x):                             # x: (B, L, 1)
        out, (hn, cn) = self.lstm(x)                  # out: (B, L, H)
        corr = self.fc(out[:, -1, :]).squeeze(-1)     # 取末步(B,H)->(B,1)->squeeze成(B,)
        return x[:, -1, 0] + corr                     # 最新收盘 + 修正量

model.train()                                         # 开训练模式(启用Dropout/BN批统计)
for xb, yb in DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True):
    optimizer.zero_grad()                             # ① 清零旧梯度(漏写会梯度累加!)
    loss = loss_fn(model(xb), yb)                     # ② 前向算损失
    loss.backward()                                   # ③ 反向传播算梯度
    nn.utils.clip_grad_norm_(model.parameters(), 1.0) # 防RNN/LSTM梯度爆炸
    optimizer.step()                                  # ④ 更新参数
model.eval()                                          # ⑤ 切评估模式(关Dropout/BN用running)
with torch.no_grad():                                 # 禁用梯度省显存
    val_loss = loss_fn(model(X_val), y_val).item()
if val_loss < best_loss:
    best_loss, best_w = val_loss, deepcopy(model.state_dict()) # 必须deepcopy独立副本!
model.load_state_dict(best_w)                         # 测试前恢复最佳验证checkpoint!
```

```python
# === 3. Gymnasium 5返回值、Tabular Q-learning & 向量化 Advantage (Ass3, RL Tut) ===
obs, info = env.reset(seed=SEED); env.action_space.seed(SEED)
while True:
    action = int(model.predict(obs, deterministic=True)[0]) # 评估必须 deterministic=True
    obs, reward, terminated, truncated, info = env.step(action) # 新版5元组!
    target = reward + gamma * (0.0 if terminated else np.max(Q[next_state]))
    Q[state + (action,)] += alpha * (target - Q[state + (action,)])
    if terminated or truncated: break                 # 二者任一为True均结束本回合
env.close()

def one_step_advantage(reward, value, next_value, terminated, gamma): # Ass3 Q8 向量化!
    target = reward + gamma * (~terminated).astype(float) * next_value
    return target, target - value
```

### 考试读码排错 Top-10 必抓 Bug 速查清单 (红灯警报!)
1. <b style="color:#C81E1E">`rolling(5, center=True)`</b> → 偷看未来2天 → 改 `rolling(5)`(`center=False`)。
2. <b style="color:#C81E1E">`scaler.fit_transform(X_val)` 或全样本 `fit`</b> → 前视泄露 → Val/Test 只能 `.transform()`。
3. <b style="color:#C81E1E">对时间序列用 `train_test_split(..., shuffle=True)` 或随机 `k-Fold`</b> → 未来泄露 → 必须按时间切分 + Purging。
4. <b style="color:#C81E1E">对 Validation/Test 做 SMOTE</b> → 分布失真/泄露 → SMOTE 只用于 Training！
5. <b style="color:#C81E1E">`predict_proba(X)` 漏 `[:, 1]`</b> → 拿到2列矩阵报错或取成类0概率。
6. <b style="color:#C81E1E">PyTorch 漏 `optimizer.zero_grad()`</b> → 各批梯度不断累加导致更新爆炸。
7. <b style="color:#C81E1E">早停漏 `deepcopy` (`best_w = model.state_dict()`)</b> → 只存了引用，后续训练把最佳权重覆盖掉了！
8. <b style="color:#C81E1E">测试前漏 `model.eval()` / `load_state_dict(best_w)` / `inverse_transform`</b> → BN/Dropout异常、用了过拟合权重、RMSE单位仍是缩放值非美元。
9. <b style="color:#C81E1E">`fc(out[:,-1,:])` 漏 `.squeeze(-1)`</b> → `(B,1)` 与 `(B,)` 算 MSE 触发错误广播成 `(B,B)`！
10. <b style="color:#C81E1E">Q-learning/Advantage 终止态未置零 `gamma * next_value`</b> → 把死后不存在的未来价值错算进 target！(`stocks-v0` `frame_bound=(a,b)` 步数 = `b − a − 1`)。

## 6. Python 零基础 API 词典 & RL 交易英文答题模板 (Side 10 Pack)
| 必认 Python / 库 API | 白话解释 (读代码题一眼看懂!) |
|---|---|
| `df.isna().sum()` / `.mean()` | 统计每列缺失值个数 / 缺失比例 |
| `df.fillna(val)` / `df.dropna()` | 填补缺失值 / 删除含缺失值的整行 |
| `df.groupby('col')['y'].mean()` | 按类别分组求均值(如各产品线欺诈率) |
| `np.corrcoef(X.T)` | 算各特征列之间的 Pearson 相关矩阵 |
| `np.argmax(arr)` / `np.searchsorted` | 返回最大值下标 / 找连续值落入的分箱号 |
| `np.stack(list)` / `.ravel()` | 把数组列表堆成新维度 / 压平为一维数组 |
| `tensor.unfold(0, L+1, 1)` | PyTorch 滑窗切出所有长度 `L+1` 的子序列 |
| `x[:, -1, :]` / `.squeeze(-1)` | 取每个序列最后1步隐藏态 / 去掉末尾长度为1的轴 |
| `scaler.inverse_transform(pred)` | 把标准化后的预测还原成真实美元/价格单位 |
| `cross_val_score(m, X, y, cv=5)` | 5折交叉验证(仅限 i.i.d.，禁用于时序!) |
| `DummyVecEnv([lambda: env])` | SB3 单进程向量化封装环境(自动加batch维 `(1,...)`) |

| 英文考点词 (RL Trading) | 中文含义与考点提示 |
|---|---|
| **Current position / Remaining time** | 状态必含：当前持仓 `p_t` / 剩余时间 `T−t` |
| **Target-position action** | 目标仓位动作 `a_t` (换手 `=\|a_t − p_t\|`) |
| **Cost-adjusted reward** | 扣除换手交易成本的奖励(防刷假分) |
| **Signal persistence / Hysteresis** | 信号持续性 / 滞后无交易缓冲带(省成本) |
| **Deadline effect / Non-stationary** | 截止期效应 / 最优策略随剩余时间变化 |
| **Exploration cost / Market impact** | 实盘试错真金白银成本 / 下单对价格冲击 |

- **英文答题模板① (为什么状态必须含持仓与剩余时间)**: `Including current position p_t is required for the Markov property because transaction costs depend on turnover |a_t − p_t|. Including remaining time T−t is needed under deadlines because optimal liquidation/holding decisions change as the deadline approaches.`
- **英文答题模板② (信号持续性如何影响最优 RL 策略)**: `When signals are persistent, trading costs are amortized over longer holding periods; when signals are noisy and mean-reverting, frequent trading bleeds costs, so an optimal cost-aware RL policy learns a no-trade buffer and only rebalances when expected gains exceed transaction costs.`
## 小白急救包 J｜交易 RL + Python：把状态/奖励设对才算入门
- **状态至少含**：价格/信号特征 + **当前持仓 p_t** + **剩余时间 T−t**(有截止日期时)。缺持仓则成本 `|a−p|` 无法马尔可夫化。
- **动作**：目标仓位或 Δ仓位；离散{空仓,持有,满仓}或连续权重。
- **奖励**：净 PnL − 交易成本；可加回撤惩罚。不扣成本→策略会疯狂刷单。
- **信号持续性**：强持续→持有摊薄成本；噪声反转→无交易区/滞后带(hysteresis)。
- **截止日期**：越接近 T，越要收敛到目标持仓(如清仓)，策略非平稳。
- **模拟器坑**：未建模冲击/滑点/停牌 → 学到虚高策略；实盘探索昂贵。
- **Python 索引**：`iloc[0:5]` 不含5；`shift(1)` 向下错位；`pct_change()` 注意首行 NaN。
- **Sklearn 管道**：`Pipeline([('imputer',...),('scaler',...),('clf',...)])`；整管只在 Train `fit`。
- **PyTorch 训练六句**：`train()` → `zero_grad` → forward → loss → `backward` → `step`；验证前 `eval()`+`torch.no_grad()`。
- **Top 加餐 Bug**：①`rolling` 未 `shift`；②对全数据 `fit` scaler；③SMOTE 打到 Test；④RL reward 忘扣费；⑤`argmax` 维数搞错；⑥LSTM 输入 `(B,F,L)` 与 `(B,L,F)` 混淆；⑦用 Test 早停；⑧年化夏普却用日历日365；⑨复利用加和；⑩忘记 `inverse_transform` 报告美元误差。

| 速记代码 | 含义 |
|---|---|
| `df.shift(1)` | 防当日泄露 |
| `model.eval(); torch.no_grad()` | 推理模式 |
| `optimizer.zero_grad()` | 清空旧梯度 |
| `clip_grad_norm_(params, 1.0)` | 防爆炸 |
| `env.reset(); env.step(a)` | RL 交互 |

- **全课程终章对照**：分类看成本与不平衡；时序看泄露与 walk-forward；回测看执行与费用；组合看相关与估计误差；深度学习看匹配损失与早停；RL 看状态奖励与探索成本。
- **英文模板③ (no-trade zone)**: `With transaction costs and noisy signals, the optimal policy often includes a no-trade band: rebalance only when expected alpha exceeds trading costs.`
- **英文模板④ (simulator gap)**: `Policies optimized in a frictionless simulator overstate performance if market impact, latency, and liquidity constraints are omitted.`
## 考前默写卡 J｜全课程 12 条终极 Checklist（打印前最后过一遍）
1. 标签与特征是否都在预测时刻可知？
2. 缩放/插补/SMOTE 是否只 fit 在 Train？
3. 时序是否禁止随机打乱与普通 k-fold？
4. 回测成交是否至少延迟到次日开盘？
5. 是否报告净收益(扣费)而非毛收益？
6. 是否报告 MDD/夏普/换手/费用敏感度？
7. 组合是否检查相关上升期的分散失效？
8. 网络损失是否与输出激活匹配？
9. 验证是否 `model.eval()` + `no_grad`？
10. RL 状态是否含持仓与剩余时间？奖励是否扣成本？
11. Test/种子是否只用于最终报告而非调参？
12. 英文关键词与简答模板是否能默写 30 秒？
- **终极金句**：<b style="color:#C81E1E">考试得分公式 ≈ 定义正确 + 金融约束(泄露/成本/时序) + 手算不翻车 + 英文关键词。</b>
- **Extra English**：`markov property`；`no-trade zone`；`policy evaluation`；`partial observability`；`sim-to-real gap`。
## 终章补强 J2｜最后一页中缝补强（Python/RL）
- **iloc vs loc**：iloc 纯位置；loc 标签。切片 iloc[0:5] 不含 5。
- **shift 方向口令**：`x.shift(1)` 让今日行显示昨日值 → 常作安全滞后特征。
- **Pipeline 口令**：变换器进管道，只在 Train fit；预测时同一管道 transform。
- **torch 形状口令**：先打印 `x.shape`；LSTM 要 `(B,L,F)`；别盲改 permute。
- **RL 奖励塑形警告**：加额外奖励可能改变最优策略；要论证不扭曲目标。
- **ε 衰减**：早期多探索，后期多利用；金融模拟器探索便宜，实盘探索贵。
- **英文段**：`A well-specified trading MDP makes transaction costs a function of current position and action so the Markov property holds after costs.`
- **交卷前 5 秒**：泄露？成本？时序切分？eval 模式？英文关键词？
## 终章补强 J3｜最后一页栏底封板
- **代码阅读顺序**：数据切分 → 特征是否 shift → 模型输出激活 → 损失 → 评估指标是否与任务匹配。
- **交易 RL 三问**：状态够不够？奖励扣没扣费？有没有截止日期？
- **英文**：`action mask`；`episode truncation`；`reward scaling`。
- **封板金句**：<b style="color:#C81E1E">先防泄露与成本，再谈模型花活。</b>
