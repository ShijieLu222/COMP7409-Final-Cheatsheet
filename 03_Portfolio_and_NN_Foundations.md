# Sheet 3 · Side 5 (正面)｜投资组合理论 · 权重漂移 · 协方差与分散化 · Markowitz 优化

> **配色图例**：黑色=基础概念/通俗解释 ｜ **加粗**=核心术语与英文词 ｜ <b style="color:#0052CC">蓝色=公式 / 手算步骤 / 代码</b> ｜ <b style="color:#C81E1E">红色=高频考点 / 易错坑 / 避雷</b>

## 1. 组合基础、权重收益与权重漂移 (Portfolio Returns & Weight Drift, L5)
- **基础词汇与数据**：
  - **Adjusted Close (复权收盘价)**：已把拆股(Stock splits)和现金分红(Cash dividends)调整进价格，用它算日总收益率：<b style="color:#0052CC">r<sub>i,t</sub> = P<sub>i,t</sub><sup>adj</sup> / P<sub>i,t−1</sub><sup>adj</sup> − 1</b>。
  - **Weight (权重 `w_i`)**：当前总财富分配给第 `i` 个资产的比例，满仓无杠杆满足 <span style="color:#0052CC">∑<sub>i</sub> w<sub>i,t</sub> = 1</span>（无卖空则 `w_i ≥ 0`）。
  - **Rebalance (调仓 / 再平衡)**：买入跌的、卖出涨的，把漂移后的权重强行恢复到目标权重。
  - **Volatility (波动率)**：组合收益率的标准差 `σ_p`。
- **单期组合收益率 (Portfolio Return)**：就是各资产收益率按期初权重加权平均：
  <b style="color:#0052CC">r<sub>p,t</sub> = w<sub>t</sub><sup>T</sup> r<sub>t</sub> = ∑<sub>i=1</sub><sup>n</sup> w<sub>i,t</sub> r<sub>i,t</sub></b>
  - **傻瓜手算例 (L5 Slide 11)**：60% 买达美航空 DAL（今日涨 `+1.0%`），40% 买埃克森美孚 XOM（今日跌 `−2.0%`）→ <span style="color:#0052CC">r<sub>p</sub> = 0.60×(+1.0%) + 0.40×(−2.0%) = +0.60% − 0.80% = −0.20%</span>（HK$100 变成 HK$99.80）。
- **权重漂移 (Weight Drift Between Rebalances, 必考手算!)**：
  - **通俗理解**：如果你今天什么都不交易（持股股数不动），涨得多的股票市值变大、占总资金比例自动升高；跌得多的股票占比自动缩小！
  - **精确公式**：
    <b style="color:#0052CC">w<sub>i,t+1</sub> = w<sub>i,t</sub> (1 + r<sub>i,t</sub>) / (1 + r<sub>p,t</sub>)</b>，权重变动 <span style="color:#0052CC">Δw<sub>i</sub> = w<sub>i,t</sub> (r<sub>i,t</sub> − r<sub>p,t</sub>) / (1 + r<sub>p,t</sub>)</span>
  - **接上例手算漂移后权重**：总资产从 100 变 99.80；DAL 从 60 涨到 `60×1.01 = 60.60` → 新权重 <span style="color:#0052CC">60.60 / 99.80 ≈ 60.72%</span>；XOM 从 40 跌到 `40×0.98 = 39.20` → 新权重 <span style="color:#0052CC">39.20 / 99.80 ≈ 39.28%</span>（加起来仍=100%！）。
  - **算法深层等价 (L5 Slide 12 & 42)**：无交易被动漂移的代数式，**完全等价于学习率 `η = 1` 的线性增益乘法权重更新 (Linear-gain Multiplicative Weights Update, MWU)**：<span style="color:#0052CC">w<sub>i,t+1</sub> ∝ w<sub>i,t</sub>(1 + η g<sub>i,t</sub>)</span>（`g = r`）；也等价于对对数财富 `g(w)=log(1+w^T r)` 的投影梯度上升：<span style="color:#0052CC">Δw = (diag(w) − ww<sup>T</sup>)∇g(w)</span>。<b style="color:#C81E1E">必考辨析：被动权重漂移是持股不变的自然会计结果，产生 0 交易、0 手续费！</b>
- **调仓单边换手率 (One-Way Turnover, L5 Slide 44 必算!)**：
  设当前漂移后权重为 `w_{i,t}`，目标权重为 `w_{i,t}^+`（同一时点价格估值）：
  <b style="color:#0052CC">One-Way Turnover = (1/2) ∑<sub>i</sub> |w<sub>i,t</sub><sup>+</sup> − w<sub>i,t</sub>|</b>（乘 1/2 是因为“卖 $100 A + 买 $100 B”只算 $100 单边换手，不重复算 $200！）
  - **手算例**：$1,000 账户当前 60/40，想调回 50/50 → 卖 $100 资产1、买 $100 资产2 → <span style="color:#0052CC">单边换手 = (|50%−60%| + |50%−40%|)/2 = 10%</span>；若费率为每单边美元 5bp (`0.0005`)，手续费 = `$100 × 0.0005 = $0.05`（占总账户财富 `0.5 bp`）。

## 2. 协方差、相关系数、组合方差与分散化 (Covariance & Diversification, L5 必考!)
- **为什么把股票拼在一起能降风险？** 核心看它们是不是**同涨同跌 (Co-movement)**！例：航司 DAL 怕油价涨，油企 XOM 喜油价涨，二者业务天然部分对冲（2014与2022一涨一跌互相抵消，但2020疫情全球停摆时双双大跌！）。
- **协方差矩阵 `Σ` 与 Pearson 相关系数 `ρ_{ij}`**：
  - 协方差：<b style="color:#0052CC">Σ<sub>ij</sub> = Cov(r<sub>i</sub>, r<sub>j</sub>) = E[(r<sub>i</sub> − μ<sub>i</sub>)(r<sub>j</sub> − μ<sub>j</sub>)]</b>（对角线 `Σ_{ii} = σ_i^2` 是单资产方差，非对角线 `Σ_{ij}` 衡量同向/反向联动；矩阵**对称** `Σ^T = Σ`）。日协方差年化：<b style="color:#0052CC">Σ<sub>annual</sub> = 252 × Σ<sub>daily</sub></b>（小数收益）。
  - 相关系数（把协方差标准化到无量纲 `[−1, +1]`）：<b style="color:#0052CC">ρ<sub>ij</sub> = Σ<sub>ij</sub> / (σ<sub>i</sub> σ<sub>j</sub>) ∈ [−1, +1]</b>（对角线恒=1）。
- **组合方差公式 (Portfolio Variance, 必背+必算!)**：
  - 矩阵通用式：<b style="color:#0052CC">σ<sub>p</sub><sup>2</sup> = Var(w<sup>T</sup>r) = w<sup>T</sup> Σ w = ∑<sub>i</sub>∑<sub>j</sub> w<sub>i</sub> w<sub>j</sub> Σ<sub>ij</sub></b>
  - **两资产展开式 (考试必算!)**：
    <b style="color:#0052CC">σ<sub>p</sub><sup>2</sup> = w<sub>1</sub><sup>2</sup>σ<sub>1</sub><sup>2</sup> + w<sub>2</sub><sup>2</sup>σ<sub>2</sub><sup>2</sup> + 2 w<sub>1</sub> w<sub>2</sub> σ<sub>12</sub> = w<sub>1</sub><sup>2</sup>σ<sub>1</sub><sup>2</sup> + w<sub>2</sub><sup>2</sup>σ<sub>2</sub><sup>2</sup> + 2 w<sub>1</sub> w<sub>2</sub> ρ<sub>12</sub> σ<sub>1</sub> σ<sub>2</sub></b>
  - **三类相关性决定分散化威力 (设 `w_1, w_2 > 0`)**：
    1. <span style="color:#0052CC">ρ = +1</span> (完全同向)：`σ_p = w_1 σ_1 + w_2 σ_2` → **零分散化效果**（风险只是加权平均）！
    2. <span style="color:#0052CC">ρ < +1</span> (非完全同向)：`σ_p < w_1 σ_1 + w_2 σ_2` → **严格分散化降风险**！相关性越低，交叉项 `2w_1w_2ρσ_1σ_2` 越小，组合波动越低！
    3. <span style="color:#0052CC">ρ = −1</span> (完全反向对冲)：`σ_p = |w_1 σ_1 − w_2 σ_2|`，令 <span style="color:#0052CC">w<sub>1</sub> = σ<sub>2</sub>/(σ<sub>1</sub>+σ<sub>2</sub>)</span> 可使波动彻底归 **0**（L5 Slide 4 完美对冲案例：C,D均波动4%，50/50组合波动=0%！）。
- **DAL / XOM 真实两股手算全流程 (L5 Slide 16)**：
  已知 2011–2025 年化协方差阵：`Σ_DAL = 0.1657`, `Σ_XOM = 0.0638`, `Cov = 0.0348`：
  1. 单股年化波动：<span style="color:#0052CC">σ<sub>DAL</sub> = √0.1657 = 40.7%，σ<sub>XOM</sub> = √0.0638 = 25.3%</span>；
  2. 相关系数：<span style="color:#0052CC">ρ = 0.0348 / (0.407 × 0.253) ≈ +0.34</span>；
  3. 50/50 组合方差与波动：<span style="color:#0052CC">σ<sub>p</sub><sup>2</sup> = 0.25(0.1657) + 0.25(0.0638) + 2(0.25)(0.0348) = 0.0414 + 0.0160 + 0.0174 = 0.0748 ⇒ σ<sub>p</sub> = √0.0748 = 27.3%</span>（远低于两股波动均值 33.0%，且月度50/50 Sharpe 0.55 高于单买DAL 0.51 和单买XOM 0.41！）。
- **方差贡献度 (Variance Contribution)**：<b style="color:#C81E1E">等资金权重 (Equal Capital 25%×4) ≠ 等风险贡献 (Equal Risk)！</b>
  - 第 `i` 个资产占总方差比例：<span style="color:#0052CC">VC<sub>i</sub> = w<sub>i</sub> (Σw)<sub>i</sub> / (w<sup>T</sup>Σw)</span>（满足 `∑ VC_i = 1`）。
  - L5 2017–19 实证：MSFT/WMT/XOM/NEM 各投 25% 资金，但高波动/高相关资产贡献更多方差：MSFT **29.2%**、NEM **26.2%**、XOM 22.5%、WMT 22.1%。
- **相关性时变与危机分散化失灵 (Time-Varying Correlation & Crisis Risk, 必考!)**：
  - 相关性不是固定物理常数，随市场周期剧烈变化：MSFT 与 XOM 相关性 2017年仅 `0.08` → 2018年 `0.48` → **2020年3月疫情暴跌24天内飙升至 `0.85`**！危机时所有股票共担 **Shared Equity Risk (共同股市风险)**，4股齐跌，等权组合也跌去 21.8%！
  - **达利欧宏观四象限框架 (Dalio's Macro Framework)**：资产涨跌看相对于市场预期的**经济增长/通胀意外 (Surprises)**——增长超预期(股票/信用债/商品)；增长低于预期(名义债/通胀挂钩债)；通胀超预期(通胀挂钩债/商品)；通胀低于预期(股票/名义债)。
  - **SEC Form 13F 机构持仓披露局限 (L5 Slide 18)**：桥水等机构季报13F**滞后季度末长达45天**、仅展示部分美股多头、**不含空头仓位(Excludes short positions)**！

## 3. Markowitz 均值-方差优化与估计误差 (Mean–Variance Optimization, L5)
- **基础公式**：<span style="color:#0052CC">E[r<sub>p</sub>] = w<sup>T</sup>μ，  Var(r<sub>p</sub>) = w<sup>T</sup>Σw</span>（期望收益向量 `μ` 与协方差 `Σ` 必须对应相同持有期！）。
- **最小方差组合 (Minimum-Variance, GMV)**：
  <b style="color:#0052CC">min<sub>w</sub> w<sup>T</sup>Σw   s.t.  ∑w<sub>i</sub>=1,  0 ≤ w<sub>i</sub> ≤ 0.60</b>（多头无卖空、无借贷、单股≤60%；注意调仓间被动漂移可临时>60%，且上限并不保证每只股都分配正权重！）。
  - **为什么是凸二次规划 (Convex QP, 必背证明!)**：协方差矩阵 `Σ` 必然**半正定 (Positive Semidefinite, PSD)**——对任意实向量 `v`，<b style="color:#0052CC">v<sup>T</sup>Σv = Var(v<sup>T</sup>r) ≥ 0</b>！凸二次目标 + 线性等式/不等式约束 ⇒ **凸优化问题，存在全局最优解**！
  - **核心优势**：**完全不需要估计极其嘈杂的期望收益 `μ`**，只依赖相对稳定的协方差 `Σ`！
- **有效前沿 (Efficient Frontier) 与风险厌恶优化**：
  - 给定方差上限 `V` 最大化期望收益：`max w^T μ  s.t. w^T Σ w ≤ V` → 写成拉格朗日惩罚形式：<b style="color:#0052CC">max<sub>w</sub> (w<sup>T</sup>μ − λ w<sup>T</sup>Σw)</b>（`λ ≥ 0` 为风险厌恶系数，越大越保守）。
  - **切点组合 T (Max-Sharpe / Tangency Portfolio)**：有效前沿上从原点出发斜率（Sharpe）最大的组合。配现金(`a<1`)或借钱加杠杆(`a>1`)构成直线：<span style="color:#0052CC">μ(a)=aμ<sub>T</sub>, σ(a)=aσ<sub>T</sub>, Sharpe S(a)=μ<sub>T</sub>/σ<sub>T</sub> 保持不变</span>（理想零利率无借贷成本假设下）。
- **优化器放大估计误差 & 协方差压缩 (Estimation Error & Shrinkage)**：
  - 若两组权重方差很接近，样本协方差 `Σ̂` 轻微变动就会让最优权重剧烈跳变（L5 Slide 35：估计窗口63天 vs 252天，MSFT 最优权重从 **40% 暴跌到 21%**！）。估计 `μ` 误差更大，导致 Rolling Max-Sharpe **年换手高达 136%**！
  - **Covariance Shrinkage (协方差压缩)**：<b style="color:#0052CC">Σ̃ = (1 − δ) Σ̂ + δ T   (0 ≤ δ ≤ 1)</b>，将嘈杂的样本协方差 `Σ̂` 向简单结构目标 `T`（如对角阵/等相关阵）混合，用极小偏差换取大幅降低估计方差与换手！
  - **四股 2020–2025 实证对比 (月调, 5bp单边成本, 60%上限, 前252日滚动估计)**：
    - **Equal B&H**：年化19.0%, 波动19.4%, Sharpe 0.99, MDD −23.9%
    - **Equal Monthly**：年化21.9%, 波动19.7%, Sharpe **1.11**, MDD −23.6%, **换手最低 31%**（2023–25子期Sharpe 1.66 反而赢过 Rolling Sharpe 1.55！）
    - **Min Variance**：年化16.3%, **波动最低 18.4%**, Sharpe 0.91, **MDD最浅 −21.7%**, 换手 49%
    - **Rolling Max-Sharpe**：年化 **26.3%**, 波动22.6%, 全期Sharpe **1.15**, MDD −22.0%, **换手最高 136%**（50bp高费率下受损最惨）

## 4. L5 四股表现总表、英文必背词库与简答模板 (Side 5 Exam Pack)
| 2020–25 四股/组合 (5bp) | 年化收益 | 年化波动 | Sharpe | Max DD | 换手/说明 |
|---|---|---|---|---|---|
| **MSFT / WMT** | 21.6% / 20.6% | 29.5% / 23.0% | 0.81 / 0.93 | −37% / −26% | 科技成长 / 消费防御 |
| **XOM / NEM** | 14.8% / 18.3% | 32.8% / 37.5% | 0.58 / 0.64 | −55% / −62% | 能源周期 / 黄金抗滞胀 |
| **Equal Monthly** | 21.9% | 19.7% | 1.11 | −23.6% | 换手仅31%；2023–25最优 |
| **Min Variance** | 16.3% | **18.4%** | 0.91 | **−21.7%** | 无需估计μ，风险最低 |
| **Rolling Max-Sharpe** | **26.3%** | 22.6% | **1.15** | −22.0% | 换手136%高，费率敏感 |

| 英文考点词 (L5) | 中文含义与考点提示 |
|---|---|
| **Adjusted close / Total return** | 复权收盘价(含拆股与分红) / 总收益 |
| **Weight drift / Rebalance** | 权重漂移(无交易赢家变重) / 再平衡调仓 |
| **One-way turnover** | 单边换手率 `(1/2)∑\|w^+ - w\|` |
| **Co-movement / Diversification** | 联动性 / 分散化(`ρ<1`时严格降风险) |
| **Covariance / Pearson correlation** | 协方差矩阵 `Σ` / 相关系数 `ρ∈[-1,1]` |
| **Variance contribution** | 方差贡献度(等资金25%≠等风险!) |
| **Positive semidefinite (PSD)** | 半正定(`v^TΣv=Var(v^Tr)≥0`，保证凸QP) |
| **Efficient frontier / Tangency T** | 有效前沿 / 切点组合(最大Sharpe) |
| **Covariance shrinkage** | 协方差压缩 `(1-δ)Σ̂ + δT` 降估计误差 |
| **Shared equity risk** | 共同股市风险(危机时相关性飙升失效) |

- **英文答题模板① (为何最小方差是凸优化且稳健)**: `Because Σ is positive semidefinite (v^T Σ v = Var(v^T r) ≥ 0), minimizing w^T Σ w subject to linear weight constraints is a convex quadratic program with a global optimum. Moreover, it avoids estimating noisy expected returns μ.`
- **英文答题模板② (危机中分散化为何受限)**: `Correlations are time-varying and tend to spike during market crashes (e.g., March 2020 correlations jumped up to 0.85), so stocks share common equity risk and can suffer simultaneous losses.`
- **英文答题模板③ (为何等资金不等于等风险)**: `Each asset's variance contribution w_i(Σw)_i/(w^TΣw) depends on both its own volatility and its covariances with other holdings; higher-volatility or higher-correlation stocks dominate portfolio variance even at equal 25% weights.`

---

# Sheet 3 · Side 6 (反面)｜神经网络基础 · 激活函数 · 前向传播 · 反向传播链式法则与完整手算

## 4. 为什么线性模型不够用？非线性隐藏层与 XOR (L6)
- **XOR 异或问题 (Linearly Inseparable 线性不可分)**：`(0,0)→0, (1,1)→0, (1,0)→1, (0,1)→1`（两输入不同时为1）。在二维平面上画不出任何一条直线能把两个 `1` 和两个 `0` 分开，因此单层逻辑回归永远无法解决 XOR！
- **堆叠仿射层坍塌定理 (Stacked Affine Layers Collapse, 必考证明!)**：
  如果不加非线性激活函数，把两层线性变换直接叠起来：
  <b style="color:#0052CC">W<sub>2</sub>(W<sub>1</sub>x + b<sub>1</sub>) + b<sub>2</sub> = (W<sub>2</sub>W<sub>1</sub>)x + (W<sub>2</sub>b<sub>1</sub> + b<sub>2</sub>) = A x + d</b>
  本质上**还是一个单层线性(仿射)函数**，无论叠100层也依然分不开 XOR！所以**必须在每层隐藏单元后插入非线性激活函数 `φ`**！
- **2个 ReLU 隐藏单元手工完美解 XOR (L6 Slide 11)**：
  <span style="color:#0052CC">h<sub>1</sub> = ReLU(x<sub>1</sub> − x<sub>2</sub>)，  h<sub>2</sub> = ReLU(x<sub>2</sub> − x<sub>1</sub>)，  z = h<sub>1</sub> + h<sub>2</sub> − 0.5，  p = σ(z)</span>
  代入检验：`(0,0)` 或 `(1,1)` → `h_1=0, h_2=0, z=−0.5 < 0` → 判类 0；`(1,0)` 或 `(0,1)` → `h_1+h_2=1, z=+0.5 > 0` → 判类 1！
- **深度学习三大核心问题 (L6 Slide 8)**：
  1. **Representation (表达能力)**：网络结构够宽/够深，能不能表达目标函数？（如 L6 Slide 9 拟合 `sin(2πx)+0.25sin(6πx)`：1层宽2 RMSE=0.577 → 1层宽8 RMSE=0.107 → **3层宽8 RMSE=0.021**）
  2. **Optimization (优化)**：用反向传播+梯度下降能不能把训练损失降下来？
  3. **Generalization (泛化)**：在未见过的新样本(Validation/Test)上表现好不好？

## 5. 神经元、激活函数对比与参数量手算 (L6 & L7 必考!)
- **单个神经元 (Neuron)**：先做**加权求和 + 偏置 (Weighted sum)**，再过**非线性激活 (Activation)**：
  <b style="color:#0052CC">a = w<sub>1</sub>x<sub>1</sub> + ⋯ + w<sub>n</sub>x<sub>n</sub> + b = w<sup>T</sup>x + b，   h = φ(a)</b>

| 激活函数 φ(a) | 数学公式 | 值域 | 导数 φ'(a) | 优缺点 & 适用位置 (必背!) |
|---|---|---|---|---|
| **Sigmoid σ(a)** | <span style="color:#0052CC">1 / (1 + e<sup>−a</sup>)</span> | (0, 1) | <span style="color:#0052CC">σ(a)(1−σ(a))</span> | **+**：输出合法概率；**−**：**两端饱和(Saturation)**梯度趋近0、非零中心。**用于二分类输出层** |
| **tanh(a)** | <span style="color:#0052CC">(e<sup>a</sup>−e<sup>−a</sup>)/(e<sup>a</sup>+e<sup>−a</sup>)</span> | (−1, 1) | <span style="color:#0052CC">1 − tanh<sup>2</sup>(a)</span> | **+**：**零中心(Zero-centered)**；**−**：两端仍饱和。**用于 RNN / LSTM 状态与候选记忆** |
| **ReLU(a)** | <span style="color:#0052CC">max(0, a)</span> | [0, +∞) | <span style="color:#0052CC">1 (a>0); 0 (a<0)</span> | **+**：正半轴梯度恒=1不饱和、计算极快；**−**：负半轴梯度=0导致**神经元死亡 (Dying ReLU)**。**隐藏层默认首选** |
| **Softplus(a)** | <span style="color:#0052CC">ln(1 + e<sup>a</sup>)</span> | (0, +∞) | <span style="color:#0052CC">σ(a) ∈ (0, 1)</span> | **+**：严格正输出、光滑且斜率永不为0。**用于预测波动率等正值回归输出层** |

- **全连接网络 (MLP) 可训练参数量计算 (必考送分题!)**：
  单层连接 `d_in → d_out` 的参数量 = **权重矩阵 `d_in × d_out` + 偏置向量 `d_out` = <span style="color:#0052CC">(d<sub>in</sub> + 1) × d<sub>out</sub></span>**（输入 `x` 本身不是可训练参数！）。
  - 例1 (`2 → 2 → 1`, L6 Slide 12)：`W(2×2=4) + b(2) + v(2) + c(1) = 9` 个参数。
  - 例2 (`1 → 8 → 1`, L7 Slide 6)：`(1+1)×8 + (8+1)×1 = 16 + 9 = 25` 个参数。
  - 例3 (`1 → 64 → 64 → 1`, L7 Slide 20)：`(1+1)×64 + (64+1)×64 + (64+1)×1 = 128 + 4160 + 65 = 4,353` 个参数。

## 6. 计算图 DAG 与反向传播通用法则 (Backpropagation, L6 必背!)
- **前馈网络 = DAG (有向无环图, Directed Acyclic Graph)**：
  - **Forward Pass (前向传播)**：从输入 `x` 出发按顺序算到损失 `L`，并**把所有中间值 (`a, h, z, p`) 存入内存缓存**供反向使用。
  - **Backward Pass (反向传播)**：从 `L` 出发逆向应用微积分**链式法则 (Chain Rule)**，高效算出损失对每个参数的梯度 `∂L/∂θ`。
- **DAG 多路径分支链式法则 (L6 Slide 27)**：若参数 `θ` 通过 `u_1` 和 `u_2` 两条路径流向 `L` → **沿每条路径相乘，把所有路径加起来**：
  <b style="color:#0052CC">∂L/∂θ = (∂L/∂u<sub>1</sub>)(∂u<sub>1</sub>/∂θ) + (∂L/∂u<sub>2</sub>)(∂u<sub>2</sub>/∂θ)</b>
- **任意全连接层反向传播 4 大通用公式**（设该层为 `a = Wu + b, h = φ(a)`，已收到上游传回的 `∂L/∂h`）：
  1. 穿激活函数：<b style="color:#0052CC">∂L/∂a = (∂L/∂h) ⊙ φ'(a)</b>（`⊙` 表示逐元素相乘）
  2. 权重梯度：<b style="color:#0052CC">∂L/∂W = (∂L/∂a) u<sup>T</sup></b>（分数梯度 × 缓存输入的外积）
  3. 偏置梯度：<b style="color:#0052CC">∂L/∂b = ∂L/∂a</b>（直接复制分数梯度）
  4. 传给前一层：<b style="color:#0052CC">∂L/∂u = W<sup>T</sup> (∂L/∂a)</b>
- **三大“输出层+损失函数”梯度秒杀公式 (记住直接省5分钟推导!)**：
  - **Sigmoid + BCE (y∈{0,1})**：`∂L/∂p = −1/p` (y=1) 乘 `dp/dz = p(1−p)` ⇒ 统一化简为 <b style="color:#0052CC">δ = ∂L/∂z = p − y</b>！
  - **Linear + MSE** `L=(1/2)(ŷ−y)^2` ⇒ <b style="color:#0052CC">∂L/∂z = ŷ − y</b>（若 `L=(ŷ−y)^2` 则为 `2(ŷ−y)`）。
  - **Softplus + MSE** `L=(1/2)(v̂−v)^2, v̂=ln(1+e^z)` ⇒ <b style="color:#0052CC">∂L/∂z = (v̂ − v) · σ(z)</b>。

## 7. 完整 9 参数手算全过程 + 死亡 ReLU 案例 (L6 Slide 14–38 照搬大题!)
网络：`h = ReLU(Wx + b)`，`z = v^T h + c`，`p = σ(z)`，`L = BCE(p, y)`。
参数初值：<span style="color:#0052CC">W = [[1, 0.2], [0.5, −0.3]], b = (0,0)<sup>T</sup>, v = (1, −1)<sup>T</sup>, c = 0, η = 0.1</span>。
- **案例 A**：<span style="color:#0052CC">x = (1, 0)<sup>T</sup>, y = 1</span>
  1. **Forward 前向**：
     - 隐藏得分：<span style="color:#0052CC">a<sub>1</sub> = 1(1)+0.2(0) = 1.0；a<sub>2</sub> = 0.5(1)−0.3(0) = 0.5</span>
     - 隐藏激活：<span style="color:#0052CC">h = ReLU((1, 0.5)<sup>T</sup>) = (1, 0.5)<sup>T</sup></span>（均为正 → 两神经元全激活！）
     - 输出 logit 与概率：<span style="color:#0052CC">z = 1(1) + (−1)(0.5) + 0 = 0.5 ⇒ p = σ(0.5) = 0.6225</span>
     - 损失：<span style="color:#0052CC">L = −ln(0.6225) = 0.4741</span>
  2. **Backward 反向**：
     - 输出得分梯度：<span style="color:#0052CC">δ = ∂L/∂z = p − y = 0.6225 − 1 = −0.3775</span>（负号说明增大 `z` 可降损失！）
     - 输出参数梯度：<span style="color:#0052CC">∂L/∂v = δ·h = (−0.3775, −0.1888)<sup>T</sup>；∂L/∂c = δ = −0.3775</span>
     - 传回隐藏激活：<span style="color:#0052CC">∂L/∂h = δ·v = (−0.3775, +0.3775)<sup>T</sup></span>（因为 `v_2=−1`，增大 `h_2` 会让 `z` 变小、损失变大，故梯度为正！）
     - 穿 ReLU：<span style="color:#0052CC">∂L/∂a = ∂L/∂h ⊙ (1, 1)<sup>T</sup> = (−0.3775, +0.3775)<sup>T</sup></span>
     - 隐藏参数梯度：<span style="color:#0052CC">∂L/∂W = (∂L/∂a)x<sup>T</sup> = [[−0.3775, 0], [+0.3775, 0]]</span>（因 `x_2=0`，第2列全为0！）；<span style="color:#0052CC">∂L/∂b = (−0.3775, +0.3775)<sup>T</sup></span>
  3. **Simultaneous Update (同步更新)**：<b style="color:#C81E1E">必须先算完所有9个梯度，再用旧参数统一更新，绝不能改完v再拿新v去算W的梯度！</b>
     - <span style="color:#0052CC">W<sub>11</sub><sup>new</sup> = 1 − 0.1(−0.3775) = 1.0378；v<sub>2</sub><sup>new</sup> = −1 − 0.1(−0.1888) = −0.9811</span>；乘 `x_2` 的两权重梯度为0保持不变。更新后重算前向：`z=0.7374, p=0.6764, L` 从 `0.4741` 降至 `0.3909`！
- **案例 B (Checkpoint Slide 22 变式)**：同权重换输入 <span style="color:#0052CC">x = (0, 1)<sup>T</sup></span>
  - <span style="color:#0052CC">a = (0.2, −0.3)<sup>T</sup> ⇒ h = ReLU(a) = (0.2, 0)<sup>T</sup></span>（第2单元 `a_2 < 0` 失活！）⇒ <span style="color:#0052CC">z = 0.2, p = σ(0.2) ≈ 0.5498</span>。
  - <b style="color:#C81E1E">反向传播关键变化：因 `ReLU'(−0.3) = 0`，`∂L/∂a_2 = 0` → `W` 的第2行与 `b_2` 梯度全为 0（死亡 ReLU 彻底截断梯度）！</b>

## 8. Minibatch、Epoch、Autodiff 与英文必背词库 (Side 6 Exam Pack)
- **Minibatch (小批量)**：每次取 `m` 条样本算批平均损失 <span style="color:#0052CC">L<sub>B</sub>(θ) = (1/m)∑<sub>i=1</sub><sup>m</sup> L<sub>i</sub>(θ)</span> 与批平均梯度 <span style="color:#0052CC">∇L<sub>B</sub> = (1/m)∑∇L<sub>i</sub></span>，执行 **1 次参数更新**（兼顾速度与随机梯度噪声正则效应）。
- **Epoch (轮次)**：打乱全部训练集分成 `k` 个 Minibatch，**把全部训练样本完整遍历一遍 = 1 个 Epoch**（执行 `k` 次更新）。
- **Autodiff / Autograd vs Optimizer**：**反向传播/自动微分只算梯度**；**优化器(SGD/Adam)负责拿梯度更新参数**！
- <b style="color:#C81E1E">必考概念题 (L6 Slide 42)：权重固定时，只改标签 y vs 改输入 x，计算图里哪些值变？</b>
  - **只改 y**：前向值 `(a, h, z, p)` **全部不变**，仅 Loss 和所有梯度重算（因 `y` 在图末端才进入）；
  - **改 x**：前向值、Loss 和梯度**全部重算**（因 `x` 在图起点进入）。

### 手算反向传播 5 步防错检查表 (弱基础必看!)
1. **检查维度**：`∂L/∂W` 形状必与 `W` 完全相同；`∂L/∂b` 与 `b` 同形！
2. **检查正负号**：`y=1` 时 `p < 1` ⇒ `δ = p − 1 < 0`，增大 `z` 会让损失下降；权重更新 `θ_new = θ_old − η·grad`（梯度为负则参数**增大**！）。
3. **检查 ReLU 开关**：哪个单元 `a_i ≤ 0`，它对应的 `h_i = 0` 且反向梯度 `∂L/∂a_i = 0`！
4. **检查输入 0 项**：若 `x_j = 0`，则权重矩阵第 `j` 列梯度全为 `0`，该列权重更新后不变！
5. **同步更新**：全部梯度算完再统一减 `η·grad`！

| 英文考点词 (L6) | 中文含义与快速识别 |
|---|---|
| **Linearly inseparable (XOR)** | 线性不可分(单直线分不开，需非线性隐藏层) |
| **Stacked affine layers** | 堆叠仿射层(无激活函数会坍塌成单线性层) |
| **Saturation / Dying ReLU** | 激活饱和(Sigmoid/tanh两端导数≈0) / 死亡ReLU |
| **DAG / Forward & Backward pass** | 有向无环图 / 前向缓存中间值 & 反向链式求导 |
| **Chain rule / Local derivative** | 链式法则(沿路径乘、跨分支加) / 局部导数 |
| **Simultaneous update** | 同步更新(先算全梯度再一起更新) |
| **Minibatch / Epoch / Autodiff** | 小批量 / 完整遍历训练集1轮 / 自动微分 |

- **英文答题模板① (为何需要非线性激活)**: `Without a nonlinear activation, stacked affine layers collapse into a single linear map W_2(W_1x+b_1)+b_2 = Ax+d, which still produces a linear boundary and cannot represent nonlinear functions like XOR.`
- **英文答题模板② (为何训练不用 0–1 损失)**: `0–1 mistake count ignores prediction confidence and is piecewise flat with zero gradient almost everywhere (and jumps at p=0.5), giving gradient descent no useful learning signal; log loss is smooth and strongly penalizes confident wrong predictions.`
