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
## 小白急救包 E｜组合：别把“分散化”只会说不会算 (L5)
- **权重定义**：`w_i = 市值_i / 总市值`；收益 `R_p=Σ w_i R_i`。不调仓时价格变→权重漂移(赢家变重)。
- **单向换手**：调仓前后权重差绝对值之和的一半或题目定义的 one-way turnover；成本=换手×费率。
- **协方差直觉**：两股票同涨同跌→正协方差；一个涨一个跌→负协方差。相关系数 `ρ∈[-1,1]` 去量纲。
- **两资产方差公式必背**：<span style="color:#0052CC">σ_p² = w²σ₁²+(1−w)²σ₂²+2w(1−w)ρσ₁σ₂</span>。ρ↓ → 组合风险↓ → **分散化红利**。
- **为什么不全仓波动最小的那个？** 因为低相关资产互相对冲，组合波动可低于任一成分（在ρ较小时）。
- **MVP / 有效前沿**：给定期望收益约束下最小化方差；或最小化方差得全局最小方差组合。有效前沿上段才是理性选择。
- **夏普最大组合**：在无风险利率下切点组合。估计误差大时样本最优组合实盘常翻车→需正则/约束/收缩协方差。
- **半正定提醒**：协方差矩阵必须 PSD，否则优化可能无意义/数值炸掉。
- **L5 读表**：看 Return/Vol/Sharpe/MDD；注意高相关配对(如同业)分散弱，跨行业/跨因子配对更稳。

| 英文词 | 中文 |
|---|---|
| **Rebalancing** | 再平衡调仓 |
| **Diversification** | 分散化 |
| **Efficient frontier** | 有效前沿 |
| **Estimation error** | 估计误差(均值更难估!) |
| **Positive semidefinite (PSD)** | 半正定 |

- **英文模板③ (为何估计误差伤 Markowitz)**: `Mean–variance weights are highly sensitive to expected-return estimates; small mean errors cause extreme long/short weights, so constraints or shrinkage improve out-of-sample stability.`
## 考前默写卡 E｜两资产方差填空 + 调仓故事
- **填空**：σ1=σ2=20%，ρ=0，等权 → σ_p=√(0.5²·0.04·2)=√0.02≈14.14% < 20%（分散化成功）。若 ρ=1 → σ_p=20%（无分散）。若 ρ=−1 可理论对冲到更低。
- **权重漂移故事**：买 50/50；A 大涨后变 60/40；若要回到 50/50 必须卖A买B → 产生换手与税/费。
- **均值难估**：历史均值噪声大，Markowitz 对均值极敏感 → 实盘常用风险平价/约束/收缩，不盲信样本最优。
- **协方差相对更好估**但仍需：足够历史、剔除异常、可能 EWMA 加重近期。
- **英文加餐**：`risk parity`；`shrinkage covariance`；`turnover constraint`；`long-only`；`tangency portfolio`。
- **默写句**：`Diversification works when correlations are imperfect; under crisis correlations often rise, so portfolio vol can jump exactly when protection is needed.`
## 小白加餐 E2｜组合手算卷 + L5 口述题
- **三资产口述**：分散化不是“股票越多越好”，而是**低相关**；20 只高度相关科技股 ≈ 1 个因子赌注。
- **约束常考**：long-only `w≥0`；全投资 `Σw=1`；单票上限；换手上限。无约束样本最优常出现极端空头。
- **夏普与方差最小区别**：MVP 只怕波动；最大夏普还要收益补偿。无风险利率变化会移动切点。
- **手算**：w=0.3/0.7，σ=15%/25%，ρ=0.2 → σ_p²=0.3²0.15²+0.7²0.25²+2·0.3·0.7·0.2·0.15·0.25=0.002025+0.030625+0.00315=0.0358 → σ_p≈18.9%。
- **再平衡频率权衡**：太勤→费高；太疏→风格漂移。考试写“权衡跟踪误差与交易成本”。
- **英文 4 连**：`covariance matrix`；`correlation spike`；`mean-variance frontier`；`out-of-sample weights`。
- **口述模板**：`Even if a stock has higher volatility, a low correlation can still reduce portfolio variance through the covariance term 2w(1-w)ρσ1σ2.`
## 终章补强 E｜组合页第四栏填充（L5 答辩速记）
- **ρ 三种故事**：ρ≈1 同涨同跌，分散无效；ρ≈0 风险近似按权重方差加总并可显著低于平均；ρ≈−1 可强烈对冲（现实少见且危机时常失效）。
- **危机相关升高**：平时分散好看，压力期一起跌 → 组合波动跳升。答案要写“相关性状态依赖”。
- **权重约束口令**：long-only、Σw=1、单票上限、行业上限、换手上限；约束=把优化从数学最优拉回可投资。
- **估计谁更难**：均值 ≫ 协方差。均值估错会让权重极端。实务常收缩均值或改做风险预算。
- **再平衡触发**：日历再平衡 vs 阈值带再平衡（漂移超过带才调）可降成本。
- **绩效归因一句**：收益来自配置/选择/交互；考试能提到“高换手侵蚀超额”即可。
- **英文 6 词**：`risk budget`；`correlation regime`；`turnover drag`；`long-only constraint`；`sample covariance`；`robust optimization`。
- **默写段**：`Minimum-variance optimization is a convex quadratic program when the covariance matrix is positive semidefinite, so a global minimum exists and standard solvers are reliable.`
- **对照 Ass**：组合作业看权重漂移、换手、协方差、有效前沿图；别只报收益。
- **小白口诀**：低相关才是分散；高相关只是“假分散”；调仓有价；估计有毒；约束救命。
## 终章补强 E2｜继续塞满组合页
- **手算速记**：等权两资产 σ=20%, ρ=0 → σ_p≈14.14%；ρ=0.5 → σ_p≈17.32%；ρ=1 → 20%。
- **MVP 权重直觉**：波动大的资产权重要更小（在ρ固定时）。
- **夏普分解口述**：提高分子(超额)或降低分母(波动)；分散化主要攻分母。
- **英文**：`covariance shrinkage`；`tracking error`；`rebalance band`；`drawdown control`。
- **小白**：买一堆高度相关股票 ≠ 分散；买低相关来源才算。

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
## 小白急救包 F｜神经网络：把链式法则当成“责任分摊” (L6)
- **为何要非线性**：线性层叠再多层仍是线性。没有激活函数就学不会 XOR/交互。ReLU/Sigmoid/Tanh 提供弯曲能力。
- **参数量口诀**：全连接层 `(in×out)+out`(若有偏置)。例：2→4→1 = `(2×4+4)+(4×1+1)=17`。考试先画层再累加。
- **前向=代入算输出；反向=从损失往回传梯度**。链式法则：局部梯度相乘。`∂L/∂w = (上游梯度)×(本地 ∂z/∂w)`。
- **Sigmoid 梯度**：`σ'(z)=σ(z)(1−σ(z))`，在两端饱和≈0 → 深层易梯度消失。ReLU 梯度：z>0为1，z≤0为0(死亡ReLU风险)。
- **死亡 ReLU**：若某单元长期 z≤0，梯度恒0，参数不再更新。缓解：减小学习率、用 LeakyReLU、检查初始化。
- **手算答题格式**：①写清每个节点数值；②写损失；③逐参数求 ∂L/∂θ；④用 `θ ← θ−η∂L/∂θ` 更新一版。
- **Minibatch / Epoch**：Batch=一次更新用的样本数；Epoch=整训一遍数据。Batch太小噪声大；太大费显存且可能泛化差。
- **Autodiff 人话**：框架自动应用链式法则；你要保证 `loss.backward()` 前 `zero_grad()`，否则梯度累加。

| 激活 | 输出范围 | 典型用途 | 风险 |
|---|---|---|---|
| Sigmoid | (0,1) | 二分类输出 | 饱和/消失梯度 |
| Tanh | (−1,1) | 中心化隐藏 | 仍可能饱和 |
| ReLU | [0,∞) | 深层默认 | 死亡 ReLU |
| Softplus | (0,∞) | 波动率>0 | 比 ReLU 更平滑 |

- **英文模板④ (XOR 论点)**: `Stacked linear layers collapse to one linear map; a nonlinear hidden activation is required to separate XOR-type non-linearly separable patterns.`
## 考前默写卡 F｜反向传播填空卷 + 激活选择
- **填空卷**：y=σ(z), L=−[y*ln ŷ+(1−y*)ln(1−ŷ)]。已知 y*=1,ŷ=0.8 → L=−ln0.8≈0.223；∂L/∂ŷ=−1/0.8=−1.25；∂ŷ/∂z=0.8×0.2=0.16；∂L/∂z=−0.2。
- **ReLU 分支**：z=−0.3 → h=0, 局部梯度0 → 该路参数本步不更新。
- **参数量再练**：输入10，隐32，出1：10×32+32 + 32×1+1=385。
- **选激活口诀**：二分类输出 Sigmoid；多类 Softmax；隐藏默认 ReLU；必须正输出 Softplus；要零中心可试 Tanh。
- **英文加餐**：`vanishing gradient`；`exploding gradient`；`computational graph`；`local gradient`；`parameter update`。
- **默写句**：`Backprop applies the chain rule on a DAG: each node multiplies the upstream gradient by its local derivative and passes the result to parents.`
## 小白加餐 F2｜NN 手算速通卷（考试最爱出）
- **速通网络**：x=(1,2), W=[[0.1,−0.2],[0.0,0.3]], b=(0,0), h=ReLU(Wx+b), v=(0.5,−0.4), c=0, ŷ=v·h+c, 回归 L=0.5(ŷ−y)², y=1。
  - Wx=(0.1−0.4, 0+0.6)=(−0.3,0.6) → h=(0,0.6)
  - ŷ=−0.4×0.6=−0.24；L=0.5(−0.24−1)²=0.5×1.5376=0.7688
  - ∂L/∂ŷ=ŷ−y=−1.24；∂L/∂v2=∂L/∂ŷ·h2=−1.24×0.6=−0.744；∂L/∂c=−1.24
  - h1 路径死亡(ReLU)→与 W 第一行相关梯度本步为0。
- **同时更新提醒**：先算完所有梯度再写新参数，不要算一个改一个。
- **学习率一步**：η=0.1 → v2←−0.4−0.1×(−0.744)=−0.3256。
- **BCE vs MSE 分类**：概率输出用 BCE；MSE 对自信错误惩罚不够“对数级”。
- **英文模板加**：`Dying ReLU occurs when a unit outputs zero and receives zero gradient, so its weights stop updating until a perturbation revives it.`
- **检查清单**：激活是否非线性；损失是否匹配；梯度是否对死区为0；更新是否同步。
## 小白加餐 F3｜把 L6 大题拆成填空模板（专治空白栏）
- **答题纸排版建议**：左列写前向数值表(节点|值)，右列写反向梯度表(参数|梯度|新值)。阅卷老师最爱这种清爽结构。
- **前向 6 格**：输入 x → 线性 z=Wx+b → 激活 h=φ(z) → 输出层线性 → 输出激活(可选) → 损失 L。
- **反向 6 格**：∂L/∂ŷ → ∂L/∂(输出线性) → ∂L/∂h → ∂L/∂z(=∂L/∂h·φ'(z)) → ∂L/∂W=∂L/∂z·xᵀ → ∂L/∂b=∂L/∂z。
- **常见计算坑**：①忘记偏置梯度；②ReLU 在 0 点约定(通常当 0)；③Sigmoid 用 ŷ(1−ŷ) 而不是再算一遍 exp；④学习率单位写错导致“一步跨爆”。
- **XOR 标准论述三句**：单层感知机只能直线；多层线性无激活仍直线；需要非线性隐藏层才能拐弯。
- **深度 vs 宽度**：加深=多组合抽象，但优化难；加宽=同层更多特征。考试提“表达能力 vs 优化/过拟合”。
- **初始化为什么重要**：全 0 → 对称破坏失败(隐藏单元学一样的)；过大 → 饱和；过小 → 信号消失。
- **训练日志读法**：先看是否数值稳定，再看泛化间隙，最后才看是否打赢 Baseline。
- **中英对照加卡**：`affine layer` 仿射层；`nonlinearity` 非线性；`logit` 未激活分数；`saturated unit` 饱和单元；`symmetry breaking` 对称性破缺。
- **英文段落**：`We store forward activations because backprop needs them for local derivatives; autodiff frameworks keep a tape of ops to apply the chain rule automatically.`
- **再来一题口算**：h=ReLU(0.5)=0.5；ŷ=0.2×0.5=0.1；y=1；L_BCE=−ln(0.1)=2.302；强烈惩罚“自信地错”(若输出经 sigmoid 且很小)。
## 终章补强 F｜反向传播竞赛卷（专治第6页留白）
- **题A**：σ(z)=0.7,y=1,L=−ln0.7≈0.357；∂L/∂z=ŷ−y=−0.3（BCE+Sigmoid 经典结果）。
- **题B**：ReLU(z)=max(0,z)；z=2,h=2,φ'=1；z=−1,h=0,φ'=0。
- **题C 参数量**：3层 20→64→32→2(含偏置)：20×64+64=1344；64×32+32=2080；32×2+2=66；合计 <span style="color:#0052CC">1344+2080+66=3490</span>。
- **题D 更新**：w=0.5, ∂L/∂w=0.2, η=0.05 → w←0.5−0.01=0.49。
- **论述题**：为何深层全用 Sigmoid 难训？饱和区梯度≈0，链式连乘 → 消失。
- **论述题**：Autodiff 与手算关系？手算练理解；Autodiff 规模化同一链式法则。
- **英文段**：`Minibatch SGD estimates the gradient on a subset, reducing compute per update while injecting noise that can help escape sharp minima.`
- **清单**：非线性；损失匹配；同步更新；检查死亡 ReLU；记录中间激活以便反传。
- **小白比喻**：前向=考试答题写出每步；反向=从扣分点一路追溯是哪一步公式传错；学习率=一次改正的步子大小。
## 终章补强 F4｜NN 第四栏再填一轮
- **链式法则口诀**：谁靠近损失谁先算；每步乘本地导数；线性层对 W 的梯度=上游梯度·输入转置。
- **BCE+Sigmoid 合并梯度**：∂L/∂z=ŷ−y，考试直接用，省步骤。
- **MSE 回归梯度**：∂L/∂ŷ=ŷ−y（或按 1/2 因子变体，跟题面定义）。
- **训练步模板背诵**：zero_grad → forward → loss → backward → step → (scheduler)。
- **调试打印**：检查 h 是否全0（死 ReLU）；检查梯度范数；检查学习率。
- **英文段**：`Symmetry breaking requires random initialization; if all hidden weights start equal, backprop keeps them equal and the network wastes capacity.`
- **再练参数量**：输入5隐10出1=5×10+10+10×1+1=71。
- **小白比喻升级**：激活函数=弯管；没有弯管，再多直管接起来还是直的（线性）。
