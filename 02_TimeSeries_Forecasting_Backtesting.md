# Sheet 2 · Side 3 (正面)｜金融时间序列预测 · 防泄露与Purging · Ridge与共线性 · Walk-Forward

> **配色图例**：黑色=基础概念/通俗解释 ｜ **加粗**=核心术语与英文词 ｜ <b style="color:#0052CC">蓝色=公式 / 手算步骤 / 代码</b> ｜ <b style="color:#C81E1E">红色=高频考点 / 易错坑 / 避雷</b>

## 1. 金融时间序列目标、特征与直觉 (Time Series Forecasting, L3)
- **电力需求 vs 金融市场 (L3 Slide 2–4)**：电力负荷按小时/月份有极强的周期性日历规律；而股票市场收益率几乎没有固定时间表，**噪声极大(Low signal-to-noise ratio)**，历史价格长期向上趋势并不告诉我们未来5天会涨还是跌。
- **为什么预测 Return (收益率) 而不是 Price Level (价格水平)？**
  - 价格水平 `P_t` 非平稳（S&P 500 2017年2300点，2024年4800点，绝对点数跨年代不可比）；**收益率 `r_t`** 衡量百分比相对变化，跨时期尺度可比、近似平稳！
  - 日收益率公式：<b style="color:#0052CC">r<sub>t</sub> = 100 × (P<sub>t</sub> / P<sub>t−1</sub> − 1)</b>（单位：百分点 percentage points, pp）。
- **两大核心预测目标 (Forecast Horizon = 5 个共享交易日 Shared Trading Sessions，非自然日!)**：
  1. **未来5日有符号收益率 (Signed 5-session Return)**：
     <b style="color:#0052CC">y<sub>t</sub> = 100 × (P<sub>t+5</sub> / P<sub>t</sub> − 1)</b>
     - **手算例 (L3 Slide 11)**：起点 2 Jan 2024 `P_t = 4742.83`，5个交易日后 9 Jan 2024 `P_{t+5} = 4756.50` → <span style="color:#0052CC">y<sub>t</sub> = 100 × (4756.50 / 4742.83 − 1) = +0.288%</span>。（在1月2日收盘时，右侧4756.50完全未知！）
  2. **未来5日已实现波动率 (Realized Volatility, RMS)**：衡量未来5天每天价格波动幅度有多大（不管涨跌方向，所以先平方再平均再开根号）：
     <b style="color:#0052CC">v<sub>t</sub> = √[ (r<sub>t+1</sub><sup>2</sup> + r<sub>t+2</sub><sup>2</sup> + r<sub>t+3</sub><sup>2</sup> + r<sub>t+4</sub><sup>2</sup> + r<sub>t+5</sub><sup>2</sup>) / 5 ]</b>
  - **为什么波动率比收益好预测得多？(高频概念题!)**：金融市场存在 **Volatility Clustering (波动率聚集性)**——大幅波动往往扎堆出现（大风大浪后几天通常仍是风浪），具有强持续性(Persistence)；而收益方向接近随机游走！实证：Ridge 预测收益仅比均值基准降 RMSE **1.3%** (`2.070 → 2.044 pp`)，但预测波动率狂降 **24.1%** (`0.605 → 0.459 pp`)！
- **滞后特征与向后滚动特征 (Lagged & Rolling Features)**：
  - `lag1(t)` = <span style="color:#0052CC">r<sub>t</sub></span>（今日/最近1个交易日收益）
  - `mom5(t)` / `mom20(t)`（过去5/20日动量）：<b style="color:#0052CC">momentum<sub>k</sub>(t) = 100 × (P<sub>t</sub> / P<sub>t−k</sub> − 1)</b>
  - `vol5(t)` / `vol20(t)`（过去5/20日历史波动率）：<b style="color:#0052CC">volatility<sub>k</sub>(t) = sd(r<sub>t−k+1</sub>, …, r<sub>t</sub>)</b>
  - `vix(t)`：由 S&P 500 期权价格反推的**未来30天年化隐含波动率**（注意：VIX 是年化30天尺度，我们的标签是5日日度波动率，二者尺度不同但 VIX 提供市场前瞻信息）。
  - <b style="color:#C81E1E">向后窗口铁律 (Backward Window)：窗口必须在预测起点 t 处截止，绝对不能包含 t+1！</b>

## 2. 信息可用性、三大泄露坑与边界清除 Purging (L3 必考!)
- **先确定 Forecast Time（预测发出时刻），再判特征是否泄露 (L3 Slide 16)**：
  - 若在**收盘价公布前 (Before close published)** 发预测：今日收盘 `P_t` 与今日 `VIX_t` **都不可用**，只能用昨日收盘 `P_{t-1}`！
  - 若在**收盘价公布后 (After close published)** 发预测：今日收盘 `P_t` 与 `VIX_t` **可用**，明日收盘 `P_{t+1}` **不可用**！
- **三大高频数据泄露 (Data Leakage) 与标准修复**：
  1. **未来输入泄露**：把 `r_{t+1}` 或未来修正过的宏观数据当输入 → 修复：仅使用 `≤ t` 时点已定稿的历史观测。
  2. **居中滚动窗口泄露 (Centered Rolling Window, L3 Slide 14 经典考题!)**：
     学生写了 <span style="color:#C81E1E">`P.rolling(5, center=True).mean()`</span>。在 `t` 日它实际平均了 `P_{t-2}, P_{t-1}, P_t, P_{t+1}, P_{t+2}`——**偷看了未来两天价格！**
     → **修复**：删掉 `center=True`（改为 `P.rolling(5).mean()` 即默认 `center=False`，只用 `P_{t-4}…P_t`）。
  3. **切分前全样本标准化 (Full-sample Scaling)**：用 2017–2025 全样本算均值和方差 → 验证集和测试集信息提前泄漏给训练集！
     → **修复**：**Training-only Preprocessing**！只在 Training(2017–22) 上算 `μ_train, σ_train`，原封不动套到 Validation(2023) 和 Test(2024–25)。
     - **标准化手算例 (L3 Slide 25)**：2 Jan 2024 `VIX = 13.20`，2017–22 训练均值 `19.72`、训练标准差 `8.64` → <span style="color:#0052CC">z = (13.20 − 19.72) / 8.64 = −0.75</span>（低于训练均值 0.75 个训练标准差）。
- **时间顺序切分与边界清除 (Chronological Split & Purging, 必考!)**：
  - <b style="color:#C81E1E">严禁随机切分时间序列！</b>随机切分会把 2024 年样本放进训练集去预测 2023 年（不仅泄露未来市场状态，相邻几天的5日收益标签窗口还高度重叠！）。
  - **Purging (边界清除)**：因为 `y_t` 用到了 `P_{t+5}`，如果训练期末尾某起点 `t`（如 23 Dec 2022）的标签终点 `t+5` 跨进了验证期（2023年1月），**必须剔除该边界样本**！确保每个划分的 **Last Label End 都严格落在本划分内部**：
    - L3 实测：Train 1,485条 (末起点 22 Dec 2022, 末标签终点 30 Dec 2022) ｜ Val 245条 (2023) ｜ Test 497条 (2024–25)。

## 3. 回归损失、多重共线性与 Ridge 回归数学本质 (L3 必考!)
- **回归损失函数与基准对比**：
  - **MAE (Mean Absolute Error)**：<b style="color:#0052CC">(1/n) ∑ |y<sub>i</sub> − ŷ<sub>i</sub>|</b>（线性惩罚误差，抗极端异常值；常数最优预测 = **样本中位数 Median**）。
  - **MSE (Mean Squared Error)** & **RMSE**：<b style="color:#0052CC">MSE = (1/n) ∑ (y<sub>i</sub> − ŷ<sub>i</sub>)<sup>2</sup>，  RMSE = √MSE</b>（与目标同单位 pp；**平方极大放大极端大误差**！例：误差 0, 1, 3 pp → MAE=1.33 pp，RMSE=√((0+1+9)/3)=1.83 pp，3pp大错主宰平方误差）。
  - **为什么训练集均值是 MSE 的最优常数基准？(L3 Slide 20 手算验证)**：
    观测收益 `−2%, +1%, +4%`（均值 `+1%`）：常数猜 `0%` → 误差 `−2, 1, 4` → MSE=(4+1+16)/3=**7**；猜 `+1%` → 误差 `−3, 0, 3` → MSE=(9+0+9)/3=**6 (最小!)**；猜 `+2%` → MSE=**7**。微积分证明 `d/dc ∑(y_i−c)^2 = 0 ⇒ c = ȳ`。
- **多重共线性 (Multicollinearity / Near-Collinearity)**：
  - L3 训练期特征高度相关：`VIX` 与 `vol20` 相关 **+0.847**，`VIX` 与 `vol5` **+0.838**，`vol5` 与 `vol20` **+0.824**。
  - **通俗危害**：当 `x_1 ≈ x_2` 时，把 `w_1` 加 +100 同时把 `w_2` 减 −100，预测值 `w_1 x_1 + w_2 x_2` 几乎不变！这意味着损失曲面沿着某个方向几乎是**平的 (Flat direction)**，普通 OLS 回归系数会因极小的数据抖动而剧烈乱跳、严重过拟合！
- **Ridge 回归 (L2 Regularized Linear Regression)**：
  - 目标函数 (sklearn 形式)：<b style="color:#0052CC">L(w) = ∑<sub>i=1</sub><sup>n</sup> (y<sub>i</sub> − ŷ<sub>i</sub>)<sup>2</sup> + α ∑<sub>j</sub> w<sub>j</sub><sup>2</sup></b>（注意：若误差项写 `(1/n)∑`，则等价 `λ = α/n`，如 `n=1485, α=1000 ⇒ λ≈0.67`）。
  - **Hessian 矩阵与强凸性推导 (L3 Slide 23 必背!)**：对中心化后的 X, y（省去截距）：
    <b style="color:#0052CC">∇<sup>2</sup>L(w) = 2 X<sup>T</sup>X + 2α I</b>
    - **四大数学效果**：① 给 Hessian 的**每一个特征值都加上 +2α**（把平底锅弯成碗状，增加曲率 **Curvature**）；② 即使完全共线性（`X^T X` 不可逆/有0特征值），只要 `α > 0` 就保证 **Strong Convexity（严格强凸）** 与**唯一闭式解** <span style="color:#0052CC">w<sup>*</sup> = (X<sup>T</sup>X + αI)<sup>−1</sup> X<sup>T</sup>y</span>；③ 近似共线性时大幅改善条件数 (**Conditioning**)，权重极其稳定！
  - **α 极值规律**：`α → 0` 退化为不稳定 OLS；**`α → ∞` 所有权重 `w → 0`，预测退化为常数训练集均值 Baseline**！`α` 必须在 **Validation** 上用对数网格(`0.01, 0.1, ..., 10^6`)选择（L3 选出 `α = 1,000`）。

## 4. Walk-Forward 评估与 L3 核心实证对照 (L3 & L4)
- **Fixed Model (固定模型)** vs **Walk-Forward (定期前滚重训)**：更新策略必须在看 Test 前先定好！
  - **Rolling Window (滚动窗口)**：保留最近固定长度(如12个月)，每月丢掉最早1个月、加入最新已完成月（适应市场变盘快，但样本较少方差略高）。
  - **Expanding Window (扩展窗口)**：起点固定，不断累积所有历史已完成数据（样本最多方差低，但受久远旧体制影响）。
  - **Exponential Weighting (指数加权)**：保留全部历史，但给越近的样本越大权重。
- <b style="color:#C81E1E">Walk-Forward 必考标签完成陷阱 (L4 Slide 49)</b>：若在 **29 Dec 2023 收盘后**重训 5 日预测模型：
  - 起点 `21 Dec 2023` → 5日标签终点 `29 Dec 2023`（**已完成 → 纳入训练**）；
  - 起点 `22 Dec 2023` → 5日标签终点 `2 Jan 2024`（**尚未完成 → 必须剔除！** 哪怕特征已知，标签还未知！）。
- **L3 2024–2025 测试集核心实证 (RMSE 越低越好, pp)**：
  - **5日收益**：Mean `2.070` ｜ Ridge `2.044` (−1.3%) ｜ RF(深度1) `2.061`（预测线几乎不动，真实收益剧烈波动）。
  - **5日波动率**：Mean `0.605` ｜ 单棵树(深3) `0.672`(输给均值!) ｜ RF(深3) `0.479` ｜ Ridge无VIX(5价格特征) `0.475`(降21.5%) ｜ **Ridge+VIX `0.459`(降24.1%，VIX额外再降3.3%)**。
  - **跨年份差异**：2024基准RMSE `1.742`，2025升至 `2.361`——单一总均值会掩盖不同年份难度差异！

## 5. L3 完整模型对比、Walk-Forward 对比与英文必背词库 (Side 3 Exam Pack)
| 模型 / 设定 | 2023 Val RMSE | 2024–25 Test RMSE | 核心考试洞见 |
|---|---|---|---|
| **5日收益: Mean Baseline** | 1.862 pp | 2.070 pp | 最优常数MSE预测 = 训练均值 +0.207% |
| **5日收益: Ridge (α=1000)** | 1.861 pp | **2.044 pp** | 仅改善1.3%（收益信噪比极低） |
| **5日收益: RF (depth=1)** | ~1.86 pp | 2.061 pp | 验证选极浅树防止拟合收益噪声 |
| **波动率: Mean Baseline** | 0.322 pp | 0.605 pp | 2023较平静，2024–25波动明显放大 |
| **波动率: Single Tree (depth=3)** | 0.259 pp | **0.672 pp** | <b style="color:#C81E1E">测试集输给均值基准！单树高方差典型反例</b> |
| **波动率: RF (depth=3, 200树)** | 0.241 pp | **0.479 pp** | 集成平均大幅降方差，稳定击败均值 |
| **波动率: Ridge (仅5价格特征)** | 0.252 pp | **0.475 pp** | 不含VIX也能降21.5% RMSE |
| **波动率: Ridge (5特征 + VIX)** | 0.241 pp | **0.459 pp** | 降24.1%最优，VIX再额外降3.3% |

| 英文考点词 (L3) | 中文含义与快速识别 |
|---|---|
| **Forecast horizon / Origin** | 预测步长(5交易日) / 预测发出起点 `t` |
| **Lagged / Rolling feature** | 滞后特征 / 向后滚动窗口特征 |
| **Information availability** | 预测时点的信息可用性(收盘前vs收盘后) |
| **Chronological split / Purging** | 按时间切分 / 清除跨划分边界标签样本 |
| **Volatility clustering** | 波动率聚集(大波动后常跟大波动，易预测) |
| **Collinearity / Conditioning** | 多重共线性 / 矩阵条件数(Ridge加2αI改善) |
| **Strong convexity / Shrinkage** | 严格强凸(唯一解) / 权重向0压缩 |
| **Walk-forward (Rolling/Expanding)** | 前滚重训（固定长度滚动 / 起点固定扩展） |

- **英文答题模板① (为什么 Ridge 解决共线性)**: `When features are strongly correlated, the MSE loss has a nearly flat direction so OLS weights are unstable. Adding α∑w_j^2 shifts every Hessian eigenvalue by +2α (∇²L = 2X^TX + 2αI), ensuring strong convexity, better conditioning, and stable weights.`
- **英文答题模板② (解释居中窗口泄露与修复)**: `P.rolling(5, center=True).mean() at day t averages P_{t-2}..P_{t+2}, leaking two future prices. Fix by using a backward window P.rolling(5).mean() (center=False), which only uses P_{t-4}..P_t.`
- **英文答题模板③ (为何收益难预测而波动率好预测)**: `Short-horizon stock returns are dominated by unpredictable news and noise, whereas volatility exhibits strong persistence (volatility clustering), making past volatility and VIX informative predictors.`

---

# Sheet 2 · Side 4 (反面)｜交易规则与执行时间线 · 换手与交易成本 · 回撤与夏普 · 回测偏差

## 5. 信号转仓位与观察/执行时间线 (Trading Rules & Timing, L4)
- **市场术语基础**：**Price Index (价格指数)** 如 S&P 500 只追踪股价、**不含现金分红 (Excludes dividends)**；**Paper Backtest (模拟回测)** 在历史数据上模拟账户盈亏，未下真实订单。
- **Forecast ≠ Position (预测不等于持仓)**：模型输出连续预测值 `ŷ_t`，还需 **Signal-to-Position Rule** 转成账户仓位 `a_t ∈ {0, 1}`（1=100%做多指数 **Long**，0=100%空仓现金 **Cash**，现金假设0利率）。
  - **L4 收益阈值规则**：<b style="color:#0052CC">a<sub>t</sub> = 1{ ŷ<sub>t</sub> > 0.206852% }</b>。<b style="color:#C81E1E">为什么不拿 0% 当阈值？</b> 因为在 2017–22 训练期有 **98.8%** 的 Ridge 预测值都大于 0，用 0 当阈值几乎变成一直满仓(Buy-and-Hold)；用训练集标签均值作阈值才有意义的切换点！
  - **L4 波动率过滤规则**：预测未来波动率 `≤ 0.966%`(训练均值) → 做多(1)，高于均值(市场恐慌大波动) → 躲现金(0)。
- **观察与执行严格时间线 (Observation & Execution Timing 必背!)**：
  1. **第 t 日收盘后 (After close t)**：看到今日收盘 `P_t` 与 `VIX_t` → 算出预测 `ŷ_t` → 决定目标仓位 `a_t`；
  2. **第 t+1 日开盘 (At open t+1)**：按 `a_t` 实际调仓入场/离场；
  3. **第 t+2 日开盘 (At open t+2)**：执行 `t+1` 日收盘后产生的新决策。
  - 因此 `a_t` 真正赚取的持有区间是 **t+1 开盘 → t+2 开盘**（包含隔夜风险）：<b style="color:#0052CC">真实收益 q<sub>t</sub> = O<sub>t+2</sub> / O<sub>t+1</sub> − 1</b>。
- **课堂开盘价代理假设 (Classroom Proxy Assumption, 高频考题!)**：
  - 若手头只有收盘价数据，必须显式假设 **每日开盘价等于前一日收盘价 (`O_{t+1} = P_t`)**，于是代理收益化简为：
    <b style="color:#0052CC">q<sub>t</sub> = P<sub>t+1</sub> / P<sub>t</sub> − 1，   单期毛收益 g<sub>t</sub> = a<sub>t</sub> · q<sub>t</sub></b>
  - **手算例 (L4 Slide 16)**：3 Jan 收盘后信号=Long → 4 Jan开盘(代理3 Jan收 `3824.14`)入场，持有到 5 Jan开盘(代理4 Jan收 `3852.97`) → <span style="color:#0052CC">q<sub>t</sub> = 3852.97 / 3824.14 − 1 = +0.754%</span>。
  - <b style="color:#C81E1E">两大必考陷阱：① 该代理假设抹掉了真实市场中的隔夜跳空(Overnight Gaps)，真实成交价会偏离；② 若把 3 Jan 收盘后算出的信号直接用来吃 3 Jan 当天收益 (P_3/P_2 − 1)，属于致命 Look-ahead Bias！</b>

## 6. 换手率、交易成本与复利财富 (Turnover, Costs & Compounding, L4 必算!)
- **换手率 (Turnover)**：<b style="color:#0052CC">u<sub>t</sub> = |a<sub>t</sub> − a<sub>t−1</sub>|</b>
  - 空仓→满仓(Entry)：`u_t = 1`；满仓→空仓(Exit)：`u_t = 1`；满仓→满仓 或 空仓→空仓：`u_t = 0`（无换手、无交易费）。
- **交易成本三大真实来源 (Transaction Costs)**：
  1. **Bid–Ask Spread (买卖价差)**：买在更高的卖一价(Ask)、卖在更低的买一价(Bid)；
  2. **Brokerage Fees / Commissions (券商佣金与印花税)**：显性手续费；
  3. **Slippage & Market Impact (滑点与市场冲击)**：大单或市价单导致实际成交价劣于预期报价。
- **基点换算 (Basis Points, bp)**：<b style="color:#0052CC">1 bp = 0.01% = 0.0001；  5 bp = 0.05% = 0.0005；  10 bp = 0.10% = 0.001</b>。
- **含成本单期账户净值递推公式 (必背手算!)**：
  设初始财富 `V_0 = 1.00`，单次满仓调仓费率 `c`（课堂取 `c = 0.0005`）：
  <b style="color:#0052CC">V<sub>t+1</sub> = V<sub>t</sub> · (1 − c · u<sub>t</sub>) · (1 + a<sub>t</sub> · q<sub>t</sub>)</b>
  单期净收益率：<b style="color:#0052CC">R<sub>t</sub> = V<sub>t+1</sub>/V<sub>t</sub> − 1 = (1 − c · u<sub>t</sub>)(1 + a<sub>t</sub> · q<sub>t</sub>) − 1</b>
  - **手算例 (L4 Slide 19)**：首次入场 `u=1, c=0.0005, q=+0.007539` → <span style="color:#0052CC">R = (1−0.0005)(1+0.007539) − 1 = 0.9995 × 1.007539 − 1 ≈ +0.704%</span>（5bp 吃掉 0.050 pp；未来离场还要再扣 5bp！）。
- **复利累计收益 (Compounded Cumulative Return)**：
  <b style="color:#0052CC">Cumulative Return = ∏<sub>t=1</sub><sup>T</sup> (1 + R<sub>t</sub>) − 1 = V<sub>T</sub> / V<sub>0</sub> − 1</b>
  - <b style="color:#C81E1E">绝对不能简单相加日收益率！</b>反例：第1天涨 **+10%** (`100→110`)，第2天跌 **−10%** (`110→99`) → 真实累计收益 = <span style="color:#0052CC">1.1 × 0.9 − 1 = −1%</span>，绝不是 `10%−10%=0%`！
  - **成本复利拖累效应 (L4 Slide 30)**：L4 ML收益规则497天换手 **94次**，名义费用和 `94 × 5bp = 4.70%`，但实际毛净收益差高达 **5.49 pp** (`+19.54% → +14.05%`)，因为前期扣掉的本金丧失了后续复利增长！而 **Buy-and-Hold** 仅入场/离场 **2次**换手，5bp 下几乎零损耗 (`46.16% → 46.01%`)。

## 7. 最大回撤 (Drawdown) 与夏普比率 (Sharpe Ratio) (L4 必算+必背!)
- **回撤 (Drawdown) 与最大回撤 (Max Drawdown, MDD)**：衡量投资者从历史最高点到最低谷承受的**最痛账面亏损幅度**：
  <b style="color:#0052CC">D<sub>t</sub> = V<sub>t</sub> / (max<sub>s ≤ t</sub> V<sub>s</sub>) − 1   (≤ 0)，    MDD = min<sub>t</sub> D<sub>t</sub></b>
  - **完整手算模板**：设账户净值序列 `V = [100, 120, 90, 110, 84]`：
    - 截至每日的**历史最高峰 (Running Peak)**：`[100, 120, 120, 120, 120]`；
    - 每日回撤 `D_t`：`[0%, 0%, (90/120−1)=−25%, (110/120−1)=−8.33%, (84/120−1)=−30%]`；
    - 最大回撤：**MDD = −30%**。<b style="color:#C81E1E">易错坑：必须除以“截止 t 的历史峰值”，不能除以初始本金100，也不能偷看未来新高！</b>
- **夏普比率 (Sharpe Ratio) 与年化假设推导 (Sharpe 1994, 必考大题!)**：
  - 定义**日超额收益 (Daily Excess Return)**：<span style="color:#0052CC">e<sub>t</sub> = R<sub>p,t</sub> − R<sub>f,t</sub></span>（组合净收益 − 无风险利率；课堂零利率假设下 `R_f = 0`）。
  - 设 `e_t` 样本日均值 `μ`、日标准差 `σ`，则日夏普：<b style="color:#0052CC">S<sub>daily</sub> = μ / σ</b>。
  - **年化公式与推导 (假设一年 N = 252 个交易日)**：
    - **核心前提假设 (Annualization Assumptions 必背英文词!)**：假设日超额收益 **i.i.d. (独立同分布)** 或至少 **serially uncorrelated (序列无自相关 / 零自相关)** 且均值/方差稳定，那么跨 N 天的收益和满足**均值线性相加、方差线性相加**：
      <b style="color:#0052CC">μ<sub>annual</sub> = N·μ，   σ<sub>annual</sub><sup>2</sup> = N·σ<sup>2</sup> ⇒ σ<sub>annual</sub> = √N · σ</b>
      <b style="color:#0052CC">S<sub>annual</sub> = μ<sub>annual</sub> / σ<sub>annual</sub> = (N·μ) / (√N·σ) = √N · S<sub>daily</sub> ≈ 15.87 × S<sub>daily</sub></b>
  - <b style="color:#C81E1E">年化假设何时失效？(高分加分点!)</b>：① 若策略收益存在 **Positive Autocorrelation (正自相关)**（如平滑估值/低流动性资产），真实年化方差 `> Nσ^2`，乘 `√252` 会**虚高/高估夏普**！② 若存在 **Negative Autocorrelation (负自相关/均值回归)**，`√252` 会**低估夏普**；③ 收益有剧烈偏态/黑天鹅厚尾时，仅用标准差会低估极端尾部风险。
  - **经验量级**：年化 `≈1` 良好，`≈2` 优秀，`≈3` 卓越；巴菲特40年长期 Sharpe `0.79`、美股长期 `0.49`。<b style="color:#C81E1E">仅2年回测高夏普绝不能证明策略长期优越！</b>

## 8. 经典策略对比、四大回测偏差与 Damodaran 原罪 (L4 必背!)
- **三大简单价格规则 (收盘看信号、次日开盘交易)**：
  1. **200-day Trend**：收盘 > 近200日均价 → 满仓，否则现金（L4 2024–25 净收益 `+38.65%`, MDD `−10.32%`, **Sharpe 1.447** 风险调整最优！）。
  2. **Bollinger Mean Reversion**：收盘跌破 `MA20 − 2·SD20` 做多，反弹回 `MA20` 平仓现金，中间保持原仓位（`+11.59%`, Sharpe `0.542`）。
  3. **20/10-day Breakout**：突破前20日最高收盘做多，跌破前10日最低收盘平仓（`+12.17%`, Sharpe `0.730`）。
- **L4 ML 收益规则为何大幅跑输 Buy-and-Hold (`+14.05%` vs `+46.01%`)？** ① 仅 **28%** 时间持仓，而它避开的空仓期指数平均依然涨 **+0.059%/期**，严重踏空牛市；② **94次**频繁换手在 5bp 下被磨掉 5.49pp（10bp 下更跌至 `+8.81%`）。而 **Past-Vol Filter**（10次换手, Sharpe `1.369`, MDD `−9.22%`）反倒比复杂的 **ML Vol Filter**（44次换手, Sharpe `1.174`）更稳！

### 四大回测偏差与控制 (Backtest Biases, L4 Slide 44 必背英文术语!)
| 英文术语 & 中文 | 核心含义与经典错误案例 | 正确控制方法 (Control) |
|---|---|---|
| **Look-ahead Bias 前视偏差** | 用了决策时刻尚不可知的未来信息（全样本标准化、居中rolling、收盘信号吃当天收益、未Purge跨边界标签） | 严格按信息时间戳对齐；只在Train上fit缩放/填充；边界Purging |
| **Survivorship Bias 幸存者偏差** | 用**今天**的S&P 500成分股去回测2017年，遗漏了期间破产退市的失败公司，人为虚高历史收益 | 使用每个历史时点当时真实的成分股 (**Point-in-Time membership**) |
| **Selection / Data-Mining Bias 选择/数据挖掘偏差** | 在测试期狂试上百个参数/阈值挑最优（L4 Slide 46 故意在24–25测202个阈值把Sharpe从0.597虚抬到1.402，本质只是精准躲过1天−3.46%暴跌！） | 在 Validation 选规则与阈值；记录全部尝试次数；保留未触碰的独立 Test 期 |
| **Execution Error 执行误差** | 把收盘价代理当作真实可成交价，忽略隔夜跳空、价差、滑点、延迟、市场冲击与流动性容量 | 用真实开盘/成交价、显式计入多档成本敏感度(0/5/10bp)与执行延迟 |

- **Damodaran 回测六大原罪 (6 Cardinal Sins)**：① 用个案轶事(**Anecdotes**)代替系统证据；② 无独立样本外评估期；③ 非代表性样本(**Unrepresentative samples**)；④ **把牛市大盘上涨误当策略选股技能**；⑤ 不调整风险直接比绝对收益；⑥ 把相关性当因果。**另四罪**：数据挖掘、幸存者偏差、遗漏交易费用、假定执行无摩擦可行。

## 9. L4 策略全对比、成本敏感度与英文必背词库 (Side 4 Exam Pack)
| 2024–25 策略 (5bp成本) | 净收益 | Max DD | 年化Sharpe | 持仓占比 |
|---|---|---|---|---|
| **Buy-and-Hold** (2次调仓) | **+46.01%** | −18.90% | 1.278 | 100.0% |
| **200-day Trend** | +38.65% | −10.32% | **1.447** | 91.5% |
| **Past-Vol Filter** (10次) | +31.45% | **−9.22%** | 1.369 | 79.9% |
| **ML Vol Filter** (44次) | +25.03% | −9.90% | 1.174 | 76.9% |
| **ML Return Rule** (94次) | +14.05% | −15.23% | 0.597 | 28.0% |
| **Bollinger / 20-10 Breakout** | +11.6% / +12.2% | −10.8% / −11.3% | 0.54 / 0.73 | 15% / 61% |

- **费率敏感度 (Cost Sensitivity, 0bp / 5bp / 10bp)**：ML 收益规则 `+19.54% → +14.05% → +8.81%`（换手高极脆弱！）；Buy-and-Hold `+46.16% → +46.01% → +45.87%`（几乎不受影响！）。

| 英文考点词 (L4) | 中文含义与快速识别 |
|---|---|
| **Signal-to-position rule** | 预测信号转仓位规则(`a_t ∈ {0, 1}`) |
| **Next-open execution / Proxy** | 次日开盘执行 / 收盘价代理开盘(`O_{t+1}=P_t`) |
| **Overnight gap** | 隔夜跳空(代理假设忽略的真实风险) |
| **Turnover / Basis point (bp)** | 换手率 `\|a_t - a_{t-1}\|` / 基点(1bp=0.01%) |
| **Bid-ask spread / Slippage** | 买卖价差 / 滑点(成交价劣于预期报价) |
| **Gross vs Net return** | 毛收益(扣费前) vs 净收益(扣费后) |
| **Compounded wealth** | 复利财富 `∏(1+R_t)` (绝非日收益相加) |
| **Maximum drawdown (MDD)** | 相对历史最高峰的最大回撤幅度 |
| **Annualization assumptions** | 夏普年化假设(252日, 独立/无自相关) |
| **Look-ahead / Survivorship / Selection** | 前视偏差 / 幸存者偏差 / 选择偏差 |

- **英文答题模板① (解释为何要乘 √252 及其局限)**: `Annualizing the daily Sharpe ratio by √252 assumes 252 trading days per year and that daily excess returns are i.i.d. (or serially uncorrelated) with constant mean and variance, so μ_ann = 252μ and σ_ann = √252 σ. Positive autocorrelation understates true annual variance and inflates the annualized Sharpe.`
- **英文答题模板② (解释测试期选阈值的危害)**: `Selecting a trading threshold to maximize 2024–2025 test Sharpe turns the test period into part of model fitting (selection bias / data mining). The reported result overstates out-of-sample performance and requires fresh unseen data.`
