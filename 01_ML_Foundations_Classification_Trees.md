# Sheet 1 · Side 1 (正面)｜ML三大范式 · 金融建模流程 · 数据预处理 · 线性与逻辑回归

> **配色图例**：黑色=基础概念/通俗解释 ｜ **加粗**=核心术语与英文词 ｜ <b style="color:#0052CC">蓝色=公式 / 手算步骤 / 代码</b> ｜ <b style="color:#C81E1E">红色=高频考点 / 易错坑 / 避雷</b>

## 1. 三大机器学习范式 (Three Types of Learning, L1)
- **通俗理解**：机器学习 (Machine Learning) 就是让程序从历史数据或试错经验中自动总结规律，而不是靠人硬写死规则（比如硬写“金额>HK$500就报警”会漏掉小额欺诈、误杀大额正常消费）。
- **判别黄金法则**：看题目给你的 **Information & Feedback（信息与反馈形式）**，而不是看输出长什么样！<b style="color:#C81E1E">经典考题陷阱：“根据专家历史标注的买卖记录学习何时买/卖” → 答案是 Supervised Learning（因为专家动作就是标准答案 label，不是通过环境交互试错得来的，绝不是 RL!）</b>

| 范式 (Paradigm) | 训练数据/反馈 (Feedback) | 目标 (Aim) | 典型金融场景 & 辨析要点 |
|---|---|---|---|
| **Supervised Learning 监督学习** | 有**标准答案 Label y** 的历史样本 `(x, y)` | 给定新特征 `x`，预测未知答案 `y`（离散类=**Classification**；连续数=**Regression**） | ① **Fraud detection** 支付欺诈(分类)；② 读新闻判正/负/中性情感 **Sentiment**(分类)；③ 预测下周涨跌幅(回归)；④ **Option pricing** 期权参考模型定价(数值标签→回归)；⑤ 模仿专家历史交易记录(分类) |
| **Unsupervised Learning 无监督学习** | 只有观测特征 `x`，**无任何标准答案 (No supplied labels)** | 发现数据内部隐藏结构、相似分组 (**Clustering 聚类**) 或异常点 (**Anomaly detection**) | ① 按历史涨跌方向给股票分组揭示**隐藏风险集中 (Hidden risk concentration)**（如2008危机同跌、Tola 2008 NYSE研究证明聚类改善后续风险估计）；② 无标签新闻按主题聚类；③ 找异常交易(<b style="color:#C81E1E">注意：Unusual/Anomalous ≠ Automatically Fraudulent! 异常只提示复核</b>) |
| **Reinforcement Learning (RL) 强化学习** | 智能体采取动作 **Action** → 获得环境反馈 **Reward/Consequence** 与新状态 **Next State** | 序列化决策 (**Sequential decisions**)，学策略 (**Policy**) 最大化长期累计收益 | ① **Optimal trade execution 最优执行**：L1 三轮卖6股游戏（需兼顾当前价、新闻、**剩余股数**、**剩余轮数**；Nevmyvaka 2006 NASDAQ实验降执行成本27–36%）；② 模拟器试错交易比较总财富；③ 动态资产调仓 |

- **预测 vs 决策 (Prediction vs Decision)**：预测(Forecast)只回答“未来价格/欺诈概率是多少”，事后可与真实值对比误差；决策(Action)回答“现在卖几股/是否拦截”，必须结合**目标(Goal)、业务成本、当前持仓与截止期限**。
- **事后诸葛亮陷阱 (Hindsight Bias, L1卖6股游戏)**：两段历史前两轮价格完全一样(10→9)且新闻相同，第3轮续约涨到12(死等赚72)、解约跌到7(死等只赚42)。<b style="color:#C81E1E">英文答题句：Judge a decision using the information available when it was made, not hindsight outcomes.</b>（必须按做决定当时的已知信息评判策略，不能用事后结果马后炮！）
- **令人信服的证据 (Convincing Evidence)**：必须匹配任务——欺诈看新样本上的**漏报(missed fraud)+误报(false alarms)**；聚类看能否改善**后续风险估计(later risk estimates)**；RL看新时期相对**固定基准(fixed benchmark)**的收益。

## 2. 金融 ML 建模与评估完整流程 (ML Workflow, L1–L3)
考试常让你“设计一个金融预测任务”（如 L1 Slide 36：月末1月31日预测哪些客户2月会逾期还款），按以下 **6 步模板**作答拿满分：
1. **Prediction Time（预测时点）**：明确何时做预测（如 31 Jan 收盘/月末），**严守 Information Availability（信息可用性）**——只用该时点及之前已公开的数据。<b style="color:#C81E1E">必须主动指出要排除的“诱人泄露特征”(Tempting Leaky Input)：如2月的逾期记录绝不能放进1月末特征！</b>
2. **Features x & Label y（特征与标签）**：特征是当下已知描述（过往逾期次数、1月31日余额）；标签是未来揭晓的答案（2月是否至少1次逾期），必须等 **Label Maturity（标签成熟期）** 结束后才能确认（2月底后）。
3. **Baseline（简单基准）**：用来验证复杂模型是否真的学到了东西！分类默认用 **Majority-class / No-alert Baseline**（全预测不违约/正常，如欺诈数据284,807笔含492笔欺诈，全猜正常准确率高达 **99.83%** 但抓0个欺诈！）；回归用 **Training Mean** 或 **Persistence（持续性基准：预测明天=今天）**。
4. **Data Splitting（数据划分三件套）**：
   - **Training Set (训练集)**：拟合模型参数（权重 w、截距 b、树分裂点）与**全部预处理统计量**（均值、方差、中位数、众数、编码映射）。
   - **Validation Set (验证集)**：比较不同模型、挑选超参数（正则强度 λ/α、树深度 `max_depth`、训练轮数 epoch）以及**报警阈值 t**。
   - **Test Set (测试集)**：**冻结所有选择(Frozen Choice)后仅打开一次**报告泛化性能。<b style="color:#C81E1E">绝不能看Test结果回头调参/改阈值，否则Test变成拟合的一部分(Selection Bias/Test Leakage)！</b>
   - **切分方式**：截面独立样本(i.i.d.)可用 **Stratified Split (`stratify=y`)** 保持各折正例比例一致（如L2 60/20/20 划18k/6k/6k）；<b style="color:#C81E1E">涉及时间先后/未来预测必须 Chronological Split（按时间严格先后切分），禁止随机打乱！</b>
5. **Generalization vs Memorization（泛化 vs 死记硬背）**：L1 金额阈值训练6笔（HK$100错3、HK$500错2、HK$1000错3→选500），测6笔新交易对4/6。死背训练标签可在训练集拿6/6，但对新交易毫无规则可言（**Overfitting 过拟合**）。

## 3. 数据清洗与特征预处理 (Data Preparation, Tut1 & Ass1)
基础薄弱必懂：原始金融表格脏、偏、含文字、量纲差十万倍，直接喂给模型会报错或崩溃！
- **缺失值处理 (Missing Values / NaN)**：`df.isna().sum()` 查每列缺失数，`df.isna().mean()` 查缺失比例。
  - **填补 (`SimpleImputer` / `.fillna()`)**：数值列常用**训练集**中位数(`median`，抗异常值)或均值(`mean`)；类别列用**训练集**众数(`most_frequent` / `.mode()[0]`)。若整列是无法填补的唯一ID(如 `TranNo` 有2456个不同字符串)直接删除列 `df.drop(columns=['TranNo'])`；少量坏行可 `df.dropna()`。
- **右偏分布与异常值 (Skewed Data & Outliers)**：
  - 交易金额均值33.42、中位数4.65、最大值4060.36 → 极度右偏！用 <b style="color:#0052CC">log(x + 1) (`np.log1p`)</b> 压缩极端大值、使分布更对称线性。
  - **五数概括 (5-number summary)**：`x_min, Q1(25%), Q2(50% median), Q3(75%), x_max`，四分位距 <span style="color:#0052CC">IQR = Q3 − Q1</span>，箱线图(Boxplot)异常值常定义为 `< Q1 − 1.5·IQR` 或 `> Q3 + 1.5·IQR`。
  - <b style="color:#C81E1E">金融高频考点：为什么欺诈检测中绝不能自动删除大额 Outliers？</b> 因为大额交易中正常与欺诈高度重叠（Tut1中≥200大多是红旗欺诈），粗暴删异常会删掉最关键的欺诈样本和真实大客户！
- **类别编码 (Categorical Encoding)**：线性模型/NN 只认数字，需把字符串转数字。有序类别可用字典 `.map()` 或 `OrdinalEncoder`；无序名义类别(如卡组织 Visa/Mastercard)优先用 **One-Hot Encoding (`OneHotEncoder(handle_unknown='ignore')`)** 生成0/1哑变量，避免模型误以为 “Mastercard=2 > Visa=1”。
- **特征缩放 (Feature Scaling)**：不同列量纲差异大（如金额100,000 vs 次数2），梯度下降与L2正则会严重失衡！
  - **Standardization 标准化 (`StandardScaler`)**：<b style="color:#0052CC">z = (x − μ<sub>train</sub>) / σ<sub>train</sub></b>（均值变0、标准差变1）。
  - **Normalization 归一化 (`MinMaxScaler`)**：<b style="color:#0052CC">x' = (x − x<sub>min</sub>) / (x<sub>max</sub> − x<sub>min</sub>)</b>（压到 [0, 1]）。
  - <b style="color:#C81E1E">防泄露铁律：只在 Train 上 `.fit_transform(X_train)`，在 Val/Test 上只调用 `.transform(X_val)`！用全数据集统计量缩放 = Look-ahead Leakage！</b>
- **Pearson 相关系数 (`np.corrcoef`)**：衡量两变量**线性相关**方向与强弱(−1到+1)；接近0仅表示无线性关系，**不代表无非线性关系**！

## 4. 线性回归 vs 逻辑回归 (Linear & Logistic Regression, L2)
| 对比维度 | Linear Regression 线性回归 | Logistic Regression 逻辑回归 |
|---|---|---|
| 预测目标 y | 连续数值 (Continuous, 如波动率/收益) | 二元事件 Binary `y ∈ {0, 1}` (违约/欺诈) |
| 数学公式 | <span style="color:#0052CC">ŷ = b + w<sub>1</sub>x<sub>1</sub> + ⋯ + w<sub>d</sub>x<sub>d</sub></span> | <span style="color:#0052CC">z = b + w<sup>T</sup>x,   p = σ(z) = 1 / (1 + e<sup>−z</sup>)</span> |
| 输出含义 | 任意实数预测值 `ŷ ∈ (−∞, +∞)` | 正类发生概率 `p = P(y=1\|x) ∈ (0, 1)` |
| 拟合损失 | 均方误差 **Squared Error (MSE)** | 对数损失 **Log Loss (Binary Cross-Entropy)** |

### Sigmoid 函数、线性得分 z 与赔率 (Odds) 必考精讲
- **为什么二分类不能直接用线性回归？** 线性得分 `z = b + w^T x` 取值范围是 `(−∞, +∞)`，会算出负数或大于1的荒谬概率。**Sigmoid 函数**把任意实数平滑压进 `(0, 1)`：
  <b style="color:#0052CC">σ(z) = 1 / (1 + e<sup>−z</sup>)</b>，满足对称性 <span style="color:#0052CC">σ(−z) = 1 − σ(z)</span>，导数 <b style="color:#0052CC">σ'(z) = p(1 − p)</b>。
- **必背数值锚点**：<span style="color:#0052CC">z=0 → p=0.500 (此处曲线最陡, 斜率0.25)；z=+2 → 0.881；z=−2 → 0.119；z=+0.1 → 0.525；z=+0.5 → 0.6225</span>。远离0时曲线变平（**Saturation 饱和**，p变化极慢）。
- **Log-Odds (Logit) 与权重含义**：<b style="color:#0052CC">ln(p / (1−p)) = z = b + w<sup>T</sup>x</b>。
  - **+1 法则**：线性得分 z 每增加 **+1**，事件赔率 **Odds = p/(1−p)** 乘以 **e ≈ 2.718**！
  - 截距 `b` 决定基准分数；权重 `w_j` 表示特征 `x_j` 每增加 1 个单位对得分 z 的影响。<b style="color:#C81E1E">注意：w_j 大小取决于特征单位（港元 vs 千港元差1000倍），且符号只反映模型内相关性(Association)，不代表因果(Causation)！</b>
- **手算例题 (L2 Slide 9 傻瓜步骤)**：已知 <span style="color:#0052CC">z = −3 + 1·x<sub>1</sub> + 2·x<sub>2</sub> + 0.2·x<sub>3</sub></span>（x<sub>1</sub>=金额/千港元, x<sub>2</sub>=是否新设备0/1, x<sub>3</sub>=近1小时笔数）。
  - 案例1：HK$700 (x<sub>1</sub>=0.7)、新设备(x<sub>2</sub>=1)、2笔(x<sub>3</sub>=2) → <span style="color:#0052CC">z = −3 + 0.7 + 2(1) + 0.2(2) = +0.1 ⇒ p = 1/(1+e<sup>−0.1</sup>) ≈ 0.525</span>。
  - 案例2（改为熟悉设备 x<sub>2</sub>=0）：<span style="color:#0052CC">z = −3 + 0.7 + 0 + 0.4 = −1.9 ⇒ p = 1/(1+e<sup>1.9</sup>) ≈ 0.130</span>。

## 5. 分类损失函数、梯度下降与 L2 正则化 (L2)
- **Log Loss (Binary Cross-Entropy, BCE)**：<b style="color:#0052CC">ℓ(y, p) = −y ln(p) − (1−y) ln(1−p)</b>
  - **通俗理解**：当真值 `y=1` 时只看 `−ln(p)`，你给的 `p` 越接近 1，损失越接近 0；当真值 `y=0` 时只看 `−ln(1−p)`，你给的 `p` 越接近 0，损失越接近 0。
  - 典型数值(y=1)：<span style="color:#0052CC">p=0.9 → 0.105；p=0.5 → ln2 ≈ 0.693；p=0.1 → 2.303；p=0.01 → 4.605</span>。
- **为什么训练用 Log Loss 而不用 0–1 错分计数？(高频简答题!)**
  1. **0–1 Loss (Mistake count)**：只看 p 是否过 0.5，对置信度瞎眼(`p=0.51` 与 `p=0.99` 均算0错)；更致命的是它是阶梯函数，**几乎处处导数为0、在0.5处跳变，梯度下降完全推不动！**
  2. **Brier Loss** <span style="color:#0052CC">(y − p)<sup>2</sup></span>：光滑有界(最大1)，奖励诚实概率；
  3. **Log Loss**：光滑可微且凸，**对“极度自信但预测错了”(Confident Wrong Prediction) 施加极重惩罚**(`p→0`时`−ln p → +∞`)，迫使模型输出校准(Calibrated)的概率。
- **梯度下降 (Gradient Descent)**：<b style="color:#0052CC">β<sub>k+1</sub> = β<sub>k</sub> − η ∇L(β<sub>k</sub>)</b>。通俗理解：梯度 `∇L` 指向山坡最陡上升方向，所以乘负号沿反方向下山，步长由学习率 **Learning Rate η** 控制。
- **过拟合与 L2 正则化 (Overfitting & Regularization)**：
  - 目标函数：<b style="color:#0052CC">Objective = (1/n) ∑<sub>i</sub> ℓ(y<sub>i</sub>, p<sub>i</sub>) + λ ∑<sub>j</sub> w<sub>j</sub><sup>2</sup></b>
  - **通俗理解**：权重太大模型就太灵活，容易把训练集的随机噪声也背下来（Train loss 持续下降但 Val loss 反弹上升 = **Overfitting**）。加 `λ∑w_j^2` 相当于给大权重“收税”，迫使权重保持温和；若 `λ` 太大，权重都被压扁成0，连真规律也学不会（**Underfitting 欠拟合**）。最优 `λ` 在 **Validation** 上挑。
  - <b style="color:#C81E1E">3大必考细节：① 偏置/截距 b 通常不惩罚；② 加 L2 惩罚前必须先在训练集上标准化特征(Scale numeric features)，否则量纲大的特征权重天然小，逃避了惩罚；③ Sklearn `LogisticRegression(C=...)` 中 C = 1/λ，C 越小正则越强！</b>

---

# Sheet 1 · Side 2 (反面)｜阈值与混淆矩阵 · 成本最优阈值 · 决策树 · 随机森林 · 类别不平衡

## 6. 概率转警报、混淆矩阵与核心评估指标 (L2 必考手算!)
- **预测概率 vs 报警规则彻底分离**：模型只负责输出概率 `p`；报警规则是 **Alert if p ≥ t**（阈值 Threshold `t`）。
  - <b style="color:#C81E1E">高频考题(L2 Slide 24)：若模型给某交易算出 p=0.30，我们把阈值 t 从 0.50 降到 0.20，什么变了？什么没变？</b>
  - 答：① **估计概率 p 不变(仍为0.30)**，也不需要重训模型；② **决策变了**(从 No Alert 变成 Alert)，整体警报数增加、Recall 上升或不变、FP 上升或不变；③ 阈值 `t` 必须在 **Validation Set** 上根据业务成本与审核容量选定！

### 混淆矩阵 (Confusion Matrix) 与全部指标公式
| 预测决策 \ 真实情况 | Actual Positive / 欺诈 (y=1) | Actual Negative / 正常 (y=0) |
|---|---|---|
| **Alert / 预测正 (ŷ=1)** | **TP (True Positive)** 抓对欺诈 | **FP (False Positive)** 误报/虚惊(耗审核人力) |
| **No Alert / 预测负 (ŷ=0)** | **FN (False Negative)** 漏网欺诈(真金白银损失) | **TN (True Negative)** 正确放行 |

- **Accuracy (准确率)**：<b style="color:#0052CC">(TP + TN) / Total</b>。<b style="color:#C81E1E">极不平衡数据下极具欺骗性！</b>如1,000笔交易含10笔欺诈，永远不报警的蠢规则 Accuracy=99%，但 Recall=0%！英文答题：`High accuracy hides a useless detector under class imbalance.`
- **Precision (精确率 / 查准率)**：<b style="color:#0052CC">TP / (TP + FP)</b> — 通俗问：“我发出的警报里，有多少是真的欺诈？”（衡量审核效率/误报多不多）。
- **Recall (召回率 / 查全率 / TPR)**：<b style="color:#0052CC">TP / (TP + FN)</b> — 通俗问：“所有真实欺诈中，我抓到了多少比例？”（衡量漏报严不严重）。
- **F1-Score**：<b style="color:#0052CC">2 · (Precision · Recall) / (Precision + Recall) = 2TP / (2TP + FP + FN)</b>（精准率与召回率的调和平均，二者都高 F1 才高）。
- **FPR (False Positive Rate 假阳率)**：<b style="color:#0052CC">FP / (FP + TN)</b> — 正常交易中被错拦的比例。
- **L2 10样本阈值手算全演练 (Slide 21–22 照搬考题!)**：
  给定10个验证样本 `(p, y)`：`(.90,1), (.80,0), (.70,1), (.60,0), (.40,1), (.30,0), (.20,0), (.10,1), (.05,0), (.02,0)`（共4个真欺诈、6个正常），设 **Cost = 1×FP + 10×FN**：
  - `t = 0.50`（前4个报警）：TP=2, FP=2, FN=2 → Precision=2/4=**50%**, Recall=2/4=**50%**, Cost=1(2)+10(2)=**22**。
  - `t = 0.20`（前7个报警）：TP=3, FP=4, FN=1 → Precision=3/7=**43%**, Recall=3/4=**75%**, Cost=1(4)+10(1)=**14**。
  - `t = 0.10`（前8个报警）：TP=4, FP=4, FN=0 → Precision=4/8=**50%**, Recall=4/4=**100%**, Cost=1(4)+10(0)=**4 (成本最低!)**。
  - <b style="color:#C81E1E">两大隐藏考点：① 降阈值时 Recall 必然单调不降，但 Precision 可以先降后升(50%→43%→50%)，不是单调的！② 若加了审核容量约束“最多审4条”，则 t=0.20(7条) 和 t=0.10(8条) 均不可行，只能选 t=0.50！</b>

### 期望成本最小化推导最优阈值 t* (L2 Slide 48 必背!)
设概率 `p` 校准准确，正确判断成本=0，误报成本 `C_FP`，漏报成本 `C_FN`：
- 报警的期望成本：<span style="color:#0052CC">E[Cost(Alert)] = (1 − p) · C<sub>FP</sub></span>（只有当它其实是正常时才付误报费）
- 不报警的期望成本：<span style="color:#0052CC">E[Cost(No Alert)] = p · C<sub>FN</sub></span>（只有当它其实是欺诈时才付漏报费）
- 令报警更划算 `(1−p)C_FP ≤ p C_FN` ⇒ 解得理论最优阈值：
  <b style="color:#0052CC">Alert when  p ≥ t<sup>*</sup> = C<sub>FP</sub> / (C<sub>FP</sub> + C<sub>FN</sub>)</b>
  - 例：`C_FP = 1, C_FN = 10` → <span style="color:#0052CC">t<sup>*</sup> = 1 / (1 + 10) = 1/11 ≈ 0.091</span>（漏报越贵，阈值越低，宁可多审也不漏抓！）。
- **ROC vs Precision-Recall (PR) 曲线**：
  - **ROC Curve**：横轴 FPR、纵轴 TPR(Recall)；**ROC AUC** 总结整体排序能力（随机把正例排在负例前的概率），但在极度不平衡数据中因 TN 巨大导致 FPR 极小，ROC 容易偏乐观。
  - **PR Curve**：横轴 Recall、纵轴 Precision，直接聚焦正类与警报质量，**极不平衡场景(欺诈/违约)更具参考价值**。<b style="color:#C81E1E">注意：AUC 仅评价排序(Ranking)，真正上线仍需选定阈值 t！</b>

## 7. 决策树 (Decision Trees) 与贪心分裂手算 (L2 必考!)
- **通俗理解**：就像医生问诊或银行风控流程图，从根节点一路问“是不是新设备？”、“金额≤500吗？”，把样本分进各个叶子(Leaf)。
  - **分类树 (Classification Tree)**：叶子输出该叶内训练样本的**正类占比** `p = 正例数 / 叶样本数`。<b style="color:#C81E1E">样本很少的小叶子(Small leaves)概率估计极不可靠、易过拟合！</b>
  - **回归树 (Regression Tree)**：叶子输出该叶内训练样本目标值 `y` 的**均值(Mean)**（最小化叶内平方误差）。
- **如何量化一个节点有多“混杂”？不纯度指标 (Impurity)**：
  设节点内正类比例为 `q ∈ [0, 1]`（负类为 `1−q`）：
  1. **Gini Impurity (基尼不纯度)**：<b style="color:#0052CC">G(q) = 1 − q<sup>2</sup> − (1−q)<sup>2</sup> = 2q(1 − q)</b>（多类推广：`1 − ∑ q_k^2`）
  2. **Entropy (信息熵, 单位 bits)**：<b style="color:#0052CC">H(q) = −q log<sub>2</sub>(q) − (1−q) log<sub>2</sub>(1−q)</b>（约定 `0 log 0 = 0`）
  - **必背锚点**：纯节点 `q=0` 或 `1` → <span style="color:#0052CC">G=0, H=0</span>；`q=1/4` 或 `3/4` → <span style="color:#0052CC">G=2(0.25)(0.75)=0.375, H=0.811</span>；最混杂 `q=1/2` → <span style="color:#0052CC">G=0.500, H=1.000</span>。
- **分裂评分与不纯度下降 (Weighted Child Impurity & Impurity Reduction)**：
  父节点 `n` 条分成左 `n_1`、右 `n_2` 条：
  <b style="color:#0052CC">I<sub>split</sub> = (n<sub>1</sub>/n) I<sub>1</sub> + (n<sub>2</sub>/n) I<sub>2</sub>，   ΔI = I<sub>parent</sub> − I<sub>split</sub></b>（选使 `I_split` 最小 / `ΔI` 最大的特征和切分点）。
- **L2 8样本分裂手算完整模板 (Slide 26–31)**：
  父节点 8 条（4欺诈4正常 → `q=0.5`, `G_parent=0.5`）：
  - 候选A `New device?`：左子4条(1诈3正, `q=1/4`, `G1=0.375`)；右子4条(3诈1正, `q=3/4`, `G2=0.375`) → <span style="color:#0052CC">G<sub>split</sub> = (4/8)(0.375)+(4/8)(0.375) = 0.375，ΔG = 0.5 − 0.375 = 0.125</span>。
  - 候选B `Amount ≤ 500?`：左子4条(2诈2正, `G1=0.5`)；右子4条(2诈2正, `G2=0.5`) → <span style="color:#0052CC">G<sub>split</sub> = 0.5，ΔG = 0</span>。
  - **结论**：选 `New device?` 作为根节点，再在每个子节点递归重复！
- **贪心局限与树复杂度控制 (Complexity Controls)**：
  - <b style="color:#C81E1E">Greedy Heuristic 局限：每步只挑当前一步最优分裂，不保证整棵树达到全局最优！</b>
  - **过拟合规律**：树越深，训练准确率直奔100%，但验证集在合适深度后开始下跌（L2 UCI 信用数据：`max_depth=4` 验证最优 81.4% vs 基准77.9%，测试 82.3% 准确率但仅 **35.0% 违约召回率**）。深树对单条训练数据极其敏感（**High Variance 高方差**）。
  - **三大防过拟合开关**（均在 Validation 上选）：① `max_depth`（限制最大深度）；② `min_samples_leaf` / `min_samples_split`（防止切出极小噪声叶子）；③ **Pruning 剪枝**（剪掉收益不抵复杂度的子树）。

## 8. Bagging 与随机森林 (Random Forest, L2)
- **通俗理解**：单棵深树像一个偏激的专家（看错1条数据就可能完全改变判断，**方差高**）。随机森林造出几百棵“背景和视角都各不相同的树”集体投票/平均，错误互相抵消，结果极其稳健！
- **两大随机性来源 (必背!)**：
  1. **Bagging (Bootstrap Aggregating)**：对每棵树，从 `n` 条训练样本中**有放回抽样 (Sampling with replacement)** `n` 次构成 Bootstrap 样本（每棵树约看到 63.2% 唯一样本，部分样本重复、约 36.8% 未被抽中叫 Out-of-Bag）。
  2. **Random Feature Subsampling (随机特征子集)**：每棵树在**每一个分裂节点**不是看全部特征，而是重新随机抽取一个特征子集(`max_features`)并在里面找最优分裂！
  - <b style="color:#C81E1E">高频简答题：为什么 Bagging 之外还要加随机特征子集？</b>
  - 答：如果只做 Bootstrap，极强的核心特征（如“是否新设备”）几乎在每棵树的根节点都会被选中，导致所有树长得一模一样（高度相关），平均多棵相同的树几乎不能降方差！随机特征强迫树之间**去相关 (Decorrelate trees)**，当各树犯的错彼此不同时，平均降方差效果最大！
- **预测聚合与抗噪手算 (L2 Slide 36–37)**：
  - 分类：平均各树叶概率（如3棵树输出 `0.20, 0.60, 0.80` → <span style="color:#0052CC">p = (0.20+0.60+0.80)/3 = 0.533</span>）；回归：平均各树预测值。
  - 若改动1条训练记录仅把 Tree 1 从 `0.20` 推到 `0.50`，森林预测仅从 `0.533` 温和变动到 `0.633`（敏感度缩小为 1/M）。

## 9. 类别不平衡、交叉验证与模型横向对比 (L2, Tut1, Ass1)
- **不平衡数据 (Class Imbalance) 三板斧**：
  1. **调阈值 t**（最优先！不扭曲真实概率分布）；
  2. **加类别权重 (`class_weight='balanced'`)**（训练损失里加大少数类错分权重）；
  3. **过采样 / 合成样本 (`SMOTE` / `SMOTENC`)**：SMOTE 在少数类近邻间做线性插值造假样本；含数值+类别混合特征用 `SMOTENC`。<b style="color:#C81E1E">两大必考陷阱：① 只能对 Training Set 重采样，严禁动 Val/Test（否则验证集分布失真且泄露）；② SMOTE 生成的不是真实观测交易，常提高 Recall 但可能拉低 Precision！</b>
- **k-Fold Cross-Validation (`cross_val_score`)**：把训练集均分 k 份，轮流用 1 份做验证、k−1 份做训练，取 k 次均值选超参。诊断：**Train差+Val差=Underfit(模型太弱)**；**Train好+Val差=Overfit**；**都好=泛化佳**。选完超参后可用整个训练集重训最终模型。<b style="color:#C81E1E">普通随机 k-Fold 只适用 i.i.d. 数据，严禁用于时间序列！</b>

| 特性 | Logistic / Ridge 线性模型 | Decision Tree 决策树 | Random Forest 随机森林 |
|---|---|---|---|
| 规律形态 | 特征的线性加权和(直线/超平面) | 逐层条件分支(轴平行矩形) | 多棵树分段平均(更平滑稳健) |
| 特征交互 | **不会自动学**，需手动构造 `x1*x2` | **自动学习**高阶交互 | 自动学习交互且方差大幅降低 |
| 特征缩放 | **需要**(尤其配合L2正则/GD) | **不需要**(单调变换不改排序) | **不需要** |
| 偏差与方差 | 偏差偏高、方差低 | 深树偏差低、**方差极高** | 偏差低、**方差显著下降** |
| 可解释性 | 强(系数直接看方向与权重) | 强(清晰 if-else 规则路径) | 较弱(上百棵树聚合) |
| 公平对比铁律 | <b style="color:#C81E1E">L2 Slide 43：必须在相同验证集、相同特征集、相同成本标准下比模型；2特征逻辑回归 vs 23特征决策树无法分离算法优劣！</b> | | |

## 10. Sheet 1 必背英文重点词汇 & 简答句型 (English Exam Pack)
| 英文考点词 | 中文含义与考点提示 |
|---|---|
| **Label / Feature / Baseline** | 标签 / 特征 / 简单基准(全预测多数类) |
| **Label maturity** | 标签成熟期(违约/欺诈需等事后确认) |
| **Stratified split** | 分层抽样(保持各类比例一致) |
| **Calibration / Honest forecast** | 概率校准 / 诚实概率预测(Log loss奖励) |
| **Class imbalance** | 类别不平衡(高Accuracy但0%Recall陷阱) |
| **Log-odds / Logit** | 对数赔率 `ln(p/(1-p))`，+1使odds×e |
| **Regularization / Overfitting** | 正则化(防过拟合) / 过拟合(背噪声) |
| **Impurity / Greedy heuristic** | 不纯度(Gini/Entropy) / 贪心局部最优 |
| **Bootstrap / Decorrelate** | 有放回抽样 / 随机特征令各树去相关 |
| **Review capacity** | 人工审核容量(限制最多可发警报数) |

- **英文答题模板① (为什么 Accuracy 不够)**: `Under severe class imbalance, a trivial no-alert baseline achieves very high accuracy (e.g., 99.83%) while catching zero frauds (0% recall). We must evaluate precision, recall, and error costs (C_FP vs C_FN).`
- **英文答题模板② (随机森林为何优于单树)**: `A single deep tree has high variance and is sensitive to individual training records. Random forests reduce variance by training trees on bootstrap samples and sampling a random subset of features at each split to decorrelate tree errors before averaging.`
- **英文答题模板③ (为何先缩放再 L2 正则)**: `L2 penalty penalizes squared weights equally; without scaling features on training data first, features with larger numeric units receive smaller weights and unfairly escape penalization.`
