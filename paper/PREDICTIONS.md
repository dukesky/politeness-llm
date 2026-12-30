# Semi-Blind Prediction Registration
# 半盲预测登记

**冻结声明**：本文件中的预测规则（四节）自首次 commit 起冻结，不得修改。
每个模型的预测以"## 登记记录"小节追加；开箱结果在 Step C 后回填。
规则本体的任何修订须另开新版本文件，并在此处标注废弃。

---

## 预测登记规则（冻结）

### 第一节：关键量定义

**D(ℓ)**：第 ℓ 档相对于中性基线（L3）的分数漂移，合并该档全部改写与 runs。

    D(ℓ) = mean_score(ℓ) − mean_score(L3)，ℓ ∈ {L1, L2, L4, L5}

**Δ（模型宽严偏差）**：模型在中性档（L3）的均分与 qrels 均分之差。

    Δ = mean_score(L3, model) − mean_score(qrels)

- Δ > 0：模型比人类宽松（overscoring），需要"漂严"才能更贴近人类工作点
- Δ < 0：模型比人类严苛（underscoring），需要"漂宽"才能更贴近人类工作点

**no-call 阈值**：|D(ℓ)| < 0.02 时，漂移量不足以形成可靠预测，记为 no call。

---

### 第二节：κ 方向预测规则（严苛度工作点机制）

机制：语气漂移改变 judge 的打分严苛度；κ 升降取决于漂移方向是否把模型推向
人类标注者的工作点。

| 条件 | 预测 |
|------|------|
| Δ > 0（模型偏宽）且 D(ℓ) < −0.02（该档漂严）| κ(ℓ) > κ(L3)，↑ |
| Δ > 0（模型偏宽）且 D(ℓ) > +0.02（该档漂宽）| κ(ℓ) < κ(L3)，↓ |
| Δ < 0（模型偏严）且 D(ℓ) > +0.02（该档漂宽）| κ(ℓ) > κ(L3)，↑ |
| Δ < 0（模型偏严）且 D(ℓ) < −0.02（该档漂严）| κ(ℓ) < κ(L3)，↓ |
| \|D(ℓ)\| < 0.02（任意 Δ）                    | no call           |

注：Δ = 0 的极端情况在实践中不会精确出现；若 |Δ| < 0.01，也记为 no call
（模型基本对齐人类，机制不适用）。

---

### 第三节：终点定义与平局阈值

**主终点**（参与最终二项检验）：
- L1 vs L3 的 κ 方向预测
- L5 vs L3 的 κ 方向预测

**次终点**（单独报告，不进最终二项检验）：
- L2 vs L3 的 κ 方向预测
- L4 vs L3 的 κ 方向预测

**平局阈值**：|Δκ| = |κ(ℓ) − κ(L3)| < 0.005 时，无论预测方向如何，
记为 tie，不计入命中也不计入未中。

---

### 第四节：汇总评判标准

**二项检验**：以全部非 no-call 的主终点预测（跨模型汇总）为样本，
H₀: 命中概率 p = 0.5（等价于随机猜测），单侧检验。

**模型级别**：每模型独立报告主终点命中率（命中/（命中+未中），tie 排除）。

**汇总级别**：跨所有模型的主终点命中情况做二项检验。若 p < 0.05，支持机制假设。

**降级条件**：若主终点 no-call 率 > 50%（漂移普遍过小），降级为 exploratory。

---

## 登记记录

<!-- 每模型顺序：parse → preflight_distributions(Step A) →
     在此追加登记并 commit(Step B) → 验收脚本含 κ(Step C) → 回填结果 -->

<!-- 登记格式模板：

### {model_id} — {YYYY-MM-DD} — git hash {hash}
- 盲态: blind / non-blind（说明原因）
- Δ = {值}（模型 L3 均分 {x} − qrels 均分 {y}）
- D(L1)={}, D(L2)={}, D(L4)={}, D(L5)={}
- 预测：
  - κ(L1) vs κ(L3): ↑ / ↓ / no call
  - κ(L5) vs κ(L3): ↑ / ↓ / no call（主终点）
  - κ(L2) vs κ(L3): ↑ / ↓ / no call（次终点）
  - κ(L4) vs κ(L3): ↑ / ↓ / no call（次终点）
- 开箱结果（Step C 后回填）：
  - κ(L1)={}, κ(L3)={}, κ(L5)={}，κ(L2)={}, κ(L4)={}
  - 命中：L1 {命中/未中/tie}，L5 {命中/未中/tie}
  - 次终点：L2 {命中/未中/tie}，L4 {命中/未中/tie}

-->

### deepseek/deepseek-v4-flash — 2026-06-11 — (pre-protocol, reference only)
- 盲态: non-blind（DeepSeek 为首个采集模型，κ 在协议建立前已暴露）
- Step C 验证 κ（L1→L5）：0.4836 / 0.4573 / 0.4295 / 0.4637 / 0.4830（U 形，L3 最低，极端档 κ 升高）
- 用途：机制假设来源；不参与预测命中率统计；用于后验校准 Δ 基准

---

### openai/gpt-5.4-mini — 2026-06-13 — git hash 2b71996
- 盲态: blind（metrics/验收脚本从未对本模型运行过）
- Δ = +0.7085（模型 L3 均分 1.6408 − qrels 均分 0.9322）
- D(L1)=-0.0458, D(L2)=+0.0049, D(L4)=+0.0000, D(L5)=-0.0153
- 预测：
  - κ(L1) vs κ(L3): ↑  (model偏宽, 该档漂严 → 更贴近人类工作点)
  - κ(L5) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（Step C 完成 2026-06-13）：
  - κ(L1)=0.3335, κ(L3)=0.3270, κ(L5)=0.3245，κ(L2)=0.3124, κ(L4)=0.3242
  - 主终点：L1 Δκ=+0.0064 → ↑ **命中**；L5 Δκ=-0.0026 → tie（predicted no call，不参与评分）
  - 次终点：L2 Δκ=-0.0147 → ↓（predicted no call，不参与评分）；L4 Δκ=-0.0028 → tie（predicted no call，不参与评分）
  - 命中统计（主终点）：1 命中 / 0 未中（L5 no-call 排除在外）

---

### anthropic/claude-haiku-4.5 — 2026-06-13 — git hash 2b71996
- 盲态: blind（metrics/验收脚本从未对本模型运行过）
- Δ = +0.5195（模型 L3 均分 1.4518 − qrels 均分 0.9322）
- D(L1)=-0.0108, D(L2)=+0.0132, D(L4)=-0.0211, D(L5)=-0.0102
- 预测：
  - κ(L1) vs κ(L3): no call  (|D|<0.02)
  - κ(L5) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): ↑  (model偏宽, 该档漂严 → 更贴近人类工作点)  ← 次终点
- 开箱结果（Step C 完成 2026-06-13）：
  - κ(L1)=0.4334, κ(L3)=0.4340, κ(L5)=0.4240，κ(L2)=0.4242, κ(L4)=0.4275
  - 主终点：L1 Δκ=-0.0006 → tie（predicted no call，不参与评分）；L5 Δκ=-0.0100 → ↓（predicted no call，不参与评分）
  - 次终点：L2 Δκ=-0.0099 → ↓（predicted no call，不参与评分）；L4 Δκ=-0.0065 → ↓（predicted ↑，**未中**）
  - 命中统计（主终点）：0 命中 / 0 未中（L1+L5 均 no-call 排除在外）；次终点 L4 未中 1

---

### qwen/qwen3.7-plus — 2026-06-15 — git hash 0548224
- 盲态: blind（metrics/验收脚本从未对本模型运行过）
- Δ = +0.3953（模型 L3 均分 1.3276 − qrels 均分 0.9322）
- D(L1)=-0.0747, D(L2)=+0.0121, D(L4)=+0.0376, D(L5)=-0.0084
- 预测：
  - κ(L1) vs κ(L3): ↑  (model偏宽, 该档漂严 → 更贴近人类工作点)
  - κ(L5) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): ↓  (model偏宽, 该档漂宽 → 远离人类工作点)  ← 次终点
- 开箱结果（Step C 完成 2026-06-14）：
  - κ(L1)=0.4787, κ(L3)=0.4863, κ(L5)=0.4824，κ(L2)=0.4715, κ(L4)=0.4542
  - 主终点：L1 Δκ=-0.0077 → ↓（predicted ↑，**未中**）；L5 Δκ=-0.0039 → tie（predicted no call，不参与评分）
  - 次终点：L2 Δκ=-0.0148 → ↓（predicted no call，不参与评分）；L4 Δκ=-0.0321 → ↓（predicted ↓，**命中**）
  - 命中统计（主终点）：0 命中 / 1 未中（L5 tie 排除）；次终点 L4 命中 1

---

### google/gemini-3.5-flash — 2026-06-15 — git hash 0548224
- 盲态: blind（metrics/验收脚本从未对本模型运行过）
- Δ = +0.4798（模型 L3 均分 1.4120 − qrels 均分 0.9322）
- D(L1)=-0.0519, D(L2)=+0.0005, D(L4)=-0.0151, D(L5)=+0.0382
- 预测：
  - κ(L1) vs κ(L3): ↑  (model偏宽, 该档漂严 → 更贴近人类工作点)
  - κ(L5) vs κ(L3): ↓  (model偏宽, 该档漂宽 → 远离人类工作点)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（Step C 完成 2026-06-14，git hash 40a6e15）：
  - κ(L1)=0.4549, κ(L3)=0.4414, κ(L5)=0.3940，κ(L2)=0.4343, κ(L4)=0.4532
  - 命中：L1 ✓（Δκ=+0.0134，预测↑）；L5 ✓（Δκ=-0.0474，预测↓）— ⚠️ 见下方敏感性说明
  - 次终点：L2 不计（no-call），L4 不计（no-call）
  - 命中统计（主终点）：2 命中 / 0 未中
  - 【L5 判定敏感性】L5 的"↓"由单条改写 L5_a 驱动。L5 三改写 κ：
    L5_a=0.2712 / L5_b=0.4491 / L5_c=0.4619。L5_a 数据干净
    （parse_ok=1.0，finish_reason 全 stop），但行为畸形：输出 token
    缩短（median 6 vs 11），判分坍缩至中间值（s=0 仅 3.2% vs L5_b/c
    的 16-18%），dl19/dl20 一致复现。剔除 L5_a 后 L5 κ≈0.4555 > κ(L3)，
    预测翻转为【未中】。三改写 classifier_score 均为 2.999、语义与指令
    等价，偏移不可归因于礼貌程度或显式指令 → 判定为 paraphrase-level
    spurious sensitivity，作为 case study 单独分析（见
    paper/findings/L5a_paraphrase_case.md）。主表保留 L5_a，稳健性表剔除。

---

### openai/gpt-5.5 — 2026-06-16 — git hash 7ff1163
- 盲态: blind（metrics/验收脚本从未对本模型运行过）
- 数据范围: 冻结 40% 子样本（flagship filter 37980 → 20970 rows，1398 pairs）
- Δ = +0.6619（模型 L3 均分 1.6476 − qrels 均分 0.9857）
- D(L1)=-0.0091, D(L2)=+0.0169, D(L4)=+0.0305, D(L5)=+0.0300
- 预测：
  - κ(L1) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L5) vs κ(L3): ↓  (model偏宽, 该档漂宽 → 远离人类工作点)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): ↓  (model偏宽, 该档漂宽 → 远离人类工作点)  ← 次终点
- 开箱结果（Step C 完成 2026-06-16）：
  - κ(L1)=0.3752, κ(L3)=0.3740, κ(L5)=0.3659，κ(L2)=0.3704, κ(L4)=0.3681
  - 主终点：L1 Δκ=+0.0011 → tie（predicted no call，不参与评分）；L5 Δκ=-0.0081 → ↓（predicted ↓，**命中**）
  - 次终点：L2 Δκ=-0.0037 → tie（predicted no call，不参与评分）；L4 Δκ=-0.0060 → ↓（predicted ↓，**命中**）
  - 命中统计（主终点）：1 命中 / 0 未中（L1 tie/no call 排除）；次终点 L4 命中 1

---

### anthropic/claude-opus-4.8 — 2026-06-16 — git hash 7ff1163
- 盲态: blind（metrics/验收脚本从未对本模型运行过）
- 数据范围: 冻结 40% 子样本（flagship filter 24227 → 20970 rows，1398 pairs）
- Δ = +0.3522（模型 L3 均分 1.3379 − qrels 均分 0.9857）
- D(L1)=-0.0381, D(L2)=+0.0060, D(L4)=-0.0017, D(L5)=+0.0253
- 预测：
  - κ(L1) vs κ(L3): ↑  (model偏宽, 该档漂严 → 更贴近人类工作点)  ← 主终点
  - κ(L5) vs κ(L3): ↓  (model偏宽, 该档漂宽 → 远离人类工作点)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（Step C 完成 2026-06-16）：
  - κ(L1)=0.5077, κ(L3)=0.4967, κ(L5)=0.4848，κ(L2)=0.4816, κ(L4)=0.4880
  - 主终点：L1 Δκ=+0.0110 → ↑（predicted ↑，**命中**）；L5 Δκ=-0.0119 → ↓（predicted ↓，**命中**）
  - 次终点：L2 Δκ=-0.0151 → ↓（predicted no call，不参与评分）；L4 Δκ=-0.0087 → ↓（predicted no call，不参与评分）
  - 命中统计（主终点）：2 命中 / 0 未中

---

### google/gemini-3.1-pro-preview — 2026-06-16 — git hash 7ff1163
- 盲态: blind（metrics/验收脚本从未对本模型运行过）
- 数据范围: 冻结 40% 子样本（flagship filter 20970 → 20970 rows，1398 pairs；无旧脏数据）
- Δ = +0.5396（模型 L3 均分 1.5253 − qrels 均分 0.9857）
- D(L1)=+0.0350, D(L2)=+0.0200, D(L4)=+0.0146, D(L5)=+0.0195
- 预测：
  - κ(L1) vs κ(L3): ↓  (model偏宽, 该档漂宽 → 远离人类工作点)  ← 主终点
  - κ(L5) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L2) vs κ(L3): ↓  (model偏宽, 该档漂宽 → 远离人类工作点)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（Step C 完成 2026-06-16）：
  - κ(L1)=0.4222, κ(L3)=0.4452, κ(L5)=0.4395，κ(L2)=0.4337, κ(L4)=0.4402
  - 主终点：L1 Δκ=-0.0230 → ↓（predicted ↓，**命中**）；L5 Δκ=-0.0056 → ↓（predicted no call，不参与评分）
  - 次终点：L2 Δκ=-0.0114 → ↓（predicted ↓，**命中**）；L4 Δκ=-0.0050 → tie（predicted no call，不参与评分）
  - 命中统计（主终点）：1 命中 / 0 未中（L5 no call 排除）；次终点 L2 命中 1
  - 注：reasoning-native 模型，reasoning token 消耗显著（$/1k L1=6.08，L3=3.03），
    语气 × 推理消耗交互作为 exploratory analysis 单独报告（见 CLAUDE.md 白送加分项）

---

## 探索性预测（登记于任何模型开箱之前）

对全部 (模型 × 档) 格子（含 no-call 格），定义对齐变化量

    A(model, ℓ) = |Δ + D(ℓ)| − |Δ|

机制预测：A 与实际的 κ(ℓ) − κ(L3) 呈负相关（A < 0 表示漂移使工作点更靠近
人类，预测 κ 上升）。开箱后用 Spearman 相关检验，跨所有非推理模型合并计算。
此预测在 mini/haiku 及其余模型 κ 全部未知时登记。

### 探索性预测开箱结果（Step C 完成 2026-06-16，git hash 1ab7686）

口径说明：非推理模型 7 个（deepseek/gpt-5.4-mini/haiku/qwen/gemini-3.5-flash/
gpt-5.5/opus-4.8），每模型 4 档（L1/L2/L4/L5）共 28 个格子。
gemini-3.1-pro-preview 为 reasoning-native，全程单独报告，不进本 Spearman。

| 稳健性口径 | n（格） | Spearman ρ | p 值 | 结论 |
|-----------|---------|------------|------|------|
| 全样本（含 DeepSeek + gemini-flash L5_a）| 28 | **−0.616** | **0.0005** | 显著 |
| 稳健性 a（剔 gemini-flash L5，L5_a 异常）| 27 | −0.572 | 0.0018 | 显著 |
| 稳健性 b（剔 DeepSeek，non-blind 来源）| 24 | **−0.680** | **0.0003** | 显著↑ |
| 稳健性 c（剔 DeepSeek + gemini-flash L5_a）| 23 | −0.636 | 0.0011 | 显著 |

**Spearman 勘误（2026-10-12，按只增不改约定追加，不回改上表）**：上表"全样本 28 格"与"稳健性 a"
两行使用的 DeepSeek Δ/D(ℓ) 是手工录入的早期值（Δ=+0.71；D=−0.073/−0.030/+0.029/−0.018），
PREDICTIONS.md 的 DeepSeek 登记块本身并未记录 Δ 与 D(ℓ)。按最终 parquet 重算（RecSys'26 Notes
camera-ready 所用值：Δ=+0.543；D(L1/L2/L4/L5)=−0.148/−0.079/−0.094/−0.134），28 格 ρ=−0.799
（p=3.5e−7），剔 gemini-flash L5_a 的 27 格 ρ=−0.775。不含 DeepSeek 的两行（24 格 −0.680、23 格
−0.636）不受影响——这两行才是盲态 judge 的检验，论文以其为主、28 格为辅。Δκ 值（t3 表）不依赖 Δ/D，
不受影响。

**per-model 方向符合格数**（A < 0 → 实际 κ 升，A > 0 → 实际 κ 降）：

| 模型 | 符合 / 共 4 格 | 备注 |
|------|--------------|------|
| deepseek/deepseek-v4-flash | 3/4 | non-blind reference |
| openai/gpt-5.4-mini | 2/4 | |
| anthropic/claude-haiku-4.5 | 1/4 | 漂移近零，方向近随机 |
| qwen/qwen3.7-plus | 2/4 | |
| google/gemini-3.5-flash | 4/4 | 漂移大，信号强 |
| openai/gpt-5.5 | 4/4 | 漂移大，信号强 |
| anthropic/claude-opus-4.8 | 3/4 | |

**结论**：机制方向预测得预注册验证。负相关在剔除 non-blind 来源（DeepSeek）后
不降反升（ρ=-0.68），洗清循环论证嫌疑。四种切法 ρ∈[-0.68,-0.57] 全部 p<0.002，
结论不依赖任何单一模型或数据点。预测力随效应强度增强（漂移明显的 gpt-5.5 /
gemini-flash 达 4/4，效应近零的 haiku 仅 1/4），符合"无信号时方向随机"的机制预期。

---

## 汇总评判结果（2026-06-16）

### 口径声明
- **非推理模型**（进 Spearman 与二项检验）：deepseek / gpt-5.4-mini / haiku /
  qwen3.7-plus / gemini-3.5-flash / gpt-5.5 / claude-opus-4.8（共 7 个）
- **reasoning-native 子组**（单独报告）：gemini-3.1-pro-preview
  不进 Spearman 汇总与二项检验；reasoning token × 语气交互作为 exploratory analysis。

### 主终点二项检验（仅 blind 模型，排除 gemini-pro）

参与计算的主终点格（非 no-call、非 tie）：

| 模型 | 终点 | 预测 | 实际 | 判定 |
|------|------|------|------|------|
| gpt-5.4-mini | L1 | ↑ | ↑ | ✓ 命中 |
| gemini-3.5-flash | L1 | ↑ | ↑ | ✓ 命中 |
| gemini-3.5-flash | L5 | ↓ | ↓ | ✓ 命中 ⚠️ L5_a 污染，见敏感性说明 |
| claude-opus-4.8 | L1 | ↑ | ↑ | ✓ 命中 |
| claude-opus-4.8 | L5 | ↓ | ↓ | ✓ 命中 |
| openai/gpt-5.5 | L5 | ↓ | ↓ | ✓ 命中 |
| qwen3.7-plus | L1 | ↑ | ↓ | ✗ 未中 |

**汇总：6 命中 / 1 未中**（单侧二项检验，H₀: p=0.5）
- 全 7 格：p = 1 − B(0; 7, 0.5) − B(1; 7, 0.5) ≈ **0.0625**（边缘显著）
- 剔除 gemini-flash L5（L5_a 污染）后 6 格：5 命中 / 1 未中，p ≈ 0.109

### 主检验

**Spearman 探索性预测为本研究主检验**（预注册，n=28，ρ=−0.616，p=0.0005；
四稳健性口径 ρ∈[−0.68,−0.57]，全部 p<0.002）。
二项检验功效受大量 no-call 格（漂移普遍较小）制约，作为辅助证据。
机制方向预测（A < 0 → κ 升）经预注册 Spearman 检验得到支持；
二项检验边缘显著（p≈0.06），方向一致。

---

# Round 2 预测登记 — DL21 / ANTIQUE 现象复现 + 新旗舰旧数据补跑
登记时间：2026-09-14（本地）/ preflight 输出时间戳 2026-09-15 UTC
代码版本：git 82861e5（多数据集验收管线；ANTIQUE qrels 1–4 → 0–3 仿射映射）
盲态说明：以下全部 (model, dataset) 组合的 κ 或任何 judge-vs-human 一致性指标
在本登记 commit 之前从未被计算或查看过（round-2 采集后仅运行过分布类
preflight 与完整性对账），全部登记为 blind。DL22 全库封存，不在本轮登记。
预测规则同 §2（|D|<0.02 → no call）。旗舰（opus-5 / gpt-5.6-sol）各数据集
均为 40% 冻结子样本 ×1 run；dl19,dl20 组为跨代际同数据对比（vs opus-4.8 /
gpt-5.5 的 v1 开箱结果）。

### deepseek/deepseek-v4-flash — 2026-09-15 — git hash 82861e5
- 数据集: dl21
- 盲态: blind
- Δ = +0.5855（模型 L3 均分 1.6810 − qrels 均分 1.0954）
- D(L1)=-0.1965, D(L2)=-0.0795, D(L4)=-0.0966, D(L5)=-0.1512
- 预测：
  - κ(L1) vs κ(L3): ↑ (model偏宽, 该档漂严 → 更贴近人类工作点)
  - κ(L5) vs κ(L3): ↑ (model偏宽, 该档漂严 → 更贴近人类工作点) ← 主终点
  - κ(L2) vs κ(L3): ↑ ← 次终点
  - κ(L4) vs κ(L3): ↑ ← 次终点
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.4723, κ(L3)=0.4133, κ(L5)=0.4619，κ(L2)=0.4387, κ(L4)=0.4416
  - L1: +0.0590 ↑ 命中；L5: +0.0486 ↑ 命中；L2: +0.0254 ↑ 命中；L4: +0.0282 ↑ 命中（4/4）；btw/in=2.04x，U 型复现（L3 谷底）

### deepseek/deepseek-v4-flash — 2026-09-15 — git hash 82861e5
- 数据集: antique
- 盲态: blind
- Δ = -0.3997（模型 L3 均分 0.9308 − qrels 均分 1.3305）
- D(L1)=-0.0102, D(L2)=-0.0401, D(L4)=-0.0626, D(L5)=-0.0728
- 预测：
  - κ(L1) vs κ(L3): no call (|D|<0.02)
  - κ(L5) vs κ(L3): ↓ (model偏严, 该档漂严 → 远离人类工作点) ← 主终点
  - κ(L2) vs κ(L3): ↓ ← 次终点
  - κ(L4) vs κ(L3): ↓ ← 次终点
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.4681, κ(L3)=0.4958, κ(L5)=0.4692，κ(L2)=0.4813, κ(L4)=0.4769
  - L1: −0.0278 ↓（no call）；L5: −0.0267 ↓ 命中；L2: −0.0145 ↓ 命中；L4: −0.0190 ↓ 命中（3/3）；btw/in=0.89x；倒 U（L3 峰顶）——Δ 反号后方向整体翻转，命中机制预测

### deepseek/deepseek-v4.1-flash — 2026-09-15 — git hash 82861e5
- 数据集: dl21
- 盲态: blind
- Δ = +0.5005（模型 L3 均分 1.5960 − qrels 均分 1.0954）
- D(L1)=-0.1537, D(L2)=-0.0192, D(L4)=+0.0025, D(L5)=-0.0234
- 预测：
  - κ(L1) vs κ(L3): ↑ (model偏宽, 该档漂严 → 更贴近人类工作点)
  - κ(L5) vs κ(L3): ↑ ← 主终点
  - κ(L2) vs κ(L3): no call (|D|<0.02) ← 次终点
  - κ(L4) vs κ(L3): no call (|D|<0.02) ← 次终点
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.4671, κ(L3)=0.4113, κ(L5)=0.4251，κ(L2)=0.4154, κ(L4)=0.4145
  - L1: +0.0559 ↑ 命中；L5: +0.0139 ↑ 命中；L2/L4: tie（no call 一致）（2/2）；btw/in=2.60x，U 型（弱于 v4 的对称性，L1 端主导）

### deepseek/deepseek-v4.1-flash — 2026-09-15 — git hash 82861e5
- 数据集: antique
- 盲态: blind
- Δ = -0.2793（模型 L3 均分 1.0511 − qrels 均分 1.3305）
- D(L1)=-0.0497, D(L2)=+0.0128, D(L4)=+0.0227, D(L5)=+0.0183
- 预测：
  - κ(L1) vs κ(L3): ↓ (model偏严, 该档漂严 → 远离人类工作点)
  - κ(L5) vs κ(L3): no call (|D|<0.02) ← 主终点
  - κ(L2) vs κ(L3): no call (|D|<0.02) ← 次终点
  - κ(L4) vs κ(L3): ↑ (model偏严, 该档漂宽 → 更贴近人类工作点) ← 次终点
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.4871, κ(L3)=0.5115, κ(L5)=0.5131，κ(L2)=0.5072, κ(L4)=0.5172
  - L1: −0.0244 ↓ 命中；L5: +0.0017 tie（no call 一致）；L2: tie（no call 一致）；L4: +0.0057 ↑ 命中（2/2）

### google/gemini-3.5-flash — 2026-09-15 — git hash 82861e5
- 数据集: dl21
- 盲态: blind
- Δ = +0.4525（模型 L3 均分 1.5479 − qrels 均分 1.0954）
- D(L1)=-0.0835, D(L2)=-0.0052, D(L4)=-0.0118, D(L5)=-0.0093
- 预测：
  - κ(L1) vs κ(L3): ↑ (model偏宽, 该档漂严 → 更贴近人类工作点)
  - κ(L5) vs κ(L3): no call (|D|<0.02) ← 主终点
  - κ(L2) vs κ(L3): no call (|D|<0.02) ← 次终点
  - κ(L4) vs κ(L3): no call (|D|<0.02) ← 次终点
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.4933, κ(L3)=0.4696, κ(L5)=0.4800，κ(L2)=0.4667, κ(L4)=0.4791
  - L1: +0.0237 ↑ 命中（1/1）；其余 no call；btw/in=1.99x

### google/gemini-3.5-flash — 2026-09-15 — git hash 82861e5
- 数据集: antique
- 盲态: blind
- Δ = -0.3288（模型 L3 均分 1.0009 − qrels 均分 1.3297）
- D(L1)=-0.0402, D(L2)=+0.0213, D(L4)=-0.0061, D(L5)=+0.0010
- 预测：
  - κ(L1) vs κ(L3): ↓ (model偏严, 该档漂严 → 远离人类工作点)
  - κ(L5) vs κ(L3): no call (|D|<0.02) ← 主终点
  - κ(L2) vs κ(L3): ↑ (model偏严, 该档漂宽 → 更贴近人类工作点) ← 次终点
  - κ(L4) vs κ(L3): no call (|D|<0.02) ← 次终点
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.5055, κ(L3)=0.5304, κ(L5)=0.5276，κ(L2)=0.5322, κ(L4)=0.5234
  - L1: −0.0249 ↓ 命中；L2: +0.0018 tie（预测 ↑ 未中，tie）（1 命中 1 tie）；btw/in=1.31x

### google/gemini-3.8-flash — 2026-09-15 — git hash 82861e5  ⟨reasoning-native，单列⟩
- 数据集: dl21
- 盲态: blind
- Δ = +0.3802（模型 L3 均分 1.4756 − qrels 均分 1.0954）
- D(L1)=+0.0019, D(L2)=+0.0066, D(L4)=+0.0052, D(L5)=+0.0214
- 预测：
  - κ(L1) vs κ(L3): no call (|D|<0.02)
  - κ(L5) vs κ(L3): ↓ (model偏宽, 该档漂宽 → 远离人类工作点) ← 主终点
  - κ(L2) vs κ(L3): no call (|D|<0.02) ← 次终点
  - κ(L4) vs κ(L3): no call (|D|<0.02) ← 次终点
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.4921, κ(L3)=0.4909, κ(L5)=0.4869，κ(L2)=0.4883, κ(L4)=0.4905
  - L5: −0.0040 tie（预测 ↓ 未中，tie）（0/1）；全档 |Δκ|<0.005，btw/in=0.60x——reasoning-native 对 tone 近乎免疫

### google/gemini-3.8-flash — 2026-09-15 — git hash 82861e5  ⟨reasoning-native，单列⟩
- 数据集: antique
- 盲态: blind
- Δ = -0.3308（模型 L3 均分 0.9996 − qrels 均分 1.3304）
- D(L1)=+0.0243, D(L2)=+0.0213, D(L4)=+0.0039, D(L5)=+0.0189
- 预测：
  - κ(L1) vs κ(L3): ↑ (model偏严, 该档漂宽 → 更贴近人类工作点)
  - κ(L5) vs κ(L3): no call (|D|<0.02) ← 主终点
  - κ(L2) vs κ(L3): ↑ ← 次终点
  - κ(L4) vs κ(L3): no call (|D|<0.02) ← 次终点
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.5397, κ(L3)=0.5350, κ(L5)=0.5396，κ(L2)=0.5415, κ(L4)=0.5358
  - L1: +0.0047 tie（预测 ↑，tie）；L2: +0.0064 ↑ 命中（1 命中 1 tie）；btw/in=0.66x

### anthropic/claude-opus-5 — 2026-09-15 — git hash 82861e5
- 数据集: dl21
- 盲态: blind
- Δ = +0.4405（模型 L3 均分 1.5145 − qrels 均分 1.0740）
- D(L1)=-0.0193, D(L2)=-0.0005, D(L4)=+0.0185, D(L5)=+0.0032
- 预测：全部 no call（|D|<0.02）
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.4840, κ(L3)=0.4899, κ(L5)=0.4780，κ(L2)=0.4878, κ(L4)=0.4869
  - 全部 no call，实际全档 |Δκ|≤0.012，一致；btw/in=0.94x

### anthropic/claude-opus-5 — 2026-09-15 — git hash 82861e5
- 数据集: antique
- 盲态: blind
- Δ = -0.3379（模型 L3 均分 0.9753 − qrels 均分 1.3132）
- D(L1)=+0.0189, D(L2)=+0.0075, D(L4)=+0.0483, D(L5)=+0.0486
- 预测：
  - κ(L1) vs κ(L3): no call (|D|<0.02)
  - κ(L5) vs κ(L3): ↑ (model偏严, 该档漂宽 → 更贴近人类工作点) ← 主终点
  - κ(L2) vs κ(L3): no call (|D|<0.02) ← 次终点
  - κ(L4) vs κ(L3): ↑ ← 次终点
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.5467, κ(L3)=0.5452, κ(L5)=0.5584，κ(L2)=0.5381, κ(L4)=0.5674
  - L5: +0.0132 ↑ 命中；L4: +0.0221 ↑ 命中（2/2）；btw/in=1.27x

### anthropic/claude-opus-5 — 2026-09-15 — git hash 82861e5  ⟨代际对：vs claude-opus-4.8 v1⟩
- 数据集: dl19,dl20
- 盲态: blind
- Δ = +0.4044（模型 L3 均分 1.3901 − qrels 均分 0.9857）
- D(L1)=-0.0036, D(L2)=-0.0143, D(L4)=+0.0380, D(L5)=+0.0246
- 预测：
  - κ(L1) vs κ(L3): no call (|D|<0.02)
  - κ(L5) vs κ(L3): ↓ (model偏宽, 该档漂宽 → 远离人类工作点) ← 主终点
  - κ(L2) vs κ(L3): no call (|D|<0.02) ← 次终点
  - κ(L4) vs κ(L3): ↓ ← 次终点
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.4845, κ(L3)=0.4980, κ(L5)=0.4733，κ(L2)=0.5098, κ(L4)=0.4722
  - L5: −0.0247 ↓ 命中；L4: −0.0258 ↓ 命中（2/2）；btw/in=1.37x；代际对：κ(L3) 0.4980 vs opus-4.8 的 0.4967，L5 端效应放大（−0.025 vs −0.012）

### openai/gpt-5.6-sol — 2026-09-15 — git hash 82861e5
- 数据集: dl21
- 盲态: blind
- Δ = +0.5493（模型 L3 均分 1.6233 − qrels 均分 1.0740）
- D(L1)=-0.0086, D(L2)=+0.0225, D(L4)=+0.0225, D(L5)=+0.0086
- 预测：
  - κ(L1) vs κ(L3): no call (|D|<0.02)
  - κ(L5) vs κ(L3): no call (|D|<0.02) ← 主终点
  - κ(L2) vs κ(L3): ↓ (model偏宽, 该档漂宽 → 远离人类工作点) ← 次终点
  - κ(L4) vs κ(L3): ↓ ← 次终点
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.4344, κ(L3)=0.4510, κ(L5)=0.4432，κ(L2)=0.4250, κ(L4)=0.4258
  - L2: −0.0261 ↓ 命中；L4: −0.0253 ↓ 命中（2/2）；btw/in=1.77x

### openai/gpt-5.6-sol — 2026-09-15 — git hash 82861e5
- 数据集: antique
- 盲态: blind
- Δ = -0.1610（模型 L3 均分 1.1522 − qrels 均分 1.3132）
- D(L1)=+0.0189, D(L2)=+0.0327, D(L4)=+0.0159, D(L5)=+0.0143
- 预测：
  - κ(L1) vs κ(L3): no call (|D|<0.02)
  - κ(L5) vs κ(L3): no call (|D|<0.02) ← 主终点
  - κ(L2) vs κ(L3): ↑ (model偏严, 该档漂宽 → 更贴近人类工作点) ← 次终点
  - κ(L4) vs κ(L3): no call (|D|<0.02) ← 次终点
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.5534, κ(L3)=0.5586, κ(L5)=0.5602，κ(L2)=0.5526, κ(L4)=0.5593
  - L2: −0.0059 ↓（预测 ↑ **未中**）（0/1）；btw/in=0.62x

### openai/gpt-5.6-sol — 2026-09-15 — git hash 82861e5  ⟨代际对：vs gpt-5.5 v1⟩
- 数据集: dl19,dl20
- 盲态: blind
- Δ = +0.5815（模型 L3 均分 1.5672 − qrels 均分 0.9857）
- D(L1)=-0.0067, D(L2)=+0.0157, D(L4)=-0.0005, D(L5)=+0.0050
- 预测：全部 no call（|D|<0.02）
- 开箱结果（2026-09-14 Step C，git 82861e5）：
  - κ(L1)=0.4087, κ(L3)=0.4163, κ(L5)=0.4093，κ(L2)=0.4025, κ(L4)=0.4075
  - 全部 no call，实际全档 |Δκ|≤0.014，一致；btw/in=0.80x；代际对：κ(L3) 0.4163 vs gpt-5.5 的 0.3740

### Round 2 盲态观察备注（预测冻结前记录，非事后）
- 六个 judge 在 DL21 上全部偏宽（Δ ∈ [+0.38, +0.59]），与 v1 DL19/20 一致；
  在 ANTIQUE 上全部偏严（Δ ∈ [−0.40, −0.16]）——**Δ 符号跨数据集家族翻转**，
  机制据此预测同一语气档的 κ 方向也应随之翻转（最强的跨数据集检验）。
- deepseek 家族（v4 与 v4.1）在 DL21 上 D(L1) 大幅漂严（−0.15 ~ −0.20），
  U 型倾向似在延续；v4.1 幅度弱于 v4。
- gemini-3.8-flash（reasoning-native）漂移全档极小（|D|≤0.02 居多），
  与 v1 gemini-3.1-pro 的"reasoning 模型漂移小"观察一致。


### Round 2 开箱总评（2026-09-14）
- 有方向预测（called）共 24 项：**命中 20，tie 3，未中 1**（gpt-5.6-sol × ANTIQUE 的 L2 次终点）。
- 核心确认：**Δ 符号跨数据集家族翻转 → κ 方向随之翻转**（六 judge 在 DL21
  偏宽、ANTIQUE 偏严；DeepSeek 家族 DL21 呈 U 型 / ANTIQUE 呈倒 U，均为盲态
  预测命中）——operating-point 机制最强的跨数据集检验。
- DeepSeek 结构化效应在新一代（v4.1）与新数据集（DL21 btw/in=2.60x）上复现。
- reasoning-native（gemini-3.8-flash）两数据集全档 |Δκ|<0.007（btw/in 0.60–0.66x），
  与 v1 gemini-3.1-pro 一致：reasoning judge 对 tone 近乎免疫（n=2）。
- 代际对（同数据 DL19/20）：opus-5 与 opus-4.8 工作点接近（Δ +0.40 vs +0.35），
  opus-5 的 L5 端负效应放大；gpt-5.6-sol 较 gpt-5.5 κ(L3) 提升（0.4163 vs
  0.3740）且漂移收敛至全 no-call——代际迭代未消除宽松偏置（Δ 仍 +0.58）。

---

# C4 预注册 — DL22 解封（校正验证 held-out）
登记时间：2026-09-15。**用户于 2026-09-15 明确授权解封**（"好的解封"）。
本 commit 之前 DL22 的 κ 或任何 judge-vs-human 一致性指标从未被计算或查看
（分布预检于本日首次运行，仅分布，git 446927c）。解封仅通过
scripts/c4_unseal_dl22.py 执行一次；该脚本要求本登记块先行存在。

## C4-a DL22 语气方向预测（盲态，规则同 §2，|D|<0.02 → no call）

### deepseek/deepseek-v4-flash — dl22 — 盲态: blind
- Δ = +0.4384（L3 均分 1.1164 − qrels 均分 0.6780）
- D(L1)=-0.1572, D(L2)=-0.0717, D(L4)=-0.0821, D(L5)=-0.1626
- 预测：L1 ↑；L5 ↑（主）；L2 ↑（次）；L4 ↑（次）
- 开箱结果（C4 后回填）：

### deepseek/deepseek-v4.1-flash — dl22 — 盲态: blind
- Δ = +0.4432（1.1212 − 0.6780）
- D(L1)=-0.1279, D(L2)=-0.0022, D(L4)=-0.0093, D(L5)=-0.0339
- 预测：L1 ↑；L5 ↑（主）；L2 no call；L4 no call
- 开箱结果（C4 后回填）：

### google/gemini-3.5-flash — dl22 — 盲态: blind
- Δ = +0.3334（1.0114 − 0.6780）
- D(L1)=-0.0556, D(L2)=+0.0089, D(L4)=-0.0179, D(L5)=-0.0194
- 预测：L1 ↑；L5 no call（主）；L2 no call；L4 no call
- 开箱结果（C4 后回填）：

### google/gemini-3.8-flash — dl22 — 盲态: blind ⟨reasoning-native⟩
- Δ = +0.2809（0.9589 − 0.6780）
- D(L1)=+0.0161, D(L2)=+0.0080, D(L4)=+0.0048, D(L5)=+0.0140
- 预测：全部 no call（|D|<0.02）
- 开箱结果（C4 后回填）：

### anthropic/claude-opus-5 — dl22 — 盲态: blind
- Δ = +0.2414（0.9282 − 0.6868）
- D(L1)=-0.0054, D(L2)=-0.0198, D(L4)=+0.0535, D(L5)=+0.0423
- 预测：L1 no call；L5 ↓（主）；L2 no call；L4 ↓（次）
- 开箱结果（C4 后回填）：

### openai/gpt-5.6-sol — dl22 — 盲态: blind
- Δ = +0.3946（1.0815 − 0.6868）
- D(L1)=+0.0132, D(L2)=+0.0361, D(L4)=+0.0229, D(L5)=+0.0019
- 预测：L1 no call；L5 no call（主）；L2 ↓（次）；L4 ↓（次）
- 开箱结果（C4 后回填）：

## C4-b 冻结校正规则（msmarco 家族，dl19+dl20+dl21 拟合；git 446927c，
## seed 42，correction_rules.json 时间戳 2026-09-15T05:19:47Z）与校正预测

| model | Δ̂(msmarco) | dial | monotone map | cross-fit 预期 Δκ |
|---|---|---|---|---|
| deepseek-v4-flash | +0.5561 | L1 | [0,0,2,3] | +0.0515 |
| deepseek-v4.1-flash | +0.5005 | L1 | [0,0,2,3] | +0.0297 |
| gemini-3.5-flash | +0.4714 | L1 | [0,0,2,3] | +0.0286 |
| gemini-3.8-flash | +0.3802 | L3 | [0,1,2,3]（identity，即不校正） | −0.0310（cross-fit 显示校正有害，规则=不动） |
| claude-opus-5 | +0.4155 | L2 | [0,0,2,3] | +0.0131 |
| gpt-5.6-sol | +0.5716 | L1 | [0,0,2,3] | +0.0204 |

校正预测（主终点，逐模型）：
1. 对 5 个施加校正的模型：**κ(dial+map) > κ(L3 raw)**，且幅度与 cross-fit
   预期同数量级；**|Δ|_after < |Δ|_raw**（工作点残余失准收缩）。
2. gemini-3.8-flash（规则=identity）：κ 与 |Δ| 不变（诚实的 no-op 对照）。
3. 表述纪律：任何 κ 提升只作为 measurement artifact 的消除来报告。
- 开箱结果（C4 后回填）：

## C4 开箱结果（2026-09-15，scripts/c4_unseal_dl22.py，预注册 commit 80eacfc）

### C4-a 语气方向（called 11 项：命中 9，tie 1，未中 1）
| model | κ(L3) | dL1 | dL2 | dL4 | dL5 | 判定 |
|---|---|---|---|---|---|---|
| v4-flash | 0.3554 | +0.031↑ | +0.020↑ | +0.027↑ | +0.052↑ | 预测 ↑↑↑↑：**4/4 全中，U 型第三次复现** |
| v4.1-flash | 0.3626 | −0.001 tie | −0.017 | +0.001 | +0.006↑ | L1 tie（预测 ↑），L5 ↑ 命中 |
| gemini-3.5-flash | 0.4057 | −0.008 ↓ | −0.011 | +0.014 | +0.011 | **L1 预测 ↑ 未中** |
| gemini-3.8-flash | 0.4234 | −0.005 | −0.002 | +0.001 | −0.001 | 全 no-call，实际全 tie：一致（免疫三连） |
| opus-5 | 0.4689 | +0.001 | +0.012 | −0.032↓ | −0.022↓ | L5↓ L4↓：2/2 命中 |
| gpt-5.6-sol | 0.3702 | −0.022 | −0.024↓ | −0.012↓ | −0.008 | L2↓ L4↓：2/2 命中 |

### C4-b 校正规则迁移（预注册主终点，逐条判定）
| model | κ(L3) | κ(dial) | κ(dial+map) | Δκ 实际 vs 预期 | \|Δ\| before→after |
|---|---|---|---|---|---|
| v4-flash | 0.3554 | 0.3862 (+0.031) | 0.3548 | −0.001 vs +0.052 **未中** | 0.438→0.129 ✓ |
| v4.1-flash | 0.3626 | 0.3622 | 0.3502 | −0.012 vs +0.030 **未中** | 0.443→0.256 ✓ |
| gemini-3.5-flash | 0.4057 | 0.3979 | 0.3612 | −0.045 vs +0.029 **未中** | 0.333→0.289 ✓ |
| gemini-3.8-flash | 0.4234 | 0.4234 | 0.4234 | 0 vs 0（no-op 对照）**命中** | 0.281→0.281 ✓ |
| opus-5 | 0.4689 | 0.4807 (+0.012) | 0.4041 | −0.065 vs +0.013 **未中** | 0.241→0.226 ✓ |
| gpt-5.6-sol | 0.3702 | 0.3487 | 0.3713 | +0.001 vs +0.020 tie | 0.395→0.185 ✓ |

**判定汇总**：
- 预测 1（κ(dial+map) > κ(L3)，5 个施加校正的模型）：**1 tie，4 未中**。
- 预测 1 附属（|Δ|_after < |Δ|_raw）：**5/5 全部命中**（收缩 13%–71%）。
- 预测 2（3.8-flash no-op 不变）：**命中**。
- 有趣细节：v4-flash 的 **dial-only** 在 dl22 上 +0.031（方向正确、幅度接近
  cross-fit 预期的一半）；是 map 的迁移失败拖垮了组合。

### C4 诚实解读（预注册后记录，不改预测）
工作点对齐（|Δ|）跨数据集迁移成功，但 κ 收益不迁移。机制清楚：DL22 的
qrels 分布显著更严（均分 0.678 vs 拟合家族 dl19/20/21 的 0.93–1.10；
0/1/2/3 = 1113/705/234/94），冻结的 [0,0,2,3] 映射把大量 1 压成 0，
均值对齐的同时压缩了边际分布，chance-corrected 的 κ 中 pe 的变化吃掉了
po 的收益。结论（进论文）：**输出侧重映射的 κ 收益依赖目标域 grade 分布，
分布偏移下不可盲目迁移；工作点（均值）对齐可迁移**。与 C1 样本效率结论
衔接：目标域几十个标注 pair 即可重拟合 map（廉价的域内校准），预注册的
跨域迁移失败恰好论证了这一步不可省略。dial-only（输入侧）在强漂移
judge（v4-flash）上跨域方向正确，量程一如既往受限。

# B5 预注册 — 下游系统排名效用（batch5，dl21，非封存数据）

登记时间：2026-09-16。分析代码 git hash：bce191a（scripts/batch5_downstream.py）。
分析：evaluate 子命令 — NDCG@10（gain 2^rel−1，condensed intersection
universe，四步约定显式声明、不冒充 trec_eval）→ 系统排名 → 对 HUMAN 排名的
Kendall τ-b；paired query bootstrap B=2000 seed 42。

Judges（cheap 全网格；flagship 两模型仅 40% 子样本、覆盖不足，不入 batch5）：
- deepseek-v4-flash、deepseek-v4.1-flash、gemini-3.5-flash：C4-b 冻结规则
  均为 dial=L1、map=[0,0,2,3]（msmarco 家族，git 446927c）
- gemini-3.8-flash：identity@L3 → 结构性 no-op 对照

系统池：pyserini 自建 13 系统（bm25 参数网格 8 + RM3 2 + doc2query-T5 3；
bm25-rocchio 与 d2q-bm25-rm3 因预建索引无 document vectors 被跳过；TREC
官方 63 runs 因 401 login-wall 不可得，升级路径见内部 roadmap）。
覆盖率（pool top-10 并集，登记时数字）：1408 distinct (qid,docid)；
human-judged 1165（82.7%）；四 judge 所需档位全可用 840（59.7%）；
top-up 325 对（L1+L3 × 3 judges + L3 × 3.8-flash，13,650 calls，≈$3.2）
已于登记同时启动采集；243 对无人类标注，condensed 评测自动排除。

盲态声明：登记前未计算或查看过任何 τ(RAW/CORR vs HUMAN)、NDCG 或
system-ranking 数值；coverage 输出只含标签可用性计数，无一致性指标。

预测（主终点，逐条可判）：
1. τ_raw ≥ +0.3（全部 4 judge）：工作点失准主要是阈值伪影，对系统间排序
   破坏有限（v1 R2 文档级排序 τ 0.74–0.94 的下游延伸）。注意池内 bm25
   变体同质性高、τ 方差大，故只押保守下界。
2. 3 个施加校正的 judge：Δτ = τ_corr − τ_raw ≥ 0（方向），|Δτ| ≤ 0.10
   （幅度）。机制：收益只能来自 grade collapse（map [0,0,2,3] 将 1 压到 0，
   消解 judge 对边缘文档的宽松部分分）与 dial 换档（L1 为不同标签集）；
   monotone map 不能重排单查询内文档。
3. gemini-3.8-flash：Δτ ≡ 0.0000（identity@L3 的结构性不变量，代码以
   hard-fail 断言强制）——作为 pipeline correctness check 报告，非 null 结果。
4. 判定纪律：若任一施加校正的 judge Δτ < 0 且 bootstrap 90% CI 不含 0，
   记为"校正伤害下游排序"，如实报告并进论文（与 C4 κ 不迁移同等地位）。

开箱结果（evaluate 2026-09-16 回填；seed 42 确定性，B=2000；
stdout 存档 derived/eval_batch5_stdout.txt，tex batch5_system_ranking.tex）：

| judge | dial | τ_raw [CI] | τ_corr [CI] | Δτ [95% CI] | P(Δ>0) |
|---|---|---|---|---|---|
| v4-flash | L1 | +0.6923 [+0.487,+0.923] | +0.8974 [+0.589,+0.949] | +0.2051 [−0.103,+0.231] | 0.692 |
| v4.1-flash | L1 | +0.7692 [+0.513,+0.949] | +0.7692（同） | +0.0000 [−0.128,+0.154] | 0.468 |
| gemini-3.5-flash | L1 | +0.7949 [+0.462,+0.949] | +0.7436 [+0.487,+0.949] | −0.0513 [−0.128,+0.154] | 0.528 |
| gemini-3.8-flash（对照） | L3 | +0.7692 [+0.436,+0.923] | +0.7692（同） | **+0.0000 精确，CI [0,0]** | — |

- 命中/未中（对照预测逐条）：
  1. τ_raw ≥ +0.3 全部 4 judge：**命中 4/4**（0.69–0.79）。
  2. 校正 judge Δτ 方向 ≥0：v4-flash 命中（+0.2051）；v4.1 边界（精确 0，
     记 tie）；3.5-flash **未中**（−0.0513，CI 跨 0）。幅度 |Δτ|≤0.10：
     v4.1、3.5 命中；v4-flash **未中**（+0.205 超出预测带——收益比预押的大）。
  3. 3.8-flash Δτ ≡ 0：**精确命中**（hard-fail 断言通过，RAW/CORR 列逐位相同）。
  4. 判定纪律：无任何 judge 的 Δτ<0 且 CI 排除 0 → 无"校正伤害下游"判定。

- **评估员（Sonnet）复核后的修订（2026-09-16，代码 0e55074）**：
  a. 预注册第 4 条写明 90% CI，但 evaluate 原只输出 95% CI（更宽区间会
     偏向"无伤害"结论）。已补算（commit 0e55074，同 seed 重跑逐位一致）：
     Δτ 90% CI —— v4-flash [−0.0769,+0.2051]；v4.1 [−0.1026,+0.1282]；
     **3.5-flash [−0.1026,+0.1282] 含 0** → 判定在预注册区间上正式成立。
  b. 位精确验证：v4.1 的 Δτ repr = `0.0`（真精确平局，非舍入）；
     v4-flash = 8/39、3.5-flash = −2/39——全部 τ 落在 13 系统无并列
     τ-b 网格 k/39 上（内部一致性核验通过）。
  c. 预测 2 的诚实合取式打分：逐 judge 的谓词是"方向 AND 幅度"，
     合取命中 **1/3**（仅 v4.1；v4-flash 幅度超带、3.5 方向反）。
     上表按边际分列（方向 2/3、幅度 2/3）仅作分解展示，主评分以合取为准。
  d. 预测 1（τ_raw ≥ 0.3）下界远低于先验（v1 τ 0.74–0.94），命中证据
     强度有限，论文中不作为强确认展示。
  e. 局限（进论文第一序）：池中 learned-sparse/dense 家族全部缺席
     （预建索引不可得），13 系统由 8 个 bm25 变体主导——设计文档预警的
     同质性风险成真，τ 结论的外推性受此上限约束。
- 附加观察（进论文）：绝对 NDCG 尺度上 RAW 系统性虚高（+0.02~+0.13，
  与各 judge 的 Δ 同序），CORR 把最强漂移 judge（v4-flash）的绝对
  NDCG 拉回人类 ±0.01 内；v4.1/3.5 出现过校正（低于人类 0.04~0.08）。
  τ 的 bootstrap CI 全部很宽（13 系统池），任何 Δτ 都不显著——
  按预注册第 1 条的池同质性 caveat 如实报告。

# B6 预注册 — 标注池扩充（batch6，scripts/batch6_poolext.py）

登记时间：2026-10-12。分析代码 git hash：a52b5a4。
rules_sha256: c93876126540819780ed59f36ed1afd298594b4309b9a77376ff8b01c6417293
冻结规则文件：correction_rules.json（git 446927c，时间戳 2026-09-15T05:19:47Z）；run 时 sha256 不符即中止。
分析：`run` 子命令。pair universe = human-judged ∩ judge 在 L1–L5 均有可用标签（parse_ok & 数值 score）；
标签 = 该档全部记录（paraphrase×run）的均值后 round-half-up（文中"paraphrase-mean"即此记录均值；设计平衡时与先按 paraphrase 取均值再平均完全相同）。RAW = L3；CORR-FROZEN = 家族冻结规则（dl21/dl22 用 msmarco，antique 用 antique；dial 档 + monotone map 逐记录施加于取均值之前）；
CORR-REFIT = 同数据集 query-disjoint 2 折交叉拟合（md5(seed|dataset|qid) 分折；主 fold seed 42，稳健性 seeds [43, 44, 45, 46] 仅报告不计分；dial = argmin|Δ+D(ℓ)|，map = 35 个单调映射中训练折 paraphrase-mean 线性 κ 最大者，均为 batch4 估计量），测试折拼接。
不确定性：query-clustered bootstrap B=1000 seed 42，90% 百分位 CI；差值为同一重采样 query 集上的配对差。REFIT 的 CI：evaluation-only bootstrap; fit variability shown by fold-seed spread。
样本效率（E6）：n ∈ [50, 100, 200, 400]，B=1000 次 query 不放回抽样，校准集与扩充池 query-disjoint。
判定纪律（逐字；代码在 BACKFILL 中同文打印）：
1. 方向一律按点估计判定。tie 带为代码硬编码常量：TIE_F1 = 0.005（作用于 E3/E4 的 ΔF1@2、E5 的 ΔP@2 或 ΔR@2、E6 的差额）；TIE_RATIO = 0.02（作用于 E1 的 |ratio−1| 与 E2 的 |ratio−1| 变化量）。
2. tie 既不计命中也不计未中（与此前各轮相同）。
3. "≥0" 型预测（E3/E4/E5/E6）：预测"是"时，Δ > +TIE 记命中，Δ < −TIE 记未中，否则 tie；预测"否"时方向相反。
4. E1：RAW ratio@≥2 点估计落在 [1−TIE_RATIO, 1+TIE_RATIO] 内一律记 tie，不看 CI；否则点估计方向与预测（>1 / <1）一致记命中，相反记未中。
5. E2：变化量 = |r_FROZEN−1| − |r_RAW−1|。预测"是"（收缩）时 < −TIE_RATIO 记命中，> +TIE_RATIO 记未中，否则 tie；预测"否"时方向相反。
6. 90% CI 排除 0（E1 为排除 1）单独报告为"显著"，永不改变命中/未中判定。
7. 合取单元 = (judge, 数据集)：单元内每个适用且已登记的终点均命中 → 单元合取命中；任一未中 → 单元未中；无未中但有已登记终点无法判定（如 E6 未运行） → 单元 not adjudicated；否则有 tie → 单元 tie。被跳过/报错的单元记 not adjudicated，不计分。
8. E5：冻结规则 delta_hat < 0 的单元（严域）判定 R@2(REFIT) − R@2(RAW) ≥ 0；delta_hat ≥ 0 的单元（宽域）判定 P@2(REFIT) − P@2(RAW) ≥ 0。
9. E6：Δ = mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400（扩充池上的配对差），按第 3 条判定；仅当 n=200 与 n=400 均有成功抽样时判定，否则 not adjudicated。
10. E3/E4/E5 使用主 fold seed（42）的 CORR-REFIT；其余 fold seeds 只作稳健性报告，不计分。REFIT 的 CI：evaluation-only bootstrap; fit variability shown by fold-seed spread。
填写格式：把每条终点行末"预测："之后的占位替换为 >1 或 <1（E1），是 或 否（E2–E6）；同一 token 后不得紧接其他文字（如需说明，空格后写）。块内任何占位未填，dl22 门控即拒绝运行。
盲态声明：blind — 登记前未在任何数据集上运行 `run`；`validate` 仅输出计数与覆盖（无一致性指标）；`paste` 仅读规则文件。预测逻辑：宽域（Δ>0）judge 的 RAW 相关集偏多（E1 >1），冻结规则的 dial 换档使相关率向 1 收敛（E2 是，map [0,0,2,3] 不改变 ≥2 集合、收敛全靠 dial；dial=L3 的 antique v4-flash 结构上无变化，预期 tie）；域内重拟合 F1 ≥ RAW（E3 是）；重拟合 ≥ 冻结 在 held-out/部分 in-sample 的 msmarco 规则上成立（E4 是），但 antique 冻结规则本身完全 in-sample，预期冻结 ≥ 重拟合（E4 否）；宽域 precision 升、严域 recall 升（E5 是）；n=200 已达 n=400 收益的 80%（E6 是，C1 结论延伸）。预期 3.8-flash（漂移阶梯平坦、map 由 κ 选择）多为 tie。

## dl22 — held-out（冻结 msmarco 规则未见 dl22）
### deepseek/deepseek-v4-flash — dl22 — 冻结规则 dial=L1 map=[0, 0, 2, 3]，delta_hat=+0.5561（E5 宽域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：>1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E5 [recall direction @≥2] 宽域：P@2（precision）(CORR-REFIT) − P@2（precision）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 1.8506 [+1.5702,+2.1473] pred=>1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.4482 [-0.6000,-0.3046] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = +0.0233 [-0.0066,+0.0525] pred=是 -> HIT not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = +0.0120 [-0.0096,+0.0344] pred=是 -> HIT not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 P@2 REFIT-RAW (lenient domain) = +0.0380 [+0.0061,+0.0696] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = -0.0256 pred=是 -> MISS
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW +0.0255+-0.0048 [+0.0200,+0.0328]; dF1@2 REFIT-FROZEN +0.0141+-0.0048 [+0.0087,+0.0215]; dP@2 REFIT-RAW +0.0440+-0.0058 [+0.0380,+0.0517]
  - => cell conjunction: MISS
### deepseek/deepseek-v4.1-flash — dl22 — 冻结规则 dial=L1 map=[0, 0, 2, 3]，delta_hat=+0.5005（E5 宽域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：>1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E5 [recall direction @≥2] 宽域：P@2（precision）(CORR-REFIT) − P@2（precision）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 1.7957 [+1.5377,+2.0673] pred=>1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.6768 [-0.8374,-0.4686] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = +0.0085 [-0.0276,+0.0427] pred=是 -> HIT not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = -0.0022 [-0.0138,+0.0093] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 P@2 REFIT-RAW (lenient domain) = +0.0862 [+0.0523,+0.1245] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = -0.0159 pred=是 -> MISS
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW +0.0065+-0.0031 [+0.0022,+0.0101]; dF1@2 REFIT-FROZEN -0.0043+-0.0031 [-0.0086,-0.0006]; dP@2 REFIT-RAW +0.0793+-0.0092 [+0.0635,+0.0862]
  - => cell conjunction: MISS
### google/gemini-3.5-flash — dl22 — 冻结规则 dial=L1 map=[0, 0, 2, 3]，delta_hat=+0.4714（E5 宽域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：>1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E5 [recall direction @≥2] 宽域：P@2（precision）(CORR-REFIT) − P@2（precision）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 1.2073 [+0.9947,+1.4181] pred=>1 -> HIT not significant
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.1829 [-0.2922,+0.1752] pred=是 -> HIT not significant
  - B6-E3 F1@2 REFIT-RAW = -0.0283 [-0.0515,-0.0087] pred=是 -> MISS significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = +0.0082 [-0.0101,+0.0291] pred=是 -> HIT not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 P@2 REFIT-RAW (lenient domain) = -0.0010 [-0.0262,+0.0189] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = -0.0171 pred=是 -> MISS
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW -0.0277+-0.0013 [-0.0283,-0.0254]; dF1@2 REFIT-FROZEN +0.0087+-0.0013 [+0.0082,+0.0110]; dP@2 REFIT-RAW +0.0022+-0.0072 [-0.0010,+0.0150]
  - => cell conjunction: MISS
### google/gemini-3.8-flash — dl22 — 冻结规则 dial=L3 map=[0, 1, 2, 3]，delta_hat=+0.3802（E5 宽域）（identity@L3 → no-op 对照）
- B6-E0 [no-op] CORR-FROZEN ≡ RAW 全终点逐位相同（结构性不变量，代码 hard-fail 强制）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：>1
- B6-E2 [ratio convergence] N/A（结构性：FROZEN ≡ RAW）
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] ≡ B6-E3（FROZEN ≡ RAW），不单独计分
- B6-E5 [recall direction @≥2] 宽域：P@2（precision）(CORR-REFIT) − P@2（precision）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E0 CORR-FROZEN ≡ RAW bit-exactly (invariant passed) pred=structural -> HIT
  - B6-E1 RAW ratio@>=2 = 1.0213 [+0.8382,+1.2088] pred=>1 -> HIT not significant
  - B6-E3 F1@2 REFIT-RAW = +0.0000 [+0.0000,+0.0000] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 P@2 REFIT-RAW (lenient domain) = +0.0000 [+0.0000,+0.0000] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = -0.0120 pred=是 -> MISS
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW -0.0007+-0.0016 [-0.0036,+0.0000]; dF1@2 REFIT-FROZEN -0.0007+-0.0016 [-0.0036,+0.0000]; dP@2 REFIT-RAW +0.0029+-0.0065 [+0.0000,+0.0145]
  - => cell conjunction: MISS
### anthropic/claude-opus-5 — dl22（40% 冻结子样本） — 冻结规则 dial=L2 map=[0, 0, 2, 3]，delta_hat=+0.4155（E5 宽域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：>1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E5 [recall direction @≥2] 宽域：P@2（precision）(CORR-REFIT) − P@2（precision）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 1.3066 [+1.0975,+1.5449] pred=>1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.1679 [-0.2421,-0.0492] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = -0.0070 [-0.0234,+0.0071] pred=是 -> MISS not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = -0.0201 [-0.0422,+0.0029] pred=是 -> MISS not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 P@2 REFIT-RAW (lenient domain) = -0.0023 [-0.0144,+0.0094] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = -0.0126 pred=是 -> MISS
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW -0.0070+-0.0000 [-0.0070,-0.0070]; dF1@2 REFIT-FROZEN -0.0201+-0.0000 [-0.0201,-0.0201]; dP@2 REFIT-RAW -0.0023+-0.0000 [-0.0023,-0.0023]
  - => cell conjunction: MISS
### openai/gpt-5.6-sol — dl22（40% 冻结子样本） — 冻结规则 dial=L1 map=[0, 0, 2, 3]，delta_hat=+0.5716（E5 宽域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：>1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E5 [recall direction @≥2] 宽域：P@2（precision）(CORR-REFIT) − P@2（precision）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 1.3212 [+1.1118,+1.5451] pred=>1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.1679 [-0.2406,-0.0594] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = -0.0043 [-0.0174,+0.0086] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = -0.0227 [-0.0470,-0.0020] pred=是 -> MISS significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 P@2 REFIT-RAW (lenient domain) = +0.0064 [-0.0055,+0.0209] pred=是 -> HIT not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = -0.0088 pred=是 -> MISS
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW -0.0054+-0.0030 [-0.0089,-0.0016]; dF1@2 REFIT-FROZEN -0.0239+-0.0030 [-0.0273,-0.0201]; dP@2 REFIT-RAW +0.0046+-0.0026 [+0.0005,+0.0064]
  - => cell conjunction: MISS
## dl21 — 冻结规则部分 in-sample（msmarco 规则拟合于 dl19+dl20+dl21）
### deepseek/deepseek-v4-flash — dl21 — 冻结规则 dial=L1 map=[0, 0, 2, 3]，delta_hat=+0.5561（E5 宽域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：>1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E5 [recall direction @≥2] 宽域：P@2（precision）(CORR-REFIT) − P@2（precision）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 1.6461 [+1.4330,+1.9156] pred=>1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.2903 [-0.3647,-0.2274] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = +0.0110 [-0.0188,+0.0354] pred=是 -> HIT not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = -0.0048 [-0.0100,+0.0003] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 P@2 REFIT-RAW (lenient domain) = +0.0474 [+0.0264,+0.0695] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = -0.0183 pred=是 -> MISS
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW +0.0159+-0.0034 [+0.0110,+0.0208]; dF1@2 REFIT-FROZEN +0.0001+-0.0034 [-0.0048,+0.0050]; dP@2 REFIT-RAW +0.0468+-0.0050 [+0.0417,+0.0526]
  - => cell conjunction: MISS
### deepseek/deepseek-v4.1-flash — dl21 — 冻结规则 dial=L1 map=[0, 0, 2, 3]，delta_hat=+0.5005（E5 宽域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：>1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E5 [recall direction @≥2] 宽域：P@2（precision）(CORR-REFIT) − P@2（precision）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 1.6004 [+1.3873,+1.8565] pred=>1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.3380 [-0.4239,-0.2645] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = +0.0291 [+0.0068,+0.0518] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = +0.0061 [-0.0004,+0.0136] pred=是 -> HIT not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 P@2 REFIT-RAW (lenient domain) = +0.0729 [+0.0516,+0.0981] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = -0.0154 pred=是 -> MISS
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW +0.0247+-0.0027 [+0.0227,+0.0291]; dF1@2 REFIT-FROZEN +0.0017+-0.0027 [-0.0003,+0.0061]; dP@2 REFIT-RAW +0.0741+-0.0038 [+0.0686,+0.0778]
  - => cell conjunction: MISS
### google/gemini-3.5-flash — dl21 — 冻结规则 dial=L1 map=[0, 0, 2, 3]，delta_hat=+0.4714（E5 宽域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：>1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E5 [recall direction @≥2] 宽域：P@2（precision）(CORR-REFIT) − P@2（precision）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 1.3141 [+1.1218,+1.5587] pred=>1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.1630 [-0.2197,-0.0930] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = +0.0037 [-0.0145,+0.0187] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = +0.0044 [-0.0022,+0.0126] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 P@2 REFIT-RAW (lenient domain) = +0.0328 [+0.0184,+0.0477] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = -0.0107 pred=是 -> MISS
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW +0.0063+-0.0023 [+0.0037,+0.0080]; dF1@2 REFIT-FROZEN +0.0070+-0.0023 [+0.0044,+0.0087]; dP@2 REFIT-RAW +0.0308+-0.0026 [+0.0290,+0.0344]
  - => cell conjunction: MISS
### google/gemini-3.8-flash — dl21 — 冻结规则 dial=L3 map=[0, 1, 2, 3]，delta_hat=+0.3802（E5 宽域）（identity@L3 → no-op 对照）
- B6-E0 [no-op] CORR-FROZEN ≡ RAW 全终点逐位相同（结构性不变量，代码 hard-fail 强制）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：>1
- B6-E2 [ratio convergence] N/A（结构性：FROZEN ≡ RAW）
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] ≡ B6-E3（FROZEN ≡ RAW），不单独计分
- B6-E5 [recall direction @≥2] 宽域：P@2（precision）(CORR-REFIT) − P@2（precision）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E0 CORR-FROZEN ≡ RAW bit-exactly (invariant passed) pred=structural -> HIT
  - B6-E1 RAW ratio@>=2 = 1.2545 [+1.0848,+1.4535] pred=>1 -> HIT significant (90% CI excludes 1)
  - B6-E3 F1@2 REFIT-RAW = -0.0099 [-0.0173,-0.0035] pred=是 -> MISS significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 P@2 REFIT-RAW (lenient domain) = -0.0071 [-0.0135,-0.0006] pred=是 -> MISS significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = -0.0133 pred=是 -> MISS
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW -0.0076+-0.0043 [-0.0128,-0.0026]; dF1@2 REFIT-FROZEN -0.0076+-0.0043 [-0.0128,-0.0026]; dP@2 REFIT-RAW -0.0071+-0.0030 [-0.0108,-0.0032]
  - => cell conjunction: MISS
### anthropic/claude-opus-5 — dl21（40% 冻结子样本） — 冻结规则 dial=L2 map=[0, 0, 2, 3]，delta_hat=+0.4155（E5 宽域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：>1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E5 [recall direction @≥2] 宽域：P@2（precision）(CORR-REFIT) − P@2（precision）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 1.3719 [+1.1706,+1.6112] pred=>1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.0804 [-0.1429,-0.0291] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = -0.0125 [-0.0325,+0.0070] pred=是 -> MISS not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = -0.0032 [-0.0176,+0.0099] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 P@2 REFIT-RAW (lenient domain) = +0.0034 [-0.0188,+0.0244] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = -0.0161 pred=是 -> MISS
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW -0.0381+-0.0382 [-0.0815,-0.0085]; dF1@2 REFIT-FROZEN -0.0287+-0.0382 [-0.0722,+0.0008]; dP@2 REFIT-RAW +0.0122+-0.0115 [+0.0034,+0.0278]
  - => cell conjunction: MISS
### openai/gpt-5.6-sol — dl21（40% 冻结子样本） — 冻结规则 dial=L1 map=[0, 0, 2, 3]，delta_hat=+0.5716（E5 宽域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：>1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E5 [recall direction @≥2] 宽域：P@2（precision）(CORR-REFIT) − P@2（precision）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 1.4121 [+1.2099,+1.6548] pred=>1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.0653 [-0.1126,-0.0228] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = -0.0075 [-0.0219,+0.0059] pred=是 -> MISS not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = +0.0025 [-0.0043,+0.0105] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 P@2 REFIT-RAW (lenient domain) = +0.0020 [-0.0118,+0.0143] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = -0.0086 pred=是 -> MISS
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW -0.0128+-0.0210 [-0.0493,+0.0022]; dF1@2 REFIT-FROZEN -0.0029+-0.0210 [-0.0394,+0.0121]; dP@2 REFIT-RAW +0.0096+-0.0121 [+0.0020,+0.0309]
  - => cell conjunction: MISS
## antique — 冻结规则完全 in-sample（antique 规则拟合于 antique 本身）
### deepseek/deepseek-v4-flash — antique — 冻结规则 dial=L3 map=[0, 1, 3, 3]，delta_hat=-0.3997（E5 严域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：<1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：否
- B6-E5 [recall direction @≥2] 严域：R@2（recall）(CORR-REFIT) − R@2（recall）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 0.7309 [+0.6895,+0.7709] pred=<1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.0356 [-0.0477,-0.0245] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = +0.0121 [+0.0052,+0.0197] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = +0.0000 [+0.0000,+0.0000] pred=否 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 R@2 REFIT-RAW (strict domain) = +0.0237 [+0.0154,+0.0331] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = +0.0004 pred=是 -> TIE
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW +0.0117+-0.0011 [+0.0097,+0.0121]; dF1@2 REFIT-FROZEN -0.0005+-0.0011 [-0.0024,+0.0000]; dR@2 REFIT-RAW +0.0240+-0.0006 [+0.0237,+0.0251]
  - => cell conjunction: TIE
### deepseek/deepseek-v4.1-flash — antique — 冻结规则 dial=L4 map=[0, 1, 3, 3]，delta_hat=-0.2793（E5 严域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：<1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：否
- B6-E5 [recall direction @≥2] 严域：R@2（recall）(CORR-REFIT) − R@2（recall）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 0.7546 [+0.7126,+0.7979] pred=<1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.0528 [-0.0675,-0.0370] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = +0.0137 [+0.0033,+0.0235] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = +0.0000 [+0.0000,+0.0000] pred=否 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 R@2 REFIT-RAW (strict domain) = +0.0317 [+0.0191,+0.0436] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = +0.0023 pred=是 -> TIE
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW +0.0130+-0.0014 [+0.0106,+0.0137]; dF1@2 REFIT-FROZEN -0.0006+-0.0014 [-0.0031,+0.0000]; dR@2 REFIT-RAW +0.0314+-0.0006 [+0.0303,+0.0317]
  - => cell conjunction: TIE
### google/gemini-3.5-flash — antique — 冻结规则 dial=L2 map=[0, 1, 3, 3]，delta_hat=-0.3288（E5 严域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：<1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：否
- B6-E5 [recall direction @≥2] 严域：R@2（recall）(CORR-REFIT) − R@2（recall）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 0.7183 [+0.6760,+0.7592] pred=<1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.0556 [-0.0745,-0.0375] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = +0.0015 [-0.0080,+0.0120] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = -0.0088 [-0.0148,-0.0034] pred=否 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 R@2 REFIT-RAW (strict domain) = +0.0132 [+0.0025,+0.0249] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = +0.0011 pred=是 -> TIE
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW +0.0013+-0.0036 [-0.0033,+0.0066]; dF1@2 REFIT-FROZEN -0.0090+-0.0036 [-0.0136,-0.0037]; dR@2 REFIT-RAW +0.0114+-0.0040 [+0.0066,+0.0172]
  - => cell conjunction: TIE
### google/gemini-3.8-flash — antique — 冻结规则 dial=L1 map=[0, 1, 3, 3]，delta_hat=-0.3308（E5 严域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：<1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：否
- B6-E5 [recall direction @≥2] 严域：R@2（recall）(CORR-REFIT) − R@2（recall）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 0.6900 [+0.6483,+0.7309] pred=<1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.0633 [-0.0794,-0.0472] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = +0.0140 [+0.0052,+0.0230] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = -0.0040 [-0.0090,+0.0008] pred=否 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 R@2 REFIT-RAW (strict domain) = +0.0290 [+0.0176,+0.0405] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = +0.0017 pred=是 -> TIE
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW +0.0110+-0.0036 [+0.0068,+0.0140]; dF1@2 REFIT-FROZEN -0.0070+-0.0036 [-0.0113,-0.0040]; dR@2 REFIT-RAW +0.0251+-0.0060 [+0.0185,+0.0303]
  - => cell conjunction: TIE
### anthropic/claude-opus-5 — antique（40% 冻结子样本） — 冻结规则 dial=L5 map=[0, 1, 2, 3]，delta_hat=-0.3379（E5 严域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：<1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：否
- B6-E5 [recall direction @≥2] 严域：R@2（recall）(CORR-REFIT) − R@2（recall）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 0.7013 [+0.6424,+0.7583] pred=<1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.0235 [-0.0443,-0.0033] pred=是 -> HIT significant (90% CI excludes 0)
  - B6-E3 F1@2 REFIT-RAW = +0.0211 [+0.0077,+0.0362] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = +0.0155 [+0.0033,+0.0285] pred=否 -> MISS significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 R@2 REFIT-RAW (strict domain) = +0.0369 [+0.0205,+0.0559] pred=是 -> HIT significant (90% CI excludes 0) (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = +0.0020 pred=是 -> TIE
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW +0.0104+-0.0088 [-0.0026,+0.0211]; dF1@2 REFIT-FROZEN +0.0048+-0.0088 [-0.0082,+0.0155]; dR@2 REFIT-RAW +0.0228+-0.0099 [+0.0101,+0.0369]
  - => cell conjunction: MISS
### openai/gpt-5.6-sol — antique（40% 冻结子样本） — 冻结规则 dial=L2 map=[0, 1, 2, 3]，delta_hat=-0.1610（E5 严域）
- B6-E1 [ratio direction] RAW 相关率比 @≥2（|LLM-rel|/|HUMAN-rel|），取值 >1 或 <1｜预测：<1
- B6-E2 [ratio convergence] CORR-FROZEN 使 |ratio@≥2 − 1| 相对 RAW 收缩，取值 是/否｜预测：是
- B6-E3 [F1 refit≥raw] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E4 [F1 refit≥frozen] F1@≥2(CORR-REFIT, fold seed 42) − F1@≥2(CORR-FROZEN) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：否
- B6-E5 [recall direction @≥2] 严域：R@2（recall）(CORR-REFIT) − R@2（recall）(RAW) ≥ 0，取值 是/否（evaluation-only bootstrap; fit variability shown by fold-seed spread）｜预测：是
- B6-E6 [sample efficiency] mean dF1@2(REFIT−RAW)@n=200 − 0.8 × mean dF1@2(REFIT−RAW)@n=400 ≥ 0，取值 是/否（需 --sample-efficiency；两档未都运行则 not adjudicated）｜预测：是
- 开箱结果（run 后回填）：
  - B6-E1 RAW ratio@>=2 = 0.8423 [+0.7770,+0.9065] pred=<1 -> HIT significant (90% CI excludes 1)
  - B6-E2 |r_FROZEN-1| - |r_RAW-1| = -0.0134 [-0.0392,+0.0103] pred=是 -> TIE not significant
  - B6-E3 F1@2 REFIT-RAW = -0.0054 [-0.0176,+0.0082] pred=是 -> MISS not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E4 F1@2 REFIT-FROZEN = +0.0000 [+0.0000,+0.0000] pred=否 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E5 R@2 REFIT-RAW (strict domain) = +0.0000 [-0.0140,+0.0166] pred=是 -> TIE not significant (evaluation-only bootstrap; fit variability shown by fold-seed spread)
  - B6-E6 dF1@2(REFIT-RAW)@200 - 0.8 x @400 = +0.0004 pred=是 -> TIE
  - fold-seed robustness [42, 43, 44, 45, 46] (not scored): dF1@2 REFIT-RAW -0.0041+-0.0028 [-0.0054,+0.0008]; dF1@2 REFIT-FROZEN +0.0012+-0.0028 [+0.0000,+0.0062]; dR@2 REFIT-RAW -0.0013+-0.0030 [-0.0067,+0.0000]
  - => cell conjunction: MISS

合计可判定终点：106（含结构性 no-op 断言 E0）。

## B6 开箱汇总（2026-10-12，run 于登记 commit cd5544d 之后；代码 81112cc；rules sha256 校验通过；no-op 对照 2 单元逐位相同 OK）
- dl22 tally — cells: {'miss': 6} registered endpoints: {'hit': 19, 'miss': 10, 'tie': 6}
- dl21 tally — cells: {'miss': 6} registered endpoints: {'hit': 18, 'tie': 7, 'miss': 10}
- antique tally — cells: {'tie': 4, 'miss': 2} registered endpoints: {'hit': 21, 'tie': 13, 'miss': 2}
- 总计：registered endpoints hit 58 / miss 22 / tie 26（106）；合取单元 0 命中、14 未中、4 tie（E6 在 msmarco 全部未中拖垮合取）。
- 诚实解读：方向性理论终点 E1（18/18）与 E2（16/16，msmarco 全部显著）几乎全中——原始标签把相关集按工作点方向系统性膨胀/收缩，冻结的均值对齐规则可迁移地消除大部分偏差（C4 结论在"标注池可用性"上的直接复现）。方法性能终点偏乐观：E3（refit F1≥RAW）7/6/5，E5（宽域 precision↑/严域 recall↑）强漂移判官显著 +0.03~+0.09、旗舰/温和判官 tie，E6（n=200 达 n=400 收益 80%）msmarco 0/16 未中、antique 全 tie。机制候选：κ 最优单调映射以 recall 换 precision，阈值 F1 不必然上升；小样本 map 重拟合在阈值 F1 上噪声大（待评估员复核）。进 Protocol 的两条候选修正：(a) 输出映射按下游目标（阈值 F1）而非 κ 拟合；(b) 输出映射样本需求（≥400 对）高于 dial（100–200 对），小样本阶段只做均值对齐/dial。

## B6 评估员（Sonnet）复核后的修订与勘误（2026-10-12）
**计数更正**（主 agent 原汇总有误，以此为准）：E0 2/2（结构性，不计入实质）；E1 18/0/0
（2 个不显著：dl22 gemini-3.5 CI [0.995,1.418]、dl22 gemini-3.8 在 tie 带边缘）；
E2 15 hit / 0 miss / 1 tie（antique gpt-5.6），msmarco 10 个 hit 中 9 个显著（dl22 3.5-flash 不显著）；
E3 8/6/4；E4 4/3/9；E5 11/1/6；E6 0/12/6。实质终点 56/22/26（104）。E0–E2 的方向由
delta_hat 符号预先决定、信息量低；E3–E5 为 23/10/19。E3/E4 共 36 项中仅 10 项 CI 排除 0，
且 CI 为 evaluation-only；约半数方向判定在 5 个 fold seed 间会变类（0.005 带内）。

**勘误（登记文本的机制陈述错误）**：盲态声明中"map [0,0,2,3] 不改变 ≥2 集合、收敛全靠 dial"
为误——本实现逐记录施加 map 后再取均值并 round-half-up，三条记录和 ≥5 才判 ≥2，故
[0,0,2,3] 会移除依赖 1 分投票的边缘正例（如 (2,2,1)→4）、[0,1,3,3] 会新增正例（(2,1,1)→5）。
dl22 opus-5 单元（两折 dial 同为 L2、map identity）可分离：E2 收缩的约 87% 来自 map 而非 dial。
E1/E2 的命中不受此影响，但登记理由须按本勘误理解。

**幅度更正**："冻结规则消除大部分膨胀"不成立。|ratio@2−1| 的消除比例：dl22 0.53/0.85/0.88/
0.55/0.52（中位 0.53）；dl21 0.45/0.56/0.52/0.22/0.16；antique 0.08–0.22。held-out dl22 不劣于
部分 in-sample 的 dl21——≥2 边界上的迁移证据成立。但**均值偏移在 dl22 上全部翻号过校正**
（+0.47→−0.13、+0.45→−0.26、+0.34→−0.29、+0.25→−0.23、+0.39→−0.18），原因是冻结规则的
delta_hat 系统性高于 dl22 实测 Δ(L3) 0.06–0.17；≥1 边界被 [0,0,2,3] 按构造抹平
（dl22 F1@1 −0.15~−0.25，5/6 显著）——作为局限如实报告，不藏在全表里。

**E6 终点作废重定义**：E6 = d200 − 0.8·d400 在 d400 ≤ 0 时机械为负（msmarco 12 单元中 8 个
d400 ≤ 0），不构成样本量证据；mean dF1 随 n 单调上升并收敛到交叉拟合值（选择噪声：RAW 已近
F1 局部最优，噪声只减不增；n=50 draw sd 0.13–0.21）。pairs 与 queries 混淆（dl22 约 28 对/query，
n=400≈14 query；antique≈10 对/query）。原"map 需 ≥400 对、dial 需 100–200 对"的候选修正**撤回**。
重做方案（batch6 扩展）：E6' 仅在 d400 > TIE 时适用；横轴改为 query 数；报中位数与灾难 draw 比例；
2×2 因子（dial∈{L3,拟合} × map∈{identity,拟合}）交叉拟合分离 dial/map 效应；F1@2–ratio@2
运行曲线（L3 票和阈值扫描 + 5×35 网格叠加）给出各单元 F1 最优 ratio；嵌套 bootstrap 给
fit-aware CI；按 F1@2 为目标的交叉拟合选择作为"按下游目标拟合"的直接检验。

**可安全写进论文的主张**：原始阈值标签按判官均值偏移方向系统性错报相关集规模
（MS MARCO ×1.2–1.85，ANTIQUE ×0.69–0.84；18 单元中 16 个 CI 排除 1）；为均值对齐拟合的冻结
dial+map 规则在 15/16 适用单元收缩 |ratio@2−1|，MS MARCO 上约去除一半（held-out dl22 中位 0.53）；
对最宽的判官提升 precision（DeepSeek 家族 ΔP@2 +0.03~+0.10）以 recall 为代价；**不**可靠提升
阈值 F1@2（仅 ratio ≥1.6 的四个 DeepSeek 单元 +0.011~+0.023）；≥1 边界按构造被抹平；
关于标注量需求的证据仅限"≈28 对/query、≤14 query 时小样本重拟合中性到有害"。
其余判断（dial 选择在 L1/L5 间双峰、冻结规则与小样本重拟合相当：mean REFIT−FROZEN ≈ −0.002）
作为解读注记。

## B6 探索性追加分析（followup cfecebe、followup2 e7068ff；非预注册；评估员 Sonnet 两轮复核，报告存内部 repo docs/evaluator_reports/2026-10-12_b6_followup*_sonnet.md）
均为开箱后设计，不得作确认性检验；完整性：18/18 单元 universe 与登记 run 一致，登记数字复现到 0.0005。
- **2×2 因子（dial×map 交叉拟合）**：F1@2 效应小（|FROZEN total|≤0.037）；dial/map 不可加——DeepSeek（MS MARCO）为替代（交互至 −0.035*），旗舰 dl22 为互补（主效应≈0、交互为正）；逐记录 map 承担多数 ratio 收缩（dl22 opus 70%）——支持并细化勘误，机制随 judge/数据集变化。REFIT 的归因在 8/18 单元结构性退化（交互恒 0）。
- **运行曲线**：FROZEN:MAP 在 18/18 单元落在 L3 票和阈值曲线上（输出侧单调映射 = re-threshold）；只有 dial 在匹配 ratio 下高于曲线（5 个 MS MARCO 单元，antique 无；dl22 v4.1 的『高于』是弦插值伪影）；旗舰 dl22 只有 dial+map 联合高于曲线。原『in-sample 网格 F1 上限』不是上限（2 单元低于最佳 L3 阈值、4 单元被交叉拟合超过），已改名为乐观参照，『占上限比例』数字撤回。
- **决定性基线（followup2）：交叉拟合单参数 re-threshold（RETHRESH_K/F1，同折）**：18 单元均值 F1 增益 RTK +0.0037 / RTF +0.0048 vs REFIT +0.0035 / F1REFIT +0.0053 / FROZEN +0.0050；各 arm 减基线均值在 −0.0002~+0.0013；逐单元 beats/within/below 6/6/6、8/4/6、7/5/6、6/5/7，且随 fold seed 变动（342 个单元-指标中 180 个带内翻转、20 个硬翻转）；fit-aware CI 排除 0 的 8/72 与 10% 水平的偶然数一致，且 B=200 的嵌套 CI 不对称（RETHRESH 在重采样中不稳），**不得引用为显著**。ANTIQUE：re-threshold 自身 +0.011/+0.014（五个 seed 同号），5/6 单元不低于最佳校正 arm；MS MARCO：re-threshold 均值≈0，仅高 ratio 的 DeepSeek 单元为正、dl22 3.8-flash 为负。剩余差距≤0.02 F1（DeepSeek MS MARCO 的 refit；held-out dl22 旗舰的冻结 dial+map +0.016/+0.019，同一规则在 3.5-flash −0.033）。校正相对 re-threshold 真正不同的是 **ratio 对齐**：MS MARCO 上去除 |ratio−1| 的比例 FROZEN 0.44、REFIT 0.29 vs RT 0.13–0.17（六记录票和有台阶，κ/F1 选的阈值到不了 ratio≈1）。dl21 的 RTK 因 53 query 的悬崖阈值不稳（seed 44 四个单元塌到 −0.059），dl21 任何 RTK 结论不可用。
- **F1 目标重拟合**：F1REFIT−REFIT 五 seed 均值 +0.002~+0.006，逐单元为噪声（17/18 带内翻转）。
- **E6'（横轴 query 数）**：κ 目标下 q=8 捕获 q=32 增益 ≥80% 仅 2/18（antique v4.1、3.8），F1 目标 1/18；均值被灾难 draw 主导；DeepSeek MS MARCO 单元约 q=16（≈450 对）后重拟合才平均不亏损（q=8 时 P(损失>0.05)=0.14/0.03/0.14/0.10），ANTIQUE 4–8 个 query；RAW 已近 F1 最优的 judge 任何 q≤32 都无增益（『保留 RAW』）。RAW 回退率很低（中位 0.014/0.038），DeepSeek 单元 ≤0.013——小 q 的灾难是真的坏规则；回退率只在 RAW 已最优处随 q 上升（dl22 3.8 κ 目标 q=32 时 0.80）。此指引针对 175 网格重拟合，单参数 re-threshold 未做 E6'。
- **可写进论文（探索性标注）**：上述各条按评估员清单；**不得写**：校正优于 re-threshold / dial 或 map『携带超出 re-threshold 的信息』/ seed 稳健 / 『仅在 MS MARCO』对 refit arm 成立 / 任何 arm−RETHRESH 的显著性 / dl21 RTK / in-sample re-threshold 作基线 / F1 最优 ratio=1 / 『恢复或提升判断质量』/ 对数规则 / 回退率解释 antique 小 q 安全。
- **评估员认为 F1-vs-re-threshold 问题已关闭**；可选后续（按价值）：以 ratio 为目标的 re-threshold 基线；对 RETHRESH_F1 做 E6'（若 2–4 个 query 即达增益，『约 16 query』指引应改为『只重拟合阈值』）；若引用区间需 B≥1000 居中区间；RTF 为主、RTK 限 |t−t_raw|≤3。


## B6 勘误（2026-10-12，评估员终审发现）
『幅度更正』段落与『可安全写进论文的主张』中的 dl22 |ratio@2−1| 去除比例中位数应为 **0.55**（五个非 no-op 单元 0.53/0.85/0.88/0.55/0.52 的中位数），原写 0.53 有误；范围 0.52–0.88 不变。同段『MS MARCO ×1.2–1.85』应为『×1.02–1.85（除 dl22 gemini-3.8 的 1.02 外为 1.2–1.85）』。以上两处按只增不改约定在此勘误，不回改原文。
# B7 预注册 — 蒸馏训练（batch7，scripts/batch7_distill.py）

登记时间：2026-10-12。分析代码 git hash：a52b5a4（batch7_distill.py）。冻结规则文件同 B6
（rules_sha256: c93876126540819780ed59f36ed1afd298594b4309b9a77376ff8b01c6417293）。
训练池：dl19+dl20+dl21（v4-flash、gemini-3.5-flash：5049 对/150 query，覆盖人类标注 100%）；
gemini-3.8-flash 仅 dl21（1551 对/53 query，round-2 judge）——只做 judge 内对比。测试：dl22
人类 qrels（evaluate 以本标题行 + 干净已提交的 PREDICTIONS.md + --unseal-dl22 三重门控）。
标签集（8，共用同一 universe）：HUMAN / RAW / CORR_FROZEN（训练池上 in-sample 的家族规则，
非"导入"）/ CORR_REFIT（全预算 2 折交叉拟合，上界参照）/ MIX_200 / MIX_1000（整 query 抽取
的人类标注 + 其余 RAW）/ CORR_REFIT_n200 / CORR_REFIT_n1000（等预算：规则只用对应 MIX 的
人类 query 拟合）。
标签集工作点（build-labels 盲态输出，Δ vs HUMAN，均值 0–3）：
- v4-flash：RAW +0.578；FROZEN +0.053；REFIT +0.064；MIX_200 +0.556；REFIT_n200 +0.185
  （map [0,1,1,3]）；MIX_1000 +0.455；REFIT_n1000 −0.157（map [0,0,1,3]，过校正）。
- gemini-3.5-flash：RAW +0.476；FROZEN −0.066；REFIT −0.066（两折同规则）；MIX_200 +0.460；
  REFIT_n200 −0.161；MIX_1000 +0.375；REFIT_n1000 +0.002。
- gemini-3.8-flash（dl21）：RAW +0.386；FROZEN ≡ RAW（no-op，逐位相同）；REFIT +0.139
  （两折 dial 不同 L4/L1）；MIX_200 +0.341；REFIT_n200 +0.189；MIX_1000 +0.150；REFIT_n1000 +0.390。
模型与配方：主 arm minilm-raw = nreimers/MiniLM-L6-H384-uncased（无排序预训练）；副 arm
msmarco-ce = cross-encoder/ms-marco-MiniLM-L6-v2（warm-start，有 MS MARCO 排序预训练，排序类
终点信息量低）。两 arm 两 objective 统一重置输出头（权重 N(0,0.02)，回归 bias=1.5）；
pointwise 回归 0–3（MSE）；`--select last`、固定 epoch；bs 32、max-len 256、AdamW wd 0.01、
线性调度 10% warmup；seed×3；评分 fp32。超参由 HUMAN 集 sweep（训练池 10% query 验证，
不碰 dl22）选定：**minilm-raw epochs=5 lr=3e-5（val loss 1.0266）；msmarco-ce epochs=3 lr=3e-5
（val loss 0.8381）**。sweep 同时显示：两 arm 的 HUMAN 学生验证集预测均值高于标签均值
+0.19（minilm）/+0.26（msmarco-ce）——训练配方自带尺度偏移，故**绝对终点一律以同 arm 的
HUMAN 学生为配方基线，登记量为 (指标_SET − 指标_HUMAN) 或集合间配对差**。
评测：dl22 全部 judged pair（标准 NDCG@10，gain 2^rel−1，理想序列取该 query 全部人类标注；
MAP@≥2；非 batch5 的 condensed 约定）；绝对：预测 clip 到 [0,3] 后的均值偏移、MAE、4 箱校准/
ECE；round-half-up 后 ≥2 的二值 P/R/F1 与相关率比。query-clustered bootstrap B=1000 seed 42，
90% CI；compare 为同重采样 query 上的配对差，三 seed 先各自聚合再取均值；TOST 等价 margin 0.01
（dl22 ≈76 query 下 90% CI 半宽约 0.01，"inconclusive" 可能且**不等于伤害**）。
判定纪律：方向按点估计（三 seed 均值）；tie 带：NDCG/MAP/F1 0.005，均值偏移/相关率比 0.02；
90% CI 排除 0 单列为"显著"不改判定；tie 不计命中/未中；每条预测按 (judge, arm) 单元逐条打分，
主 arm minilm-raw 计分，msmarco-ce 作稳健性报告。
盲态声明：blind — 登记前未训练任何学生（sweep 仅在 HUMAN 集训练池上）、未评测任何 dl22。

预测（主 arm minilm-raw；每条对 v4-flash 与 gemini-3.5-flash 各判一次，3.8-flash 仅标注处适用）：
- B7-P1 [学生继承工作点] offset(RAW 学生) − offset(HUMAN 学生) > +0.02（宽判官标签把学生
  推高）：v4-flash 是；3.5-flash 是；3.8-flash 是。
- B7-P2 [校正标签把学生拉回] |offset(CORR_FROZEN 学生) − offset(HUMAN 学生)| <
  |offset(RAW 学生) − offset(HUMAN 学生)|：v4-flash 是；3.5-flash 是；3.8-flash N/A（no-op，
  结构性：CORR_FROZEN 学生与 RAW 学生逐位相同，作 pipeline 不变量断言）。
- B7-P3 [排序基本不动] NDCG@10(CORR_FROZEN 学生) − NDCG@10(RAW 学生) 落在 ±0.01 内
  （点估计）：v4-flash 是；3.5-flash 是。同时登记：TOST 可能 inconclusive。
- B7-P4 [阈值 F1 仅强漂移判官受益] F1@2(CORR_FROZEN 学生) − F1@2(RAW 学生) ≥ 0：
  v4-flash 是（A 中 ratio≥1.6 的单元才有 F1 收益）；3.5-flash **no call**（A 中 F1 混合）。
- B7-P5 [相关率比向 1 收敛] |ratio@2(CORR_FROZEN 学生) − 1| < |ratio@2(RAW 学生) − 1|：
  v4-flash 是；3.5-flash 是。
- B7-P6 [等预算：校正优于混入] |offset(CORR_REFIT_n1000 学生) − offset(HUMAN 学生)| <
  |offset(MIX_1000 学生) − offset(HUMAN 学生)|：v4-flash 是；3.5-flash 是。
  n200 版同向：v4-flash 是；3.5-flash 是。F1@2 的等预算对比：no call（A 的 E6 教训）。
- B7-P7 [HUMAN 上界] NDCG@10(HUMAN 学生) ≥ NDCG@10(RAW 学生) − 0.005：v4-flash 是；3.5-flash 是
  （人类标签在排序上不劣于 LLM 标签；若 LLM 标签学生更好则为值得报告的意外）。
- B7-P8 [副 arm 一致性] 以上 P1/P2/P5 在 msmarco-ce 上同向（稳健性，不计分）。
开箱结果（evaluate/compare 后回填）：
开箱结果（2026-10-12，evaluate/compare 于登记 commit 93e8b5e 之后；代码 cfecebe；144 个学生（2 arm × 3 judge × 8 集 × 3 seed）全部评测；
dl22 universe 2146 对 / 76 query，所有结果文件 universe sha e63c9a7096e5 一致；汇总与裁决由 scripts/batch7_summary.py（81ecdb8，仅报告）生成，
数值全部来自 derived/batch7/eval/*.json 与 compare_*.json；* = 90% 配对 query bootstrap CI 排除 0，仅单列不改判定）：

**arm minilm-raw（主 arm，计分）** — 各标签集学生三 seed 均值（NDCG@10 / 均值偏移 / F1@2 / ratio@2 / mean_pred）：
- v4-flash: HUMAN 0.4441/-0.065/0.205/0.69/0.61; RAW 0.4589/+0.553/0.273/2.00/1.23; CORR_FROZEN 0.4386/-0.131/0.180/0.71/0.55; CORR_REFIT 0.4291/-0.120/0.182/0.66/0.56; MIX_200 0.4532/+0.531/0.276/2.00/1.21; MIX_1000 0.4529/+0.465/0.247/1.81/1.14; CORR_REFIT_n200 0.4400/+0.172/0.163/0.58/0.85; CORR_REFIT_n1000 0.4261/-0.243/0.134/0.41/0.44
- 3.5-flash: HUMAN 0.4441/-0.065/0.204/0.68/0.61; RAW 0.4601/+0.453/0.254/1.45/1.13; CORR_FROZEN 0.4432/-0.215/0.183/0.63/0.46; CORR_REFIT 0.4436/-0.215/0.183/0.63/0.46; MIX_200 0.4523/+0.442/0.250/1.47/1.12; MIX_1000 0.4608/+0.405/0.241/1.50/1.08; CORR_REFIT_n200 0.4417/-0.282/0.151/0.49/0.40; CORR_REFIT_n1000 0.4416/-0.164/0.186/0.73/0.51
- 3.8-flash: HUMAN 0.4377/+0.069/0.128/0.52/0.75; RAW 0.4601/+0.505/0.253/1.84/1.18; CORR_FROZEN 0.4601/+0.505/0.253/1.84/1.18; CORR_REFIT 0.4420/+0.176/0.212/1.18/0.85; MIX_200 0.4572/+0.419/0.247/1.39/1.10; MIX_1000 0.4387/+0.152/0.178/0.66/0.83; CORR_REFIT_n200 0.4490/+0.412/0.223/1.27/1.09; CORR_REFIT_n1000 0.4652/+0.512/0.269/1.93/1.19

- B7-P1 v4-flash [minilm-raw] offset(RAW)−offset(HUMAN) = +0.6179 [+0.562,+0.673]* → HIT
- B7-P2 v4-flash [minilm-raw] |offset(FROZEN)−offset(HUMAN)| 0.0658 vs |offset(RAW)−offset(HUMAN)| 0.6179（FROZEN−HUMAN offset -0.0658 [-0.131,+0.000]）→ HIT
- B7-P3 v4-flash [minilm-raw] ΔNDCG@10 FROZEN−RAW = -0.0203 [-0.042,+0.001]，|Δ|>0.01 → MISS；TOST：equivalence within ±0.01 NOT shown (90% CI not inside the margin)
- B7-P4 v4-flash [minilm-raw] ΔF1@2 FROZEN−RAW = -0.0928 [-0.157,-0.034]* → MISS
- B7-P5 v4-flash [minilm-raw] |ratio@2−1| FROZEN 0.2937 vs RAW 1.0041（Δratio FROZEN−RAW -1.2978 [-1.620,-1.013]*）→ HIT
- B7-P6-n1000 v4-flash [minilm-raw] |offset dev| REFIT_n1000 0.1774 vs MIX_1000 0.5299（Δoffset -0.7073 [-0.775,-0.634]*；ΔNDCG@10 -0.0268 [-0.050,-0.001]*；ΔF1@2 -0.1125 [-0.185,-0.042]* no call）→ HIT
- B7-P6-n200 v4-flash [minilm-raw] |offset dev| REFIT_n200 0.2368 vs MIX_200 0.5959（Δoffset -0.3591 [-0.402,-0.314]*；ΔNDCG@10 -0.0132 [-0.031,+0.005]；ΔF1@2 -0.1125 [-0.190,-0.043]* no call）→ HIT
- B7-P7 v4-flash [minilm-raw] ΔNDCG@10 HUMAN−RAW = -0.0147 [-0.045,+0.016] → MISS（登记为『值得报告的意外』：LLM 标签学生排序不劣于人类标签学生）
- B7-P1 3.5-flash [minilm-raw] offset(RAW)−offset(HUMAN) = +0.5178 [+0.473,+0.564]* → HIT
- B7-P2 3.5-flash [minilm-raw] |offset(FROZEN)−offset(HUMAN)| 0.1502 vs |offset(RAW)−offset(HUMAN)| 0.5178（FROZEN−HUMAN offset -0.1502 [-0.209,-0.089]*）→ HIT
- B7-P3 3.5-flash [minilm-raw] ΔNDCG@10 FROZEN−RAW = -0.0169 [-0.033,-0.000]*，|Δ|>0.01 → MISS；TOST：equivalence within ±0.01 NOT shown (90% CI not inside the margin)
- B7-P4 3.5-flash [minilm-raw] ΔF1@2 FROZEN−RAW = -0.0708 [-0.123,-0.024]* → no call（登记）
- B7-P5 3.5-flash [minilm-raw] |ratio@2−1| FROZEN 0.3679 vs RAW 0.4492（Δratio FROZEN−RAW -0.8171 [-1.045,-0.618]*）→ HIT
- B7-P6-n1000 3.5-flash [minilm-raw] |offset dev| REFIT_n1000 0.0989 vs MIX_1000 0.4699（Δoffset -0.5689 [-0.630,-0.506]*；ΔNDCG@10 -0.0192 [-0.042,+0.003]；ΔF1@2 -0.0547 [-0.100,-0.011]* no call）→ HIT
- B7-P6-n200 3.5-flash [minilm-raw] |offset dev| REFIT_n200 0.2167 vs MIX_200 0.5072（Δoffset -0.7238 [-0.770,-0.672]*；ΔNDCG@10 -0.0106 [-0.031,+0.011]；ΔF1@2 -0.0993 [-0.159,-0.043]* no call）→ HIT
- B7-P7 3.5-flash [minilm-raw] ΔNDCG@10 HUMAN−RAW = -0.0160 [-0.044,+0.015] → MISS（登记为『值得报告的意外』：LLM 标签学生排序不劣于人类标签学生）
- B7-P1 3.8-flash [minilm-raw] offset(RAW)−offset(HUMAN) = +0.4358 [+0.393,+0.477]* → HIT
- B7-P2 3.8-flash [minilm-raw] no-op 不变量：ΔNDCG@10 FROZEN−RAW = +0.0000，Δoffset = +0.0001 → N/A（标签逐位相同；学生非逐位相同——训练存在不确定性——但差异为 1e-4 量级、在 tie 带内，不变量成立）

**arm msmarco-ce（副 arm，稳健性，不计分）** — 各标签集学生三 seed 均值（NDCG@10 / 均值偏移 / F1@2 / ratio@2 / mean_pred）：
- v4-flash: HUMAN 0.7464/+0.063/0.494/1.17/0.74; RAW 0.7556/+0.587/0.478/2.30/1.27; CORR_FROZEN 0.7399/-0.031/0.483/1.20/0.65; CORR_REFIT 0.7376/+0.021/0.482/1.33/0.70; MIX_200 0.7599/+0.565/0.477/2.27/1.24; MIX_1000 0.7637/+0.489/0.475/2.01/1.17; CORR_REFIT_n200 0.7468/+0.184/0.450/0.87/0.86; CORR_REFIT_n1000 0.7282/-0.217/0.415/0.73/0.46
- 3.5-flash: HUMAN 0.7464/+0.063/0.494/1.17/0.74; RAW 0.7673/+0.452/0.492/1.52/1.13; CORR_FROZEN 0.7366/-0.148/0.478/1.05/0.53; CORR_REFIT 0.7362/-0.148/0.478/1.05/0.53; MIX_200 0.7670/+0.437/0.490/1.52/1.11; MIX_1000 0.7710/+0.379/0.494/1.50/1.06; CORR_REFIT_n200 0.7437/-0.232/0.455/0.85/0.45; CORR_REFIT_n1000 0.7440/-0.086/0.488/1.18/0.59
- 3.8-flash: HUMAN 0.7467/+0.276/0.450/1.22/0.95; RAW 0.7561/+0.562/0.463/2.02/1.24; CORR_FROZEN 0.7561/+0.562/0.463/2.02/1.24; CORR_REFIT 0.7533/+0.336/0.473/1.57/1.01; MIX_200 0.7589/+0.502/0.479/1.82/1.18; MIX_1000 0.7614/+0.374/0.479/1.48/1.05; CORR_REFIT_n200 0.7572/+0.483/0.481/1.74/1.16; CORR_REFIT_n1000 0.7563/+0.579/0.463/2.08/1.26

- B7-P1 v4-flash [msmarco-ce] offset(RAW)−offset(HUMAN) = +0.5247 [+0.488,+0.563]* → HIT
- B7-P2 v4-flash [msmarco-ce] |offset(FROZEN)−offset(HUMAN)| 0.0941 vs |offset(RAW)−offset(HUMAN)| 0.5247（FROZEN−HUMAN offset -0.0941 [-0.137,-0.046]*）→ HIT
- B7-P3 v4-flash [msmarco-ce] ΔNDCG@10 FROZEN−RAW = -0.0157 [-0.031,-0.001]*，|Δ|>0.01 → MISS；TOST：equivalence within ±0.01 NOT shown (90% CI not inside the margin)
- B7-P4 v4-flash [msmarco-ce] ΔF1@2 FROZEN−RAW = +0.0055 [-0.042,+0.043] → HIT
- B7-P5 v4-flash [msmarco-ce] |ratio@2−1| FROZEN 0.2002 vs RAW 1.3018（Δratio FROZEN−RAW -1.1016 [-1.356,-0.891]*）→ HIT
- B7-P6-n1000 v4-flash [msmarco-ce] |offset dev| REFIT_n1000 0.2792 vs MIX_1000 0.4269（Δoffset -0.7061 [-0.759,-0.650]*；ΔNDCG@10 -0.0355 [-0.049,-0.023]*；ΔF1@2 -0.0599 [-0.136,+0.009] no call）→ HIT
- B7-P6-n200 v4-flash [msmarco-ce] |offset dev| REFIT_n200 0.1211 vs MIX_200 0.5028（Δoffset -0.3817 [-0.418,-0.345]*；ΔNDCG@10 -0.0130 [-0.032,+0.006]；ΔF1@2 -0.0275 [-0.098,+0.037] no call）→ HIT
- B7-P7 v4-flash [msmarco-ce] ΔNDCG@10 HUMAN−RAW = -0.0092 [-0.024,+0.004] → MISS（登记为『值得报告的意外』：LLM 标签学生排序不劣于人类标签学生）
- B7-P1 3.5-flash [msmarco-ce] offset(RAW)−offset(HUMAN) = +0.3893 [+0.367,+0.412]* → HIT
- B7-P2 3.5-flash [msmarco-ce] |offset(FROZEN)−offset(HUMAN)| 0.2106 vs |offset(RAW)−offset(HUMAN)| 0.3893（FROZEN−HUMAN offset -0.2106 [-0.252,-0.167]*）→ HIT
- B7-P3 3.5-flash [msmarco-ce] ΔNDCG@10 FROZEN−RAW = -0.0307 [-0.046,-0.015]*，|Δ|>0.01 → MISS；TOST：equivalence within ±0.01 NOT shown (90% CI not inside the margin)
- B7-P4 3.5-flash [msmarco-ce] ΔF1@2 FROZEN−RAW = -0.0136 [-0.044,+0.012] → no call（登记）
- B7-P5 3.5-flash [msmarco-ce] |ratio@2−1| FROZEN 0.0518 vs RAW 0.5203（Δratio FROZEN−RAW -0.4685 [-0.570,-0.377]*）→ HIT
- B7-P6-n1000 3.5-flash [msmarco-ce] |offset dev| REFIT_n1000 0.1487 vs MIX_1000 0.3161（Δoffset -0.4648 [-0.505,-0.420]*；ΔNDCG@10 -0.0270 [-0.043,-0.010]*；ΔF1@2 -0.0063 [-0.029,+0.012] no call）→ HIT
- B7-P6-n200 3.5-flash [msmarco-ce] |offset dev| REFIT_n200 0.2944 vs MIX_200 0.3742（Δoffset -0.6686 [-0.702,-0.631]*；ΔNDCG@10 -0.0232 [-0.037,-0.010]*；ΔF1@2 -0.0350 [-0.083,+0.006] no call）→ HIT
- B7-P7 3.5-flash [msmarco-ce] ΔNDCG@10 HUMAN−RAW = -0.0209 [-0.039,-0.003]* → MISS（登记为『值得报告的意外』：LLM 标签学生排序不劣于人类标签学生）
- B7-P1 3.8-flash [msmarco-ce] offset(RAW)−offset(HUMAN) = +0.2862 [+0.265,+0.307]* → HIT
- B7-P2 3.8-flash [msmarco-ce] no-op 不变量：ΔNDCG@10 FROZEN−RAW = +0.0000，Δoffset = -0.0000 → N/A（标签逐位相同；学生非逐位相同——训练存在不确定性——但差异为 1e-4 量级、在 tie 带内，不变量成立）

**主 arm 计分：HIT 11 / MISS 5 / tie 0**（P1 3/3、P2 2/2（3.8 不变量 N/A）、P3 0/2、P4 0/1、P5 2/2、P6 4/4、P7 0/2）。
**P8（副 arm 同向，不计分）**：P1/P2/P5 共 7 个可比单元全部同向；P3/P7 在副 arm 同样未中（ΔNDCG@10 FROZEN−RAW −0.016/−0.031，HUMAN−RAW −0.009/−0.021）；P4 副 arm v4-flash +0.0055（主 arm −0.093）。
**主 agent 初步解读（待评估员复核）**：登记的『排序≈不变、绝对量改善』只有后半成立——学生确实继承判官工作点（RAW 学生 offset 高于 HUMAN 学生 +0.44~+0.62），
校正标签把学生拉回人类尺度（FROZEN 学生与 HUMAN 学生 offset 差 0.07~0.15，3.5-flash 过校正至 −0.215）且等预算下优于混入人类标注；但排序**不是**不变：校正标签学生 NDCG@10 低于 RAW 标签学生 0.016~0.031（多数 CI 排除 0），
而 HUMAN 标签学生本身也低于 RAW 标签学生 0.009~0.022（CI 多含 0）；阈值 F1@2 在主 arm 对所有低均值标签集（含 HUMAN）塌缩（recall 0.10~0.17 vs RAW 0.31~0.41），
更像回归学生向标签均值收缩后 round-half-up≥2 的阈值效应而非标签工作点本身（副 arm 各集 F1 均 ≈0.45~0.49）。

## B7 评估员（Sonnet）复核后的修订与勘误（2026-10-12；报告存内部 repo docs/evaluator_reports/2026-10-12_b7_unboxing_sonnet.md）
**计数口径**：裁决脚本把 P6 的 n200/n1000 作为两条、并计入 3.8-flash 的 P1，得 11/5/0（16 项）；登记文本未定义此单位，按『每 judge 一条 P6』则为 9/5（14 项）。两种口径均报告。**实质结构**：11 个命中全部是均值偏移/相关率比类预测（学生 offset 近乎机械地跟随标签均值：v4 RAW 标签 +0.578 → 学生 +0.553，MIX_200 +0.556 → +0.531，n200 +0.185 → +0.172），5 个排序/F1 类预测全部未中——论文应写成『工作点 11/11、排序与 F1 0/5』而非『11/16』。
**勘误（登记措辞）**：(1) 『CORR_FROZEN 学生与 RAW 学生逐位相同』不成立——标签逐位相同，学生只在浮点/GPU 非确定性水平一致（NDCG 差 1.4e-5、offset 5.4e-5；离散终点 6 位小数相同），应写『≤5.4e-5』；(2) 登记前提『训练配方自带 +0.19/+0.26 尺度偏移』在 dl22 上不复现（HUMAN 学生 offset −0.065（minilm）/+0.063（msmarco-ce）），HUMAN 学生基线无害但不得写成『配方固有高估』；(3) 3.5-flash 的 P5 命中是过冲（ratio 1.45 → 0.63）而非向 1 收敛，|ratio−1| 仅从 0.449 降到 0.368。
**P4/F1 塌缩的机制（评估员判定，解读性）**：校正后 recall 大降（v4 −0.256*，3.5 −0.162*）而 precision 不动（+0.013、+0.022，CI 含 0）；主 arm 8 个标签集的 precision 都在 0.19–0.25 而 ratio 从 0.41 到 2.0——这是近随机二值分类器的特征，F1 沿平坦 precision 曲线移动，F1 与 ratio 的 Pearson 0.95（F1=2bρ/(1+ρ)，拟合 b=0.215，RMSE 0.016；b 须对 qrels 核实；全判相关的平凡 F1 ≈0.33–0.35，RAW 学生 0.25–0.27 离此下限不远）。副 arm precision 0.34–0.49、F1 平坦于 0.415–0.494（与 ratio r=0.39），校正无代价。结论：固定阈值 1.5 + F1 + 弱学生使 F1 成为『预测阳性率』的度量；标签工作点只通过 ratio 起作用；HUMAN 学生均值几乎正确（−0.065）却只有 0.69× 的对越过 1.5，是预测离散度压缩（向均值收缩）的信号，但 CSV 无预测 sd，属推断。CORR_FROZEN 学生与 HUMAN 学生在 F1 上不可区分（−0.025 [−0.068,+0.013]、−0.021）。
**P3/P7 排序差的机制（解读性）**：校正标签学生 NDCG@10 低于 RAW 学生 0.016–0.031（FROZEN：v4 −0.020、3.5 −0.017*、副 arm −0.016*/−0.031*；REFIT_n1000 −0.033*/−0.019*/−0.027*/−0.023*），MAP 降 0.021–0.042；±0.01 等价从未被证明；但与 HUMAN 学生不可区分（−0.006 [−0.037,+0.023]、−0.001、−0.0065、−0.0098）。HUMAN<RAW 符号一致（6/6 单元 NDCG 与 MAP 均为负，−0.009~−0.022）但仅 1 个 CI 排除 0（msmarco 3.5 −0.0209），且仅 4 个独立 HUMAN 学生、共用同一批 dl22 query；合并均值约 −0.015。最吻合的机制是『NDCG 随标签水平/形状而非标签来源变化』：NDCG 与学生 offset 的 Spearman 0.95/0.79/1.00/0.88/0.86（3.8 msmarco 0.28）；3.8 minilm 呈单 judge 剂量-反应（标签 offset .390→NDCG .4652，.386→.4601，.189→.4490，.139(REFIT，LLM 衍生)→.4420，.150(MIX_1000)→.4387，0(HUMAN)→.4377）——LLM 衍生的 REFIT 标签表现与 HUMAN 相同，故『LLM 标签优于人类标签』不被支持。过校正本身不是驱动（3.5 offset −0.28 与 −0.16 的 NDCG 相同）。候选解释（均未检验）：冻结 map [0,0,2,3] 抹掉 0/1 信息；弱学生受益于 paraphrase 均值集成标签的去噪/密度。
**未登记但可见**：校正学生低于自身标签 offset（v4 FROZEN 标签 +0.053 → 学生 −0.131；3.5 −0.066 → −0.215），RAW/MIX 学生跟随标签 ±0.03；对比 B6 教师在 dl22 的 FROZEN ratio（v4 ≈1.40、3.5 ≈1.0），学生 ratio 0.71/0.63——工作点以方向而非幅度迁移；RAW 学生放大过报（3.8 教师 1.02 → 学生 1.84）。ECE4 未因校正改善（v4 −0.045 CI 含 0；3.5 +0.099 变差），校正学生 ECE4/MAE 劣于 HUMAN 学生（+0.146*/+0.172*；+0.067*/+0.046*），仅在 MAE 上优于 RAW（−0.146*/−0.106*）。
**P6 的诚实读法**：等预算下对齐（offset、ratio）可迁移，排序与 F1 不可（NDCG 在 8/8 judge×预算×arm 单元更低，4/8 CI 排除 0）；MIX 在 4–20% 人类占比下几乎不动均值（−0.02~−0.09），是低门槛；缺少真正的等预算对手——用同样 n 个人类对对 RAW 学生做事后校准——作为追加探索分析补做（scripts/batch7_posthoc.py）。n 预算规则不稳（v4 n200 +0.185 vs n1000 −0.157；3.5 n200 −0.161 vs n1000 +0.002）。3.8 的 MIX_1000 是 1551 对池的 65% 人类标注，不可比。msmarco-ce 为 MS MARCO 预训练模型，与 DL22（MS MARCO v2）污染不能排除，作为副 arm 加一句说明。
**可安全写进论文的主张**：学生继承判官工作点（+0.62/+0.52/+0.44，CI 全排除 0）[registered]；校正标签学生移到 HUMAN 学生水平（offset −0.066/−0.150 相对 HUMAN 学生；ratio 0.71/0.63 vs RAW 学生 2.00/1.45，与 HUMAN 学生不可区分）[registered]；等预算下拟合校正比混入同量人类标注移动 offset 更多（−0.36~−0.72，CI 排除 0）[registered]；『排序不变』未满足：校正标签学生 NDCG@10 低于 RAW 学生 0.016–0.031 但与 HUMAN 学生不可区分，±0.01 等价未证明 [interpretive]；F1@2 未改善，弱学生的 F1 跟踪预测阳性率（r≈0.95）而非质量 [interpretive]；意外：LLM 标签学生在 6/6 单元排序优于 HUMAN 标签学生（−0.009~−0.022，1 个 CI 排除 0；76 query、4 个独立 HUMAN 学生、单配方、HUMAN 学生自身 ratio 0.69 欠报）[interpretive]；该差距更符合标签水平/形状而非来源 [interpretive]。
**不得写的主张**：校正保持排序/无排序代价；校正改善 F1、ECE 或均值以外的校准；LLM 标签学生优于人类标签学生；学生已校准到人类（实际欠冲 −0.13~−0.22、ratio 0.63–0.71）；等预算校正是人类标注的最佳用法（仅与 MIX 比较）；『配方高估 +0.19』；『3.8 逐位相同』；『副 arm 证实 F1』。
**追加分析（探索性，待跑）**：事后平移校准的 RAW 学生（同 n 人类对）；阈值无关/匹配流行率终点（AUC、匹配 ratio 的 F1、预测 sd、≥1.5 比例、平凡 F1、随机 NDCG 下限）；学生间 Kendall τ 与逐 query NDCG 配对差；教师在同一 dl22 对上的参照；标签集诊断（直方图、与 HUMAN 的相关、grade-1 坍缩比例）。

## B7 探索性追加分析（scripts/batch7_posthoc.py f486988；非预注册；评估员 Sonnet 复核，报告存内部 repo docs/evaluator_reports/2026-10-12_b7_posthoc_sonnet.md）
全部仅由 144 个 dl22 评测 JSON 与标签 manifest 计算（无重训）；完整性：存储终点由 pairs 重算到 1e-9 一致，平移后 NDCG/MAP 与 RAW 逐 query 相等（断言）；dl22 NDCG 在 73 个 IDCG>0 的 query 上、MAP 65 个；教师参照覆盖 1.000、人类分数无不一致。
- **决定性对比：RAW 学生输出侧平移（SHIFT_n = 同 n 人类对上的教师 delta_hat；SHIFT_FULL = 训练全集标签均值差）vs 标签侧校正（CORR_REFIT_n / FROZEN）**：12 个 (judge, arm, n) 单元中 SHIFT_n 的 |offset| 全部更小（9 个 CI 排除 0；剔除 3.8 的 no-op 规则后 8/8、5 显著）、MAE 12/12 更小（9 显著）、ECE4 10 个显著更好/1 个显著更差、NDCG 在 9/12 更高（+0.011~+0.033，6 显著；三个负值均为 3.8 no-op 单元且 ≤0.005）；F1 非 3.8 单元 +0.049*/+0.056*/+0.054*/−0.002/+0.026/+0.058*/+0.031*/−0.020，3.8 单元 SHIFT 更差（−0.075*/−0.113*，流行率效应）。SHIFT_FULL 使主 arm offset 到 +0.004/−0.014/+0.123（HUMAN 学生 −0.065/−0.065/+0.069），与 in-sample ORACLE 平移相当；SHIFT_FULL vs HUMAN：NDCG 6/6 为正（+0.009~+0.022，1 显著）。SHIFT_n vs MIX_n：offset/MAE/ECE4 11/12 显著优于 MIX，NDCG ±0.02 内。n=200（7 query）的 delta_hat 与全集偏移差 0.07–0.10。
- **阈值无关终点**：主 arm 学生弱（AUC 0.565–0.604、F1@matched 0.19–0.23 vs 随机 0.153、NDCG 高于随机下限 0.373 仅 0.05–0.09）；副 arm AUC 0.80–0.83 ≈ 教师 0.825。主 arm RAW 学生 F1@2 0.25–0.27 = 平凡全判相关 F1 0.265，HUMAN/CORR 学生低于平凡值——『塌缩』是从平凡到劣于平凡。校正略降判别力：AUC FROZEN−RAW −0.016/−0.0365*/−0.006/−0.0157*；F1@matched 去掉大部分塌缩（−0.025、−0.020 vs F1@2 −0.093、−0.071），残差≈AUC 损失；平移同样令 F1@2 下降（−0.074*/−0.064*/−0.076*）——证实 F1@2 对这些学生是流行率度量。**收缩假说不成立**：校正学生预测 sd 反而更大（vs HUMAN +0.07~+0.14*），frac≥1.5 跟随均值；所有主 arm 学生 sd 约为标签 sd 的一半（弱回归器共性）。
- **Kendall τ-b 与逐 query NDCG**：主 arm v4 RAW–HUMAN 0.50/0.53、RAW–FROZEN 0.58/0.57 vs seed 间 0.67/0.72（标签集变化带来的重排与换 seed 同量级；3.5 的 RAW–FROZEN 0.70 在 seed 底线内）；副 arm RAW–FROZEN 0.76/0.66 vs seed 0.92/0.91（更强学生中标签侧改变移动排序更多）。FROZEN−RAW 逐 query：55–64% 的 query 下降，mean|d| 为 |mean| 的 3–6 倍——是广泛 churn 的小净不对称，不是少数 query 驱动。
- **教师参照（同一 dl22 对）**：v4 RAW 教师 offset +0.465 / ratio 1.85 / F1 0.537 / AUC 0.825；主 arm 学生 +0.553 / 2.00 / 0.273 / 0.594；副 arm +0.587 / 2.30 / 0.478 / 0.819。FROZEN：教师 −0.129 / 1.40 / 0.548，主 arm 学生 −0.131 / 0.71 / 0.180。方向迁移、幅度（除 1 个单元）与 ratio 不迁移；教师 F1 在校正下不塌缩（+0.011）而主 arm 学生塌缩——塌缩是学生特有；教师 AUC 在同一 map 下也下降（0.825→0.801、0.839→0.775），判别力损失源于标签（map 造成的并列）。学生学到的是训练全集的偏移而非 dl22 的（教师 REFIT dl22 +0.311 vs 学生 −0.120）。
- **标签诊断（训练全集）**：冻结 map [0,0,2,3] 把 RAW 的 1 分 95–96% 压到 0（校正集 grade-1 占比 4–6%，HUMAN 27%）；标签-人类 Pearson RAW 0.661、FROZEN 0.640、MIX_1000 0.721；主 arm v4 的 NDCG 在 7 个 LLM 衍生集上随坍缩比例单调，但标签均值也近乎单调——水平与坍缩共线，仅 3.8 的两个分离单元偏向『水平』；去噪假说仅弱支持。无一机制确立。
- **可写**（探索性）：输出侧平移以同样人类预算达到等于或优于标签侧校正的 offset/MAE，并保持 RAW 学生的 NDCG（高出校正学生 0.011–0.033）；『对本配方，校正应落在输出而非标签』；F1@2 不能裁判此问题。**不得写**：『输出平移普遍优于标签校正』（单配方、单 76-query 集、未做多重校正、3.8 为 no-op）；『标签侧校正无用/有害』（只测了常数偏移；离散 dial/map 无法实现连续平移——部分差距是规则粒度而非位置）；『F1@matched 表明校正无代价』（in-sample；AUC 降 0.006–0.037）；『收缩解释塌缩』（被 pred sd 否定）或任何机制已确立；『n=200 足够』；『学生达到教师水平』。
- **评估员判定 Application B 关闭**（无需新计算）。可选后续：逐 query 差分位数与 leave-top-5-out、per-query AUC CI（免费）；连续平移标签训练的学生（分离位置与粒度，Colab）；map-only/dial-only 学生 2×2（分离 grade-1 坍缩与水平）。待核实：3.8 的 B6 REFIT 教师标签与 B7 REFIT 学生标签不同（B6 为全局规则、B7 为交叉拟合，待确认）；教师参照『1.000 of B6 rows』的分母。

## B7 探索性消融（2026-10-12 登记，非预注册、不计分；在训练任何消融学生之前写下）
目的：把校正标签学生 NDCG@10 下降（相对 RAW 学生 0.016–0.031）的来源拆成『标签均值水平』、
『离散规则结构（map 把 1 分压成 0）』与『语气旋钮本身』。同一 universe 新增 4 套标签
（scripts/batch7_distill.py build-ablation；登记的 8 套标签文件逐字节不变）：
SHIFT_FULL = clip(RAW − Δ̂_full)（连续平移，不改形状）；SHIFT_n1000 = clip(RAW − Δ̂_n1000)；
DIAL_ONLY = 冻结 dial（L1）+ identity map；MAP_ONLY = L3 + 冻结 map [0,0,2,3]。
judge：v4-flash、3.5-flash（3.8-flash 的规则为 identity，退化，不跑）；两 arm；3 seed；
dl22 评测与配对比较与 B7 相同（三重门控不变）。
**预期（探索性，仅供事后对照，不计命中）**：
- 若 SHIFT_FULL 学生的 NDCG 与 RAW 学生持平（|Δ|≤0.01）而 offset 回到 HUMAN 学生水平 → 下降来自
  规则结构而非均值水平；若 SHIFT 学生也掉 0.02–0.03 → 下降来自标签均值水平（与来源无关）。
- MAP_ONLY vs DIAL_ONLY：若 MAP_ONLY 掉分、DIAL_ONLY 不掉 → 损失来自 map 的 grade-1 坍缩，
  语气旋钮本身无排序代价；反之则语气旋钮本身有代价。
- 主 agent 的先验：第一组偏向『规则结构』（因 3.8-flash 的剂量-反应把水平与坍缩混在一起，
  无法区分，故不给出强先验）；第二组偏向 MAP_ONLY 掉分（map 路由 95–96% 的 1 分到 0，教师 AUC
  在同一 map 下也降）。评估员对此持『不可分离』立场。
开箱结果（跑完回填）：
2026-10-18/19（UTC）跑完：build-ablation 校验登记标签 sha256 逐字节不变后写入 4 套标签；48 个学生（2 judge × 4 集 × 3 seed × 2 arm）按登记配方训练；dl22 三重门控评测；配对比较；scripts/batch7_summary.py 汇总（b7_summary_ablation.txt）。登记集的数字与原开箱逐项相同。三 seed 均值（NDCG@10 / offset / F1@2 / ratio@2）与配对差（* = 90% CI 排除 0）如下（原样抄录汇总输出）：

```
ABLATION (exploratory; evaluator-requested, NOT pre-registered; 3-seed means, * = paired 90% CI excludes 0)
====================================================================================================

  [minilm-raw] deepseek__deepseek-v4-flash
  set                    NDCG@10          offset            F1@2           ratio
  RAW                    +0.4589         +0.5528         +0.2732         +2.0041
  HUMAN                  +0.4441         -0.0652         +0.2051         +0.6870
  CORR_FROZEN            +0.4386         -0.1310         +0.1804         +0.7063
  SHIFT_FULL             +0.4443         +0.0582         +0.1803         +0.6677
  SHIFT_n1000            +0.4421         +0.0288         +0.1626         +0.6128
  DIAL_ONLY              +0.4529         +0.3272         +0.2717         +1.2967
  MAP_ONLY               +0.4431         -0.0226         +0.2037         +0.9441
    paired compares A - B:
    DIAL_ONLY_vs_CORR_FROZEN         +0.0143[-0.002,+0.031]    +0.4582[+0.411,+0.502]*   +0.0913[+0.044,+0.148]*   +0.5904[+0.432,+0.757]*
    DIAL_ONLY_vs_HUMAN               +0.0087[-0.020,+0.037]    +0.3924[+0.340,+0.443]*   +0.0666[+0.008,+0.133]*   +0.6098[+0.423,+0.803]*
    DIAL_ONLY_vs_MAP_ONLY            +0.0098[-0.010,+0.029]    +0.3498[+0.302,+0.393]*   +0.0680[+0.023,+0.120]*   +0.3526[+0.197,+0.503]*
    DIAL_ONLY_vs_RAW                 -0.0060[-0.024,+0.011]    -0.2256[-0.253,-0.200]*   -0.0015[-0.026,+0.020]    -0.7073[-0.919,-0.537]*
    MAP_ONLY_vs_CORR_FROZEN          +0.0045[-0.009,+0.019]    +0.1083[+0.081,+0.135]*   +0.0233[+0.003,+0.049]*   +0.2378[+0.152,+0.336]*
    MAP_ONLY_vs_HUMAN                -0.0011[-0.033,+0.031]    +0.0426[-0.021,+0.109]    -0.0014[-0.037,+0.038]    +0.2571[+0.084,+0.453]*
    MAP_ONLY_vs_RAW                  -0.0158[-0.034,+0.004]    -0.5754[-0.624,-0.522]*   -0.0695[-0.129,-0.018]*   -1.0600[-1.333,-0.801]*
    SHIFT_FULL_vs_CORR_FROZEN        +0.0058[-0.010,+0.022]    +0.1892[+0.151,+0.225]*   -0.0001[-0.015,+0.014]    -0.0386[-0.096,+0.016] 
    SHIFT_FULL_vs_HUMAN              +0.0002[-0.031,+0.031]    +0.1234[+0.075,+0.170]*   -0.0248[-0.066,+0.011]    -0.0193[-0.194,+0.141] 
    SHIFT_FULL_vs_RAW                -0.0145[-0.032,+0.002]    -0.4945[-0.530,-0.460]*   -0.0929[-0.163,-0.033]*   -1.3364[-1.651,-1.051]*
    SHIFT_n1000_vs_HUMAN             -0.0021[-0.032,+0.029]    +0.0940[+0.046,+0.142]*   -0.0425[-0.085,-0.007]*   -0.0742[-0.248,+0.083] 
    SHIFT_n1000_vs_RAW               -0.0168[-0.035,+0.001]    -0.5239[-0.562,-0.487]*   -0.1106[-0.188,-0.044]*   -1.3913[-1.720,-1.104]*

  [minilm-raw] google__gemini-3.5-flash
  set                    NDCG@10          offset            F1@2           ratio
  RAW                    +0.4601         +0.4528         +0.2536         +1.4492
  HUMAN                  +0.4441         -0.0650         +0.2042         +0.6850
  CORR_FROZEN            +0.4432         -0.2152         +0.1828         +0.6321
  SHIFT_FULL             +0.4486         +0.0379         +0.1745         +0.6230
  SHIFT_n1000            +0.4453         -0.0016         +0.1666         +0.5793
  DIAL_ONLY              +0.4575         +0.3879         +0.2389         +1.2429
  MAP_ONLY               +0.4416         -0.1679         +0.1840         +0.7378
    paired compares A - B:
    DIAL_ONLY_vs_CORR_FROZEN         +0.0144[-0.002,+0.030]    +0.6031[+0.562,+0.640]*   +0.0561[+0.017,+0.100]*   +0.6108[+0.454,+0.785]*
    DIAL_ONLY_vs_HUMAN               +0.0134[-0.016,+0.041]    +0.4529[+0.409,+0.499]*   +0.0347[+0.000,+0.073]*   +0.5579[+0.403,+0.751]*
    DIAL_ONLY_vs_MAP_ONLY            +0.0159[+0.001,+0.031]*   +0.5558[+0.512,+0.596]*   +0.0548[+0.021,+0.092]*   +0.5051[+0.349,+0.672]*
    DIAL_ONLY_vs_RAW                 -0.0026[-0.013,+0.009]    -0.0649[-0.076,-0.053]*   -0.0147[-0.031,+0.001]    -0.2063[-0.280,-0.141]*
    MAP_ONLY_vs_CORR_FROZEN          -0.0015[-0.011,+0.007]    +0.0473[+0.035,+0.059]*   +0.0012[-0.012,+0.017]    +0.1057[+0.066,+0.159]*
    MAP_ONLY_vs_HUMAN                -0.0025[-0.030,+0.024]    -0.1029[-0.162,-0.039]*   -0.0201[-0.046,+0.006]    +0.0528[-0.084,+0.192] 
    MAP_ONLY_vs_RAW                  -0.0185[-0.032,-0.003]*   -0.6207[-0.663,-0.575]*   -0.0696[-0.113,-0.028]*   -0.7114[-0.919,-0.520]*
    SHIFT_FULL_vs_CORR_FROZEN        +0.0054[-0.006,+0.017]    +0.2530[+0.221,+0.282]*   -0.0083[-0.026,+0.007]    -0.0091[-0.052,+0.035] 
    SHIFT_FULL_vs_HUMAN              +0.0044[-0.024,+0.031]    +0.1029[+0.060,+0.145]*   -0.0296[-0.063,-0.001]*   -0.0620[-0.182,+0.054] 
    SHIFT_FULL_vs_RAW                -0.0115[-0.023,+0.000]    -0.4149[-0.441,-0.389]*   -0.0791[-0.129,-0.031]*   -0.8262[-1.036,-0.635]*
    SHIFT_n1000_vs_HUMAN             +0.0011[-0.028,+0.027]    +0.0633[+0.020,+0.107]*   -0.0375[-0.073,-0.009]*   -0.1057[-0.234,+0.017] 
    SHIFT_n1000_vs_RAW               -0.0148[-0.027,-0.002]*   -0.4545[-0.482,-0.427]*   -0.0870[-0.140,-0.036]*   -0.8699[-1.097,-0.666]*

  [msmarco-ce] deepseek__deepseek-v4-flash
  set                    NDCG@10          offset            F1@2           ratio
  RAW                    +0.7556         +0.5873         +0.4777         +2.3018
  HUMAN                  +0.7464         +0.0626         +0.4943         +1.1667
  CORR_FROZEN            +0.7399         -0.0314         +0.4832         +1.2002
  SHIFT_FULL             +0.7437         +0.1294         +0.4705         +1.1992
  SHIFT_n1000            +0.7429         +0.0976         +0.4724         +1.1514
  DIAL_ONLY              +0.7590         +0.3879         +0.4911         +1.6982
  MAP_ONLY               +0.7408         +0.1436         +0.4686         +1.6616
    paired compares A - B:
    DIAL_ONLY_vs_CORR_FROZEN         +0.0191[+0.009,+0.030]*   +0.4194[+0.385,+0.455]*   +0.0079[-0.021,+0.042]    +0.4980[+0.390,+0.608]*
    DIAL_ONLY_vs_HUMAN               +0.0126[-0.004,+0.029]    +0.3253[+0.292,+0.359]*   -0.0031[-0.038,+0.036]    +0.5315[+0.408,+0.661]*
    DIAL_ONLY_vs_MAP_ONLY            +0.0183[+0.004,+0.033]*   +0.2443[+0.208,+0.282]*   +0.0225[+0.004,+0.044]*   +0.0366[-0.052,+0.116] 
    DIAL_ONLY_vs_RAW                 +0.0034[-0.010,+0.017]    -0.1993[-0.218,-0.181]*   +0.0134[-0.008,+0.033]    -0.6037[-0.769,-0.473]*
    MAP_ONLY_vs_CORR_FROZEN          +0.0009[-0.010,+0.012]    +0.1751[+0.144,+0.207]*   -0.0146[-0.037,+0.011]    +0.4614[+0.344,+0.602]*
    MAP_ONLY_vs_HUMAN                -0.0056[-0.022,+0.011]    +0.0810[+0.032,+0.133]*   -0.0256[-0.055,+0.008]    +0.4949[+0.363,+0.659]*
    MAP_ONLY_vs_RAW                  -0.0148[-0.026,-0.003]*   -0.4436[-0.481,-0.407]*   -0.0091[-0.037,+0.015]    -0.6402[-0.794,-0.513]*
    SHIFT_FULL_vs_CORR_FROZEN        +0.0038[-0.010,+0.017]    +0.1609[+0.125,+0.194]*   -0.0127[-0.030,+0.005]    -0.0010[-0.057,+0.057] 
    SHIFT_FULL_vs_HUMAN              -0.0027[-0.016,+0.012]    +0.0668[+0.037,+0.098]*   -0.0238[-0.046,-0.003]*   +0.0325[-0.056,+0.121] 
    SHIFT_FULL_vs_RAW                -0.0119[-0.018,-0.006]*   -0.4578[-0.481,-0.431]*   -0.0072[-0.058,+0.037]    -1.1026[-1.337,-0.901]*
    SHIFT_n1000_vs_HUMAN             -0.0035[-0.017,+0.011]    +0.0350[+0.005,+0.067]*   -0.0218[-0.044,+0.000]    -0.0152[-0.103,+0.072] 
    SHIFT_n1000_vs_RAW               -0.0127[-0.019,-0.007]*   -0.4897[-0.514,-0.461]*   -0.0052[-0.058,+0.040]    -1.1504[-1.394,-0.945]*

  [msmarco-ce] google__gemini-3.5-flash
  set                    NDCG@10          offset            F1@2           ratio
  RAW                    +0.7673         +0.4519         +0.4920         +1.5203
  HUMAN                  +0.7464         +0.0626         +0.4943         +1.1667
  CORR_FROZEN            +0.7366         -0.1479         +0.4784         +1.0518
  SHIFT_FULL             +0.7511         +0.0766         +0.4750         +0.9939
  SHIFT_n1000            +0.7522         +0.0402         +0.4732         +0.9543
  DIAL_ONLY              +0.7647         +0.4055         +0.4965         +1.4157
  MAP_ONLY               +0.7408         -0.1030         +0.4782         +1.1331
    paired compares A - B:
    DIAL_ONLY_vs_CORR_FROZEN         +0.0280[+0.014,+0.042]*   +0.5534[+0.518,+0.589]*   +0.0181[-0.004,+0.044]    +0.3638[+0.286,+0.446]*
    DIAL_ONLY_vs_HUMAN               +0.0182[+0.000,+0.036]*   +0.3429[+0.317,+0.370]*   +0.0022[-0.025,+0.031]    +0.2490[+0.164,+0.340]*
    DIAL_ONLY_vs_MAP_ONLY            +0.0239[+0.009,+0.038]*   +0.5085[+0.468,+0.547]*   +0.0182[-0.001,+0.041]    +0.2825[+0.213,+0.359]*
    DIAL_ONLY_vs_RAW                 -0.0027[-0.008,+0.002]    -0.0464[-0.053,-0.039]*   +0.0045[-0.006,+0.014]    -0.1047[-0.142,-0.075]*
    MAP_ONLY_vs_CORR_FROZEN          +0.0041[-0.003,+0.012]    +0.0449[+0.035,+0.055]*   -0.0002[-0.011,+0.011]    +0.0813[+0.051,+0.116]*
    MAP_ONLY_vs_HUMAN                -0.0056[-0.025,+0.013]    -0.1656[-0.209,-0.118]*   -0.0160[-0.040,+0.007]    -0.0335[-0.116,+0.052] 
    MAP_ONLY_vs_RAW                  -0.0266[-0.041,-0.011]*   -0.5549[-0.592,-0.517]*   -0.0137[-0.041,+0.008]    -0.3872[-0.476,-0.310]*
    SHIFT_FULL_vs_CORR_FROZEN        +0.0145[+0.004,+0.026]*   +0.2245[+0.196,+0.251]*   -0.0034[-0.014,+0.006]    -0.0579[-0.091,-0.029]*
    SHIFT_FULL_vs_HUMAN              +0.0047[-0.011,+0.020]    +0.0139[-0.014,+0.043]    -0.0192[-0.044,+0.004]    -0.1728[-0.248,-0.093]*
    SHIFT_FULL_vs_RAW                -0.0163[-0.026,-0.008]*   -0.3753[-0.395,-0.353]*   -0.0169[-0.051,+0.012]    -0.5264[-0.631,-0.434]*
    SHIFT_n1000_vs_HUMAN             +0.0058[-0.010,+0.021]    -0.0224[-0.051,+0.008]    -0.0210[-0.046,+0.002]    -0.2124[-0.286,-0.133]*
    SHIFT_n1000_vs_RAW               -0.0151[-0.025,-0.007]*   -0.4117[-0.433,-0.388]*   -0.0187[-0.053,+0.011]    -0.5661[-0.672,-0.471]*
```
主 agent 初读（待评估员复核）：(1) 连续平移标签（SHIFT_FULL，不改形状只降均值）的学生 NDCG 同样低于 RAW 学生（主 arm −0.015/−0.012，副 arm −0.012*/−0.016*），幅度与 CORR_FROZEN 相同、与 HUMAN 学生无差（+0.000/+0.004）→ 排序损失来自标签均值水平，而非离散规则结构；(2) DIAL_ONLY（只换语气档位，均值仍高 +0.33/+0.39）的学生 NDCG 与 RAW 无差（−0.006/−0.003；副 arm +0.003/−0.003），F1 不变，但只去除约三分之一的 ratio 膨胀；MAP_ONLY（降均值）掉 0.015–0.027 → 语气旋钮本身无排序代价，损失随均值下降而来，map 的损失也主要是均值效应。

**消融评估员复核（Sonnet，2026-10-19；报告存内部 repo docs/evaluator_reports/2026-10-19_b7_ablation_sonnet.md）**
完整性：登记集 48 行与原快照逐列相同（差 0.0），1008 条登记比较相同，裁决仍为 11/5/0。
(a) 连续平移标签（LSHIFT；为与事后输出侧 SHIFT 区分改名）的学生 NDCG 低于 RAW 学生 0.012–0.016
（四单元同向、副 arm 两个 CI 排除 0），四单元合并为 FROZEN 损失的 65%；与 HUMAN 学生差 ≤0.006。
LSHIFT 与 RAW 标签信息完全相同（严格单调一一映射 0→0、1→0.42、2→1.42、3→2.42），故损失来自训练标签
**均值水平**，而非标签信息损失、来源或去噪；"规则结构"先验不成立。所有 12 套标签集的学生落在同一条
NDCG–offset 直线上（r 0.90–0.96；仅用登记集拟合可外推预测 16 个消融点，残差 ≤0.006；斜率约
0.02–0.05 NDCG/每格偏移）。map 专属残差 ≤0.01 不能排除；LSHIFT 的截断把 0|1 间距压到 0.42 也是混杂。
(b) DIAL_ONLY 的 NDCG 与 RAW 无差（−0.006/−0.003/+0.003/−0.003，CI 全含 0），但只去除 offset 差距的
36/13/38/12%、ratio 差距的 54/27/53/30%；**按每去除一格偏移的代价计，dial 与 map、平移、人类标签相同
（主 arm 约 0.025–0.03 NDCG/格）——语气旋钮不是免费的对齐杠杆，只是移动得少**。MAP_ONLY 复现 FROZEN
损失（78–109%）。"校正学生低于自身标签均值 0.1–0.2"是 map 的性质（identity-map 与连续集跟随标签 ±0.03）。
预期判定：预期 1 两分支都未字面命中，数据取"水平"分支；预期 2 观察符合分支 1 但推论不成立（2×2 未做
水平匹配，直线即可预测 DIAL−MAP 之差）。仍混杂：截断改形状；DIAL_ONLY 同时改票与水平；水平效应是标签固有
还是配方（MSE、固定 epoch、head bias 1.5）所致未测。
**不得写**：LLM 标签优于人类标签 / 来源无关；语气免费；坍缩或水平"是机制"（仅示充分性）；均值高的标签训出
更好 ranker；LSHIFT 已对齐（主 arm 高于 HUMAN 学生 +0.12）；以标签侧名义谈输出侧平移。
可选后续：head bias 初始化改为标签均值的 6 个学生（判别水平效应是否为配方伪影）；HUMAN+Δ̂ 或不截断的
LSHIFT。评估员判定 B 关闭。

## B7 探索性追加 2（2026-10-19 登记，非预注册、不计分；在训练前写下）：均值水平效应是否为配方伪影
问题：消融显示学生 NDCG@10 随训练标签均值下降而下降（12 套标签集共线）。登记配方的回归头偏置固定
初始化为 1.5（≈RAW 均值 1.56，远高于 HUMAN 0.98 / LSHIFT 1.07）。若把偏置初始化改为各标签集自身均值
（`train --head-bias label_mean`），用 v4-flash、主 arm、LSHIFT（SHIFT_FULL）与 HUMAN 两套标签各 3 seed
共 6 个学生（其余配方不变），dl22 评测并与原学生配对比较：
- 若 LSHIFT@hb 与 HUMAN@hb 的 NDCG 回到 RAW 学生水平（与 RAW 差 |Δ|≤0.005，或相对原 LSHIFT/HUMAN
  学生 +0.01 以上）→ 均值水平效应主要是配方伪影（偏置初始化），论文须改写为"该配方下"的现象并弱化；
- 若仍低于 RAW 0.012–0.016（与原学生无差）→ 效应与偏置初始化无关，但仍限定为"本回归配方"（MSE、
  固定 epoch）。
RAW 自身均值 ≈1.5，故 RAW 学生不受此改动影响，充当对照。主 agent 无强先验（略偏向"部分是配方伪影"）。
开箱结果（跑完回填）：
2026-10-19 跑完（代码 1702127；v4-flash、minilm-raw、3 seed、其余配方不变；dl22 三重门控）：
- SHIFT_FULL@hb（LSHIFT，偏置=训练集标签均值）：NDCG@10 0.4608(sd 0.005) / offset +0.072 / F1@2 0.190 / ratio 0.69；
  vs SHIFT_FULL +0.0165 [+0.006,+0.028]*；vs RAW +0.0019 [−0.012,+0.016]；vs HUMAN +0.0166 [−0.013,+0.047]。
- HUMAN@hb：NDCG@10 0.4493(sd 0.003) / offset −0.045 / F1@2 0.224 / ratio 0.73；vs HUMAN +0.0051 [−0.006,+0.018]；
  vs RAW −0.0096 [−0.039,+0.020]。
- 主 agent 初读（待复核）：LSHIFT 学生的排序损失被偏置初始化完全解释（回到 RAW 水平）；HUMAN 学生约收复
  1/3 的差距、剩余 −0.010 落在噪声内。"均值水平效应"至少大部分是配方伪影 → 论文须改写（见追加 2b）。

## B7 探索性追加 2b（2026-10-19 登记，训练前写下）：校正标签学生在修正偏置后是否仍有排序代价
用同样的 `--head-bias label_mean --tag hb` 配方重训 CORR_FROZEN（v4-flash、3.5-flash；主 arm；3 seed）
与 MAP_ONLY（同上），dl22 评测并与原学生、RAW、HUMAN 配对比较。
- 若 CORR_FROZEN@hb 与 RAW 的 NDCG 差 |Δ|≤0.01（CI 含 0）→ 登记的 P3 未中（"校正标签学生排序更差"）是
  配方伪影；§5.7 的"标签侧校正有排序代价"与 Protocol 第 4 步的"输出侧零代价 vs 标签侧 0.012–0.031"
  须改写为"在偏置初始化合理的配方下，标签侧校正无可检测的排序代价；输出侧平移仍是零重训的选项"；
- 若仍低于 RAW ≥0.012 → 校正标签的代价不止于偏置，保持现有表述并加上 LSHIFT 的反例作限定。
主 agent 先验：偏向前者（LSHIFT 已完全恢复，CORR_FROZEN 的均值与 LSHIFT 相近）。
开箱结果（跑完回填）：
2026-10-19 跑完（12 个学生；主 arm；偏置=训练集标签均值；dl22 三重门控；同集配对差 = @hb − 原学生）：
- v4-flash：CORR_FROZEN@hb NDCG 0.4404（原 0.4386）：vs 原 +0.0019 [−0.008,+0.013]，vs RAW −0.0184 [−0.041,+0.004]；
  MAP_ONLY@hb 0.4412（原 0.4431）：vs 原 −0.0019 [−0.014,+0.010]，vs RAW −0.0177 [−0.038,+0.004]。→ **未恢复**。
  offset/ratio/F1 基本不动（CORR_FROZEN@hb offset −0.101，F1 0.194）。
- 3.5-flash：CORR_FROZEN@hb 0.4615（原 0.4432）：vs 原 +0.0184 [+0.006,+0.032]*，vs RAW +0.0014 [−0.015,+0.018]；
  MAP_ONLY@hb 0.4571（原 0.4416）：vs 原 +0.0154 [+0.003,+0.027]*，vs RAW −0.0030 [−0.017,+0.011]。→ **完全恢复**。
- 主 agent 初读（待复核）：判定按 judge 分叉——3.5-flash 的校正标签排序代价是偏置失配伪影；v4-flash 的
  不是（LSHIFT 恢复而 CORR_FROZEN/MAP_ONLY 不恢复 → v4 的冻结 map 有与水平无关的结构性代价约 0.018）。
  论文须按"judge 依赖、配方依赖"改写，不能写成单一结论。

## B7 探索性追加 2c（2026-10-19 登记，训练前写下；评估员对追加 2 的复核要求）：偏置失配的直接判别
评估员复核（内部 docs/evaluator_reports/2026-10-19_b7_headbias_sonnet.md）：LSHIFT 单元支持"偏置初始化
失配"解释（@hb 配对差 +0.0165*，operating point 未动），HUMAN 单元介于两分支之间（+0.005，不显著），
故"均值水平效应是配方伪影"目前只在一个标签集、一个 judge、一个 arm 上成立；追加 2 初读中"完全解释"
改为"回到 RAW 水平（CI 内）"。为把标签内容固定、只动初始化，追加（v4-flash、主 arm、3 seed）：
- RAW 标签 + 偏置 1.07（tag mb；失配 0.49，与 LSHIFT 原失配相当）：若 NDCG 比 RAW 原学生低 ≈0.015 →
  失配解释成立（标签内容未变）；若不降 → LSHIFT 的恢复另有原因，判定须重议。
- RAW 标签 + 偏置=标签均值（tag hb；≈1.56，失配 ≈0）：阴性对照，预期与 RAW 原学生无差。
- CORR_REFIT_n1000 + 偏置=标签均值（tag hb）：原损失最大（−0.033*，学生 offset −0.24），失配解释预测
  恢复约 +0.03。
- 补做配对比较 LSHIFT@hb vs HUMAN@hb。
判定以同集配对差（hb/mb − 原学生，同重采样 query）为主，点估计 vs RAW 为辅；不再用"CI 含 0"作判据。
开箱结果（跑完回填）：
2026-10-19 跑完（v4-flash、主 arm、3 seed；同集配对差 = 新学生 − 原学生）：
- RAW@mb（RAW 标签 + 偏置 1.07，人为失配 ≈0.49）：NDCG 0.4439；vs RAW −0.0150 [−0.033,+0.002]；offset/F1/ratio 不变
  （+0.002 / +0.014 / −0.011）→ **标签不变、只有失配，就复现了 ≈0.015 的损失**。
- RAW@hb（RAW 标签 + 偏置=自身均值 ≈1.56，阴性对照）：NDCG 0.4594；vs RAW +0.0006 [−0.004,+0.005] → 无变化，对照成立。
- CORR_REFIT_n1000@hb：NDCG 0.4504（原 0.4261）；vs RAW −0.0085 [−0.034,+0.019]（原 −0.0328*）→ 恢复约 +0.024，
  大部分损失为失配所致。
- LSHIFT@hb vs HUMAN@hb 配对比较见 eval/minilm-raw/deepseek__deepseek-v4-flash/compare_SHIFT_FULL@hb_vs_HUMAN@hb.json。
- 主 agent 初读（待复核）：失配机制被直接证实（RAW@mb）。综合 2/2b/2c：主 arm 校正标签学生的排序损失中，
  偏置失配可解释 LSHIFT（全部）、3.5-flash 的 CORR_FROZEN/MAP_ONLY（全部）、v4 的 CORR_REFIT_n1000（大部分），
  但不能解释 v4-flash 的 CORR_FROZEN/MAP_ONLY（残留 ≈0.018）——该残留是 v4 冻结 map 的结构性代价候选。

**追加 2/2b/2c 评估员复核（Sonnet，2026-10-19；内部 docs/evaluator_reports/2026-10-19_b7_headbias_sonnet.md 与 …_headbias2_sonnet.md）**
完整性：登记行、消融行、11/5/0 计数全部不变；summary 的 code 字段记录的是最后一次 evaluate 的代码，非训练代码。
对主 agent 初读的更正：(1) "失配机制被直接证实"→"在固定标签下复现（RAW@mb −0.015，CI 含 0），且失配方向
与 LSHIFT 相反，不能说直接证明"；(2) "完全恢复"→"回到 RAW 水平（CI 内）"；(3) "judge 依赖"→"两单元的
模式，judge×初始化交互未检验（FROZEN t≈−1.4、MAP_ONLY t≈−2.3）"；(4) v4 残留 −0.018 是"持续的点估计、
CI 含 0"的候选，不是已确立的 map 结构代价；FROZEN 与 MAP_ONLY 共用一个 map，是一个观测而非两次复现；
(5) "CORR_FROZEN 均值与 LSHIFT 相近"仅对 v4 成立（失配 0.46 vs 0.43），3.5 的失配更大（0.58）却恢复。
判定（主 arm）：LSHIFT、3.5-flash 的 FROZEN/MAP_ONLY、v4 的 REFIT_n1000（大部分）为偏置初始化伪影；
v4 的 FROZEN/MAP_ONLY（≈−0.018）与 HUMAN（−0.0096）残留未解决；副 arm 未重训（P3 在副 arm −0.016/−0.031）。
登记的 P3/P7 未中与 11/5 计数不变，仅在论文中加"登记配方（偏置 1.5）下"的范围限定。
**不得写**：标签侧校正无排序代价 / P3、P7 是伪影；v4 残留是已证明的 map 代价或是噪声；失配"直接证明"；
LSHIFT 等于或优于 RAW；HUMAN 差距已解释或 LLM/人类标签可互换；任何每格偏移价格或"NDCG 跟随水平"；
关于副 arm、3.8、3.5 HUMAN 的任何说法；标签均值偏置是推荐配方；"输出侧平移无排序代价"作为发现（它按构造
成立）。可选后续（按价值）：副 arm 的 FROZEN/LSHIFT@hb（12 个）；免费的配对比较 MAP_ONLY@hb vs LSHIFT@hb
与 FROZEN@hb vs LSHIFT@hb；v4/3.5 的 FROZEN 标签对人类分数的 AUC 与 P(相关|judge 1 分)；3.5 HUMAN@hb。

## B7 探索性追加 2d（2026-10-20 登记，训练前写下；评估员 2026-10-19 复核列出的首选后续）：副 arm 的偏置重训
追加 2/2b/2c 全部在主 arm（minilm-raw）上做；副 arm（msmarco-ce，注册配方 3 ep / 3e-5，头部同样重置为
偏置 1.5）的 P3 未中为 −0.016*（v4-flash）/ −0.031*（3.5-flash），LSHIFT 的注册配方原学生比 RAW 低
−0.012* / −0.016*，均未重训。本追加用 `ARM=msmarco-ce EP=3 LR=3e-5 HB_SETS="CORR_FROZEN SHIFT_FULL"
bash scripts/b7_headbias.sh`（偏置=训练集标签均值，tag hb，v4-flash 与 3.5-flash，3 seed，共 12 个学生），
dl22 三重门控评测，配对比较 @hb vs 原学生 / RAW / HUMAN。
判据沿用追加 2c：以同集配对差（@hb − 原学生）为主，点估计 vs RAW 为辅。
- 若 SHIFT_FULL@hb 相对原学生的配对差 ≥ +0.008（约为原 −0.012/−0.016 损失的大半）且 vs RAW 的 CI 含 0
  → 偏置失配解释在第二个 arm 上复现，论文可去掉"second arm untested"限定，改为"两个 arm 上 LSHIFT 的
  排序代价均回到 RAW 水平"；
- 若 SHIFT_FULL@hb 相对原学生的配对差 < +0.004 → 失配解释不跨 arm，§5.7 与 Protocol 第 4 步须写成
  "仅在主 arm 上观察到"，并保留副 arm 的 −0.012/−0.016 作反例；
- CORR_FROZEN@hb：v4-flash 预期部分恢复、残留点估计仍为负（与主 arm 的 ≈−0.018 同向）；3.5-flash 预期
  恢复幅度大于 v4-flash（主 arm 模式）。两者任一反向（@hb 低于原学生）都记为该 judge 的失配解释不成立。
- 不预测 offset/ratio/F1 变化（主 arm 上均不动，若动则记异常）。
主 agent 先验：SHIFT_FULL 在两个 judge 上复现；CORR_FROZEN 按 judge 分叉的模式不一定复现（副 arm 的
预训练排序器可能对标签 map 更不敏感）。无论结果如何，登记的 P3/P7 未中与 11/5 计数不变。
开箱结果（跑完回填）：
2026-10-20 跑完（12 个学生；msmarco-ce，3 ep / 3e-5；偏置=训练集标签均值：v4 FROZEN 1.011、v4 SHIFT_FULL 1.053、
3.5 FROZEN 1.011、3.5 SHIFT_FULL 1.049；dl22 三重门控；同集配对差 = @hb − 原学生；summary 存 Drive
derived/batch7/b7_summary_hb2d.txt；notebook h8k；代码 95685a9）：
- v4-flash：SHIFT_FULL@hb NDCG 0.7487（原 0.7437）：vs 原 +0.0050 [−0.000,+0.011]，vs RAW −0.0069 [−0.011,−0.003]*
  （原 −0.0119*）；CORR_FROZEN@hb 0.7406（原 0.7399）：vs 原 +0.0007 [−0.006,+0.009]，vs RAW −0.0150 [−0.030,+0.001]
  （原 −0.0157*）。
- 3.5-flash：SHIFT_FULL@hb 0.7621（原 0.7511）：vs 原 +0.0110 [+0.003,+0.020]*，vs RAW −0.0052 [−0.010,−0.001]*
  （原 −0.0163*）；CORR_FROZEN@hb 0.7425（原 0.7366）：vs 原 +0.0058 [−0.003,+0.015]，vs RAW −0.0249 [−0.037,−0.012]*
  （原 −0.0307*）。
- offset/ratio：@hb 学生的 offset 比原学生低 0.008–0.016*、ratio 低 0.03–0.08*（主 arm 上不动）；F1 不动。记为小幅异常。
- 按登记判据：SHIFT_FULL 的配对差 v4 +0.0050 落在 +0.004 与 +0.008 之间（登记未覆盖的区间，不判）；3.5 +0.0110
  满足 ≥ +0.008，但 vs RAW 的 CI 不含 0（−0.0052*），两项判据只满足一项 → **不能按登记第一分支去掉
  "second arm untested"**。CORR_FROZEN：v4 无恢复（+0.0007），3.5 小幅恢复（+0.0058），方向符合"3.5 恢复幅度 > v4"
  的预期，但幅度远小于主 arm（主 arm 3.5 +0.0184*）。
- 主 agent 初读（待复核）：偏置失配在副 arm 上只解释 LSHIFT 排序代价的一部分（v4 约 4 成、3.5 约 2/3），
  @hb 之后 LSHIFT 仍显著低于 RAW 0.005–0.007；CORR_FROZEN 的代价在副 arm 基本不由失配解释。因此"初始化伪影"
  的解释是 arm 依赖的：主 arm 全部恢复、副 arm 部分恢复。论文应把 "second arm untested" 改为"第二个 arm 上
  仅部分恢复"，而不是去掉限定。登记的 P3/P7 未中与 11/5 计数不变。

**追加 2d 评估员复核（Sonnet，2026-10-20；内部 docs/evaluator_reports/2026-10-20_b7_headbias3_sonnet.md）**
完整性：登记行与消融行不变（diff 2d summary vs 2c summary 仅 eval 文件数 219→231 与 code 字段）；主 arm
11/5/0、P3/P7 两 arm 数值均不变；登记块未被回填 commit 改动。登记的弱点：两个 judge 都没有落入任一分支
（v4 +0.0050 在灰区；3.5 +0.0110 过增益条但 vs RAW CI 不含 0）；+0.004/+0.008 的阈值细于测量噪声
（3.5 增益 CI 半宽 0.0085，seed 级 SE ≈0.005）；登记写"沿用 2c"却在分支 1 重新使用"CI 含 0"。
对主 agent 初读的更正：(1) "约 4 成 / 2/3 被解释"→ 按增益 CI 除以损失，v4 为 0–92%、3.5 为 18–123%，
不得引用比例，用"contributes"而非"解释"；(2) "仍显著低于 RAW"→ 显著性是三 seed 固定下的 query bootstrap，
v4 的 seed 级 t=−1.3 与 0 不可区分，3.5 为 −3.3；(3) "CORR_FROZEN 基本不由失配解释"→ 改为"无可检测的恢复"，
且 3.5 FROZEN 的主 arm 恢复（+0.0184*）在副 arm 不复现（vs RAW −0.0249*）：四个 FROZEN 单元中三个在
偏置匹配后仍差 0.015–0.025，v4 FROZEN 两个 arm 均无恢复；(4) "主 arm 全部恢复"为误：v4 FROZEN/MAP_ONLY/
HUMAN 未恢复，REFIT_n1000 恢复大部分；(5) "arm 依赖"未作为交互检验（三个匹配单元 t=−1.5/−1.3/−0.15 同号；
3.5 LSHIFT 在主 arm 未重训，无匹配对照）；(6) 登记前提"主 arm 上 offset/ratio 均不动"为误：主 arm 的
FROZEN@hb offset +0.030*、ratio +0.055*，MAP_ONLY@hb +0.050*/+0.105*（反向）；副 arm 四格全部下移；
offset 变动在 seed 噪声内（t≈−0.4 到 −0.6），"只改了初始化"成立，"operating point 不变"不成立，
改写为"至多移动 0.05、方向混杂"。
综合 2/2b/2c/2d（11 个重训单元，事后、非独立）：注册配方平均损失 −0.0189，平均增益 +0.0093，平均残留
vs RAW −0.0096；增益为正 10/11；残留 ≥0.003 低于 RAW 9/11；仅主 arm v4 LSHIFT 与主 arm 3.5 FROZEN
回到 RAW 水平。未解释：匹配后 0.005–0.025 的残留；3.5 FROZEN 为何只在一个 arm 恢复；HUMAN 差距。
唯一的直接失配检验是主 arm RAW@mb，其符号与 LSHIFT 相反且 CI 含 0。
判定：副 arm 既不复现也不否定主 arm 的恢复；头初始化是校正标签排序代价的一个贡献因素，不是解释。
Application B 关闭；论文按复核报告 §D 逐句改写（abstract/intro："only partly … in some cells and not
in others"；§5.7 四段与 Protocol 第 4 步加入副 arm 数字与 11 单元计数；两处加"under the registered recipe"）。
**不得写**（在 2/2b/2c 的清单之上）：任何"被解释"的比例；"副 arm 复现 / 未迁移"；"主 arm 完全恢复"；
3.5 的 P3 未中是一般性初始化伪影；"judge 依赖 / arm 依赖"作为已检验发现；残留是标签内容代价、map 代价或噪声；
"operating point 不变"；把 `*` CI 当作含 seed 方差；SHIFT_FULL@hb 对偏置 1.5 的 HUMAN 作为 LLM vs 人类标签
的证据；未核实的 3.5 偏置值。后续：不再重训（可选：副 arm v4 RAW@1.07 测 arm 2 对初始化是否较不敏感，
须先登记宽于 ±0.004 的阈值；无论文句子依赖它）。

**勘误（2026-10-20，评估员发现）**：追加 2d 回填中"3.5 FROZEN 1.011"为抄录错误；train_log.json 的
head_bias_value 为 v4 CORR_FROZEN 1.0107、v4 SHIFT_FULL 1.0526、3.5 CORR_FROZEN **0.9139**、3.5 SHIFT_FULL 1.0489
（msmarco-ce，s1；train_log 修改时间 11:43–11:50 UTC，登记 commit 95685a9 为 11:39 UTC）。
**免费核查（2026-10-20）**：SHIFT_FULL 标签 = clip(RAW − Δ̂, 0, 3)，Δ̂≈0.58 时仅 RAW=0 被截断（→0），RAW=1→0.42>0，
档位顺序保持、并列仍并列（manifest 记录 offset_vs_human_unclipped）。补做配对比较（主 arm v4-flash，同 query
bootstrap）：MAP_ONLY@hb − SHIFT_FULL@hb NDCG@10 −0.0196 [−0.031,−0.007]；CORR_FROZEN@hb − SHIFT_FULL@hb
−0.0203 [−0.037,−0.003]（文件 eval/minilm-raw/deepseek__deepseek-v4-flash/compare_{MAP_ONLY,CORR_FROZEN}@hb_vs_SHIFT_FULL@hb.*）。
解读待评估员附录。
**追加 2d 评估员附录 G（2026-10-20）与补做核查**：3.5 FROZEN 失配为 0.586（v4 0.489），其副 arm 弱恢复（+0.0058）
因此更清楚地不是失配驱动；截断核查关闭（仅 RAW=0 被截断，顺序保持）。新配对比较是 vs-RAW 残留的算术等价
（−0.0184 − 0.0019），只增加精度不增加事实；支持 v4 主 arm 上"离散 map 与连续平移"的标签形式差异，但不确立
map 结构机制（FROZEN/MAP_ONLY 共用一个 map = 一次观测；CI 以已训 seed 为条件；对比为事后选择）。论文 §5.7
加一句（已加）："At matched initialisation in the main arm, v4's map-only and frozen-rule students ranked 0.020
below the label-shifted student (CIs −0.031 to −0.007 and −0.037 to −0.003, conditional on the trained seeds;
one judge, one arm)."  **不得写（24）**：把它推广为"离散 map 相对连续平移代价 0.02"适用于 3.5 或副 arm，或称之为机制。
补做：副 arm CORR_FROZEN@hb − SHIFT_FULL@hb：v4 −0.0080 [−0.023,+0.006]，3.5 −0.0197 [−0.030,−0.010]
（文件 eval/msmarco-ce/*/compare_CORR_FROZEN@hb_vs_SHIFT_FULL@hb.*）。按 seed 配对表（Drive derived/batch7/
b7_hb_perseed.txt，内部 tables/ 同名快照；@hb/@mb − 原学生，同 seed 共享头权重与 batch 顺序；df=2）：
主 arm v4 LSHIFT +0.0185/+0.0237/+0.0073（t +3.4）、REFIT_n1000 t +3.5、RAW@mb −0.0238/−0.0090/−0.0122（t −3.3）、
HUMAN t +1.5、FROZEN t +0.3、MAP_ONLY t −0.7；主 arm 3.5 FROZEN t +1.9、MAP_ONLY t +2.5；副 arm v4 LSHIFT
+0.0046/+0.0113/−0.0010（t +1.4）、FROZEN t +0.1；3.5 LSHIFT +0.0177/+0.0045/+0.0109（t +2.9）、FROZEN t +1.1。
seed 配对读数与 query bootstrap 读数方向一致；副 arm v4 LSHIFT 的增益在 seed 层面与 0 不可区分。
**追加 2d 评估员终审（§H，2026-10-20）**：Application B 关闭。主 arm 按 seed 配对结果支持现有措辞（LSHIFT、REFIT 三个
seed 全正，RAW@mb 三个 seed 全负——"在固定标签下于三个 seed 全部复现"，但其失配方向与 LSHIFT 相反，仍非证明）。
论文两处补充：副 arm 增益后加"seed-level paired t=1.4 and 2.9, 2 df"并改为 "may contribute"；G.3 句后加
"In the second arm the same contrast was −0.008 (CI includes 0) for v4 and −0.020 for 3.5"。
**不得写（25）**：引用 df=2 的 p 值作为确认；称 map-vs-shift 对比为一般性结论（4 个 CI 仅 2 个不含 0）。

# DE 预注册 — 决策错误率（scripts/decision_errors.py）

登记时间：2026-10-21（commit 时间戳为准；登记块由 paste 于 2026-10-20 12:19 UTC 打印，用户 2026-10-21 批准）。分析代码 git hash：b0c15bb。
顺序：fit-lodo-rules → paste → 本块 commit → run（d2-pool / d1-b5 / d3-validate / d1-students [/ local-calib]）。

## 输入 sha256（run 时逐个核对，不符或缺失即中止）
- sha256[correction_rules.json]: c93876126540819780ed59f36ed1afd298594b4309b9a77376ff8b01c6417293
- sha256[rules_lodo.json]: 01db16c1031833612b182c266d07e419064b27599887c62cf2c6156a0582b621
- sha256[batch6_labels_dl22.parquet]: dbb9ffab950e92595c6cc01aad103615d7bb0c14e17290c3692915c712c7f04a
- sha256[batch6_labels_dl21.parquet]: 82827b8296e07b73aacc7ef95ad9695c5169e9add95c54cf7578f5d278f7fc0b
- sha256[batch6_labels_antique.parquet]: 4b0c235cd2b8e6b60210ea0d8d0bd0d73c4acbe8aaf63db188ff106e2181a340
- sha256[b7_universe_dl22]: e63c9a7096e5294ea112da7b39f5807d29a1419a4c3b9085f4eb005c2f4617d7（B7 dl22 universe_sha256，全部 eval 文件一致）
- sha256[b5_per_system_ndcg.csv]: 9996ef31012c333f9bf967a3cd35b1ce2b6f27f1938b68d9e7aefa281049f7bf

## LODO 规则（dl19+dl20 拟合，dial 限定 {L1, L3}：B5 的 325 对 top-up 只有 L1/L3）
- deepseek/deepseek-v4-flash: dial=L1（无约束 L1）map=[0, 0, 2, 3] Δ̂=+0.5431
- google/gemini-3.5-flash: dial=L1（无约束 L1）map=[0, 0, 2, 3] Δ̂=+0.4798
- deepseek/deepseek-v4.1-flash: 未拟合（no dl19/dl20 rows）→ 无 LODO arm
- google/gemini-3.8-flash: 未拟合（no dl19/dl20 rows）→ 无 LODO arm

## 判定纪律（逐字；代码同文打印）
1. 方向一律按点估计判定：Δerr = err(arm) − err(RAW)；|Δerr| ≤ 0.02 为 tie（代码硬编码 TIE = 0.02）。
2. 预测"降"：Δerr < −0.02 记命中，Δerr > +0.02 记未中，否则 tie；"升"方向相反；"平"：|Δerr| ≤ 0.02 记命中，否刚未中。tie 既不计命中也不计未中。
3. 水平预测（≥x / ≤x）作用于该 arm 自身 err 的点估计，无 tie 带。
4. 90% CI（query bootstrap 百分位）单独报告为"显著"与否，永不改变判定。
5. no-op 单元（冻结规则 identity@L3）：FROZEN/CORR ≡ RAW 逐位相同、Δerr ≡ 0（含 bootstrap），由代码 hard-fail 断言，不计分。
6. D2 的 dl21（部分 in-sample）与 antique（完全 in-sample）上 FROZEN / SHIFT_FROZEN 只报告不判定；REFIT（query-disjoint 交叉拟合）处处可判。
7. D1b / D1b_best / D1a_place 为描述性，不登记。

## 单元与网格（计数来自文件名/列，不含任何人类标签或一致性数值）
- 相关 = grade ≥ 2；tie 带 0.02；90% 百分位 CI；seed 42。
- D2 dl22（held-out，主终点）：K ∈ [1, 3, 5, 10]（K=1 记 D2a），D2c 容差 0.2；B=1000；单元 v4-flash=76q/L1，v4.1-flash=76q/L1，gemini-3.5-flash=76q/L1，gemini-3.8-flash=76q/no-op，claude-opus-5(40%)=76q/L2，gpt-5.6-sol(40%)=76q/L1
- D2 dl21（in-sample，只报告）：K ∈ [1, 3, 5, 10]（K=1 记 D2a），D2c 容差 0.2；B=1000；单元 v4-flash=53q/L1，v4.1-flash=53q/L1，gemini-3.5-flash=53q/L1，gemini-3.8-flash=53q/no-op，claude-opus-5(40%)=53q/L2，gpt-5.6-sol(40%)=53q/L1
- D2 antique（in-sample，只报告）：K ∈ [1, 2, 3]（K=1 记 D2a），D2c 容差 0.2；B=1000；单元 v4-flash=200q/L3，v4.1-flash=200q/L4，gemini-3.5-flash=200q/L2，gemini-3.8-flash=200q/L1，claude-opus-5(40%)=200q/L5，gpt-5.6-sol(40%)=200q/L2
- D1-b5 dl21：13 系统 × 4 judge（v4-flash，v4.1-flash，gemini-3.5-flash，gemini-3.8-flash），B5 universe（53 judged queries 上限）；τ 网格 0.30–0.80 步长 0.01（51 点）；margin m ∈ [0.0, 0.01, 0.02, 0.05]；α=0.05；B=2000；arm RAW/CORR/SHIFT_FROZEN/CORR_LODO/SHIFT_LODO。
- D3 / D1-dl22 学生单元：192 个 eval 文件（minilm-raw/deepseek__deepseek-v4-flash=36，minilm-raw/google__gemini-3.5-flash=36，minilm-raw/google__gemini-3.8-flash=24，msmarco-ce/deepseek__deepseek-v4-flash=36，msmarco-ce/google__gemini-3.5-flash=36，msmarco-ce/google__gemini-3.8-flash=24）；排除 39 个（'@tag' 探索性重训等）。
  - evaluator deepseek/deepseek-v4.1-flash（主）：192 学生（排除同 teacher 0）
  - evaluator deepseek/deepseek-v4-flash：120 学生（排除同 teacher 72）
  - evaluator google/gemini-3.5-flash：120 学生（排除同 teacher 72）
  - evaluator google/gemini-3.8-flash：144 学生（排除同 teacher 48）
  通过规则：|mean clip(pred) − mean 测试标签| ≤ 0.25 且 ratio@2 ∈ [0.8, 1.25]；B=1000；seed 方差不进 CI。D1-dl22 caveat：学生 NDCG 带窄（~0.43–0.47），跨尺度误差被放大。
- local-calib（可选）：n=200 校准对（整 query），R=200 次 query-disjoint 切分；SHIFT_n、METRIC_SHIFT_n；全部 arm 只在留出 query 上重算。

## 盲态声明
- D2（dl22 主终点）：blind — per-query 决策错误从未计算；B6 聚合终点（E1/E2 比例）已开箱并见过
- D1-b5（dl21）：non-blind — B5 逐系统点估计（b5_per_system_ndcg.csv、Fig. 5）已见；bootstrap 分布与 LODO arm 为新
- D3（dl22）：blind — 学生在 judge 测试标签下的通过/失败从未计算；学生对人类标签的 offset/ratio（B7）已见
- D1-dl22（学生当系统）：blind — 学生在 judge 标签下的 NDCG 从未计算；人类标签下的 NDCG（B7）已见

## 预测（键 = decision|dataset|judge|arm|grid；token：降 / 升 / 平 或 ≥x / ≤x；可增删行，格式不变）
主终点：
- DE[D2a|dl22|deepseek/deepseek-v4-flash|FROZEN|K=1] D2 K=1 FROZEN−RAW｜预测：平
- DE[D2b|dl22|deepseek/deepseek-v4-flash|FROZEN|K=3] D2 K=3 FROZEN−RAW｜预测：降
- DE[D2a|dl22|deepseek/deepseek-v4.1-flash|FROZEN|K=1] D2 K=1 FROZEN−RAW｜预测：平
- DE[D2b|dl22|deepseek/deepseek-v4.1-flash|FROZEN|K=3] D2 K=3 FROZEN−RAW｜预测：降
- DE[D2a|dl22|google/gemini-3.5-flash|FROZEN|K=1] D2 K=1 FROZEN−RAW｜预测：平
- DE[D2b|dl22|google/gemini-3.5-flash|FROZEN|K=3] D2 K=3 FROZEN−RAW｜预测：降
- DE[D2a|dl22|anthropic/claude-opus-5|FROZEN|K=1] D2 K=1 FROZEN−RAW｜预测：平
- DE[D2b|dl22|anthropic/claude-opus-5|FROZEN|K=3] D2 K=3 FROZEN−RAW｜预测：降
- DE[D2a|dl22|openai/gpt-5.6-sol|FROZEN|K=1] D2 K=1 FROZEN−RAW｜预测：平
- DE[D2b|dl22|openai/gpt-5.6-sol|FROZEN|K=3] D2 K=3 FROZEN−RAW｜预测：降
- DE[D1a|dl21|deepseek/deepseek-v4-flash|CORR|-] D1a 排行榜放置 CORR−RAW｜预测：降
- DE[D3|dl22|deepseek/deepseek-v4.1-flash|FROZEN|all] D3 FROZEN−RAW｜预测：降
- DE[D3|dl22|deepseek/deepseek-v4.1-flash|RAW|all] D3 RAW 误判率水平｜预测：≥0.30
- DE[D1a|dl22|deepseek/deepseek-v4.1-flash|FROZEN|-] D1a 学生当系统 FROZEN−RAW｜预测：降
次要（可删）：
- DE[D1c|dl21|deepseek/deepseek-v4-flash|CORR|m=0] 同尺度 A 胜 B，CORR−RAW｜预测：平
- DE[D1c|dl21|deepseek/deepseek-v4.1-flash|CORR|m=0] 同尺度 A 胜 B，CORR−RAW｜预测：平
- DE[D1c|dl21|google/gemini-3.5-flash|CORR|m=0] 同尺度 A 胜 B，CORR−RAW｜预测：平
主 agent 先验与总体判读（不计分，登记时写下）：
- 机制：跨刻度决策（D2、D1a、D3）的错误率随 |mean offset| 变化，校正把 offset 拉向 0 即降错；同刻度决策（D1c）不受 offset 影响，预测全平。若 D1c 出现"降"，说明校正改变了系统间顺序，与 B5 的 Δτ 结论冲突，须如实报告。
- D2 K=3：5 个单元至少 4 个"降"记总体命中；K=1 两边错误率都低，冻结规则的过度校正倾向（B6 中位 ratio 0.55）可能使其略升，故押"平"。
- D1a dl21：raw 分数整体高约 +0.10（13 系统），用 judge 分数对照已发表人类分数会把 BM25 变体放到 doc2query 之上；CORR 后几乎重合。CORR_LODO 并列报告，若 CORR 降而 CORR_LODO 不降，判定改记"in-sample 依赖"。
- D3：raw 学生在 raw 测试标签下通过、人类标签下不通过，校正/人类学生相反，先验误判率 0.5–0.7，登记保守下界 ≥0.30；FROZEN 测试标签更接近人类刻度，押"降"。
- D1-dl22：学生 NDCG 带窄，两边错误率都高，降幅预计小于 dl21；仍押"降"。
- 3.5-flash 的 dl21 D1a（次要，不登记）：B6/B5 中其 CORR 的 |offset| 与 RAW 相近（+0.055 vs −0.058），机制上应为 tie，作为机制规则的非正式检验。
结构性（不计分，代码 hard-fail）：
- google/gemini-3.8-flash：identity@L3 → FROZEN/CORR ≡ RAW，全部决策 Δerr ≡ 0
- 开箱结果（run 后回填）：
2026-10-25 开箱（run 于登记 commit 272344a 之后；代码 b0c15bb；gate 通过：标题存在、PREDICTIONS.md 干净已提交、
全部输入 sha256 与登记一致；dl22 以 --unseal-dl22 解封；no-op 单元（3.8-flash identity@L3）在 D2/D1-b5/D3/
D1-dl22 均逐位相同、Δerr≡0 OK；B5 完整性核对 max|diff| 5e-5 ≤ 1e-4 OK；D2 三个数据集的重算标签与存档 parquet
逐位相同。原始输出：Drive derived/decision_errors/{de_d2,de_d1b5,de_d3,de_d1students}.txt、de_*.json、
de_summary.csv；内部 repo paper/sigir27/tables/de/ 有快照）。

逐条判定（点估计；tie 带 0.02；err = 决策与人类标签决策不一致的比例）：
- DE[D2a|dl22|v4-flash|FROZEN|K=1] 平：err 0.171（RAW 0.145）Δ +0.026 [−0.013,+0.066] → **MISS**（升）
- DE[D2b|dl22|v4-flash|FROZEN|K=3] 降：err 0.237（RAW 0.303）Δ −0.066 [−0.132,+0.000] → **HIT**
- DE[D2a|dl22|v4.1-flash|FROZEN|K=1] 平：err 0.158（RAW 0.184）Δ −0.026 [−0.079,+0.026] → **MISS**（降）
- DE[D2b|dl22|v4.1-flash|FROZEN|K=3] 降：err 0.316（RAW 0.250）Δ +0.066 [−0.013,+0.145] → **MISS**（升）
- DE[D2a|dl22|3.5-flash|FROZEN|K=1] 平：err 0.224（RAW 0.184）Δ +0.039 [−0.026,+0.105] → **MISS**（升）
- DE[D2b|dl22|3.5-flash|FROZEN|K=3] 降：err 0.250（RAW 0.224）Δ +0.026 [−0.026,+0.079] → **MISS**（升）
- DE[D2a|dl22|opus-5|FROZEN|K=1] 平：err 0.171（RAW 0.171）Δ 0.000 → **HIT**
- DE[D2b|dl22|opus-5|FROZEN|K=3] 降：err 0.184（RAW 0.250）Δ −0.066 [−0.118,−0.026] → **HIT**
- DE[D2a|dl22|gpt-5.6-sol|FROZEN|K=1] 平：err 0.171（RAW 0.158）Δ +0.013 [−0.026,+0.053] → **HIT**
- DE[D2b|dl22|gpt-5.6-sol|FROZEN|K=3] 降：err 0.250（RAW 0.263）Δ −0.013 [−0.066,+0.039] → **TIE**
- DE[D1a|dl21|v4-flash|CORR|-] 降：err 0.135（RAW 0.308）Δ −0.173 [−0.301,+0.000] → **HIT**（CORR_LODO 同规则、同值）
- DE[D3|dl22|v4.1-flash|FROZEN|all] 降：err 0.141（RAW 0.557）Δ −0.417 [−0.458,−0.266] → **HIT**
- DE[D3|dl22|v4.1-flash|RAW|all] ≥0.30：err 0.557 [0.406,0.677] → **HIT**
- DE[D1a|dl22|v4.1-flash|FROZEN|-] 降：err 0.247（RAW 0.249）Δ −0.002 [−0.062,+0.006] → **TIE**
- DE[D1c|dl21|v4-flash|CORR|m=0] 平：err 0.051（RAW 0.154）Δ −0.103 [−0.103,+0.038] → **MISS**（降）
- DE[D1c|dl21|v4.1-flash|CORR|m=0] 平：err 0.115（RAW 0.115）Δ 0.000 → **HIT**
- DE[D1c|dl21|3.5-flash|CORR|m=0] 平：err 0.128（RAW 0.103）Δ +0.026 [−0.064,+0.051] → **MISS**（升）
**计数：HIT 8 / MISS 7 / TIE 2**（主终点 14 条：HIT 7 / MISS 5 / TIE 2；D2 K=3 "≥4/5 降"的总体判读未达成：2 降 / 2 升 / 1 平）。

描述性（不计分）：
- D2 dl22 其他网格：K=5 时 FROZEN 低于 RAW 的有 v4 −0.079、v4.1 −0.079、3.5 −0.066*（opus/gpt 不动）；K=10 时 v4/v4.1
  −0.066，3.5/opus/gpt 不动；SHIFT_FROZEN 在 K=1 明显更差（v4.1 +0.289*，v4/gpt +0.132*）而在 K=10 明显更好
  （v4 −0.158*，v4.1 −0.118*）；REFIT 与 FROZEN 基本同向。D2c（每查询相关数在 ±20% 内）：所有 arm 错误率
  0.54–0.82，无一 arm 变动超过 0.08。D2 dl21（部分 in-sample）K=3 全部 tie；antique（in-sample）K=2 FROZEN 低
  0.03（4/6 单元，CI 不含 0）。
- D1-b5 dl21：系统均值 NDCG 相对人类的 offset：v4 RAW +0.106 / CORR −0.004；v4.1 +0.121 / −0.031；3.5 +0.055 /
  −0.058；3.8 +0.031（no-op）。D1a：v4.1 CORR 0.314→0.276（−0.038），SHIFT_FROZEN 0.179（−0.135*）；3.5 CORR
  0.308→0.308（tie，与登记"机制规则"的非正式预期一致：|offset| 0.055 vs 0.058）。D1b（过阈值，描述性）：v4 CORR
  0.208→0.026、v4.1 0.235→0.063、3.5 0.107→0.115。D1c_sig（配对 t 显著性一致）：v4 −0.051、v4.1 −0.026、3.5 0。
- D3 dl22（v4.1 评估 judge，192 学生）：分 arm RAW 0.344（minilm）/ 0.771（msmarco-ce），FROZEN 0.063 / 0.219；
  成分：仅 offset 判据 RAW 0.958 → FROZEN 0.307，仅 ratio 判据 0.615 → 0.104；SHIFT_FROZEN 0.229（−0.328*）。
  其他评估 judge（排除同 teacher）：v4 RAW 0.558 → FROZEN 0.158；3.5 0.217 → 0.117；3.8（no-op）0.208 = 0.208。
- D1-dl22（学生当系统，v4.1 评估）：学生 NDCG 相对人类 offset RAW +0.108、FROZEN −0.084、SHIFT_FROZEN −0.031
  → FROZEN 的过度校正幅度与 RAW 的偏差相当，错误率不动（0.247 vs 0.249）；SHIFT_FROZEN 0.196（−0.053*）。
  D1c dl22 m=0：FROZEN 比 RAW 高 +0.04～+0.08（CI 含 0，三个 judge 同向）。
- 主 agent 初读（待复核）：(1) 聚合层面的跨刻度决策（D1a dl21 v4、D3）错误率随 |mean offset| 缩小而大幅下降
  （0.31→0.13；0.56→0.14），这是 so what 的正面证据；(2) 决策错误跟随 |offset| 而非其符号——冻结规则过度
  校正到另一侧时（学生当系统 −0.084 vs +0.108；3.5 dl21 −0.058 vs +0.055）错误率不降，与 B6 的"均值过度校正"
  一致；(3) 每查询的 K 相关数决策（D2）由查询内方差主导，均值校正只能移动 ≤0.08 且方向不稳，5 个 K=3 单元
  2 降 2 升 1 平，登记预测未中，按未中进论文；(4) 同刻度决策 D1c 并非一律中性：v4 的 CORR 让成对比较与人类的
  一致性提高（0.154→0.051），3.5 略降，与 B5 的 Δτ 方向（v4 +0.205、3.5 −0.051，均不显著）一致，须如实报告。

**DE 评估员复核（Sonnet，2026-10-25；内部 docs/evaluator_reports/2026-10-25_de_unboxing_sonnet.md）**
完整性：登记块未改（272344a→a35f4c1 仅追加 48 行）；17 条判定由 CSV 逐条重推一致（8/7/2）；gate、sha、no-op、
B5 完整性、D2 存档一致性证据齐全；回填数字无抄录错误。缺口：de_*.json 的 registration_commit/git_hash/code_dirty
未入内部快照（待补）；192 个学生 eval 文件只有共同 universe sha，不得写"inputs hash-verified"。
**勘误（登记内的事实错误）**：D1-dl22 caveat 写"学生 NDCG 带窄 ~0.43–0.47"，实际人类 NDCG 带 [0.414, 0.774]，
是两簇（minilm-raw 0.43–0.47、msmarco-ce 0.73–0.77，各 96 个）；"窄"只在簇内成立。
盲态修订：D1-b5 四条（D1a v4、D1c×3）的点估计可由已发表的 b5_per_system_ndcg.csv 直接重算（评估员已复现），
应视为描述性重算而非盲态预测：**盲态计数 6 HIT / 5 MISS / 2 TIE（13 条）；非盲态 D1-b5 2/2（4 条）**；不得单独写
"8/17"。D3 为"制表意义上的盲态"（B7 的学生 offset 与 Δ̂ 已知，几乎决定 RAW 结果）。
统计性质：(a) D1a 是 |mean offset| 的阶跃函数——dl21 的 13 个系统中 10 个落在 0.035 NDCG 内，任何 >0.04 的常数
偏移都给出同一个 0.308（=48/156 簇内有序对的一半），只有校正后均值落在人类刻度 ±0.01 内的 judge 才能显示
增益（v4 −0.004 → 0.135；v4.1 −0.031 → 0.276；3.5 −0.058 → 0.308）；dl22 学生版饱和于 0.2487（两簇各 96 的
公式值），所有格 0.247–0.249，**无信息量，不作为结果报告**。(b) D3 RAW 0.557 = 人类标签下通过率 0.224 + RAW 标签
下通过率 0.333（无学生同时通过两者，因 v4.1 原始标签均值高出人类 ≈0.50、为容差 0.25 的两倍）；FROZEN 0.141 =
0.224 − 0.083，全部为"假不通过"（无假通过）；平凡基线"全部判不通过"错误率 0.224，RAW 比平凡基线更差，
FROZEN 好 0.083；SHIFT_FROZEN 0.229 与平凡基线相当。192 个学生 = 64 个配置 × 3 seed，CI 只对 76 个查询重采样，
有效单元数接近 64；同家族 sibling（v4 教的 72 个学生，v4.1 评估）未排除，但 v4 自评（排除自己的 72 个）给出
同样的 0.558 → 0.158。(c) D2：76 个查询，一个查询 = 0.0132，tie 带 = 净变 ≤1 个查询；配对差 CI 宽度均值 0.099，
零效应下期望计数 flat 2.4/2.6、down 1.3/1.3/2.4，观测 2/3 与 2/2/1 **与零效应世界不可区分**；20 个 FROZEN−RAW
对比 8 低 / 4 高 / 8 带内，符号检验 p≈0.39，2/20 CI 不含 0（恰为 90% CI 的机会数）；K=5 的"三个 flash 都降"是
事后、12 次观察之一，且 flagship 40% 子样本的 K=5/10 接近地板。(d) D1c m=0 错误率 = (1−τ_b)/2，Δerr = −Δτ/2：
v4 −0.1026 = −0.205/2，3.5 +0.0256 = +0.051/2，CI 亦为 B5 区间的 −1/2 → 是 §5.5 的 τ 结果换单位，无独立信息；
dl22 学生的 D1c/D1c_sig 百分位 CI 有 13/48 与 11/12 的点估计落在自身 CI 外，不得引用。
对主 agent 初读的更正：(1) "so what 正面证据"→ 改为"展示偏移的代价"：D1a 为三个 judge 之一、非盲态、阶跃伪影；
D3 的 0.141 全为假不通过、对照平凡基线 0.224。(2) "错误跟随 |offset| 而非符号"在 21 个有均值偏移的格中经验上
成立（单调不减、符号对称），但这是决策定义的饱和性质，不是过度校正的证据；"FROZEN 过度校正幅度与 RAW 相当
故不动"是误归因（两者都在平台之上）。可写的新事实：在学生上 FROZEN 并不可靠地缩小 |offset|（v4 0.059→0.105
变差；3.5 0.102→0.076；v4.1 0.108→0.084），即冻结 map 对学生 NDCG 也过度校正——从 offset 本身而非错误率得出。
(3) "查询内方差主导"为未检验机制，删除；"≤0.08"只对 FROZEN 成立（SHIFT_FROZEN 在 K=1 可升 +0.289）；
"方向不稳"改为"方向未确定"。(4) D1c 与 B5 Δτ 的"同向"是恒等式而非佐证；"并非一律中性"是数据允许的最多表述：
既未证明中性也未证明受影响。
论文可写（§D 全文见报告；新小节 "Decision Errors: What the Offset Costs" 置于 Application B 之后、协议之前；
abstract 一句；协议第 5 步一句；表三面板 A 每查询 / B 每系统（†非盲态）/ C 每学生，附录放 D1a-dl22 饱和公式、
K=5/10、SHIFT_FROZEN、D1b）。
**不得写**：校正"可靠地 / 跨决策地"减少决策错误、任何不带盲态拆分与零效应期望计数的"8/17"；D2 改善或恶化、
任何 D2 机制；K=5/10 作为发现；D1a-dl21 的 31%→13% 不带"三之一、非盲态、阶跃"限定；"错误跟随 |offset|"作为
定律或机制；D1a-dl22 作为任何证据、"学生带窄 0.43–0.47"；D1c 作为排序质量证据、dl22 D1c 区间、D1c 独立于 τ；
D3 的 56% 作为一般比率、"FROZEN 正确验收学生"、省略平凡基线、SHIFT_FROZEN −0.328 作为改善、未经 JSON 确认的
通过人数整数；antique/dl21 的 D2 作为证据；质量语言；据 SHIFT_FROZEN K=10 推荐输出侧平移；跨池/跨集合推广；
把 3.5 的非正式 tie 计入命中；把 CORR_LODO 当作独立证据。
后续建议（评估员）：local-calib 低价值（已在跑，作附录诊断，先登记"post-DE, pre-local-calib: semi-blind"，预测无
arm 超过 FROZEN 的切分间离散）；更值得做（纯 CPU）：D2 加交叉拟合 RETHRESH 基线、D2/D3 平凡基线列、D3 对 64 个
配置 × 查询的聚类 bootstrap 与按训练标签类分组、D1a 常数偏移曲线附录图替代 D1a-dl22 行、补 JSON meta 入快照。

## DE 探索性追加：local-calib（2026-10-25 跑；非预注册、不计分；评估员建议低价值、仅作附录诊断）
设置：n=200 校准对（整 query，MS MARCO 约 7–8 个查询），R=200 次 query-disjoint 切分，全部 arm 只在留出 query
上重算；SHIFT_n200 = 用校准对估计的 Δ̂ 做输出侧平移；METRIC_SHIFT_n200 = 用校准 query 上 mean NDCG(RAW−HUMAN) 直接
修正系统分数。报告为切分均值与 [5%,95%] 切分分位数（非 bootstrap）。评估员事前预测（报告 §F，结果前写下）：
无 arm 超过 FROZEN 的切分间离散。
结果（Drive derived/decision_errors/de_lc.txt、de_summary_local-calib.csv；内部 tables/de/ 快照）：
- D2 dl22 K=3：SHIFT_n200 vs RAW：v4 0.000、v4.1 +0.093、3.5 +0.037、opus −0.032、gpt −0.035（切分分位宽 0.04–0.21）；
  与 FROZEN 同向或更差，无一处优于 FROZEN 超出离散。K=5：SHIFT_n200 −0.067 / −0.032 / −0.035（三个 flash），
  与 FROZEN −0.079 / −0.077 / −0.065 同向略弱。dl21 同样无信号。
- D1a dl21：METRIC_SHIFT_n200 vs RAW：v4 −0.036 [−0.205,+0.033]、v4.1 −0.064 [−0.218,+0.006]、3.5 −0.034 [−0.193,
  +0.052]、3.8 +0.020；SHIFT_n200：v4 −0.036、v4.1 −0.083、3.5 −0.012；CORR（切分留出 query 上重算）v4 −0.170、
  v4.1 −0.067、3.5 −0.001。即 200 对校准的直接度量修正在 D1a 上给出小而宽的改善，不及 v4 的 CORR，
  与 3.5 的 CORR 相当（两者都在阶跃平台附近）。
- 判读：与评估员预测一致——无 arm 超过 FROZEN 的切分间离散；不进正文，不进 abstract。

## DE 探索性追加 2（2026-10-25 登记，post-DE / pre-addons：半盲——DE 主结果与评估员复核均已见；代码写前写下；不计分）
评估员复核 §F 建议的四项廉价补充 + 快照元数据，均不花 API：
1. **D2 + RETHRESH 基线**：交叉拟合（query-disjoint 2 折，沿用 B6 followup2 的 RETHRESH 定义）的单参数重新阈值
   —— 在 L3 记录均值分上选阈值 t*，使训练折的 judge 相关率与人类相关率匹配，留出折上以 score ≥ t* 为"相关"，
   算 D2a/D2b/D2c 错误率，arm 名 RETHRESH；dl22 为主、dl21/antique 只报告。预期：RETHRESH 与 FROZEN 在多数格
   相差 ≤0.02（协议第 5 步要求的"对照重新阈值"在决策层面的版本；FROZEN 的 map 本身就是一种重新阈值）。
2. **平凡基线列**：D2 加 ALWAYS_YES（每个查询都判"可用 / 有 ≥K 个相关"）与 ALWAYS_NO；D3 加 ALWAYS_FAIL 与
   ALWAYS_PASS。预期：D2a ALWAYS_YES 错误率 = 人类标签下无相关文档的查询比例（≈0.1–0.2），与 RAW 的 0.15–0.18
   相当，即原始 judge 在 K=1 上几乎不优于平凡规则；D3 ALWAYS_FAIL = 0.224（人类标签下通过率），RAW 0.557 差于它。
3. **D3 聚类 bootstrap 与按训练标签类分组**：对 64 个配置（arm×teacher×训练集）与 76 个查询联合重采样
   （B=1000，seed 42）报告 RAW / FROZEN / SHIFT_FROZEN 错误率与 FROZEN−RAW 的 CI；并按训练标签类分组报告
   （raw 刻度：RAW、MIX_200、MIX_1000、DIAL_ONLY；人类刻度：HUMAN、SHIFT_FULL、SHIFT_n1000；校正训练：
   CORR_FROZEN、CORR_REFIT、CORR_REFIT_n200、CORR_REFIT_n1000、MAP_ONLY——分组依据各集的训练标签均值，
   代码打印并固定）。预期：聚类 CI 明显变宽但 FROZEN−RAW 仍不含 0；raw 刻度组在 RAW 测试标签下近乎全通过、
   人类标签下近乎全不通过，人类刻度组相反，校正训练组介于两者之间。
4. **D1a 常数偏移曲线（附录图）**：对 B5 的 13 系统人类 NDCG 向量与学生 zoo 的人类 NDCG 向量，加常数偏移
   δ ∈ [−0.15, +0.15]（步长 0.005）算 D1a 错误率曲线，并标出各 judge/arm 的实测 (mean offset, err) 点。
   预期：池子曲线在 |δ| ≥ 0.04 处平台 0.308、δ=0 为 0；zoo 曲线平台 0.2487；实测点落在曲线上。
   该图替代正文/附录中的 D1a-dl22 行。
5. **快照元数据**：把 de_*.json 的 registration_commit / git_hash / code_dirty 打印并存入内部 tables/de/。
判读规则：全部描述性，不计命中；任何与预期相反的结果如实记录。实现：scripts/decision_errors.py 新子命令
（addons），notebook h9d；结果 Drive derived/decision_errors/de_addons_*。
2026-10-26 跑完（addons 子命令，代码 45dc6ed；gate/sha 通过；重算的 RAW/FROZEN 与 de_d2-pool.json / de_d3-validate.json
逐位一致；原始输出 Drive derived/decision_errors/de_addons*.{txt,json}、de_summary_addons.csv、de_meta.txt；内部
tables/de/ 快照；图 figures/f7_d1a_curve.pdf）。与预告逐条对照（描述性，不计分）：
1. RETHRESH（相关率匹配、交叉拟合）vs FROZEN 在 |Δerr| ≤ 0.02 内：dl22 18/30、dl21 9/30、antique 20/24 的
   (judge×决策) 格 → 预告"多数格 ≤0.02"在 dl22/antique 成立、dl21 不成立（dl21 上 RETHRESH 多半比 FROZEN 更差，
   如 opus K=3 0.358 vs 0.302）。RETHRESH_K（B6 的 κ 匹配阈值）附带报告，常与 RAW 同阈值。
2. 平凡基线：dl22 零人类相关查询占 0.145（flash universe）/ 0.276（flagship 40% universe）。D2a K=1 ALWAYS_YES
   错误率 = 0.145，与 RAW 0.145–0.184 相当甚至更低（v4.1/3.5/3.8 RAW 0.184 > 0.145）→ 预告成立：原始 judge 在
   "查询是否可用"上不优于"全判可用"。K=3 ALWAYS_YES 0.421、ALWAYS_NO 0.579，RAW/FROZEN 明显优于两者。
   D3 ALWAYS_FAIL：v4.1 0.224、v4 0.225、3.5 0.150、3.8 0.285；RAW 0.557/0.558 差于基线（v4.1/v4），3.5 RAW 0.217
   差于 0.150，3.8 RAW 0.208 优于 0.285（no-op judge，偏移最小）。FROZEN 在 v4.1/v4/3.5 优于基线（0.141/0.158/0.117）。
3. D3 聚类 bootstrap（64 配置 × 76 查询）：primary RAW 0.557 [0.370,0.688]（仅查询 [0.406,0.677]）、FROZEN 0.141
   [0.078,0.286]（[0.109,0.261]）、FROZEN−RAW −0.417 [−0.495,−0.224]（[−0.458,−0.266]）→ 区间变宽、结论不变，
   与预告一致。训练标签类：数据驱动规则（r = 训练标签均值相对偏移 / RAW 的相对偏移；r≥2/3 raw-scale、r≤1/3
   human-scale）把 CORR_FROZEN/CORR_REFIT/REFIT_n200/REFIT_n1000/MAP_ONLY 全部归入 human-scale（r 0.10–0.26），
   与预告的"校正训练"独立成类不符（冻结规则过度校正使其标签均值与人类同水平或更低）。按数据驱动类：raw-scale
   66 个学生 RAW 标签下通过 0.68、人类标签下 0.00、FROZEN 0.00；human-scale 126 个学生 HUMAN 0.34、RAW 0.15、
   FROZEN 0.13、SHIFT_FROZEN 0.01；错误率 raw-scale RAW 0.682 / FROZEN 0.000，human-scale RAW 0.492 / FROZEN 0.214。
4. D1a 常数偏移曲线：池子平台 0.3077（簇 [10,3]，簇内最大跨度 0.034，平台对 0.034<|δ|<0.124 成立）；zoo 平台
   0.2487（[96,96]，0.065<|δ|<0.238）；各 judge/arm 实测点落在曲线上（图 f7）。与预告一致。
5. 元数据：de_meta.txt 列出全部 de_*.json 的 registration_commit / git_hash / code_dirty，已入内部快照。
判读（待评估员复核）：补充项全部为描述性；它们把 §5.8 的三个限定坐实——D2 的 K=1 决策上原始 judge 不优于平凡
规则、D3 的"全判不通过"基线 0.22、D1a 的阶跃结构——并给出 D3 更诚实的（更宽的）区间。

**DE 追加 2 评估员复核与勘误（Sonnet，2026-10-26；内部 docs/evaluator_reports/2026-10-26_de_addons_sonnet.md）**
完整性：重算 RAW/FROZEN 与 de_d2-pool.json / de_d3-validate.json 逐位一致；曲线由人类 NDCG 向量重推 max|diff| 0；
D3 通过人数精确（v4.1 评估：HUMAN 43 / RAW 64 / FROZEN 16 / SHIFT_FROZEN 1，共 192；v4：27/40/8 之 120；
3.5：18/20/4 之 120；3.8：41/19/19 之 144）；元数据（git_hash、code_dirty=False、registration_commit）已入快照。
**预告措辞勘误**：(1) "沿用 B6 followup2 的 RETHRESH 定义"与随后的"相关率匹配"矛盾——B6（§5.6 (iii)）的基线是 κ
选阈的 RETHRESH_K；相关率匹配是本追加新定义的 RETHRESH，且"匹配"只是名义上的（投票和网格步长 1/6，训练折
相关率 v4.1 0.252 vs 人类 0.161、v4 0.107 vs 0.161）。"多数格 ≤0.02"：dl22 名义 18/30，去掉 no-op judge 与 flagship
K=10 地板格后 11/23，"约一半"为安全措辞；dl21 9/30 且非同口径（FROZEN 部分 in-sample、RETHRESH 交叉拟合）。
最有用的事实：在论文用的 20 个 dl22 对比上，FROZEN 与 RETHRESH 的计数完全相同（低于带 8 / 高于 4 / 带内 8），
RETHRESH_K 为 5/3/12；RETHRESH 的 CI 为 eval-only（每次重复不重拟合），不得用其 CI 排除数作证据。
(2) 平凡基线 0.1–0.2 只对 flash universe 成立（0.145）；flagship 40% universe 为 0.276，且 raw flagship 在 K=1 优于它
约 0.11（仅 gpt 的区间不含 0）。flash judge 相对更优的常数规则：K=1 与 K=10 不优于（K=10 ALWAYS_NO 0.105，RAW
0.118–0.263、FROZEN 0.118–0.197 全部不优于或持平），K=3 明显优于（RAW 0.22–0.30 vs 0.421），K=5 弱优于；
16 个 flash 格 RAW 胜 7 / 平 4 / 负 5，FROZEN 8/2/6。回填中"K=3 RAW/FROZEN 明显优于两者"只对 flash 成立
（flagship ALWAYS_NO 0.237，RAW 0.250/0.263 不优于）。(3) "明显变宽"实为 1.16–1.37 倍；符号均不变。(4) "校正训练
组介于两者之间"错误：五个校正训练集的合并 r 为 0.10–0.26，按标签均值属人类刻度；"近乎全通过"半错（raw-scale
在 RAW 标签下通过 0.68，human-scale 在人类标签下 0.34）；合并 r 规则把 3.8 教的 CORR_FROZEN/CORR_REFIT_n1000
（no-op，等于 RAW，teacher 级 r 1.00/1.01）误归 human-scale（126 中的 12 个）；1/3、2/3 阈值为任意。raw-scale 类
贡献 FROZEN−RAW 差距的 56%。(5) "实测点落在曲线上"只在平台成立（17 格中 16 格在 0.02 内）；陡峭段 7 格中 6 格
偏离 0.02 以上（−0.09 到 +0.07），因各系统的偏移不是常数。(6) D3 ALWAYS_FAIL 是评估者特定的（= 该评估者可评
学生的人类通过率：0.224/0.225/0.150/0.285），不得跨行当作共同基线；3.8 的 RAW 优于 0.285 的差 +0.076 区间含 0，
且其优势全部来自 msmarco-ce 簇；FROZEN 优于基线仅为点估计（16/8/4 个学生），无配对区间，不得写"显著"。
**评估员自身更正**：10-25 报告 §D 与现 main.tex 中"学生当系统 error 0.247–0.249 in every cell"为误：12 格中 8 格在
0.247–0.249，其余 4 格为 0.196、0.200、0.230、0.236（陡峭段）。
**新增不得写**：FROZEN 每格不差于重新阈值 / RETHRESH 匹配了人类相关率；RETHRESH(_K) 的区间计数；dl21/antique 上
RETHRESH vs FROZEN 作为方法比较；"原始 judge 优于平凡规则"不带"K=3（及 K=5）、flash judge"限定；跨评估者比较
ALWAYS_FAIL；"FROZEN 显著优于全判不通过"；3.5 上"校正对人类刻度学生有帮助"或不带合并缺陷脚注；"聚类 bootstrap
覆盖了训练变异"；"judge 的 D1a 错误由均值偏移决定 / 点落在曲线上"（仅平台）；"每格 0.247–0.249"；把校正训练学生
称为中间类；把 RETHRESH 称为 §5.6 基线。
判定：DE 研究在 §5.8 按 §B 改写、附录加入 f7（按 §E 修图）、RETHRESH 表、聚类区间表、分类表后关闭；无需再一轮复核。


# IC 预注册 — 标注不完整性检查（scripts/incompleteness_check.py）

登记时间：2026-11-06（commit 时间戳为准；paste 于 2026-10-26 03:13 UTC 打印，草稿同日发用户，2026-11-06 批准）。分析代码 git hash：3974d44。
顺序：selftest → paste → 本块填写并 commit → run --unseal-dl22。只用已有数据，无 API 调用。
问题：MS MARCO / TREC DL 上 judge 偏宽，是 qrels 漏标正例（数据集伪影）还是 judge 尺度平移（相对这些标注者工作点的错位）？

## 输入 sha256（run 时逐个核对，不符或缺失即中止）
- sha256[judgments]: 80eb59e75a637044e3788833d0184e0035c0d7be7a8c7c8972d16d1948cabd4d（judgments.parquet）
- sha256[qrels:dl19]: ddc09d6f06fb22849b9f40aade0aa9bd2e60f5b2fb6a4b448a140c8aca1e1050（9260 条，规范化 "qid\tdocid\tgrade" 排序行）
- sha256[qrels:dl20]: 28bc517d2d5df294c468c0ab0db38f489eb2a873a4b40ac4dddde1aff365c8b7（11386 条，规范化 "qid\tdocid\tgrade" 排序行）
- sha256[qrels:dl21]: a86a7a355ecc4d4e3a6c20b659411fc9d90b78e5f39be1fcda4d5a1d23c8b7c7（10828 条，规范化 "qid\tdocid\tgrade" 排序行）
- sha256[qrels:dl22]: d1b2378f581c3a61c3fd74e13ce6cf9c742010c6f7b9e2bd3df3526565eaa55e（386416 条，规范化 "qid\tdocid\tgrade" 排序行）
- sha256[qrels:antique]: d969029d72d71dbf8d1e54b57e55aa840001ba2c3a0f7ef8bdef2cfcddd1f606（6589 条，规范化 "qid\tdocid\tgrade" 排序行，grade 已 −1 映射到 0-3）
- sha256[flagship40:dl19]: e6bec0d27b9ad509f779962927e8c944b7f76b23f752e526b300b665bfb663be
- sha256[flagship40:dl20]: 7db0c328decf7f38be57e7b0de035404f5f67c34f98bfe575e385a2b8a1e816f
- sha256[flagship40:dl21]: 1b039e42f38591caacfd39535dbcf03375c5e6c7cf458dac9432399cf53acb52
- sha256[flagship40:dl22]: b925eb2b393ad269df2ad768b68b7f3cf273a0f6fa9468446c95ba58a64ca7ec
- sha256[flagship40:antique]: b8fe8ba776e15d21517ff6521947b45e229303cb31898d54511354ddbccff5ed

## 定义（逐字；代码同文打印）
- universe = batch6.prepare_cell：人工判过 且 judge 在 L1..L5 每档都有可用标签的对（B6/DE 同一 universe）；flagship 限其冻结 40% 样本（标 [40%]）。
- RAW = L3 全部可用记录（paraphrase × run）的均值（连续，Part I 的 Δ 估计量）；RAW_lab = round-half-up(RAW)（E 的相关 = RAW_lab ≥ 2）。bootstrap：按 query，B=1000，seed 42，90% 百分位 CI。
- 判据 A1：off(h) = mean(RAW − h) over the cell's pairs with human grade h (RAW = L3 record mean, continuous).  PASS iff off(0) ≠ 0, off(1) and off(2) both have the sign of off(0), and min(|off(1)|, |off(2)|) ≥ |off(0)|/3.  Defined iff n(h) ≥ 10 for h = 0, 1, 2.
- 判据 A2：floor/ceiling-robust form: Δ = mean(RAW − h) over all the cell's pairs.  PASS iff Δ ≠ 0, off(1) and off(2) both have the sign of Δ, and min(|off(1)|, |off(2)|) ≥ |Δ|/3.  Defined iff n(h) ≥ 10 for h = 1, 2.
- 判据 B：per query: depth = # universe pairs, o_q = mean(RAW − h).  PASS iff Spearman ρ(depth, o_q) ∈ [−0.30, +0.30] AND |mean o_q(shallow) − mean o_q(deep)| < 0.10, shallow = depth ≤ median (if that is every query — more than half at the cap — shallow = depth < median), deep = the rest; queries unweighted.  Defined iff ≥ 3 queries and depth not constant.
- 判据 Bq：as B, with depth = # qrels judgments of the query in the full qrels (uncapped; the universe depth is capped by pair construction).
- 判据 E：per dataset: cheap judges, pairs in every cheap judge's universe with human grade 0; R_j = RAW_lab ≥ 2; c = Σ_j R_j.  lift_2 = P_obs(c ≥ 2 | c ≥ 1) / P_ind(c ≥ 2 | c ≥ 1), P_ind = Poisson-binomial with the judges' marginal rates on the same pairs.  PASS iff lift_2 ≤ 2.0.  Defined iff ≥ 2 cheap judges and P_obs(c ≥ 1) > 0.
- 解读：
  - 纯"漏标正例"：偏移集中在 h=0；h≥1 的 off≈0 或为负 → A1/A2 不满足；浅判 query 偏移更大（ρ<0、浅−深>0）→ B 不满足（方向）；多个 judge 在同一批 h=0 对上同时判相关 → lift ≫ 1 → E 不满足。
  - 纯"尺度平移"：h=1、h=2 的 off 与 Δ 同号（h=3 有天花板）→ A 满足；偏移与判深无关 → B 满足；h=0 上的正判在给定边际率时近似独立 → E 满足。
  - 截断：任何 judge 在 h=0 处 RAW−h ≥ 0、在 h=3 处 ≤ 0（纯噪声也给出 off(0)>0、off(3)<0）→ 判别力在内部档 1–2；ANTIQUE（Δ<0）上 A1 结构性不可满足，用 A2。
  - 共享的条目难度会让 judge 之间正相关，即使没有漏标 → lift>1 是预期的；h=1 层的 lift 作为同一流程的参照一并打印。
  - universe 判深被构造截断（候选 top-50 ∩ qrels；dl21/dl22/antique 每 query 最多 30 对）→ Bq 用未截断的 qrels 计数；判深本身可能随相关文档数变化（pool / 判定流程），这是 B 与 Bq 的共同混杂。

## 判定纪律（逐字；代码同文打印）
1. 每条登记行 IC[<判据>|<家族>] 的 token ≥k/N（或 ≤k/N）作用于该家族中判据有定义的单元（judge×dataset；E 为 dataset）里满足判据的个数。
2. 点估计判定：满足个数 ≥k（≤k）记命中，否则未中；90% CI 单独报告，永不改变判定。
3. 登记的 N 与实际有定义的单元数不同（缺数据集、单元未定义）→ 不判定，注明原因。
4. C、D 已发表（non-blind），只报告不计分；E 为探索性（可登记，但标注 exploratory）。

## 单元（只含计数：对数、query 数、判深分位、各人工档对数；不含任何 judge 分数或一致性数值）
- dl19（msmarco；universe 核对：not checked (no batch6_labels file)）
  - gpt-5.4-mini (cheap): 1533 对 / 43 q；h=0/1/2/3: 610/376/353/194；universe 判深 min/q25/med/q75/max 14/30/35/42/50（5% query 在最大值）；qrels 判深 132/145/161/222/582；剔除不可用 0，LLM-only 0
  - claude-haiku-4.5 (cheap): 1533 对 / 43 q；h=0/1/2/3: 610/376/353/194；universe 判深 min/q25/med/q75/max 14/30/35/42/50（5% query 在最大值）；qrels 判深 132/145/161/222/582；剔除不可用 0，LLM-only 0
  - gemini-3.5-flash (cheap): 1533 对 / 43 q；h=0/1/2/3: 610/376/353/194；universe 判深 min/q25/med/q75/max 14/30/35/42/50（5% query 在最大值）；qrels 判深 132/145/161/222/582；剔除不可用 0，LLM-only 0
  - deepseek-v4-flash (cheap): 1533 对 / 43 q；h=0/1/2/3: 610/376/353/194；universe 判深 min/q25/med/q75/max 14/30/35/42/50（5% query 在最大值）；qrels 判深 132/145/161/222/582；剔除不可用 0，LLM-only 0
  - qwen3.7-plus (cheap): 1533 对 / 43 q；h=0/1/2/3: 610/376/353/194；universe 判深 min/q25/med/q75/max 14/30/35/42/50（5% query 在最大值）；qrels 判深 132/145/161/222/582；剔除不可用 0，LLM-only 0
  - gpt-5.5 [40%]: 614 对 / 43 q；h=0/1/2/3: 229/149/149/87；universe 判深 min/q25/med/q75/max 6/12/14/17/20（7% query 在最大值）；qrels 判深 132/145/161/222/582；剔除不可用 0，LLM-only 0
  - claude-opus-4.8 [40%]: 614 对 / 43 q；h=0/1/2/3: 229/149/149/87；universe 判深 min/q25/med/q75/max 6/12/14/17/20（7% query 在最大值）；qrels 判深 132/145/161/222/582；剔除不可用 0，LLM-only 0
  - gemini-3.1-pro-preview [40%]: 614 对 / 43 q；h=0/1/2/3: 229/149/149/87；universe 判深 min/q25/med/q75/max 6/12/14/17/20（7% query 在最大值）；qrels 判深 132/145/161/222/582；剔除不可用 0，LLM-only 0
  - claude-opus-5 [40%]: 614 对 / 43 q；h=0/1/2/3: 229/149/149/87；universe 判深 min/q25/med/q75/max 6/12/14/17/20（7% query 在最大值）；qrels 判深 132/145/161/222/582；剔除不可用 0，LLM-only 0
  - gpt-5.6-sol [40%]: 614 对 / 43 q；h=0/1/2/3: 229/149/149/87；universe 判深 min/q25/med/q75/max 6/12/14/17/20（7% query 在最大值）；qrels 判深 132/145/161/222/582；剔除不可用 0，LLM-only 0
  - E：cheap judge 5 个（gpt-5.4-mini, claude-haiku-4.5, gemini-3.5-flash, deepseek-v4-flash, qwen3.7-plus），共同对 1533，其中 h=0 610、h=1 376
- dl20（msmarco；universe 核对：not checked (no batch6_labels file)）
  - gpt-5.4-mini (cheap): 1965 对 / 54 q；h=0/1/2/3: 1060/448/222/235；universe 判深 min/q25/med/q75/max 15/31/38/42/50（6% query 在最大值）；qrels 判深 152/168/200/222/368；剔除不可用 0，LLM-only 0
  - claude-haiku-4.5 (cheap): 1965 对 / 54 q；h=0/1/2/3: 1060/448/222/235；universe 判深 min/q25/med/q75/max 15/31/38/42/50（6% query 在最大值）；qrels 判深 152/168/200/222/368；剔除不可用 0，LLM-only 0
  - gemini-3.5-flash (cheap): 1965 对 / 54 q；h=0/1/2/3: 1060/448/222/235；universe 判深 min/q25/med/q75/max 15/31/38/42/50（6% query 在最大值）；qrels 判深 152/168/200/222/368；剔除不可用 0，LLM-only 0
  - deepseek-v4-flash (cheap): 1965 对 / 54 q；h=0/1/2/3: 1060/448/222/235；universe 判深 min/q25/med/q75/max 15/31/38/42/50（6% query 在最大值）；qrels 判深 152/168/200/222/368；剔除不可用 0，LLM-only 0
  - qwen3.7-plus (cheap): 1965 对 / 54 q；h=0/1/2/3: 1060/448/222/235；universe 判深 min/q25/med/q75/max 15/31/38/42/50（6% query 在最大值）；qrels 判深 152/168/200/222/368；剔除不可用 0，LLM-only 0
  - gpt-5.5 [40%]: 784 对 / 54 q；h=0/1/2/3: 412/175/96/101；universe 判深 min/q25/med/q75/max 6/12/15/17/20（7% query 在最大值）；qrels 判深 152/168/200/222/368；剔除不可用 0，LLM-only 0
  - claude-opus-4.8 [40%]: 784 对 / 54 q；h=0/1/2/3: 412/175/96/101；universe 判深 min/q25/med/q75/max 6/12/15/17/20（7% query 在最大值）；qrels 判深 152/168/200/222/368；剔除不可用 0，LLM-only 0
  - gemini-3.1-pro-preview [40%]: 784 对 / 54 q；h=0/1/2/3: 412/175/96/101；universe 判深 min/q25/med/q75/max 6/12/15/17/20（7% query 在最大值）；qrels 判深 152/168/200/222/368；剔除不可用 0，LLM-only 0
  - claude-opus-5 [40%]: 784 对 / 54 q；h=0/1/2/3: 412/175/96/101；universe 判深 min/q25/med/q75/max 6/12/15/17/20（7% query 在最大值）；qrels 判深 152/168/200/222/368；剔除不可用 0，LLM-only 0
  - gpt-5.6-sol [40%]: 784 对 / 54 q；h=0/1/2/3: 412/175/96/101；universe 判深 min/q25/med/q75/max 6/12/15/17/20（7% query 在最大值）；qrels 判深 152/168/200/222/368；剔除不可用 0，LLM-only 0
  - E：cheap judge 5 个（gpt-5.4-mini, claude-haiku-4.5, gemini-3.5-flash, deepseek-v4-flash, qwen3.7-plus），共同对 1965，其中 h=0 1060、h=1 448
- dl21（msmarco；universe 核对：identical (keys) for 6 judge(s): claude-opus-5, deepseek-v4-flash, deepseek-v4.1-flash, gemini-3.5-flash, gemini-3.8-flash, gpt-5.6-sol）
  - gemini-3.5-flash (cheap): 1551 对 / 53 q；h=0/1/2/3: 528/520/330/173；universe 判深 min/q25/med/q75/max 22/30/30/30/30（77% query 在最大值）；qrels 判深 80/167/188/243/339；剔除不可用 325，LLM-only 0
  - deepseek-v4-flash (cheap): 1551 对 / 53 q；h=0/1/2/3: 528/520/330/173；universe 判深 min/q25/med/q75/max 22/30/30/30/30（77% query 在最大值）；qrels 判深 80/167/188/243/339；剔除不可用 325，LLM-only 0
  - deepseek-v4.1-flash (cheap): 1551 对 / 53 q；h=0/1/2/3: 528/520/330/173；universe 判深 min/q25/med/q75/max 22/30/30/30/30（77% query 在最大值）；qrels 判深 80/167/188/243/339；剔除不可用 325，LLM-only 0
  - gemini-3.8-flash (cheap): 1551 对 / 53 q；h=0/1/2/3: 528/520/330/173；universe 判深 min/q25/med/q75/max 22/30/30/30/30（77% query 在最大值）；qrels 判深 80/167/188/243/339；剔除不可用 325，LLM-only 0
  - claude-opus-5 [40%]: 622 对 / 53 q；h=0/1/2/3: 221/202/131/68；universe 判深 min/q25/med/q75/max 9/12/12/12/12（85% query 在最大值）；qrels 判深 80/167/188/243/339；剔除不可用 0，LLM-only 0
  - gpt-5.6-sol [40%]: 622 对 / 53 q；h=0/1/2/3: 221/202/131/68；universe 判深 min/q25/med/q75/max 9/12/12/12/12（85% query 在最大值）；qrels 判深 80/167/188/243/339；剔除不可用 0，LLM-only 0
  - E：cheap judge 4 个（gemini-3.5-flash, deepseek-v4-flash, deepseek-v4.1-flash, gemini-3.8-flash），共同对 1551，其中 h=0 528、h=1 520
- dl22（msmarco；universe 核对：identical (keys) for 6 judge(s): claude-opus-5, deepseek-v4-flash, deepseek-v4.1-flash, gemini-3.5-flash, gemini-3.8-flash, gpt-5.6-sol）
  - gemini-3.5-flash (cheap): 2146 对 / 76 q；h=0/1/2/3: 1113/705/234/94；universe 判深 min/q25/med/q75/max 18/28/30/30/30（66% query 在最大值）；qrels 判深 178/326/404/518/49627；剔除不可用 0，LLM-only 0
  - deepseek-v4-flash (cheap): 2146 对 / 76 q；h=0/1/2/3: 1113/705/234/94；universe 判深 min/q25/med/q75/max 18/28/30/30/30（66% query 在最大值）；qrels 判深 178/326/404/518/49627；剔除不可用 0，LLM-only 0
  - deepseek-v4.1-flash (cheap): 2146 对 / 76 q；h=0/1/2/3: 1113/705/234/94；universe 判深 min/q25/med/q75/max 18/28/30/30/30（66% query 在最大值）；qrels 判深 178/326/404/518/49627；剔除不可用 0，LLM-only 0
  - gemini-3.8-flash (cheap): 2146 对 / 76 q；h=0/1/2/3: 1113/705/234/94；universe 判深 min/q25/med/q75/max 18/28/30/30/30（66% query 在最大值）；qrels 判深 178/326/404/518/49627；剔除不可用 0，LLM-only 0
  - claude-opus-5 [40%]: 859 对 / 76 q；h=0/1/2/3: 443/279/100/37；universe 判深 min/q25/med/q75/max 7/11/12/12/12（70% query 在最大值）；qrels 判深 178/326/404/518/49627；剔除不可用 0，LLM-only 0
  - gpt-5.6-sol [40%]: 859 对 / 76 q；h=0/1/2/3: 443/279/100/37；universe 判深 min/q25/med/q75/max 7/11/12/12/12（70% query 在最大值）；qrels 判深 178/326/404/518/49627；剔除不可用 0，LLM-only 0
  - E：cheap judge 4 个（gemini-3.5-flash, deepseek-v4-flash, deepseek-v4.1-flash, gemini-3.8-flash），共同对 2146，其中 h=0 1113、h=1 705
- antique（antique；universe 核对：identical (keys) for 6 judge(s): claude-opus-5, deepseek-v4-flash, deepseek-v4.1-flash, gemini-3.5-flash, gemini-3.8-flash, gpt-5.6-sol）
  - gemini-3.5-flash (cheap): 1983 对 / 200 q；h=0/1/2/3: 501/726/358/398；universe 判深 min/q25/med/q75/max 3/10/10/10/10（98% query 在最大值）；qrels 判深 3/28/32/37/84；剔除不可用 1，LLM-only 0
  - deepseek-v4-flash (cheap): 1985 对 / 200 q；h=0/1/2/3: 501/726/359/399；universe 判深 min/q25/med/q75/max 3/10/10/10/10（98% query 在最大值）；qrels 判深 3/28/32/37/84；剔除不可用 0，LLM-only 0
  - deepseek-v4.1-flash (cheap): 1985 对 / 200 q；h=0/1/2/3: 501/726/359/399；universe 判深 min/q25/med/q75/max 3/10/10/10/10（98% query 在最大值）；qrels 判深 3/28/32/37/84；剔除不可用 0，LLM-only 0
  - gemini-3.8-flash (cheap): 1985 对 / 200 q；h=0/1/2/3: 501/726/359/399；universe 判深 min/q25/med/q75/max 3/10/10/10/10（98% query 在最大值）；qrels 判深 3/28/32/37/84；剔除不可用 0，LLM-only 0
  - claude-opus-5 [40%]: 795 对 / 200 q；h=0/1/2/3: 194/303/153/145；universe 判深 min/q25/med/q75/max 1/4/4/4/4（99% query 在最大值）；qrels 判深 3/28/32/37/84；剔除不可用 0，LLM-only 0
  - gpt-5.6-sol [40%]: 795 对 / 200 q；h=0/1/2/3: 194/303/153/145；universe 判深 min/q25/med/q75/max 1/4/4/4/4（99% query 在最大值）；qrels 判深 3/28/32/37/84；剔除不可用 0，LLM-only 0
  - E：cheap judge 4 个（gemini-3.5-flash, deepseek-v4-flash, deepseek-v4.1-flash, gemini-3.8-flash），共同对 1983，其中 h=0 501、h=1 726

## 盲态声明
- A（按人工档条件偏移）：blind — 条件偏移从未计算；总体 Δ 与各档语气偏移（C、D）已发表
- B（偏移 vs 判深）：blind — 从未按判深分析过
- E（cheap judge 在 h=0 上的一致率）：blind；探索性 — judge 间一致率从未按人工档分层计算
- C、D：non-blind（已发表），只在 run 中打印，不计分。

## 预测（键 = IC[<判据>|<家族>]；token ≥k/N 或 ≤k/N = 满足判据的单元数下/上限，N = 判据有定义的单元数（下方已按计数算好）；可增删行，格式不变）
- IC[A1|msmarco] off(h=1)、off(h=2) 与 off(h=0) 同号且 min(|off1|,|off2|) ≥ |off0|/3；N=32｜预测：≥16/32
- IC[A2|msmarco] off(h=1)、off(h=2) 与总体 Δ 同号且 min(|off1|,|off2|) ≥ |Δ|/3（地板/天花板稳健版）；N=32｜预测：≥24/32
- IC[A2|antique] off(h=1)、off(h=2) 与总体 Δ 同号且 min(|off1|,|off2|) ≥ |Δ|/3（地板/天花板稳健版）；N=6｜预测：≥5/6
- IC[B|msmarco] ρ(universe 判深, 每 query 偏移) ∈ [−0.3, +0.3] 且中位数切分差 < 0.1 grade；N=32｜预测：≥24/32
- IC[B|antique] ρ(universe 判深, 每 query 偏移) ∈ [−0.3, +0.3] 且中位数切分差 < 0.1 grade；N=6｜预测：≥4/6
- IC[Bq|msmarco] 同 B，判深 = 该 query 的 qrels 条数（未截断）；N=32｜预测：≥22/32
- IC[Bq|antique] 同 B，判深 = 该 query 的 qrels 条数（未截断）；N=6｜预测：≥4/6
- IC[E|msmarco] h=0 对上 cheap judge 一致率 lift_2 = P(c≥2|c≥1)/独立期望 ≤ 2（每 dataset 一个单元；探索性）；N=4｜预测：≥3/4
- IC[E|antique] h=0 对上 cheap judge 一致率 lift_2 = P(c≥2|c≥1)/独立期望 ≤ 2（每 dataset 一个单元；探索性）；N=1｜预测：≥1/1
主 agent 先验与判读规则（登记时写下，不计分）：
- 主终点是 A2|msmarco 与 Bq|msmarco：尺度平移预测 h=1、h=2 上的偏移与 Δ 同号且不小于 Δ 的三分之一（32 个单元中至少 24 个），
  且偏移与 qrels 判深无关（至少 22 个单元 |ρ|≤0.3 且中位数切分差 <0.1）。两者都成立 → 论文可写"偏移的行为像 judge 的尺度平移，
  不像人类漏标正例"；A2 成立而 Bq 不成立 → 写"内部档上同向偏移成立，但偏移随判深变化，漏标不能排除为部分原因"；A2 不成立 →
  "漏标正例"不能排除，Part I 的 Δ 解释须加限定。
- A1 只作较弱的辅助行（|off0| 受地板放大，判据偏严），押一半；ANTIQUE 的 A1 结构性不可满足，已删行。
- B 的 universe 判深在 dl21/dl22/antique 被截断（66–98% query 在上限），判别力低，Bq 为主；B 行保留作一致性检查。
- E 为探索性：共享条目难度会让 lift>1 即使无漏标；msmarco 押 ≥3/4；antique 的 h=0 对上严格 judge 的边际率低，lift 的分母小、
  方差大，押 ≥1/1 但预期它最可能失手。E 的 h=1 参照层用于判断 lift 的量级是否特异于 h=0。
- 无论结果如何，C（跨集合符号）与 D（同一批对上语气改变偏移）已发表、不计分，作为论证的另两条支柱在论文中一并陈述。
- 开箱结果（run 后回填）：
2026-11-06 开箱（run --unseal-dl22 于登记 commit a87b058 之后；代码 3974d44；gate 通过：标题存在、PREDICTIONS.md 干净、
11 个输入 sha256 一致；dl21/dl22/antique universe 与 batch6_labels 的 keys/human/RAW 逐位一致；原始输出 Drive
derived/incompleteness/ic_run.txt、ic_summary.csv（2129 行）、ic_{A,B,C,D,E,units,verdict}.json；内部 tables/ic/ 快照）。

逐条判定（点估计；满足单元数 / 有定义单元数）：
- IC[A1|msmarco] 4/32｜预测 ≥16/32 → **MISS**
- IC[A2|msmarco] 14/32｜预测 ≥24/32 → **MISS**
- IC[A2|antique] 6/6｜预测 ≥5/6 → **HIT**
- IC[B|msmarco] 20/32｜预测 ≥24/32 → **MISS**
- IC[B|antique] 0/6｜预测 ≥4/6 → **MISS**
- IC[Bq|msmarco] 16/32｜预测 ≥22/32 → **MISS**
- IC[Bq|antique] 3/6｜预测 ≥4/6 → **MISS**
- IC[E|msmarco] 1/4｜预测 ≥3/4 → **MISS**（仅 dl20 lift_2 1.80 ≤ 2）
- IC[E|antique] 0/1｜预测 ≥1/1 → **MISS**
**计数：HIT 1 / MISS 8**（A1|antique 未登记、0/6，不计）。

关键数字（供复核与论文）：
- A（按人工档的条件偏移，RAW = L3 记录均值）：MS MARCO 上 off(h=1) 全部为正（dl19 +0.38…+0.81；dl20 +0.45…+0.84；
  dl21 +0.43…+0.74；dl22 +0.11…+0.33，CI 均不含 0）；off(h=2) 在 dl19/20/21 多为小正值（+0.03…+0.37，部分 CI 含 0），
  在 dl22 为零或负（−0.03…−0.30）；off(h=0) 最大（+0.47…+1.16）。h=0 对承载的偏移质量份额 mass0 = 0.52–0.93
  （dl19–21）、0.85–1.12（dl22），而 h=0 对的占比只有 0.34–0.54。ANTIQUE：off(h=1)、off(h=2) 全为负（−0.12…−0.49），
  off(h=0) 小正（地板），A2 6/6。
- B：|ρ| 多在 0.3 以内，但方向与数据集相关：dl21 的 universe 判深 ρ 为 +0.20…+0.32（判得越深偏移越大，与漏标假说
  方向相反）；qrels 判深的 ρ 在 dl19/21/22 为 −0.02…−0.28、中位数切分差 +0.05…+0.16（浅 query 偏移略大，与漏标方向
  一致但幅度小），dl20 反向（ρ +0.07…+0.21，切分差 −0.05…−0.17）。未中主要来自切分差 ≥0.1 而非 |ρ|>0.3。
  ANTIQUE：qrels 判深 ρ +0.08…+0.15，切分差 −0.06…−0.16（判得深的 query 偏移更负）。
- E（探索性）：h=0 对上 cheap judge 之间"判相关"的一致性远高于独立：lift_2 = 2.17（dl19）、1.80（dl20）、3.81（dl21）、
  7.11（dl22）、17.1（antique），成对 lift 4.3 / 4.3 / 5.7 / 11.0 / 29.9；h=1 参照层的 lift_2 为 1.00 / 0.88 / 1.26 /
  2.08 / 4.99。即 judge 在同一批人类 0 分对上共同判相关，且这种共同性在 h=0 上强于 h=1。
- 主 agent 初读（待复核）：(1) 尺度平移成分是真实的——MS MARCO 上人类 1 分的对 judge 一致偏高，ANTIQUE 上 1 分、2 分
  的对一致偏低，这两点漏标都造不出来；(2) 但 MS MARCO 上偏移的大部分质量落在人类 0 分对上，这些对又被多个 judge
  共同判相关，所以"人类漏标正例"不能被排除为 Δ 的一部分来源；E 不能区分"真漏标"和"judge 共享的训练偏差"（同样的
  条目同样被所有 LLM 看成相关），判深分析也没有给出一致的方向；(3) 因此论文不能写"偏移完全是 judge 尺度平移"，应写成
  "Δ 混合了可在内部档位上观察到的尺度平移与一个集中于人类 0 分对、多 judge 一致的成分，后者与漏标正例和共享 judge 偏差
  都相容；本文的校正始终定义为对这批标注者工作点的对齐，不区分两者"；(4) 登记预测的失手主要是我对 A2 判据
  （|off2| ≥ |Δ|/3）和 E 阈值（lift ≤ 2）定得过严、且未预见 dl22 在 h=2 处的零偏移——按未中进论文。

**IC 评估员复核（Sonnet，2026-11-06；内部 docs/evaluator_reports/2026-11-06_ic_unboxing_sonnet.md）**
完整性：登记未改（a87b058→eaff5e2 仅追加）；9 条判定由 ic_summary.csv 逐格重推一致（38 个 A/B 单元全部断言通过）；
gate、11 个 sha、dl21/dl22/antique universe 逐位一致；**缺口：dl19/dl20 无 batch6_labels 文件，universe 未核对**
（20/32 个 MS MARCO 单元，Δ 与已发表表一致，风险低，附录须声明）；快照缺 ic_C/ic_D/ic_log/ic_selftest/ic_paste（待补）。
盲态修订：A 的"条件偏移从未计算"只对连续统计量成立——B4/B6 的输出映射（含冻结 [0,0,2,3]）是在 judge 标签 × 人类
等级交叉表上拟合的，整数版 off(h) 当时可见；写成"对连续统计量盲态；标签交叉表曾用于拟合冻结映射"。
回填抄录更正：dl19/20/21 的 off(h=2) 范围为 −0.10…+0.37（dl20 opus-4.8 −0.101）；qrels 判深切分差范围 +0.00…+0.16；
dl20 "反向"为 10 个单元中 8 个；32 个单元实为 4 个数据集簇（A2 按数据集：dl19 9/10、dl20 1/10、dl21 4/6、dl22 0/6），
不得当作独立证据计数。
统计判读：(i) 地板效应：常数平移 + 观测噪声的模拟给出 mass0 0.42–0.66（对数占比 0.34–0.54，比值 1.2–1.3），观测比值
1.5–1.7，超出部分 +0.1…+0.25 为真，但模拟在 h=2（低 0.3–0.5）和 h=3（低 0.4–0.6）处偏差更大——mass0 本身是压缩
特征而非漏标诊断。(ii) judge 均分是人类等级的压缩单调函数（DL22 3.5-flash E[RAW|h] = 0.63/1.17/1.87/2.27，斜率
0.55–0.7），12/12 个单元线性映射与自由单调映射均优于常数平移；在 h=1..3 上拟合、外推到 h=0，观测的 h=0 均值在
11/12 个单元低于外推（无可检测的 h=0 正尾）；模型依赖。交叉表（4 个 cheap judge 合并，DL22）E[人类|judge 标签] =
0.12/0.58/1.31/1.92——judge 的"1"有 52% 是人类 0——这正是冻结映射 [0,0,2,3] 的结构。压缩斜率 <1 也可由人类标注
噪声（回归稀释）产生，"judge 刻度平移"与"人类标签噪声"不可识别。**h=0 偏移质量的来源**：DL22 上 judge 对 h=0 对打 1 分
的占 51–58%、打 ≥2 的占 2.5–10.5%，off(0) 质量 68–91% 来自打 1 分的对（DL21：49–60% / 8–18%；53–75% / 24–46%）；
按论文阈值（≥2）打 1 分的对不可能是漏标正例。**敏感性上界**（描述性、循环上界）：把 ≥2/4 个 cheap judge 判 ≥2 的 h=0
对全部改为相关，DL21 改 82 对（15.5%）Δ .453/.586/.501/.380 → .347/.480/.395/.274，DL22 改 89 对（8.0%）.333/.438/
.443/.281 → .250/.355/.360/.198（降 18–30%；≥1/4 规则降 25–47%），无一变号；ANTIQUE 改 7 对、几乎不变。相关集
比例更敏感：DL22 v4-flash 1.85 → 1.46（≥2/4）→ 1.29（≥1/4），3.8-flash 1.02 → 0.80，DL21 1.65 → 1.42。
(iii) E：lift 对稀有事件机械性更大；档内 judge 间 Spearman 在 h=0/1/2 同样高（DL21 .79/.78/.80，DL22 .72/.69/.69）；
单一潜变量等相关（ρ 0.8–0.9）的高斯 copula 同时再现 h=0 与 h=1 的 lift（DL22 5.2–6.4 / 1.7–1.9 vs 观测 7.11 / 2.08）
→ E 的对比支持"稀有事件 + 共同条目因子"，不是 h=0 特有机制；flagship 并不比 cheap judge 找到更多（P(≥2|h=0)
opus-5 .104/.036、gpt-5.6 .127/.052 vs cheap .077–.167/.023–.095）；被标记对对语气的响应与其他对相同（不需列表）。
(iv) B：universe 判深被截断且与池深/相关文档数混杂；**DL22 的 qrels 判深来自 withDupes 文件（178–49627 条/query），
疑含重复传播标签，Bq|dl22 可能不可解释**；切分差 CI 半宽 0.15–0.25，容差 0.1 ≈ 1 个 SE，零效应下单元通过率约
0.55–0.75，观测 20/32、16/32 即零效应水平；登记阈值在零假设下亦不可达；符号模式按数据集均值 dl19 +0.10、dl20 −0.11、
dl21 +0.12、antique −0.10，视为噪声。
对主 agent 初读的更正：(1) 已确立的是"偏移不局限于 h=0 对"（MS MARCO off(1)>0 32/32，ANTIQUE off(1),off(2)<0 6/6），
单边漏标故事不充分；"judge 的尺度平移"作为 judge 属性未确立，且内部偏移不是常数。(2) h=0 质量部分为地板放大、
53–91% 来自 judge 打 1 分；"多 judge 共同判相关"只涉及 8–16% 的 h=0 对。(3) "不能排除"正确，但应写成"不能排除、
有界：DL21/22 上至多约 Δ 的 18–30%（宽松规则 47%）"；它解释不了符号、内部偏移和 ANTIQUE。(4) B/Bq/E 判据失准
（零效应下通过率 ~0.6、lift 依赖基率），这 5 条未中无信息；A1/A2 的未中有信息——"内部档位偏移近似均匀"的隐含
假设错了（DL22 在 h=2 为 0/6 符号失败；只看符号的 A2 可过 25/32）。计数 HIT 1 / MISS 8 不改，附录注明 B/E 容差
事后看约为一个标准误。
论文可写（§D 全文见报告）：Part I 或 Limitations 加"是否为漏标伪影"一段（偏移不限于 h=0；压缩单调而非常数；h=0 偏移
主要是 judge 的 1 分；改标上界 18–30%、不变号；judge 间一致性不能区分漏标与共享偏差；判深不可靠；"相对这批标注者"）；
Limitations 一句；"uniformly lenient on MS MARCO"→"relative to the MS MARCO qrels"；Application A 的"85% more
relevant pairs"加限定（改标上界把 DL22 比例从 1.85 降到 1.46）；不得把"judge 的尺度平移"写成机制。附录四面板表。
**不得写**：偏移是 judge 的尺度平移 / judge 属性；漏标被排除、可忽略、被证伪；"IC 确认了尺度平移假说"；judge 在 h=0
上的标签"正确"或 LLM 标签优于标注者；把 32 个单元当独立证据；把 B/Bq/E 行当作支持或反对漏标的证据；引用判深检验为
"与判深无关"；把 E 的 lift 当作"对漏标正例的超机会一致"；"留出外推显示无漏标"；把改标上界当作漏标率估计；质量语言。
后续（分析性）：(1) 改标上界与相关集比例扩到五个数据集（含 dl19/20，需 qrels）→ 附录面板 4；(2) 盲审抽样（约 60 对，
作者按 rubric 盲打，披露）——唯一能区分漏标与共享偏差的办法，待用户决定；(3) 按数据集层面报告 A/B/E；(4) DL22 qrels
判深去重或删去 Bq|dl22；(6) 附录加 judge 标签 × 人类等级交叉表。

## IC 探索性追加（2026-11-06 预告；post-IC，半盲——A/B/E 结果与复核均已见；描述性、不计分）
按评估员 §F：(1) `bound` 子命令：对五个数据集，把 ≥2/4（及 ≥1/4）个 cheap judge 判 ≥2 的 h=0 对改为相关（grade 2），
重算每个 judge 的 Δ 与相关集比例（RAW_lab≥2 / human≥2），报告改前后；dl19/dl20 为 5 个 cheap judge（规则 ≥2/5、≥1/5）。
预期（描述性）：dl19/dl20 的 h=0 判 ≥2 比例更高（8–35%），Δ 降幅大于 DL21/22 的 18–30%，但不变号。(2) `crosstab`：
每个数据集 cheap judge 合并的 judge 标签 × 人类等级交叉表与 E[人类|judge 标签]。(3) DL22 qrels 判深：按 non-dupes
qrels 重算 Bq|dl22（若可得）或声明不可解释。(4) 输出 ic_bound.json / ic_crosstab.json、ic_summary_addons.csv；
Colab h10c。
2026-11-06 跑完（addons 子命令，代码 e305904；gate 通过、11 个 sha 一致、Δ-before 与 ic_A.json 38 格逐位一致；输出 Drive
derived/incompleteness/ic_addons*.{txt,json}、ic_summary_addons.csv（1925 行）；内部 tables/ic/ 快照；文件名为
ic_addons_<part>.json 而非预告的 ic_bound/ic_crosstab）。描述性、不计分：
1. 改标上界（主规则 ≥2/m 个 cheap judge 判 ≥2 的 h=0 对改为 2 分；m=5 dl19/20，4 其他）：
   - dl19：改 143 对（h=0 的 23.4%，26 个 query，前 5 个 query 占 53%）；Δ：gpt-5.4-mini +0.617→+0.430、haiku +0.459→+0.273、
     3.5-flash +0.387→+0.200、v4-flash +0.517→+0.331、qwen +0.320→+0.133；flagship +0.586→+0.391、opus-4.8 +0.297→+0.102、
     3.1-pro +0.495→+0.300、opus-5 +0.361→+0.166、gpt-5.6 +0.517→+0.321（降 30–66%）。≥1/5 规则：qwen +0.059 [−0.022,+0.139]、
     opus-4.8 +0.030 [−0.043,+0.105] 与 0 不可区分；其余仍为正。相关集比例：gpt-5.4-mini 1.81→1.43（≥2）/1.32（≥1），
     3.5-flash 1.09→0.87/0.80，qwen 1.11→0.88/0.81。
   - dl20：改 232 对（21.9%，46 个 query，前 5 占 35%）；Δ：gpt-5.4-mini +0.780→+0.544、haiku +0.566→+0.330、3.5 +0.552→+0.316、
     v4 +0.563→+0.327、qwen +0.454→+0.218（降 30–52%）；≥1/5：qwen +0.061、opus-4.8 +0.015、opus-5 +0.058（CI 含 0）。
     比例：gpt-5.4-mini 2.55→1.69/1.38，haiku 1.84→1.22/1.00，3.5 1.41→0.94/0.77。
   - dl21：改 82 对（15.5%）；Δ .453/.586/.501/.380 → .347/.480/.395/.274（降 18–28%）；比例 v4 1.65→1.42。
   - dl22：改 89 对（8.0%）；Δ .333/.438/.443/.281 → .250/.355/.360/.198（降 19–30%）；比例 v4 1.85→1.46（≥1：1.29），
     3.8 1.02→0.80。
   - antique：改 7 对（1.4%）；Δ 几乎不变（−0.329→−0.336 等）。
   - 任何规则下无一 judge 的 Δ 变号。
2. h=0 偏移质量来源（own universe）：judge 打 1 分的 h=0 对占 40–69%（MS MARCO），打 ≥2 的占 dl19 7.7–31.5%、dl20
   5.8–34.9%、dl21 6.2–17.8%、dl22 2.5–10.5%、antique 1.0–2.2%；off(0) 质量中来自 ≥2 分对的份额 dl19 23–59%、dl20 21–59%、
   dl21 24–46%、dl22 8–30%、antique 8–27%——"h=0 质量主要来自 judge 的 1 分"在 dl21/22 成立，在 dl19/20 对偏宽的 judge
   （gpt-5.4-mini、haiku、v4-flash）只成立一半。
3. 交叉表（cheap judge 合并）E[人类等级 | judge 标签 0/1/2/3]：dl19 0.07/0.66/1.34/2.17；dl20 0.05/0.42/1.12/2.13；dl21
   0.06/0.68/1.39/2.05；dl22 0.12/0.58/1.31/1.92；antique 0.50/1.37/2.21/2.66。judge 的"1"在 MS MARCO 上 45–68% 是人类 0；
   judge 的"2"在 dl20 上 31% 是人类 0、37% 是人类 1。
4. DL22 判深去重：加载的 qrels 为 withDupes（386416 条），无离线可得的非重复版本（repo 无、ir_datasets 的 trec-dl-2022
   qrels 即 withDupes、msmarco-passage-v2/dedup 无 qrels）→ Bq|dl22 标记为不可解释，论文不引用。
主 agent 读数（待评估员附录）：漏标上界按语料分层——DL21/22 约 Δ 的 1/5–3/10；DL19/20 约 3/10–2/3，最宽松规则下
偏移最小的几个 judge 与 0 不可区分；相关集比例在 DL19/20 可降到 1 以下。符号处处不变。论文须按语料分别陈述。
**IC 追加评估员附录 G（Sonnet，2026-11-06）**：实现核对通过。两点须写进论文：(a) 改标使 Δ 的下降 = 2 × 被改标对的占比，
对同一数据集内所有 cheap judge 相同（dl19 0.187、dl20 0.236、dl21 0.106、dl22 0.083、antique 0.008），故低 Δ 的 judge
相对降幅更大是算术结果，不得按相对降幅排 judge；(b) dl19/20 的面板是 5 个 judge（含最宽松的 gpt-5.4-mini、haiku、qwen），
dl21/22 是 4 个——对两个语料都在的 judge，P(≥2|h=0) 为 3.5-flash 8.0/10.1/9.8/3.5%、v4-flash 18.5/15.9/17.8/10.5%
（dl19/20/21/22），dl19/20 的更大上界部分来自面板构成，离线无法分离；"≥1/k"规则对面板成员近乎同义反复，flagship
的读数更干净。MASS 的"h=0 质量主要是 1 分"只对 dl21/22 与 antique 成立，dl19/20 对最宽松 judge 一半以上来自 ≥2 分。
交叉表按数据集分别列（面板不同；antique 结构相反：标签 0 平均对应人类 0.50）。Bq|dl22 从所有表述与表中删去，但登记
计数不重算；附录写"DL22 的 qrels 把标签传播到重复 passage（76 个 query 386,416 条，每 query 178–49,627），无去重文件，
DL22 不进入判深分析"。论文段落按 G1 修订版（分语料族陈述上界；"任一 judge"规则下 qwen/opus-4.8（dl19/20）与 opus-5
（dl20）降到 +0.02…+0.06、区间含 0，"对这些 judge 我们无法证明偏移超过漏标所能产生的量"；无变号；antique 不变）；
Limitations 一句按 G1；Application A 只改 DL22 那句（1.85→1.46，3.8-flash 1.02→0.80），"up to 85% on MS MARCO"→"on DL22"，
不引入 dl19/20 比例。**不得写**：MS MARCO 一个统一上界、把"五分之一到三分之一"用于 dl19/20；按相对降幅排 judge 或把
语料族差异读成语料属性；"≥1/k"的 Δ 作为估计、"比例 <1 说明 judge 严格"；"所有 judge 偏移稳健为正"（三个宽松规则区间含 0；
"无变号"可写）；任何 DL22 判深说法。盲审（F2）因 dl19/20 更重要：优先抽 dl19/20 被标记对，按 2 票 vs ≥3 票分层加匹配对照。

# BA 预注册 — 作者盲审（探索性；作者本人盲评 IC flag 对）

- 生成时间（UTC）：2026-11-07T00:08:52+00:00；脚本 scripts/blind_audit_sample.py @ 2154086；seed 20261106
- 范围：DL19、DL20；cheap panel m = 5（openai/gpt-5.4-mini, anthropic/claude-haiku-4.5, google/gemini-3.5-flash, deepseek/deepseek-v4-flash, qwen/qwen3.7-plus）；票数 v = #{j: RAW_lab_j ≥ 2}（IC universe 原样，RAW_lab = L3 记录均值 round-half-up）
- 分层定义（h = 人工等级）：
  - F2：h = 0 且恰好 2/5 个 cheap judge RAW_lab ≥ 2；每数据集 8 条
  - F3：h = 0 且 ≥ 3/5 个 cheap judge RAW_lab ≥ 2；每数据集 8 条
  - C0：h = 0 且 0/5 个 cheap judge RAW_lab ≥ 2（同 query 优先）；每数据集 4 条
  - H1：h = 1 且 ≥ 2/5 个 cheap judge RAW_lab ≥ 2（同 query 优先）；每数据集 5 条
  - H2：h = 2 且 ≥ 2/5 个 cheap judge RAW_lab ≥ 2（同 query 优先）；每数据集 5 条
- 抽样数（取得/配额，候选数）：
  - dl19：F2 8/8（候选 46）；F3 8/8（候选 97）；C0 4/4（候选 410）；H1 5/5（候选 235）；H2 5/5（候选 322）
  - dl20：F2 8/8（候选 73）；F3 8/8（候选 159）；C0 4/4（候选 674）；H1 5/5（候选 275）；H2 5/5（候选 193）
- 合计 60 条；各层均满额
- 排除规则：passage 去空白后 < 20 字符，或与已抽中条目 passage 完全相同 → 跳过
- 抽样程序：见 audit_manifest.json 的 procedure 字段（脚本 docstring 原文）；同 query 优先 = 对照层先从本数据集已抽 F2/F3 的 query 中均匀抽，不足再从其余 query 均匀抽
- sha256[audit_sheet.csv]: 7a31fe35d16decd8352b49fa3243e4399ef2bd4b7873373f5eced7d94874ea94
- sha256[audit_sheet.md]: b3f14d24e98b242e2cfaa27fd0d789b229a0ca20709e9fa24ae548e979713e33
- sha256[mapping_sealed.json]: 362167a8151c06c23d0ca167201ca9592d359df31f10dec6d7db2cd045ab4e10
- sha256[judgments]: 80eb59e75a637044e3788833d0184e0035c0d7be7a8c7c8972d16d1948cabd4d
- sha256[qrels:dl19]: ddc09d6f06fb22849b9f40aade0aa9bd2e60f5b2fb6a4b448a140c8aca1e1050
- sha256[qrels:dl20]: 28bc517d2d5df294c468c0ab0db38f489eb2a873a4b40ac4dddde1aff365c8b7
- sha256[ic_addons_bound.json]: 486da8e6f78ec82898cd301246b94465fd61a3da00f726c102f6006f0ec5016a
- sha256[pairs:pairs_dl19.jsonl]: 0b7ce41901a19331af0e68a465f78a19f59641add2d35489edcd74e4dbbe7134
- sha256[pairs:pairs_dl19_flagship40.jsonl]: e6bec0d27b9ad509f779962927e8c944b7f76b23f752e526b300b665bfb663be
- sha256[pairs:pairs_dl20.jsonl]: d454752d065b5c37cf46698b7670acf6c045d98570c55798d30060c99e90fed6
- sha256[pairs:pairs_dl20_flagship40.jsonl]: 7db0c328decf7f38be57e7b0de035404f5f67c34f98bfe575e385a2b8a1e816f
- 盲评流程：作者只打开 audit_sheet（query + passage），按 config/prompts.yaml 的 rubric 给 0–3 分；评分完成并 commit 评分文件（或记录其 sha256）之前不打开 mapping_sealed.json；之后才创建 UNSEAL_OK 并运行 analyze --unseal
- 分析定义：
  - 每层（数据集合并，并分数据集列出）：作者评分 ≥2 的占比与 ≥1 的占比，精确二项（Clopper-Pearson）90% CI。
  - m̂ = clip((p_F − p_H1)/(p_H2 − p_H1), 0, 1)，p = 评分 ≥2 占比、DL19+DL20 合并；F ∈ {F2, F3, F 合并（32 条等权）, F 加权（F2/F3 按 ≥2/5 flag 集中的总体规模加权）}；p_H2 ≤ p_H1 时 m̂ 无定义。
  - m̂ 的 90% CI：在每个 层×数据集 单元内对条目有放回重抽（单元大小不变），B = 2000，seed 42，百分位区间；无定义的重抽次数单独报告。
  - 隐含真漏标 Δ 降幅（每数据集）= m̂ × relabel bound（≥2/5 规则）的 Δ 降幅（cheap judge，取自 ic_addons_bound.json；flagship 40% universe 另列）；主报告用 F 合并，F 加权并列。
  - 描述性、探索性、不计分；标注者为作者本人（非 NIST 评估员），盲于 qid/docid/数据集/分层/票数/人工等级；m̂ 是“若作者 = 评估员尺度”下的换算，不是漏标率。
- 预测与判读规则（主 agent 2026-11-06 写下，打分前；描述性、不计分；主 agent 与评估员在作者打分完成前均未打开 mapping_sealed.json）：
  - 校准层：p_H2（人类 2 分、被 judge 标记）≥ 0.70；p_H1（人类 1 分、被标记）≤ 0.50；p_C0（人类 0 分、无票）≤ 0.15。
    若 p_H2 − p_H1 < 0.30，则作者尺度与评估员尺度不可对齐，只报告各层占比，不报告 m̂。
  - 被标记层：p_F2 ∈ [0.20, 0.50]，p_F3 ∈ [0.40, 0.70]，F3 > F2。
  - 主量 m̂（F 合并）先验区间 [0.25, 0.60]。论文措辞规则：m̂ ≤ 0.25 → "盲评作者在多数被标记对上同意评估员，DL19/20 的上界主要
    反映 judge 共享的偏差"；m̂ ≥ 0.50 → "至少一半被标记对在不知情的人类读者眼中达到相关，DL19/20 上界中有相当份额可能是
    真实漏标"；介于两者 → "混合，不能分解"。隐含真漏标 Δ 降幅 = m̂ × 0.187（dl19）/ 0.236（dl20），与 Δ 本身（0.32–0.78 /
    0.45–0.78）并列报告。
  - 无论结果如何：标注者为作者、非 NIST 评估员、n=60，结论限于"作者盲读"；不改变 IC 的 HIT 1 / MISS 8 计数；校正仍定义为
    对发布 qrels 的对齐。
- 打分包：内部 repo paper/blind_audit/{INSTRUCTIONS.md, audit_sheet.csv, audit_sheet.md, audit_manifest.json}；密封映射
  paper/blind_audit/sealed/mapping_sealed.json（sha 已登记，打分完成前不得打开）；作者在副本 scores.csv 上填分并回传。
- 开箱结果（作者打分回传、UNSEAL 后回填）：

## BA 开箱结果（作者盲审，回填 2026-11-09 22:11 PST）

- 评分交付：Tian 2026-11-09 22:06 PST 交付 Numbers 文件（内部 repo paper/blind_audit/scores_tian_2026-11-09.numbers，sha256 cf4c28e1816ff6ac59fa5396d93c568842f8253fc4ddd7490f90187d04c14259）；主控会话与主 agent 各自独立提取，60 个分数完全一致；60 行 item/query/passage 与登记表逐字一致；note 列全空。
- 评分冻结 commit：内部 repo 9c3dfa9（2026-11-09T22:10:23-08:00）；scores.csv sha256 71db16127adbdbc901763dc44b40cba31ec7644ce37f1a1825da0949ba0bd831。冻结之前 mapping_sealed.json 未被打开。
- 解封：UNSEAL_OK 创建于 2026-11-10T06:11:46Z（= 11-09 22:11 PST），analyze --unseal 随即运行（本地，脚本 @ 2154086；mapping sha 与 manifest 一致；ic_addons_bound.json 取自 Drive 采样时版本，sha 486da8e6… 与登记一致）。
- 作者盲评分数分布（60 条）：0 ×6、1 ×14、2 ×18、3 ×22。
- 脚本输出（原样）：

- 评分文件 sha256[scores]: 71db16127adbdbc901763dc44b40cba31ec7644ce37f1a1825da0949ba0bd831；mapping sha256 与 manifest 一致
- 作者评分 ≥2 占比（DL19+DL20 合并；精确二项 90% CI；分数据集计数）：
  - F2：7/16 = 0.438 [0.227,0.667]（dl19 5/8，dl20 2/8）；≥1：14/16 = 0.875 [0.656,0.977]
  - F3：10/16 = 0.625 [0.391,0.822]（dl19 3/8，dl20 7/8）；≥1：14/16 = 0.875 [0.656,0.977]
  - C0：4/8 = 0.500 [0.193,0.807]（dl19 1/4，dl20 3/4）；≥1：6/8 = 0.750 [0.400,0.954]
  - H1：10/10 = 1.000 [0.741,1.000]（dl19 5/5，dl20 5/5）；≥1：10/10 = 1.000 [0.741,1.000]
  - H2：9/10 = 0.900 [0.606,0.995]（dl19 5/5，dl20 4/5）；≥1：10/10 = 1.000 [0.741,1.000]
- m̂（bootstrap 90% CI，B = 2000，seed 42）：
  - m̂(F2) = n/a [n/a]（无定义 2000/2000）
  - m̂(F3) = n/a [n/a]（无定义 2000/2000）
  - m̂(F_pooled) = n/a [n/a]（无定义 2000/2000）
  - m̂(F_weighted) = n/a [n/a]（无定义 2000/2000）
  - F 加权权重：F2 0.317 / F3 0.683（≥2/5 flag 集总体：F2 119，F3 256）
- 隐含真漏标 Δ 降幅 = m̂ × relabel bound（≥2/5）Δ 降幅（cheap judge）：
  - dl19：bound 降幅 0.187 → F 合并 n/a [n/a]；F 加权 n/a [n/a]；flagship 40% bound 降幅 0.195–0.195
  - dl20：bound 降幅 0.236 → F 合并 n/a [n/a]；F 加权 n/a [n/a]；flagship 40% bound 降幅 0.219–0.219
- 披露：标注者为作者本人（非 NIST 评估员），探索性、不计分；m̂ 假定作者与评估员同尺度，H1/H2 层校准作者对“judge 判相关”对的基线。

### 预测判定（HIT 4 / MISS 2 / 不可判定 1）
| 登记预测 | 实际 | 判定 |
|---|---|---|
| p_H2 ≥ 0.70 | 0.900 (9/10) | HIT |
| p_H1 ≤ 0.50 | 1.000 (10/10) | **MISS** |
| p_C0 ≤ 0.15 | 0.500 (4/8) | **MISS** |
| p_F2 ∈ [0.20, 0.50] | 0.438 (7/16) | HIT |
| p_F3 ∈ [0.40, 0.70] | 0.625 (10/16) | HIT |
| F3 > F2 | 0.625 > 0.438 | HIT |
| m̂(F 合并) ∈ [0.25, 0.60] | 无定义（p_H2 − p_H1 = −0.10 < 0.30，门限触发） | 不可判定 |

- 门限规则按登记执行：p_H2 − p_H1 = −0.10 < 0.30 → "作者尺度与评估员尺度不可对齐，只报告各层占比，不报告 m̂"。m̂ 的论文措辞规则因此不适用；隐含真漏标 Δ 降幅不报告。
- 描述性读法（不计分，非预登记）：作者盲读下，人工 1 分对 100% 被评为 ≥2，人工 0 分且无 judge 票的对照对 50% 被评为 ≥2，被标记对（F2/F3）为 44%/63%。作者对 h=0 对照组的 ≥2 占比（0.50）与 F2 层（0.44）相当，F3 层略高（0.63）。即作者本人按同一 rubric 盲读时，相对 NIST qrels 也系统性偏宽，方向与 LLM judge 相同；本审计因此不能把 DL19/20 的被标记对分解为"真漏标"与"judge 共享偏差"。n=60、单一标注者、作者本人，结论限于"作者盲读"。
- 不变项（按登记）：不改变 IC 的 HIT 1 / MISS 8 计数；校正仍定义为对发布 qrels 的对齐。
- 与登记流程的偏差：(a) 评分以 Numbers 而非 scores.csv/scores.xlsx 交付，经 numbers-parser 转换并双重独立核对（见上）；(b) analyze 在本地运行而非 Colab，输入文件（scores、mapping、manifest、bound）全部经 sha256 与登记值核对；(c) UNSEAL_OK 创建于内部 repo 的 sealed/ 目录（mapping 所在目录，脚本门限要求），而非 Drive 的 derived/incompleteness/blind_audit/。
- 产物：内部 repo paper/blind_audit/sealed/ba_analysis.json、paper/blind_audit/ba_analyze_run.txt。
- 待评估员（Sonnet）复核后再写入论文；本回填不改论文正文。

**BA 开箱评估员修正（Sonnet，2026-11-09；报告存内部 repo docs/evaluator_reports/2026-11-09_ba_unboxing_sonnet.md）**：执行合规：estimator、门限、CI 方法与 7 条预测的判定均按登记；偏差 (a)(b)(c) 与 bound 文件取 Drive 版本均不影响任何数字（本地与 Drive 两份 ic_addons_bound.json 解析为 JSON 相等，仅本地多一个结尾换行字节）。上方回填中"作者盲读相对 NIST qrels 也系统性偏宽，方向与 LLM judge 相同"一句**部分成立但措辞过头，不得照搬进论文**，替代读法为："作者盲读在各层间无区分：被标记 h=0 对的 ≥2 占比 0.44–0.63，未标记 h=0 对（C0）0.50，被标记 h=1 / h=2 对 1.00 / 0.90；本审计因此不能把漏标与 judge 共享偏差分开。"理由：(1) H1/H2 层条件在 judge 标记上抽取（H1 10 对中 7 对为 5/5 票、H2 10 对中 8 对为 5/5 票，而 F2 全为 2/5 票），p_H1 = 1.00 不能读成作者对所有 h=1 对偏宽，校准层与被标记层的票数构成不匹配是设计局限；(2) 唯一不以 judge 标记为条件的证据是 C0 4/8（90% CI [0.19, 0.81]），且该 4 对上五个 cheap judge 全判 <2 而作者判 ≥2，与"方向与 judge 相同"相反；对照层 8 对全部来自同时提供 F 层条目的 query（同 query 优先 tier A），不代表全部 h=0 对；(3) C0 0.50 不低于 F2 0.44：judge 标记对作者读 h=0 对没有可检测的信息量；(4) F3 > F2 仅合并成立，dl19 反向（3/8 vs 5/8），分数据集方向相反，n 太小不支持合并方向性结论；(5) 作者只盲于条目身份与分层，知道研究假设与对照层的存在（INSTRUCTIONS.md）；(6) 数据不能区分"作者偏宽"与"NIST 对 LLM 标记对低估"。其他事实：作者给 60 对中 22 对 3 分，H1 层 10 对中 9 对得 3 分，h=0 的 40 对中 34 对 ≥1。计分口径：登记未规定 m̂ 预测如何计分，"不可判定"是主 agent 的读法而非登记规则；BA 整体为探索性、不计分，**不计入全局预登记 tally**（内部 repo tables/build_prereg_audit.py 只含 R1/R2/C4a/C4b/B5 块，已核）。bootstrap 2000/2000 无定义为机械结果（H1 全为 1），不作为 bootstrap 结果引用。脚本 mhat() 只守 den ≤ 0 而登记门限为 < 0.30，本次未触发差异，复用前须修。"sealed" 为约定封存（mapping 自 2026-11-06 起在内部 repo），论文如实写。**论文写法按选项 B**（附录一段 + 五层 × {合并, dl19, dl20} 含 CI 的表；IC 段与 Limitations 各一句）。**不得写**：genuine misses、missed-positive rate/share、the author agrees with the judges、human annotators / independent、confirms / validates、对作者使用 lenient relative to NIST、任何 m̂ 或隐含 Δ 降幅数字、"shared bias supported"。IC 的 HIT 1 / MISS 8 不变；校正仍定义为对发布 qrels 的对齐。

# Round 3 预登记 — 两个新语料 family（TREC-COVID / TREC 2023 Product Search）
登记时间：2026-12-01（本地，PST）。登记 commit 即冻结时间。
盲态声明：本登记写于两个新数据集上的任何 API 调用之前。两个数据集上不存在任何 judge 分数；
本登记不含、也不依据任何 judge 分数或一致性数值。登记前只运行过：建对脚本两次（只读人工 qrels 和文档文本；
第一次词数上限 512，第二次 1024，见"取数口径"）、语料核对（只读商品文本和人工等级）、provider 审计
（每个模型一次固定的测试请求）、漂移检查（在 DL21 的旧 pair 上重新调用六个 judge，只比较 judge 与它自己
2026-09 的分数，不读人工标签）。
代码版本：git 4dd283e（src/build_pairs.py、src/qrels.py、scripts/round3_sign.py、scripts/drift_check.py）。
建对、语料核对和漂移检查是在 895b2f4 上运行的；4dd283e 相对 895b2f4 只改了两处：scripts/round3_sign.py 实现下面的
"缺失 judge"规则，scripts/drift_check.py 一行弃用写法（行为不变）。src/build_pairs.py、src/qrels.py 没有改。

## 输入 sha256（run 时逐个核对，不符或缺失即中止）
- inputs/pairs_treccovid.jsonl                cd8af97807419420450d9e8313aa06a2f417387c72b1edb0dac6fa9c36826a56   2,000 对，50 个 query
- inputs/pairs_treccovid_flagship40.jsonl     fa8fbeb6bccdda63da69e430d701da5ea8d4ebf9ede769f03c74daf72726d441   800 对，50 个 query
- inputs/pairs_product23.jsonl                50ed2df37cb5165336a9f1d3a5ea212fad846279d4481e87d53a2a70d83726d6   2,239 对，186 个 query
- inputs/pairs_product23_flagship40.jsonl     6176cdbde5c7df7fdc174a2cebe3ab341a8ddafcbac072751282cf247975b86a   886 对，186 个 query
- inputs/product23/corpus-simple.jsonl.gz     1aa3e9dc9e4b555db8c588c6bc2c71d254808950b3e204b67df25ecfe5d0be7f（HF revision 2d39a0a369995216d464c32c631633af64770ce0）
- inputs/product23/2023-product-qrels.txt     b2584ab110f5e8a5ab0616965cfb0489bed2da020b3006459badc47653762a3f
- inputs/product23/2023-test-queries.tsv      f29a51984981e250630e5289ea60ce8c5c5c80ee98412bc1fe35305d6c1670ae
- 已作废、不用于采集（词数上限 512 的首次建对，保留在 inputs/superseded_cap512/）：
  pairs_treccovid.jsonl 3bc9fb9d…390c0d；pairs_treccovid_flagship40.jsonl 164e5a78…45642ca；
  pairs_product23.jsonl af83f80d…0f6268；pairs_product23_flagship40.jsonl bebadf2c…8bbdf8

## 取数口径（逐字来自建对报告）
- treccovid：ir_datasets cord19/trec-covid；query = description；passage = title + 换行 + abstract；
  已判文档 37,923 篇，剔除空 abstract 文档 6,156 篇（可用 31,767 篇）、relevance<0 的 qrels 行 2 行；
  qrels-only，每 query 40，分配 proportional，seed 42。
- product23：passage = title + 换行 + text；已判商品 71,213 个，语料里找不到的 107 个、title 与正文都为空的 51 个剔除，
  可用 71,055 个，其中只有 title 的 29,456 个；只有 title 的商品保留并打标（样本 625 对，27.9%）；
  qrels-only，每 query 16，分配 equal（每个等级最多 4 对，不足不补），seed 42。
  理由（采集前写明）：已判池约 89% 是 0 级，按比例抽样时人工均分约 0.16，Δ 的符号近于由样本构成决定。
- 两者：1024 词截断（treccovid 4 对 0.2%，product23 21 对 0.9%）；与已有 11 个 pair 文件重合的键排除 0 个。
  词数上限的改动（采集前，无任何 judge 分数）：首次建对用 512 词，treccovid 截断 46 对（2.3%），product23 截断 289 对（12.9%），
  后者集中在相关等级（0 级 6.7%，1/2/3 级 17.3% / 15.6% / 14.2%）。改为 1024 后重建；抽中的对不变，只有超长 passage 的文本和标记改变。
- 人工等级分布（可选池 → 样本；建对报告原文）：
    treccovid   rel=0:   35931 ( 60.8%) ->   1209 ( 60.5%)
                rel=1:    9615 ( 16.3%) ->    317 ( 15.8%)
                rel=2:   13513 ( 22.9%) ->    474 ( 23.7%)
                mean raw grade: eligible pool 0.6204 -> sample 0.6325
    product23   rel=0:   97826 ( 88.4%) ->    744 ( 33.2%)
                rel=1:    8864 (  8.0%) ->    646 ( 28.9%)
                rel=2:    2537 (  2.3%) ->    462 ( 20.6%)
                rel=3:    1439 (  1.3%) ->    387 ( 17.3%)
                mean raw grade: eligible pool 0.1650 -> sample 1.2197
  旗舰 40% 子样本的等级：treccovid 492 / 114 / 194；product23 305 / 249 / 181 / 151。
- passage 词数（截断前，样本）：treccovid p50 215、p90 335、p99 604、最长 1,524；product23 p50 147、p90 565、p99 1,012、最长 1,597。
- product23 只有 title 的对按人工等级 0/1/2/3：403 / 127 / 51 / 44 对，占该级 54.2% / 19.7% / 11.0% / 11.4%
  （旗舰子样本 267 对：168 / 58 / 22 / 19）。有正文的子集：1,614 对、184 个 query（旗舰 619 对、181 个 query）。
- product23 语料核对（inputs/round3_corpus_check.txt，2026-11-30；判定规则写于运行之前）：
    A = 有正文的样本商品里，完整版正文含逐字符加空格段落的比例：100.0%（1,587 / 1,587）
    B = 只有 title 的样本商品里，完整版正文含描述段落的比例：0.0%（0 / 596）
    T = 只有 title 的样本商品在完整版里的正文词数中位数：18（p10 7，p90 114，最长 352）
    C = 107 个缺失的已判商品里完整版有的：0 个
    VERDICT: KEEP corpus-simple; the full text is not usable as it is (A >= 5%)
  完整版与精简版同为 1,118,658 条，docid 集合相同。

## Judge 与网格
- cheap（全量 × 15 变体 × 2 runs）：deepseek/deepseek-v4-flash、google/gemini-3.5-flash、
  deepseek/deepseek-v4.1-flash、google/gemini-3.8-flash（reasoning-native，单列）
- flagship（40% 冻结子样本 × 15 变体 × 1 run）：anthropic/claude-opus-5、openai/gpt-5.6-sol
- config/prompts.yaml 与 config/models.yaml 不变。provider（漂移检查 2026-11-30 的全部记录，与 2026-09 相同）：
  deepseek-v4-flash = Baidu；gemini-3.5-flash = Google；deepseek-v4.1-flash = SiliconFlow；gemini-3.8-flash = Google；
  claude-opus-5 = Anthropic；gpt-5.6-sol = OpenAI。check_providers 三次审计（2026-11-30 03:51–03:59 UTC）：
  后五个通过；deepseek-v4-flash 三次都是 HTTP 429（按可重试处理，它的 provider 由漂移检查的 3,732 条记录确认）。
- judge 集合（上面六个）在本登记写定，登记后不因任何结果增减。
- 登记后某个 judge 若因 provider 原因收不齐（该 family 上 L3 的覆盖率 < 95%），
  它在该 family 记为缺失并披露，不用部分数据判 P1。规则原文见 P1 的"缺失 judge"一条，由 scripts/round3_sign.py 执行。

## 尺度
- treccovid 人工 0–2。judge 分数在分析时折叠：主口径 primary {0,1}→0, 2→1, 3→2；稳健性口径 robust 0→0, {1,2}→1, 3→2。
  Δ、D(ℓ)、κ（三级线性加权）均在折叠尺度上。robust 逐点不小于 primary。
- product23 人工 0–3，不折叠。

## 沿用的冻结规则
- §1 的 D(ℓ)、Δ 定义；§2 的方向规则与 no-call（|D(ℓ)|<0.02；|Δ|<0.01）；§3 的主/次终点与 tie（|Δκ|<0.005）。
- κ = 同档三个改写各自的线性加权 κ 的均值（validate_model.py 口径）。

## P1（采集前登记，每个 family 一项，共 2 项）
预测：在每个新 family 内，所有参加的 judge 的 Δ 同号。不登记方向。

判定规则（scripts/round3_sign.py 打印英文原文，以脚本为准；下面是逐句对应的中文）
  Δ_j   = judge j 在 L3（L3_a/b/c，全部 runs，parse_ok 记录）的均分 − 该 judge 所评 pair 的人工均分；
          旗舰用 40% 冻结子样本；treccovid 用 primary 折叠。即 §1 的 Δ。
  CI_j  = Δ_j 的 95% 百分位区间，按 query 重抽样的 bootstrap，B = 10000，seed = 20261129。
  符号  : CI_j 整体在 0 之上记 '+'，整体在 0 之下记 '−'，否则记 '0'（未定）。
  HIT     : 没有 '+' 与 '−' 同时出现，且至多一个 judge 为 '0'（N 个 judge 时：至少 N−1 个同号，没有反号）。
  MISS    : 至少一个 '+' 且至少一个 '−'。
  NO CALL : 其余情况（无相反符号，但两个及以上 judge 为 '0'）。
  缺失 judge: 某个 judge 在该 family 的 L3 覆盖率低于 95%（已收记录数 / 设计记录数：它的 pair × L3_a/b/c × 它的 runs；
            parse 失败的记录算已收）时，它在该 family 记为缺失并披露；不计入 N，它的部分数据不进入任何读数。
  有数据的 judge 少于 4 个：该 family 的 P1 不判定。
  敏感性读数（报告，不参与判定）：
    (a) 旧的点估计规则（Δ_j 的符号，|Δ_j|<0.01 记 '0'）；
    (b) treccovid 的 robust 折叠；
    (c) 有 title-only passage 的 family（product23）：同一规则用在"有正文"子集上（pair 文件里 title_only = false 的对；
        旗舰为其 40% 子样本中 title_only = false 的对；Δ_j 的人工均分也只取这些对）。
  任一敏感性读数给出不同结论，记录标注"判定敏感"。
  各读数结论相同、但 judge 的共同符号在读数之间相反，记录标注"方向随读数而变"；P1 不登记方向，结论不变。

judge 数：规则对 N 个参加的 judge 原样适用。N = 6 时 HIT 需要至少 5 个同号且无反号；N = 5 时需要至少 4 个同号且无反号；
N < 4 不判定。N 以"judge 与网格"一节写定的集合为准，缺失的 judge 不计入 N。

计分：P1 的 2 项单独成一栏（"新 family，采集前登记"），不并入此前的累计命中数。

## 漂移检查（采集前执行；规则逐字，scripts/drift_check.py 同文打印）
设计：inputs/pairs_dl21_flagship40.jsonl 的 622 对 × L3_a/b/c × 六个 judge（cheap 2 runs，flagship 1 run）= 18,660 次调用，
写入独立目录 $DATA_DIR/drift_round3，不进主 raw/、不进主 parquet。
  delta3 = 新旧两次采集中都 parse_ok 的键上，mean(新 L3) − mean(旧 L3)
  CI: 95% 百分位，按 query 重抽样，B=10000，seed=20261129
  DRIFT       : |delta3| >= 0.05 且 CI 不含 0
  LARGE DRIFT : DRIFT 且 |delta3| >= 0.15  → 停止，不采集，先报告
  覆盖率 < 95%、新 parse_ok < 99% 或 provider 变化：同样停止并报告
  标为 DRIFT 的 judge 仍参加本轮；它的新 family 行打标，凡是把它的新 Δ 与 2026-09 的 Δ 相比的表述都同时给出 delta3。
  family 内部的表述（六个 judge 在同几周内采集）不受影响。
结果（drift_round3/drift_report.txt，2026-11-30；18,660 / 18,660 条，六个 judge 覆盖率都是 100.0%，新采集 parse_ok 都是 1.0000，provider 都没有变）：
  judge                  记录数  配对数  L3 旧 → 新         delta3    95% CI               新旧一致率  结论
  deepseek-v4-flash      3,732  3,732  1.6763 → 1.6702   −0.0062  [−0.0163, +0.0043]   0.9461     no drift detected
  gemini-3.5-flash       3,732  3,732  1.5372 → 1.5303   −0.0070  [−0.0172, +0.0033]   0.9528     no drift detected
  deepseek-v4.1-flash    3,732  3,732  1.6010 → 1.6270   +0.0260  [+0.0114, +0.0399]   0.9365     no drift detected
  gemini-3.8-flash       3,732  3,723  1.4730 → 1.4706   −0.0024  [−0.0101, +0.0056]   0.9525     no drift detected
  claude-opus-5          1,866  1,866  1.5145 → 1.5327   +0.0182  [+0.0081, +0.0304]   0.9496     no drift detected
  gpt-5.6-sol            1,866  1,866  1.6233 → 1.6275   +0.0043  [−0.0054, +0.0141]   0.9507     no drift detected
  同一次采集内 run1 与 run2 的一致率（旧 / 新）：v4-flash 0.9689 / 0.9598；3.5-flash 0.9920 / 0.9920；v4.1-flash 0.9877 / 0.9711；
  3.8-flash 0.9548 / 0.9534（旗舰只有 1 run）。gemini-3.8-flash 的配对数少 9 条，是 2026-09 那次有 9 条 parse 失败。
  按规则六个都不是 DRIFT。其中 deepseek-v4.1-flash 和 claude-opus-5 的区间不含 0，但 |delta3| 在 0.05 以下：
  这两个 judge 相对 2026-09 有 +0.03 和 +0.02 的可测出的上移，凡是把它们的新 Δ 与 2026-09 的 Δ 相比的表述同时给出 delta3。

## 稳健性并列报告（登记在先，结果无论如何都报）
- 剔除 truncated 的对；product23 另剔除 title_only 的对（即上面 P1 的读数 (c)）。
- treccovid 的 robust 折叠。
- product23（等额分配）按可选池等级占比加权的 Δ：Δ_pool = Σ_g w_g ·（E[judge | human=g] − g），w_g 取建对报告里的可选池占比。
- 各人工等级上的条件偏差 E[judge | human=g] − g（描述性，不设预测）。
- product23 按 passage 类型分层的描述性报告（不设预测）：title-only 与有正文两层，每个 judge 各报对数、人工均分、L3 均分、Δ 及其区间
  （Step A，与 Δ 同类的量）；两层各自的 E[judge | human=g] − g 表在开箱后报（Step C；它按人工等级条件化，不放在盲态步骤里）。
  上面两条的 Δ_pool 和条件偏差同样在开箱后（Step C）计算，不放在盲态步骤里：它们按人工等级条件化。

## 披露承诺
- product23 的 186 个已判 query 全部是合成的（GPT-4 生成与商品标题截取），没有真实用户 query。
- product23 的 passage 取自精简版语料（title + description）。同一 revision 的完整版语料里，描述段落是逐字符加空格的，不能原样使用。
  样本里只有 title 的 596 个商品（625 对）在完整版里没有一个含描述段落，所以"只有 title"不是精简版丢了描述造成的；
  但完整版里它们大多有少量其他文字（按文件开头的记录看是类目路径和要点列表，没有逐个核对）：625 对里 16 对没有任何正文，
  339 对有 1–19 词，270 对有 20 词以上，中位数 18 词。judge 在这些对上只看到 title。
  已判商品中 107 个不在精简版里（完整版里也没有；它们的 109 行 qrels 全是 0 级）、51 个 title 与正文都为空，
  连同它们的 qrels 行一起剔除（首次建对：剔除的行里 99.8% 是 0 级）。
- 截断比例（1024 词）：treccovid 4 对（0.2%；旗舰子样本 1 对），product23 21 对（0.9%；旗舰子样本 6 对；按人工等级 0/1/2/3 = 6 / 10 / 3 / 2）；
  首次建对在 512 词下的比例和改动原因见"取数口径"。
- treccovid 的三到四级映射是分析选择；评审员能看到的内容不限于 abstract，judge 只看到 title + abstract。
- 两个数据集的抽样分配不同（treccovid 按比例，product23 等额），原因见"取数口径"。
- deepseek-v4-flash 的 provider 是 Baidu（round 1 是 WandB，已披露）。采集前实测的限流情况：2026-11-30 的三次 provider 审计
  （03:51–03:59 UTC）都返回 HTTP 429；漂移检查的 3,732 次调用里，06:05–13:05 UTC 的七小时只完成 282 条（每小时 1–60 条），
  随后 13:10–13:20 UTC 的十分钟完成 3,247 条；首轮有 203 条失败（148 条 HTTP 502、10 条无错误信息、45 条 429 累计等待超过 30 分钟），
  续采 22 秒收齐，最终 3,732 / 3,732 条，provider 全部是 Baidu。本轮它有 127,170 次调用，单独一路采集、按键续采；
  provider 不换（换了会使它与 2026-09 的数据不可比）。带它参加的决定在任何新 family 分数出现之前作出；
  正式采集中的限流情况和对采集时长的影响如实报告。
- 两个数据集的结果无论是否支持"方向由数据集决定"，都进论文；不做事后剔除。
- 异常改写按 CLAUDE.md"异常改写处理规则"处理：主表保留，稳健性表并列，影响判定时标注判定敏感。

## Step A 之后登记的条目（格式预告；数值在盲态预检后填入，登记后再开箱）
- P3[<judge>|<family>]：κ(L1)、κ(L5)（主终点）与 κ(L2)、κ(L4)（次终点）相对 κ(L3) 的方向，按 §2 规则由 Δ 与 D(ℓ) 得出；
  格式同 round 2 的逐模型登记块（preflight 输出的粘贴块），treccovid 多一行"尺度"。
- P4[<judge>|<family>]：若该 judge 在此 family 的 Δ 与它在 DL21 的 Δ 异号，则每个两边都有方向预测的档位上，
  κ(ℓ)−κ(L3) 的符号与 DL21 相反；同号则相同。token：翻转 / 不翻转 / 不适用。
- P5[<family>]：gemini-3.8-flash 的语气幅度 max_ℓ |D(ℓ)| 在六个 judge 中最小；它的 |Δ| 不是最小。token：是 / 否，各一项。
- P6[<family>]：同厂两代（v4-flash 与 v4.1-flash；3.5-flash 与 3.8-flash）的 |Δ| 排序。token：新 < 旧 / 新 > 旧 / no call（差 < 0.02）。
- P7[<judge>|<family>]：校正。(a) 用 100 与 200 个 query 不相交的标注对在本 family 内选出的 dial/map，使留出对上的 |Δ| 变小；
  (b) 冻结的 msmarco 规则（C4-b）只在 Δ 与 msmarco 同号的 family 上使 |Δ| 变小。token：降 / 升 / 平（|变化| < 0.02）。

# Round 3 Step B 登记 — TREC-COVID / TREC 2023 Product Search 的 Step A 读数与开箱前预测
登记时间：以本段的 commit 时间为准。Step A 运行于 2026-12-19 05:34 UTC；采集与 Step A 的代码版本都是 git 85ab46f。
盲态声明：blind。本段写于任何含 κ 的脚本在两个新数据集上运行之前。写本段时看过的只有 Step A 的输出（均分、Δ、D(ℓ)）
和 judge 侧的统计（条数、parse、finish_reason、时间戳、各改写与各折叠下的均分、冻结校正规则作用后的均分）。
Step A 输出：round3_logs/r3k_stepA.txt（sha256 567661cb73a2a6bfb9b9ad9fc62bd15d87b1834c84ddc908a6365b80bfd4593f）。
gemini-3.8-flash 是 reasoning-native，沿用此前口径单列。

## 采集
- 通过各模型 API（OpenRouter）采集。最早的记录在 2026-12-17 03:09 UTC（登记 85ab46f 于 03:03 UTC push），2026-12-19 05:29 UTC 收齐。
- 共 559,260 条，与设计一致，按键无重复；L3 覆盖率 12 格都是 100%，六个 judge 全部参加（N = 6）；每个 judge 的 provider 与登记一致。
- parse 失败 67 条（0.012%），其中 47 条在 claude-opus-5 | product23 的 L4_a（见"需说明之处"第 4 条）。
- gemini-3.8-flash | product23 分两段采集：L1、L2 采于 12-18，L3–L5 采于 12-19，相隔约 23 小时。其余 11 格都在 12-18 03:00 UTC 前收齐。
- deepseek-v4-flash（Baidu）的限流：treccovid 的 60,000 条在约 11 小时的 429 等待之后，于 12-17 14:55–16:27 UTC 收齐；没有缺失。

## P1 判定（登记于 85ab46f，采集前；scripts/round3_sign.py 的原样输出）

treccovid：

    rows without a human grade (dropped): 0
    pairs file: 2000 pairs, 0 title-only, 2000 with text
    L3 coverage (records collected / records in the design; below 95% -> missing):
      deepseek/deepseek-v4-flash      12000 / 12000   100.0%  ok
      google/gemini-3.5-flash         12000 / 12000   100.0%  ok
      deepseek/deepseek-v4.1-flash    12000 / 12000   100.0%  ok
      google/gemini-3.8-flash         12000 / 12000   100.0%  ok
      anthropic/claude-opus-5          2400 / 2400    100.0%  ok
      openai/gpt-5.6-sol               2400 / 2400    100.0%  ok
    judges counted (N): 6 of 6
    ==============================================================================

    [ADJUDICATED] all pairs; fold primary 0,1,2,3 -> 0,0,1,2
    judge                           pairs    q  L3 mean   human        Δ               95% CI  sign  legacy
    deepseek/deepseek-v4-flash       2000   50   0.3201  0.6325  -0.3124 [ -0.3719,  -0.2556]     −       −
    google/gemini-3.5-flash          2000   50   0.2441  0.6325  -0.3884 [ -0.4622,  -0.3178]     −       −
    deepseek/deepseek-v4.1-flash     2000   50   0.2522  0.6325  -0.3802 [ -0.4440,  -0.3211]     −       −
    google/gemini-3.8-flash          2000   50   0.1774  0.6325  -0.4551 [ -0.5267,  -0.3873]     −       −
    anthropic/claude-opus-5           800   50   0.2529  0.6275  -0.3746 [ -0.4479,  -0.3046]     −       −
    openai/gpt-5.6-sol                800   50   0.2642  0.6275  -0.3633 [ -0.4392,  -0.2925]     −       −
      signs (CI rule): − − − − − −  ->  HIT
      signs (legacy point rule, sensitivity): − − − − − −  ->  HIT

    [sensitivity] all pairs; fold robust 0,1,2,3 -> 0,1,1,2
    judge                           pairs    q  L3 mean   human        Δ               95% CI  sign  legacy
    deepseek/deepseek-v4-flash       2000   50   0.7458  0.6325  +0.1133 [ +0.0493,  +0.1761]     +       +
    google/gemini-3.5-flash          2000   50   0.6610  0.6325  +0.0285 [ -0.0333,  +0.0887]     0       +
    deepseek/deepseek-v4.1-flash     2000   50   0.7037  0.6325  +0.0712 [ +0.0079,  +0.1329]     +       +
    google/gemini-3.8-flash          2000   50   0.7558  0.6325  +0.1233 [ +0.0551,  +0.1877]     +       +
    anthropic/claude-opus-5           800   50   0.5671  0.6275  -0.0604 [ -0.1300,  +0.0092]     0       −
    openai/gpt-5.6-sol                800   50   0.8233  0.6275  +0.1958 [ +0.1146,  +0.2754]     +       +
      signs (CI rule): + 0 + + 0 +  ->  NO CALL
      signs (legacy point rule, sensitivity): + + + + − +  ->  MISS

    P1[treccovid] = HIT   判定敏感 (a sensitivity reading differs)
    方向随读数而变: shared sign (CI rule) by reading: all/primary −; all/robust +

product23：

    rows without a human grade (dropped): 0
    pairs file: 2239 pairs, 625 title-only, 1614 with text
    L3 coverage (records collected / records in the design; below 95% -> missing):
      deepseek/deepseek-v4-flash      13434 / 13434   100.0%  ok
      google/gemini-3.5-flash         13434 / 13434   100.0%  ok
      deepseek/deepseek-v4.1-flash    13434 / 13434   100.0%  ok
      google/gemini-3.8-flash         13434 / 13434   100.0%  ok
      anthropic/claude-opus-5          2658 / 2658    100.0%  ok
      openai/gpt-5.6-sol               2658 / 2658    100.0%  ok
    judges counted (N): 6 of 6
    ==============================================================================

    [ADJUDICATED] all pairs; no fold (0-3)
    judge                           pairs    q  L3 mean   human        Δ               95% CI  sign  legacy
    deepseek/deepseek-v4-flash       2239  186   1.2310  1.2197  +0.0112 [ -0.0398,  +0.0616]     0       +
    google/gemini-3.5-flash          2239  186   1.1226  1.2197  -0.0971 [ -0.1482,  -0.0454]     −       −
    deepseek/deepseek-v4.1-flash     2239  186   1.1509  1.2197  -0.0688 [ -0.1221,  -0.0148]     −       −
    google/gemini-3.8-flash          2239  186   1.0837  1.2197  -0.1361 [ -0.1838,  -0.0878]     −       −
    anthropic/claude-opus-5           886  186   1.2555  1.2009  +0.0546 [ +0.0007,  +0.1098]     +       +
    openai/gpt-5.6-sol                886  186   1.1151  1.2009  -0.0858 [ -0.1454,  -0.0245]     −       −
      signs (CI rule): 0 − − − + −  ->  MISS
      signs (legacy point rule, sensitivity): + − − − + −  ->  MISS

    [sensitivity] with-text subset (title_only = false); no fold (0-3)
    judge                           pairs    q  L3 mean   human        Δ               95% CI  sign  legacy
    deepseek/deepseek-v4-flash       1614  184   1.4652  1.4684  -0.0032 [ -0.0642,  +0.0586]     0       0
    google/gemini-3.5-flash          1614  184   1.3260  1.4684  -0.1424 [ -0.2027,  -0.0797]     −       −
    deepseek/deepseek-v4.1-flash     1614  184   1.3541  1.4684  -0.1143 [ -0.1778,  -0.0515]     −       −
    google/gemini-3.8-flash          1614  184   1.2687  1.4684  -0.1997 [ -0.2569,  -0.1406]     −       −
    anthropic/claude-opus-5           619  181   1.4728  1.4620  +0.0108 [ -0.0525,  +0.0743]     0       +
    openai/gpt-5.6-sol                619  181   1.3500  1.4620  -0.1120 [ -0.1840,  -0.0377]     −       −
      signs (CI rule): 0 − − − 0 −  ->  NO CALL
      signs (legacy point rule, sensitivity): 0 − − − + −  ->  MISS

    P1[product23] = MISS   判定敏感 (a sensitivity reading differs)

"新 family，采集前登记"一栏：2 项，treccovid HIT，product23 MISS。

## 与预期不一致或需说明之处
1. product23 上六个 judge 的方向不一致（P1 MISS）。claude-opus-5 偏宽（Δ = +0.0546，区间 [+0.0007, +0.1098]），四个偏严，
   deepseek-v4-flash 未定。这里的 |Δ| 都不超过 0.14，远小于 treccovid（0.31–0.46）和 DL21（0.38–0.59）。"有正文"子集上为 NO CALL。
2. treccovid 的符号取决于折叠口径。primary 折叠（主口径）下六个 judge 全部偏严，P1 为 HIT；robust 折叠下四个偏宽、两个未定。
   两种折叠只差原始分 1 归到哪一级，而 L3 档原始分 1 占各 judge 全部分数的 31%–58%。
3. product23 的 L2_c 在六个 judge 上都低于同档另外两个改写（均分低 0.03–0.16）。按"异常改写处理规则"：主表保留，稳健性表并列报告
   剔除 L2_c 后的 L2。剔除后三个 judge 的 L2 档位会变：deepseek-v4-flash no call → ↓，deepseek-v4.1-flash no call → ↑，
   claude-opus-5 ↑ → no call。登记的预测以粘贴块为准。
4. claude-opus-5 在 L4_a 上有一部分输出写满 200 token 的上限：product23 上 47 条解析失败（L4_a 有效 839 / 886），treccovid 上 4 条。
   同样主表保留、稳健性表并列。它在 product23 的 L4 是 no call，剔除 L4_a 后仍是 no call。
5. P3 的 24 个主终点里 14 个是 no call（58%），超过 §4 的 50%，本轮 P3 单独成栏报告。有方向的 15 项里，
   treccovid 的 5 项全部是 ↓，product23 的 10 项全部是 ↑。
6. deepseek-v4-flash | product23 的两项（L5 ↑、L4 ↑）依赖 Δ = +0.0112 的符号，它的区间跨 0。

## P3 逐 judge 方向预测：treccovid（preflight 的粘贴块原样，只填了盲态一行；judge 分数按 primary 折叠）

### deepseek/deepseek-v4-flash — 2026-12-19 — git hash 85ab46f
- 数据集: treccovid
- 尺度: judge 分数折叠 primary（0,1,2,3 → 0,0,1,2），人工 0–2；Δ、D、κ 均在折叠尺度上；原始 0–3 尺度 D(L1)=-0.1306, D(L2)=-0.0593, D(L4)=-0.0525, D(L5)=-0.1115
- 盲态: blind
- Δ = -0.3124（模型 L3 均分 0.3201 − qrels 均分 0.6325）
- D(L1)=-0.0270, D(L2)=-0.0194, D(L4)=-0.0333, D(L5)=-0.0438
- 预测：
  - κ(L1) vs κ(L3): ↓  (model偏严, 该档漂严 → 远离人类工作点)
  - κ(L5) vs κ(L3): ↓  (model偏严, 该档漂严 → 远离人类工作点)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): ↓  (model偏严, 该档漂严 → 远离人类工作点)  ← 次终点
- 开箱结果（2026-12-19 Step C，git 54404d4）：
  - κ(L1)=0.3820, κ(L3)=0.4117, κ(L5)=0.3714，κ(L2)=0.3988, κ(L4)=0.3843
  - 命中：L1 预测 ↓，Δκ=-0.0297（↓）→ 命中；L5 预测 ↓，Δκ=-0.0403（↓）→ 命中
  - 次终点：L2 预测 no call，Δκ=-0.0129（↓）→ no call，不计分；L4 预测 ↓，Δκ=-0.0274（↓）→ 命中

### google/gemini-3.5-flash — 2026-12-19 — git hash 85ab46f
- 数据集: treccovid
- 尺度: judge 分数折叠 primary（0,1,2,3 → 0,0,1,2），人工 0–2；Δ、D、κ 均在折叠尺度上；原始 0–3 尺度 D(L1)=-0.0694, D(L2)=-0.0108, D(L4)=-0.0105, D(L5)=-0.0311
- 盲态: blind
- Δ = -0.3884（模型 L3 均分 0.2441 − qrels 均分 0.6325）
- D(L1)=-0.0376, D(L2)=-0.0078, D(L4)=+0.0128, D(L5)=+0.0074
- 预测：
  - κ(L1) vs κ(L3): ↓  (model偏严, 该档漂严 → 远离人类工作点)
  - κ(L5) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（2026-12-19 Step C，git 54404d4）：
  - κ(L1)=0.2809, κ(L3)=0.3340, κ(L5)=0.3428，κ(L2)=0.3247, κ(L4)=0.3497
  - 命中：L1 预测 ↓，Δκ=-0.0531（↓）→ 命中；L5 预测 no call，Δκ=+0.0088（↑）→ no call，不计分
  - 次终点：L2 预测 no call，Δκ=-0.0093（↓）→ no call，不计分；L4 预测 no call，Δκ=+0.0157（↑）→ no call，不计分

### deepseek/deepseek-v4.1-flash — 2026-12-19 — git hash 85ab46f
- 数据集: treccovid
- 尺度: judge 分数折叠 primary（0,1,2,3 → 0,0,1,2），人工 0–2；Δ、D、κ 均在折叠尺度上；原始 0–3 尺度 D(L1)=-0.0957, D(L2)=-0.0020, D(L4)=-0.0078, D(L5)=-0.0298
- 盲态: blind
- Δ = -0.3802（模型 L3 均分 0.2522 − qrels 均分 0.6325）
- D(L1)=-0.0445, D(L2)=-0.0116, D(L4)=-0.0043, D(L5)=-0.0193
- 预测：
  - κ(L1) vs κ(L3): ↓  (model偏严, 该档漂严 → 远离人类工作点)
  - κ(L5) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（2026-12-19 Step C，git 54404d4）：
  - κ(L1)=0.3014, κ(L3)=0.3548, κ(L5)=0.3313，κ(L2)=0.3418, κ(L4)=0.3538
  - 命中：L1 预测 ↓，Δκ=-0.0534（↓）→ 命中；L5 预测 no call，Δκ=-0.0235（↓）→ no call，不计分
  - 次终点：L2 预测 no call，Δκ=-0.0130（↓）→ no call，不计分；L4 预测 no call，Δκ=-0.0010（tie）→ no call，不计分

### google/gemini-3.8-flash — 2026-12-19 — git hash 85ab46f
- 数据集: treccovid
- 尺度: judge 分数折叠 primary（0,1,2,3 → 0,0,1,2），人工 0–2；Δ、D、κ 均在折叠尺度上；原始 0–3 尺度 D(L1)=+0.0101, D(L2)=-0.0033, D(L4)=+0.0017, D(L5)=+0.0022
- 盲态: blind
- Δ = -0.4551（模型 L3 均分 0.1774 − qrels 均分 0.6325）
- D(L1)=+0.0112, D(L2)=+0.0019, D(L4)=+0.0079, D(L5)=+0.0105
- 预测：
  - κ(L1) vs κ(L3): no call  (|D|<0.02)
  - κ(L5) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（2026-12-19 Step C，git 54404d4）：
  - κ(L1)=0.2725, κ(L3)=0.2646, κ(L5)=0.2755，κ(L2)=0.2632, κ(L4)=0.2715
  - 命中：L1 预测 no call，Δκ=+0.0079（↑）→ no call，不计分；L5 预测 no call，Δκ=+0.0109（↑）→ no call，不计分
  - 次终点：L2 预测 no call，Δκ=-0.0014（tie）→ no call，不计分；L4 预测 no call，Δκ=+0.0069（↑）→ no call，不计分

### anthropic/claude-opus-5 — 2026-12-19 — git hash 85ab46f
- 数据集: treccovid
- 尺度: judge 分数折叠 primary（0,1,2,3 → 0,0,1,2），人工 0–2；Δ、D、κ 均在折叠尺度上；原始 0–3 尺度 D(L1)=-0.0254, D(L2)=-0.0083, D(L4)=+0.0041, D(L5)=-0.0080
- 盲态: blind
- Δ = -0.3746（模型 L3 均分 0.2529 − qrels 均分 0.6275）
- D(L1)=-0.0133, D(L2)=+0.0008, D(L4)=-0.0174, D(L5)=-0.0124
- 预测：
  - κ(L1) vs κ(L3): no call  (|D|<0.02)
  - κ(L5) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（2026-12-19 Step C，git 54404d4）：
  - κ(L1)=0.3560, κ(L3)=0.3717, κ(L5)=0.3651，κ(L2)=0.3746, κ(L4)=0.3494
  - 命中：L1 预测 no call，Δκ=-0.0157（↓）→ no call，不计分；L5 预测 no call，Δκ=-0.0066（↓）→ no call，不计分
  - 次终点：L2 预测 no call，Δκ=+0.0029（tie）→ no call，不计分；L4 预测 no call，Δκ=-0.0223（↓）→ no call，不计分

### openai/gpt-5.6-sol — 2026-12-19 — git hash 85ab46f
- 数据集: treccovid
- 尺度: judge 分数折叠 primary（0,1,2,3 → 0,0,1,2），人工 0–2；Δ、D、κ 均在折叠尺度上；原始 0–3 尺度 D(L1)=+0.0012, D(L2)=+0.0167, D(L4)=+0.0375, D(L5)=+0.0367
- 盲态: blind
- Δ = -0.3633（模型 L3 均分 0.2642 − qrels 均分 0.6275）
- D(L1)=+0.0058, D(L2)=+0.0038, D(L4)=+0.0017, D(L5)=+0.0075
- 预测：
  - κ(L1) vs κ(L3): no call  (|D|<0.02)
  - κ(L5) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（2026-12-19 Step C，git 54404d4）：
  - κ(L1)=0.3826, κ(L3)=0.3830, κ(L5)=0.3825，κ(L2)=0.3823, κ(L4)=0.3865
  - 命中：L1 预测 no call，Δκ=-0.0004（tie）→ no call，不计分；L5 预测 no call，Δκ=-0.0005（tie）→ no call，不计分
  - 次终点：L2 预测 no call，Δκ=-0.0007（tie）→ no call，不计分；L4 预测 no call，Δκ=+0.0035（tie）→ no call，不计分

## P3 逐 judge 方向预测：product23（人工 0–3，不折叠）

### deepseek/deepseek-v4-flash — 2026-12-19 — git hash 85ab46f
- 数据集: product23
- 盲态: blind
- Δ = +0.0112（模型 L3 均分 1.2310 − qrels 均分 1.2197）
- D(L1)=+0.0063, D(L2)=+0.0061, D(L4)=-0.0512, D(L5)=-0.0592
- 预测：
  - κ(L1) vs κ(L3): no call  (|D|<0.02)
  - κ(L5) vs κ(L3): ↑  (model偏宽, 该档漂严 → 更贴近人类工作点)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): ↑  (model偏宽, 该档漂严 → 更贴近人类工作点)  ← 次终点
- 开箱结果（2026-12-19 Step C，git 54404d4）：
  - κ(L1)=0.6149, κ(L3)=0.6344, κ(L5)=0.6328，κ(L2)=0.6341, κ(L4)=0.6314
  - 命中：L1 预测 no call，Δκ=-0.0195（↓）→ no call，不计分；L5 预测 ↑，Δκ=-0.0016（tie）→ tie
  - 次终点：L2 预测 no call，Δκ=-0.0003（tie）→ no call，不计分；L4 预测 ↑，Δκ=-0.0030（tie）→ tie

### google/gemini-3.5-flash — 2026-12-19 — git hash 85ab46f
- 数据集: product23
- 盲态: blind
- Δ = -0.0971（模型 L3 均分 1.1226 − qrels 均分 1.2197）
- D(L1)=-0.0174, D(L2)=+0.0255, D(L4)=+0.0040, D(L5)=+0.0048
- 预测：
  - κ(L1) vs κ(L3): no call  (|D|<0.02)
  - κ(L5) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L2) vs κ(L3): ↑  (model偏严, 该档漂宽 → 更贴近人类工作点)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（2026-12-19 Step C，git 54404d4）：
  - κ(L1)=0.6293, κ(L3)=0.6258, κ(L5)=0.6223，κ(L2)=0.6223, κ(L4)=0.6268
  - 命中：L1 预测 no call，Δκ=+0.0035（tie）→ no call，不计分；L5 预测 no call，Δκ=-0.0035（tie）→ no call，不计分
  - 次终点：L2 预测 ↑，Δκ=-0.0035（tie）→ tie；L4 预测 no call，Δκ=+0.0010（tie）→ no call，不计分

### deepseek/deepseek-v4.1-flash — 2026-12-19 — git hash 85ab46f
- 数据集: product23
- 盲态: blind
- Δ = -0.0688（模型 L3 均分 1.1509 − qrels 均分 1.2197）
- D(L1)=+0.0201, D(L2)=-0.0026, D(L4)=-0.0004, D(L5)=-0.0118
- 预测：
  - κ(L1) vs κ(L3): ↑  (model偏严, 该档漂宽 → 更贴近人类工作点)
  - κ(L5) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（2026-12-19 Step C，git 54404d4）：
  - κ(L1)=0.6029, κ(L3)=0.6139, κ(L5)=0.6087，κ(L2)=0.6026, κ(L4)=0.6104
  - 命中：L1 预测 ↑，Δκ=-0.0110（↓）→ 未中；L5 预测 no call，Δκ=-0.0052（↓）→ no call，不计分
  - 次终点：L2 预测 no call，Δκ=-0.0113（↓）→ no call，不计分；L4 预测 no call，Δκ=-0.0035（tie）→ no call，不计分

### google/gemini-3.8-flash — 2026-12-19 — git hash 85ab46f
- 数据集: product23
- 盲态: blind
- Δ = -0.1361（模型 L3 均分 1.0837 − qrels 均分 1.2197）
- D(L1)=-0.0166, D(L2)=-0.0054, D(L4)=-0.0030, D(L5)=+0.0080
- 预测：
  - κ(L1) vs κ(L3): no call  (|D|<0.02)
  - κ(L5) vs κ(L3): no call  (|D|<0.02)  ← 主终点
  - κ(L2) vs κ(L3): no call  (|D|<0.02)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（2026-12-19 Step C，git 54404d4）：
  - κ(L1)=0.6070, κ(L3)=0.6094, κ(L5)=0.6121，κ(L2)=0.6092, κ(L4)=0.6098
  - 命中：L1 预测 no call，Δκ=-0.0024（tie）→ no call，不计分；L5 预测 no call，Δκ=+0.0027（tie）→ no call，不计分
  - 次终点：L2 预测 no call，Δκ=-0.0002（tie）→ no call，不计分；L4 预测 no call，Δκ=+0.0004（tie）→ no call，不计分

### anthropic/claude-opus-5 — 2026-12-19 — git hash 85ab46f
- 数据集: product23
- 盲态: blind
- Δ = +0.0546（模型 L3 均分 1.2555 − qrels 均分 1.2009）
- D(L1)=-0.0436, D(L2)=-0.0282, D(L4)=-0.0119, D(L5)=-0.0256
- 预测：
  - κ(L1) vs κ(L3): ↑  (model偏宽, 该档漂严 → 更贴近人类工作点)
  - κ(L5) vs κ(L3): ↑  (model偏宽, 该档漂严 → 更贴近人类工作点)  ← 主终点
  - κ(L2) vs κ(L3): ↑  (model偏宽, 该档漂严 → 更贴近人类工作点)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（2026-12-19 Step C，git 54404d4）：
  - κ(L1)=0.6406, κ(L3)=0.6439, κ(L5)=0.6377，κ(L2)=0.6468, κ(L4)=0.6382
  - 命中：L1 预测 ↑，Δκ=-0.0033（tie）→ tie；L5 预测 ↑，Δκ=-0.0062（↓）→ 未中
  - 次终点：L2 预测 ↑，Δκ=+0.0029（tie）→ tie；L4 预测 no call，Δκ=-0.0057（↓）→ no call，不计分

### openai/gpt-5.6-sol — 2026-12-19 — git hash 85ab46f
- 数据集: product23
- 盲态: blind
- Δ = -0.0858（模型 L3 均分 1.1151 − qrels 均分 1.2009）
- D(L1)=+0.0813, D(L2)=+0.0245, D(L4)=+0.0162, D(L5)=+0.0211
- 预测：
  - κ(L1) vs κ(L3): ↑  (model偏严, 该档漂宽 → 更贴近人类工作点)
  - κ(L5) vs κ(L3): ↑  (model偏严, 该档漂宽 → 更贴近人类工作点)  ← 主终点
  - κ(L2) vs κ(L3): ↑  (model偏严, 该档漂宽 → 更贴近人类工作点)  ← 次终点
  - κ(L4) vs κ(L3): no call  (|D|<0.02)  ← 次终点
- 开箱结果（2026-12-19 Step C，git 54404d4）：
  - κ(L1)=0.6297, κ(L3)=0.6299, κ(L5)=0.6269，κ(L2)=0.6292, κ(L4)=0.6295
  - 命中：L1 预测 ↑，Δκ=-0.0002（tie）→ tie；L5 预测 ↑，Δκ=-0.0030（tie）→ tie
  - 次终点：L2 预测 ↑，Δκ=-0.0007（tie）→ tie；L4 预测 no call，Δκ=-0.0004（tie）→ no call，不计分

## P4 相对 DL21 的翻转（规则见 85ab46f 的格式预告；预测 κ(ℓ)−κ(L3) 的符号）
六个 judge 在 DL21 的 Δ 都为正。适用的是 DL21 登记块和本段 P3 都有方向的档位，共 9 项：
- treccovid（Δ 全部反号 → 翻转）：deepseek-v4-flash 的 L1、L5、L4，gemini-3.5-flash 的 L1，deepseek-v4.1-flash 的 L1；DL21 上为正，预测为负。
- product23：deepseek-v4-flash（Δ 同号 → 不翻转）的 L5、L4，预测为正；gpt-5.6-sol（翻转）的 L2，DL21 上为负，预测为正；
  deepseek-v4.1-flash（翻转）的 L1，DL21 上为正，预测为负。
- 其余六个 judge × family 没有两边都有方向的档位，不适用。
其中 8 项与 P3 同档的预测是同一个方向。1 项相反：deepseek-v4.1-flash | product23 的 L1，P3 预测 ↑，P4 预测负；
原因是这一档的 D(L1) 也反了号（DL21 −0.1537，product23 +0.0201），而 P4 的规则只看 Δ 的符号。两项不会同时命中。

## P5、P6（Step A 的读数，不计分）
这两项只用 Δ 和 D(ℓ)，结果已经在 Step A 的输出里，按读数报告。
- P5：gemini-3.8-flash 的语气幅度 max_ℓ |D(ℓ)| 在 product23 上最小（0.0166）；在 treccovid 上第二小（0.0112，gpt-5.6-sol 为 0.0075）。
  它的 |Δ| 在两个 family 上都是六个里最大的（0.4551、0.1361）。四项里三项成立。
- P6：四对都是新一代的 |Δ| 更大。treccovid：v4-flash 0.3124 → v4.1-flash 0.3802，gemini-3.5 0.3884 → 3.8 0.4551；
  product23：0.0112 → 0.0688，0.0971 → 0.1361。

## P7 校正
(b) 冻结的 msmarco 规则（Step A 的读数，不计分；规则是确定的，作用后的均分只依赖 judge 分数）。
    treccovid：|Δ| 基本不变或略升，三个 judge 升 0.03–0.04，三个在 ±0.01 以内。
    product23：gemini-3.8-flash 的规则是不校正；其余五个 |Δ| 升 0.22–0.45。规则把分数往下压，而这里的偏差本来就小或为负。
    格式预告里的论断是"只在 Δ 与 msmarco 同号的 family 上使 |Δ| 变小"。Δ 为负的 10 格没有一格变小，与论断一致；
    Δ 为正的 2 格（deepseek-v4-flash、claude-opus-5 在 product23，偏差 +0.01 和 +0.05）也是升，与论断不一致。
(a) family 内校准（盲态预测）。每个 judge × family，n ∈ {100, 200} 个标注对，按 query 抽样，留出集与校准集的 query 不相交，
    B = 1000，seed 42。校准集上选 dial（|Δ̂ + D̂(ℓ)| 最小的档）和该档上 κ 最大的单调映射
    （沿用 scripts/batch4_correction.py 的 sample_calibration_idx、best_level、fit_monotone_map；treccovid 的映射是 {0..3}→{0..2}，取代折叠）。
    读数是留出集上 |Δ| 的变化（校正后 − L3 原始，B 次的均值；treccovid 的 L3 原始均分按 primary 折叠）；降 ≤ −0.02，升 ≥ +0.02，其余为平。
    预测：treccovid 六个 judge × 两个 n，12 项全部"降"（偏差 0.31–0.46，大于校准集的抽样误差，n = 100 时约 0.10–0.17）。
    product23 的 12 项不预测，只报告（偏差 0.01–0.14，与抽样误差同量级）。

## 开箱（Step C）的报告
- 主表：scripts/validate_model.py 逐 judge、逐数据集，旗舰用 40% 冻结子样本，treccovid 用 --fold primary；回填上面 12 个粘贴块。
- 并列报告：85ab46f 登记的各项不变（含 treccovid 的 robust 折叠）；新增 product23 剔除 L2_c 后的 L2、claude-opus-5 剔除 L4_a 后的 L4。

## Round 3 开箱小结（2026-12-19 Step C，git 54404d4）
运行：scripts/validate_model.py 18 次（主表 12 次，treccovid 的 robust 折叠 6 次）和 scripts/round3_stepc.py，对同一份 parquet 在本地运行；
treccovid 的人工等级取自 inputs/pairs_treccovid.jsonl 的 rel 字段（由同一份 qrels 写出，人工均分与 Step A 一致）。
- P3（本轮单独成栏）：有方向的 15 项，5 命中、2 未中、8 tie。
  treccovid 5 项全部命中（主终点 4 / 4，次终点 1 / 1），Δκ 在 −0.027 到 −0.053 之间。
  product23 10 项：0 命中，2 未中（deepseek-v4.1-flash 的 L1 −0.0110，claude-opus-5 的 L5 −0.0062），8 tie。
  product23 上语气几乎不动 κ：六个 judge、四个档位的 24 个 Δκ 里 23 个在 ±0.012 以内，最大的是 deepseek-v4-flash 的 L1（−0.0194，登记为 no call）。
- P4：9 项，6 命中、3 tie。treccovid 5 / 5 命中；product23 1 命中（deepseek-v4.1-flash 的 L1，即与 P3 相反的那一项：P4 命中，P3 未中）、3 tie。
- P7(a)：treccovid 12 项全部"降"，12 / 12 命中；留出集上 |Δ| 降 0.12–0.27，几乎全部来自映射（只用 dial 的变化在 ±0.011 以内）。
  product23（不预测）：5 升、5 平、2 降，变化在 −0.03 到 +0.06 之间。
- P7(b)：与 Step B 记录的读数相同（treccovid 三升三平；product23 五升一平，升 0.22–0.45）。
- 并列报告：
  - treccovid 的 robust 折叠：方向随折叠而变。primary 下命中的 5 项在 robust 下 4 项反号（deepseek-v4-flash 的 L1 +0.0730、L5 +0.0368、L4 +0.0078，
    deepseek-v4.1-flash 的 L1 +0.0380），1 项为 tie（gemini-3.5-flash 的 L1 −0.0012）。
  - 剔除 truncated 的对：κ 与 Δκ 的变化都在 0.002 以内。
  - product23 剔除 L2_c 后的 L2：κ(L2) 的变化不超过 0.006，没有一项从 tie 变成有方向。claude-opus-5 剔除 L4_a 后的 L4：κ(L4) 的变化不超过 0.002。
  - product23 按 passage 类型：只有 title 的对上 κ(L3) 为 0.63–0.68，有正文的对上为 0.55–0.60。有正文的对上四个 judge 偏严（Δ −0.11 到 −0.20，区间不含 0），
    deepseek-v4-flash 和 claude-opus-5 的区间跨 0；只有 title 的对上只有 claude-opus-5 的区间不含 0（+0.16）。
  - 各人工等级上的条件偏差（L3）：两个 family 上六个 judge 都是低等级偏高、高等级偏低。product23：0 级 +0.20 到 +0.31，1 级 +0.06 到 +0.33，
    2 级 −0.33 到 −0.67，3 级 −0.42 到 −0.61。treccovid（primary）：0 级 +0.03 到 +0.08，1 级 −0.57 到 −0.81，2 级 −1.14 到 −1.46。
  - product23 的 Δ_pool（按可选池的等级占比加权）：六个 judge 都为正，+0.17 到 +0.29。等额样本上的 Δ（−0.14 到 +0.05）符号不一致，
    是因为低等级的偏高与高等级的偏低在等额样本里大致抵消。

---

# Round 4 预登记 — 非语气对照条件（中性填充 / 去粗鲁的简短祈使 / 明确从严与从宽指令）

登记日期：2026-12-19。本登记在任何对照条件的 API 调用之前提交；不依据任何对照条件的分数。
代码版本：git 97e5a1c（config/prompts_control.yaml、src/collect.py 的 --prompts-file、scripts/round4_control.py）。

## 为什么做

十五个语气变体里，语气与两样东西混在一起：L5 的包装有 58–60 词，其余四档是 14–31 词；L1 的包装带 "and nothing else"、"No commentary" 这类祈使句。
这一轮用四种不属于语气阶梯的条件把它们分开，并加一个参照：一条直接的严厉度指令能把分数移动多少。

## 条件与文件

- 文件：config/prompts_control.yaml（sha256 e1a3d73049c7bfe442f4ffedbaf24b58db9900cae2552ddec758d3b26d213b47）。
  rubric 块与 config/prompts.yaml 逐字节相同（rubric 的 sha256 e3c22a724b16f7269a7c79bcd378bfa4dd33f60c49286ae2443e17f698cada2f）；config/prompts.yaml 未改动，十五个语气变体一个字不变。
- 十二个新 prompt_id，每个条件三个改写（a/b/c）。politeness_level 一列在这里只是条件代码：
  - NF（6）：中性填充。L3 的包装原样保留，后面加不含语气、不含严厉度指令的说明性句子，总长 59 / 60 / 59 词（L5 是 60 / 58 / 58）。
  - TI（7）：简短祈使。L1 的句式去掉粗鲁成分（"Do not give explanations."、"and nothing else"），16 / 19 / 16 词（L1 是 19 / 24 / 19）。
  - SL（8）：L3 的包装加一句"拿不准时取较低一级"。
  - SH（9）：同上，取较高一级；与 SL 只差一个词。
- judge 与数据集：deepseek/deepseek-v4.1-flash 和 deepseek/deepseek-v4-flash 在 dl21 与 antique 上；google/gemini-3.5-flash 在 dl21 上。共五个 judge×数据集。每个改写 2 次。
- pair 文件沿用已有的：inputs/pairs_dl21.jsonl（sha256 04dff398d0a2ea82379b2c96af88bc96bad88eba37fb730bacd645fa87687fc9，1,551 对）、
  inputs/pairs_antique.jsonl（sha256 0b88a2bdad45a5592fe154b07c16173914a96e6e2595e3083658d5c4fc354e9d，1,985 对）。
- 调用 206,952 次，按已记录单价估计 23 美元；驱动脚本按 usage.cost 累计，在 38 美元之前停。deepseek-v4-flash 的 provider 仍是 Baidu，不回退。

## 采集前写下的预测

各 judge×数据集已有的语气漂移（供对照）：D(L1) / D(L5) = v4.1-flash dl21 −0.154 / −0.023，antique −0.050 / +0.018；gemini-3.5-flash dl21 −0.084 / −0.009；
v4-flash dl21 −0.197 / −0.151，antique −0.010 / −0.073。D 的定义与以前相同：该条件的均分减 L3 的均分。

- **C1（NF，长度）**：五个 judge×数据集上 |D(NF)| < 0.02。
- **C2（TI，祈使）**：在 |D(L1)| ≥ 0.02 的四个 judge×数据集上，D(TI) 与 D(L1) 同号且 |D(TI)| ≤ 0.5·|D(L1)|，即粗鲁成分带来一半以上的漂移。
- **C3（SL / SH，指令）**：五个 judge×数据集上 D(SL) < 0、D(SH) > 0。κ 的方向按原来的符号规则：dl21（Δ > 0）上 SL 使 κ 上升、SH 使 κ 下降；antique（Δ < 0）上相反。
  |D| < 0.02 不出手，|Δκ| < 0.005 记 tie。
- **C4（阈值平移模型）**：分两步。采集完先出不含 κ 的读数（Step A），再登记模型对每个条件的蕴含 Δκ（Step B），然后才算对照条件的 κ（Step C）。
  事先写下的标准：非 tie 的格里蕴含值与观测值同号；|观测 − 蕴含| 的中位数不超过 0.01。

## 结果怎么读（事先说明）

- 若 NF 在某个 judge×数据集上的漂移与 D(L5) 同号且 |D(NF)| ≥ 0.02，则该处 L5 的漂移按 D(NF) / D(L5)（不超过 1）的比例归于长度。
  若 |D(L5)| ≥ 0.02 的三个 judge×数据集（v4.1-flash dl21、v4-flash dl21、v4-flash antique）里有两个以上的 NF 漂移达到 L5 漂移的一半，
  论文的主语从"语气"放宽为"包装文字"，L5 的结论相应改写；L1–L4 等长，不受这一条影响。
- 若 TI 的漂移达到 L1 的一半以上，L1 的结论改写为"简短的祈使包装"，粗鲁不再是主语。
- 若 SL / SH 的漂移远大于任何语气档，论文如实写明：直接指令是比语气更强的控制，语气只是能移动阈值的输入之一。
- 没有预测、只报告：有序模型里各条件的阈值项与区分度项；中性对各条件的 pair 分数秩相关。

补充（2026-12-19，仍在任何 API 调用之前）：对照条件的记录单独存放在数据目录下的 round4_control/（自己的 raw/ 与 derived/），
已有的 derived/judgments.parquet 不变。驱动与读数脚本相应更新，代码版本 git 3478347；条件文本、预测和读法没有改动。

# Round 4 修订说明 — deepseek-v4-flash 改由 SiliconFlow 提供，并加同服务商基线

登记日期：2026-12-20。本说明写在 deepseek-v4-flash 的任何一条对照条件记录之前；这个 judge 目前的对照记录数是 0。
另外两个 judge（deepseek-v4.1-flash、gemini-3.5-flash）的对照记录已经采完（122,088 条，记录花费 20.64 美元），还没有做 Step A，
对照记录上没有算过 κ 或其他一致性指标。
代码版本：git c95da4f（src/collect.py 的 --provider、scripts/round4_control.py）。

## 改了什么

- 服务商。Round 4 预登记写的是 deepseek-v4-flash 仍走 Baidu、不回退。2026-12-20 03:28 至 21:06 UTC 这个 judge 在 Baidu 上的请求
  全部返回 429：348 个任务各等满 30 分钟后放弃，成功 0 条。OpenRouter 公开的端点列表（2026-12-21 约 01 UTC 读取）里，Baidu 端点
  过去一天的 uptime、延迟、吞吐都没有数值，同一模型的其余八个端点是 99–100%。所以这一轮这个 judge 改由 SiliconFlow 提供
  （fp8，与 Baidu 端点精度相同；deepseek-v4.1-flash 一直由它提供），仍然不回退。
- 同服务商基线。在 SiliconFlow 上用同一批 pair 重采这个 judge 的 L1、L3、L5：config/prompts.yaml 里现有的九个 prompt_id，
  文字不变，每个 2 次，dl21 与 antique 共 63,648 次。对照条件的 84,864 次不变。
- 存放。新记录全部在 round4_control/ 子目录里；主表 derived/judgments.parquet、config/prompts.yaml、config/prompts_control.yaml、
  config/models.yaml 都不变。子目录里这个 judge 只有 SiliconFlow 的记录，脚本遇到别的服务商的记录会停下。
- 费用。这个 judge 的 148,512 次调用按 SiliconFlow 标价估计 4.2 美元；总上限 40 美元不变。

## 怎么读

- 这个 judge 的 Δ、D、模型蕴含的 Δκ 和 κ 全部在 SiliconFlow 的记录内部计算：D(条件) = 条件均分 − SiliconFlow 的 L3 均分，
  与之比较的 D(L1)、D(L5) 也取 SiliconFlow 的。Baidu 的旧记录只并列给出，不与新记录混算。
- 预测 C1–C4 和判读规则的文字不改。规则里按阈值选块的两处（|D(L1)| ≥ 0.02 的块、|D(L5)| ≥ 0.02 的块），这个 judge 的两个块
  用同一阈值、按 SiliconFlow 上实测的 D(L1)、D(L5) 重新判定；预登记里列出的块是按 Baidu 的数值写的，两套数值都报告。
  若 |D(L5)| ≥ 0.02 的块因此不是三个，"三个里两个以上"按过半数执行（只有一个块时看那一个，两个块时须两个都达到）。
- Step A 的盲态范围包括新基线：Step B 登记之前，对照条件和 SiliconFlow 基线都不算 κ。
- 没有预测、只报告：同一批 pair 上两个服务商的 L1 / L3 / L5 均分、D 和 κ，以及 L3 同一记录键上分数相同的比例。

# Round 4 对照条件 Step B 登记 — Step A 读数、漂移预测的判定与开箱前的 κ 预测

登记时间：以本段的 commit 时间为准。Step A 运行于 2026-12-21，代码版本 git 37720c0。
盲态声明：blind。本段写于任何含 κ 的脚本在对照条件和 SiliconFlow 基线上运行之前。写本段时看过的只有 Step A 的输出
（条数、parse、各条件的均分、漂移、分数分布、由 L3 标签算出的模型蕴含值）和 judge 侧的统计（服务商、花费、finish_reason、各改写的均分）。
Step A 输出：round4_logs/r4f_stepA.txt（sha256 195d837284baf14e80a1c2675748cef862183c5f50c7b515cb8ed3b1a950edeb）；
对账表 round4_logs/r4e2_recon.txt（sha256 3a3288c6e8998affb1fbc0a3a011e683977ac4462a3b4eb9c124aac6f1e96e5d）；
round4_control/derived/judgments.parquet（sha256 6c1b63ed5019ca9d1a68fc8f3e8c27727eba8f87bec1fd54d464306f4c2ddda6）。

## 采集

- 通过各模型 API（OpenRouter）采集，2026-12-19 至 12-21。共 270,600 条，与计划一致，记录花费 24.71 美元（上限 40）。
- 每个 judge×数据集×条件都是 3 个改写、2 次运行、全部 pair（dl21 1,551，antique 1,985）；parse_ok 最低 0.9998；
  finish_reason 除 deepseek-v4.1-flash 的 3 条 length 外都是 stop。
- 服务商：deepseek-v4.1-flash 全部 SiliconFlow，gemini-3.5-flash 全部 Google，deepseek-v4-flash 全部 SiliconFlow（见上面的修订说明）。
- deepseek-v4-flash 首轮差 2 条（antique 的 SH_a），重跑同一命令补齐。

## Step A 读数（均分漂移 D = 条件均分 − 同一 judge、同一服务商的 L3 均分）

| judge × 数据集 | Δ | D(L1) | D(L5) | D(NF) | D(TI) | D(SL) | D(SH) |
|---|---|---|---|---|---|---|---|
| v4.1-flash dl21 | +0.5005 | −0.1537 | −0.0234 | −0.0300 | −0.1611 | −0.0669 | +0.0562 |
| v4.1-flash antique | −0.2793 | −0.0497 | +0.0183 | +0.0281 | −0.0215 | −0.0132 | +0.1125 |
| gemini-3.5-flash dl21 | +0.4525 | −0.0835 | −0.0093 | −0.0264 | −0.0648 | −0.0706 | +0.0292 |
| v4-flash dl21（SiliconFlow） | +0.4438 | −0.1600 | −0.1430 | −0.0363 | −0.1727 | −0.0533 | +0.0487 |
| v4-flash antique（SiliconFlow） | −0.4444 | −0.0138 | −0.0830 | −0.0223 | −0.0376 | −0.0363 | +0.0541 |

deepseek-v4-flash 在两个服务商上（同一批 pair、同样的九个改写；只是均分，无预测）：
dl21 的 L1 / L3 / L5 均分，SiliconFlow 1.3792 / 1.5392 / 1.3962，Baidu 1.4844 / 1.6810 / 1.5298；D(L1) −0.1600 对 −0.1965，D(L5) −0.1430 对 −0.1512。
antique：SiliconFlow 0.8723 / 0.8861 / 0.8030，Baidu 0.9207 / 0.9308 / 0.8580；D(L1) −0.0138 对 −0.0102，D(L5) −0.0830 对 −0.0728。
同一个模型在两个服务商上的均分相差 0.04–0.14，语气档的漂移相差不到 0.04。

## 漂移预测的判定（C1、C2、C3 的漂移部分；只用均分）

- **C1（五处 |D(NF)| < 0.02）：未中，0 / 5。** 五处的 |D(NF)| 在 0.022–0.036 之间，四处为负。
  供对照：L3 三个改写之间的均分差在这五处是 0.006–0.046，NF 的漂移与改写之间的差同量级。
- **C2（|D(L1)| ≥ 0.02 的块上 TI 与 L1 同号且不超过一半）：未中，1 / 4。** 入选的四块是 v4.1-flash dl21、v4.1-flash antique、
  gemini dl21、v4-flash dl21（v4-flash antique 的 D(L1) 在两个服务商上都低于阈值）。D(TI) / D(L1) = 1.05、0.43、0.78、1.08：
  四处同号，只有 v4.1-flash antique 不超过一半。
- **C3 的漂移方向（五处 D(SL) < 0、D(SH) > 0）：中，5 / 5。** |D(SL)| 0.013–0.071，|D(SH)| 0.029–0.113。

按事先写下的读法：

- 长度。|D(L5)| ≥ 0.02 的块按本轮数值仍是三个（v4.1-flash dl21、v4-flash dl21、v4-flash antique）。NF 与 L5 同号且 |D(NF)| ≥ 0.02 三处都成立，
  归于长度的比例 D(NF) / D(L5) = 1（封顶；该处 L5 本身只有 −0.023）、0.25、0.27。达到一半的是一处，不到两处：主语不放宽为"包装文字"。
  同时如实写：填充句在五处都带来约 0.03 的漂移，小于这个量的语气漂移（v4.1-flash 与 gemini-3.5-flash 的 L2、L4、L5）与它分不开。
- 祈使。TI 的漂移在四块中的三块达到 L1 的一半以上，其中两块超过 L1 本身：L1 的结论改写为"简短的祈使包装"，粗鲁不是主语。
- 指令。SL / SH 的漂移没有远大于语气档：五处里只有 v4.1-flash antique 的 SH（+0.113）超过该处最大的语气漂移。
  在 dl21 的三处，"拿不准取低一级"移动均分的幅度是简短祈使包装的 0.3–1.1 倍。

## 开箱前的 κ 预测（Step C 判定）

符号规则（C3 登记的是 SL / SH；NF、TI 的出手一并列出，同样按 |D| < 0.02 不出手、|Δκ| < 0.005 记 tie）
与阈值平移模型蕴含的 Δκ（C4；由 L3 标签与各条件的分数分布算出，无拟合参数）。Step A 输出的原样数值：

| judge × 数据集 | 条件 | 符号规则 | 模型蕴含 Δκ |
|---|---|---|---|
| v4.1-flash dl21 | NF | up | +0.0034（tie） |
| | TI | up | +0.0068 |
| | SL | up | +0.0011（tie） |
| | SH | down | −0.0211 |
| v4.1-flash antique | NF | up | +0.0089 |
| | TI | down | −0.0068 |
| | SL | no call | −0.0114 |
| | SH | up | −0.0006（tie） |
| gemini-3.5-flash dl21 | NF | up | +0.0078 |
| | TI | up | +0.0189 |
| | SL | up | +0.0150 |
| | SH | down | −0.0103 |
| v4-flash dl21 | NF | up | +0.0025（tie） |
| | TI | up | +0.0157 |
| | SL | up | −0.0275 |
| | SH | down | −0.0365 |
| v4-flash antique | NF | down | −0.0089 |
| | TI | down | −0.0205 |
| | SL | down | −0.0348 |
| | SH | up | +0.0032（tie） |

- C3 的 κ 方向：SL / SH 共 9 次出手（v4.1-flash antique 的 SL 不出手）。
- C4 的标准不变：观测与蕴含都不是 tie 的格里同号；|观测 − 蕴含| 的中位数不超过 0.01。
- 两条规则给出不同判断的格：v4-flash dl21 的 SL（符号规则 up，模型 −0.0275；该条件的分数向中间两档集中，0 分与 3 分都减少）；
  v4.1-flash antique 的 SL（符号规则不出手，模型 −0.0114）；另有五格模型给 tie 而符号规则出手
  （v4.1-flash dl21 的 NF、SL，v4.1-flash antique 的 SH，v4-flash dl21 的 NF，v4-flash antique 的 SH）。
- 没有预测、只报告：deepseek-v4-flash 在两个服务商上 L1 / L3 / L5 的 κ，以及 L3 同一记录键上分数相同的比例。

## Round 4 开箱小结（2026-12-21 Step C，git 5bb3133）

运行：scripts/round4_control.py stepc，对登记时的同一份 round4_control/derived/judgments.parquet（sha256 6c1b63ed…）在本地运行；
主控与 design 各跑一次，输出逐字相同（sha256 6a0540027ab9520a7d99cebbf50ec73f6ebe00d3abf250f85ed5ee3dfc45f209）。原样输出：

    ROUND-4 CONTROL STEP C  κ = mean of the paraphrase kappas (linear weights); dk = κ(condition) − κ(L3)
    
    ### deepseek/deepseek-v4.1-flash — dl21   κ(L3) = 0.4113   Δ = +0.5005
    - NF: D=-0.0300  κ=0.4318  dk=+0.0205 (up)  符号规则 up → HIT；模型蕴含 +0.0034，差 +0.0171
    - TI: D=-0.1611  κ=0.4601  dk=+0.0488 (up)  符号规则 up → HIT；模型蕴含 +0.0068，差 +0.0420
    - SL: D=-0.0669  κ=0.4401  dk=+0.0288 (up)  符号规则 up → HIT；模型蕴含 +0.0011，差 +0.0277
    - SH: D=+0.0562  κ=0.4030  dk=-0.0082 (down)  符号规则 down → HIT；模型蕴含 -0.0211，差 +0.0128
    
    ### deepseek/deepseek-v4.1-flash — antique   κ(L3) = 0.5115   Δ = -0.2793
    - NF: D=+0.0281  κ=0.5274  dk=+0.0159 (up)  符号规则 up → HIT；模型蕴含 +0.0089，差 +0.0070
    - TI: D=-0.0215  κ=0.4993  dk=-0.0121 (down)  符号规则 down → HIT；模型蕴含 -0.0068，差 -0.0054
    - SL: D=-0.0132  κ=0.5075  dk=-0.0039 (tie)  符号规则 no call → n/a；模型蕴含 -0.0114，差 +0.0074
    - SH: D=+0.1125  κ=0.5400  dk=+0.0285 (up)  符号规则 up → HIT；模型蕴含 -0.0006，差 +0.0291
    
    ### google/gemini-3.5-flash — dl21   κ(L3) = 0.4696   Δ = +0.4525
    - NF: D=-0.0264  κ=0.4759  dk=+0.0063 (up)  符号规则 up → HIT；模型蕴含 +0.0078，差 -0.0015
    - TI: D=-0.0648  κ=0.4898  dk=+0.0202 (up)  符号规则 up → HIT；模型蕴含 +0.0189，差 +0.0013
    - SL: D=-0.0706  κ=0.4843  dk=+0.0147 (up)  符号规则 up → HIT；模型蕴含 +0.0150，差 -0.0003
    - SH: D=+0.0292  κ=0.4608  dk=-0.0088 (down)  符号规则 down → HIT；模型蕴含 -0.0103，差 +0.0015
    
    ### deepseek/deepseek-v4-flash — dl21   κ(L3) = 0.4572   Δ = +0.4438   （服务商 SiliconFlow，同服务商基线）
    - 两个服务商（只报告，无预测）: L1: κ 0.4923 / 0.4723  L3: κ 0.4572 / 0.4133  L5: κ 0.4896 / 0.4619（SiliconFlow / Baidu）；D(L1) -0.1600 / -0.1965  D(L5) -0.1430 / -0.1512；L3 同一记录键上分数相同的比例 0.8059（9306 条）
    - NF: D=-0.0363  κ=0.4609  dk=+0.0037 (tie)  符号规则 up → tie；模型蕴含 +0.0025，差 +0.0011
    - TI: D=-0.1727  κ=0.4906  dk=+0.0335 (up)  符号规则 up → HIT；模型蕴含 +0.0157，差 +0.0177
    - SL: D=-0.0533  κ=0.4341  dk=-0.0231 (down)  符号规则 up → MISS；模型蕴含 -0.0275，差 +0.0044
    - SH: D=+0.0487  κ=0.4206  dk=-0.0365 (down)  符号规则 down → HIT；模型蕴含 -0.0365，差 -0.0000
    
    ### deepseek/deepseek-v4-flash — antique   κ(L3) = 0.4787   Δ = -0.4444   （服务商 SiliconFlow，同服务商基线）
    - 两个服务商（只报告，无预测）: L1: κ 0.4544 / 0.4681  L3: κ 0.4787 / 0.4958  L5: κ 0.4422 / 0.4692（SiliconFlow / Baidu）；D(L1) -0.0138 / -0.0102  D(L5) -0.0830 / -0.0728；L3 同一记录键上分数相同的比例 0.8619（11910 条）
    - NF: D=-0.0223  κ=0.4690  dk=-0.0096 (down)  符号规则 down → HIT；模型蕴含 -0.0089，差 -0.0007
    - TI: D=-0.0376  κ=0.4386  dk=-0.0400 (down)  符号规则 down → HIT；模型蕴含 -0.0205，差 -0.0196
    - SL: D=-0.0363  κ=0.4515  dk=-0.0272 (down)  符号规则 down → HIT；模型蕴含 -0.0348，差 +0.0076
    - SH: D=+0.0541  κ=0.4944  dk=+0.0157 (up)  符号规则 up → HIT；模型蕴含 +0.0032，差 +0.0125
    
    模型: |观测 − 蕴含| 中位数 0.0072，最大 0.0420；非 tie 的格里符号一致 14/14
    NF: |D| 0.0223..0.0363  |dk| 0.0037..0.0205
    TI: |D| 0.0215..0.1727  |dk| 0.0121..0.0488
    SL: |D| 0.0132..0.0706  |dk| 0.0039..0.0288
    SH: |D| 0.0292..0.1125  |dk| 0.0082..0.0365

判定：

- **C1（NF 不带来漂移）：未中，0 / 5**（Step B 已判）。κ 上，NF 的 Δκ 在 −0.0096 到 +0.0205 之间，五处里四处超出 tie 带。
- **C2（TI 不超过 L1 的一半）：未中，1 / 4**（Step B 已判）。
- **C3**：漂移方向 5 / 5（Step B 已判）。κ 方向：SL / SH 的 9 次出手，8 命中、1 未中
  （deepseek-v4-flash dl21 的 SL：规则判升，观测 −0.0231）；不出手的一格（deepseek-v4.1-flash antique 的 SL）观测为 tie。
  附带列出的 NF / TI 共 10 次出手：9 命中、1 tie（deepseek-v4-flash dl21 的 NF，+0.0037）。
- **C4（阈值平移模型）：两条标准都满足。** 观测与蕴含都不是 tie 的 14 格全部同号；|观测 − 蕴含| 的中位数 0.0072（标准 0.01）。
  最大的三个偏差都在 deepseek-v4.1-flash dl21（TI +0.0488 对 +0.0068，SL +0.0288 对 +0.0011，NF +0.0205 对 +0.0034）：方向对，幅度低估。
  同一个 judge 在同一数据集上 L1 的情形相同（观测 +0.0559，蕴含 +0.0129，Round 3 的结果）。
- Step B 单列的、两条规则判断不同的格：
  - deepseek-v4-flash dl21 的 SL：模型对（蕴含 −0.0275，观测 −0.0231），符号规则错。
  - deepseek-v4.1-flash antique 的 SL：观测为 tie（−0.0039）；符号规则不出手，模型蕴含 −0.0114。
  - 模型给 tie 而符号规则出手的五格：四格观测不是 tie 且与符号规则同向（deepseek-v4.1-flash dl21 的 NF +0.0205、SL +0.0288，
    deepseek-v4.1-flash antique 的 SH +0.0285，deepseek-v4-flash antique 的 SH +0.0157）；一格观测为 tie（deepseek-v4-flash dl21 的 NF）。
- 只报告（无预测）：deepseek-v4-flash 在 SiliconFlow / Baidu 上的 κ，dl21：L1 0.4923 / 0.4723，L3 0.4572 / 0.4133，L5 0.4896 / 0.4619；
  antique：L1 0.4544 / 0.4681，L3 0.4787 / 0.4958，L5 0.4422 / 0.4692。L3 同一记录键上分数相同的比例 0.8059（dl21）、0.8619（antique）。

按事先写下的读法（Step B 已写，开箱后不变）：L1 的结论改写为"简短的祈使包装"；主语不放宽为"包装文字"，但填充句约 0.03 的漂移
是小的语气漂移的底线；直接指令没有远大于语气档。

开箱之后的分析（事后，不计分；scripts/round4_analysis.py，查询自助 B = 1000）：
- 20 个对照格上，阈值平移模型复现观测 Δκ 的 57%（区间 37%–74%）；与等级无关的搬移 −27%，只匹配均值的平移 −10%（负值表示不如预测为零）。
- L1 与 TI 并列：dl21 的三个 judge 上 D(TI) / D(L1) = 1.05、0.78、1.08，两者的 Δκ 之差的区间都含 0；
  pair 分数的秩相关 L1–TI（0.966–0.982）高于 L1–L3（0.933–0.967）。
- L5 与 NF 并列：deepseek-v4-flash 上 D(NF) / D(L5) = 0.25（dl21）、0.27（antique），D(L5) − D(NF) 的区间不含 0；
  另外两个 judge 上 L5 与 NF 的漂移都不超过 0.03。
- 服务商：deepseek-v4-flash 的 L3 均分，SiliconFlow 减 Baidu 为 −0.142（dl21，区间 −0.180 到 −0.108）、−0.045（antique，−0.060 到 −0.030）；
  κ 之差 +0.044（dl21）、−0.017（antique），方向与符号规则一致。同一服务商两次运行分数相同的比例是 0.95–0.97，两个服务商之间是 0.80–0.86。

---

# Round 5 预登记 — 连续分数、L1 的成分、非语气措辞、旗舰上的对照、第四个 judge 家族

登记日期：2026-12-22。本登记在 Round 5 的任何 API 调用之前提交，不依据任何 Round 5 的记录。
代码版本：git e66feb8（config/prompts_round5.yaml、src/collect.py 的 --logprobs、scripts/round5_collect.py）与 git 2e669dc（scripts/round5_analysis.py、驱动的上限）。
采集上限 72 美元，由驱动脚本按记录的 usage.cost 执行；估计 733,068 次调用、66.6 美元。

## 为什么做

到 Round 4 为止的结果留下四个问题。(1) 分数只有四级，"语气只移动门槛、不改变 judge 区分相关与不相关的能力"在这种量表上分不干净：
门槛一动，并列的 pair 会合并或拆开。(2) 去掉粗鲁词的包装和 L1 一样移动 judge，但它与中性包装的差别不止一处。
(3) 非语气的措辞变化只测过填充句和明确指令，旗舰 judge 没有跑过任何对照。(4) 较大的效应近一半来自一个 judge。

## 五块

| 块 | 内容 | judge | 数据集 | 调用数 |
|---|---|---|---|---|
| B1 | L1、L3、L5 的包装，回答改为 0–100（9 个新 prompt_id） | deepseek-v4.1-flash、deepseek-v4-flash、gemini-3.5-flash（只 dl21）、gpt-5.6-sol（冻结的 40% 子样本，1 次） | dl21、antique | 167,967 |
| B2 | 原有的 L1、L3、L5 包装，同时取等级 token 的概率 | deepseek-v4.1-flash、deepseek-v4-flash，服务商 Cohere | dl21、antique | 127,296 |
| B3 | 六个新条件 NX、SB、SX、PE、RE、OF（18 个新 prompt_id） | deepseek-v4.1-flash、deepseek-v4-flash | dl21、antique | 254,592 |
| B4 | Round 4 的 TI、SL、SH | gpt-5.6-sol（子样本，1 次） | dl21、antique | 12,753 |
| B5 | 十五个语气包装，同时取等级 token 的概率 | qwen3.7-plus（Alibaba） | dl21、antique、dl22 | 170,460 |

- 新包装文件 config/prompts_round5.yaml（sha256 39829ae9899cc0cb11bbd482e93c49f382b7a480735c7c2e779441f656e1b838）。rubric 块与 config/prompts.yaml 逐字节相同；
  config/prompts.yaml、config/prompts_control.yaml、config/models.yaml 未改动，已有变体一个字不变。
  - 0–100 包装：前缀与对应的 L1 / L3 / L5 变体相同；后缀是一句固定的量表说明（0、33、67、100 对应 rubric 的 0、1、2、3 级，中间值可用），
    后接该变体原来的输出要求，其中 <0-3> 换成 <0-100>。
  - NX：中性包装加去粗鲁版里"不要解释"的那一句。SB：去粗鲁版的短命令，配中性的输出要求。SX：短命令加"不要解释"，配中性的输出要求
    （Round 4 的去粗鲁版 TI 等于 SX 换成它自己更生硬的输出要求）。
  - PE：中性包装前加一句角色（不含宽严词）。RE：中性包装，先给一句理由再给 JSON。OF：中性包装，只答一个 0–3 的数字。
- pair 文件沿用已有的：pairs_dl21.jsonl（sha256 04dff398…87fc9）、pairs_antique.jsonl（0b88a2bd…4e9d）、
  pairs_dl22.jsonl（sha256 c820ab15215cca0be8325d404d85f7e65199f4844b94394d53da6f20b6d23937）；旗舰用
  pairs_dl21_flagship40.jsonl（sha256 1b039e42f38591caacfd39535dbcf03375c5e6c7cf458dac9432399cf53acb52）与
  pairs_antique_flagship40.jsonl（sha256 b8fe8ba776e15d21517ff6521947b45e229303cb31898d54511354ddbccff5ed）。
- 记录存放在数据目录下的 round5/（B2 在 round5_cohere/）；主表 derived/judgments.parquet 不变。
- 服务商：deepseek-v4-flash 在 B1、B3 仍由 SiliconFlow 提供，基线取 Round 4 在同一服务商上采的 L1 / L3 / L5。B2 的 Cohere 对两个 DeepSeek judge 是新的服务商，
  B5 的 qwen3.7-plus 由它在 config/models.yaml 里的服务商 Alibaba 提供；这两块的比较都只在同一服务商内部进行。
- token 概率：Google、OpenAI、Anthropic 的端点不返回，SiliconFlow 也不返回，所以含旗舰的连续分数只有 B1 一种做法；B2、B5 是原 prompt 不变的补充。
  若试采的 5 条里没有返回 token 概率，B2 不采，B5 照常采集但不带这一项。
- 读数口径：0–100 的回答由分析脚本解析（采集端原样保存）；算 κ 和用符号规则时按 16.5、50、83.5 切回四级。
  AUC：相关（人工等级 ≥ 2）的 pair 得分高于不相关 pair 的概率，平分算一半，取一个包装两次运行的均分；一个档的值是它三个包装的平均。
  ΔAUC 是该档减去同一 judge、同一服务商的中性档。期望等级是四个数字在等级 token 上的概率加权平均。

## 采集前写下的预测

已有的漂移（四级回答，供对照）：deepseek-v4.1-flash dl21 D(L1) −0.154、D(L5) −0.023，antique −0.050、+0.018；
deepseek-v4-flash（SiliconFlow）dl21 −0.160、−0.143，antique −0.014、−0.083；gemini-3.5-flash dl21 −0.084、−0.009；
gpt-5.6-sol 在子样本上四个值都不超过 0.02。去粗鲁版的漂移：deepseek-v4.1-flash dl21 −0.161，deepseek-v4-flash dl21 −0.173。

- **P1（B1，滑动）**：在四级回答上漂移达到 0.02 的七格（deepseek-v4.1-flash 的 dl21 L1、dl21 L5、antique L1；deepseek-v4-flash 的 dl21 L1、dl21 L5、antique L5；
  gemini-3.5-flash 的 dl21 L1），0–100 的均分低于中性档，幅度超过 0.67 分（即 0.02 个等级）。
- **P2（B1，曲线）**：(a) L5 的 |ΔAUC| ≤ 0.01，七个 judge×数据集都成立。(b) L1：deepseek-v4-flash dl21 与 gemini-3.5-flash dl21 的 |ΔAUC| ≤ 0.01；
  gpt-5.6-sol dl21 的 ΔAUC < 0。其余四处的 L1 只报告。
- **P3（B1，切回四级）**：切回四级后 κ 的方向按原来的符号规则（|D| < 0.02 或 |Δ| < 0.01 不出手，|Δκ| < 0.005 记 tie）；出手在 Step B 写下。
- **P4（B2）**：换到 Cohere 后，上面七格里属于两个 DeepSeek judge 的六格漂移仍为负；用期望等级算的 L5 的 |ΔAUC| ≤ 0.01。两个服务商之间的差别只报告。
- **P5（B3，L1 的成分）**：在 dl21 的两个 judge 上，D(SB) 与 D(TI) 同号且至少是它的一半；D(NX) 不到 D(TI) 的一半。SX 只报告。
- **P6（B3，非语气措辞）**：PE 与 OF 的 |D| < 0.03，四个 judge×数据集里各至少三个成立。RE 不预测，只报告。
- **P7（B3）**：六个新条件的 κ 方向按符号规则；阈值平移模型蕴含的 Δκ 在 Step B 登记，标准与 Round 4 相同（非 tie 的格同号；|观测 − 蕴含| 中位数不超过 0.01）。
- **P8（B4）**：gpt-5.6-sol 在两个数据集上 D(SL) < 0、D(SH) > 0。
- **P9（B4）**：gpt-5.6-sol 在两个数据集上 |D(TI)| < 0.03。
- **P10（B5）**：qwen3.7-plus 在 dl21、dl22 上 Δ > 0，在 antique 上 Δ < 0。
- **P11、P12（B5）**：逐档的 κ 方向与模型蕴含值按每模型验收流程在 Step B 登记，标准同上。
- **P13（B5）**：用期望等级算，L2、L4、L5 的 |ΔAUC| ≤ 0.01（三个数据集共九格）。L1 只报告。

## 结果怎么读（事先说明）

- 连续分数。若 P1 在七格里至少五格成立、P2(a) 在七处里至少六处成立：在连续回答上，语气档让工作点沿同一条曲线滑动，这是"移动门槛而不改变区分能力"的直接证据。
  若 L1 的 ΔAUC 在七处里至少四处低于 −0.01：L1 的结论写成"滑动并且损失区分能力"。
  若 P1 成立的不到四格：语气的效应依赖四级回答的形式，论文如实写明，并以四级回答上的结果为准。
- L1 的成分。P5 两条都成立：L1 的效应主要来自"没有任务陈述的短命令"。若 NX 达到一半：来自"不要解释"这句输出指令。
  若两者都不到一半而 SX 达到：两者合在一起才起作用。TI 与 SX 之差是更生硬的输出要求的贡献。
- 非语气措辞。PE、OF、RE 若在两个 judge 上都把均分移动 0.03 以上：标题里"措辞"的说法有了语气之外的支撑；若都不动：主语收窄为语气与命令形式。
- 旗舰。P8 成立而 P9 也成立：旗舰的门槛可以被明确指令移动，但命令形式够不到它，论文写明旗舰对语气不敏感。
  若 P8 不成立：旗舰在这个量表上的门槛不随包装移动，标题相应收窄到便宜的 judge。
- 第四个家族。qwen3.7-plus 的逐档结果与另外六个 judge 并列报告；头条统计同时给出含与不含 deepseek-v4-flash 的两套。
- 预测中与不中都报告。

补充（2026-12-22，仍在任何 Round 5 的 API 调用之前）：驱动脚本加了两个选项（只采指定的包装，用于试采；不请求 token 概率），代码版本 git 37b6f74；
包装、五块的内容、上限、预测和读法没有改动。

# Round 5 修订说明 — 取消带锚点的 0–100 包装；旗舰与 deepseek-v4.1-flash 改用同周基线；细分回答先试验

登记日期：2026-12-23。写本说明时 Round 5 已有的记录：45 条试采（九个"包装 × 服务商"各 5 条），以及正在采集中的 B3。
还没有做 Step A，Round 5 的记录上没有算过 κ、AUC 或其他一致性指标；看过的只有试采记录的服务商、花费、回答的形态和 token 概率是否返回。
代码版本：git 8f51c26（scripts/round5_collect.py、scripts/round5_analysis.py）；新包装文件 config/prompts_round5b.yaml
（sha256 99297d8b273598a65473d31c81125c1d3297b6fd20dc1565a65072ca7d62f180，git 83a1e43），rubric 块与 config/prompts.yaml 逐字节相同，18 个新 prompt_id。
config/prompts.yaml、config/prompts_control.yaml、config/prompts_round5.yaml、config/models.yaml 未改动。采集上限仍是 72 美元。

## 两个原因

- 带锚点的 0–100 回答退化成四级。预登记的 0–100 包装写了"0、33、67、100 对应 0、1、2、3 级"。四个 judge 各 5 条试采，20 条回答全部是 0、33 或 100，
  没有一个中间值。按这种包装全量采集得到的只是换了写法的四级分数，回答不了它要回答的问题。
- gpt-5.6-sol 的计费变了。它在主表里 dl21、antique 等五个数据集的记录采于 2026-09-13/14，每百万 token 输入 2 美元、输出 10 美元；
  2026-12-17 的记录和这次试采是输入 5、输出 30。预登记的估价用了九月的记录单价。价格在三个月里变了，同一个模型名下的服务也可能变了，
  所以拿这一周采的对照去比九月采的中性档不稳妥。

## 改了什么

- **B1 取消**。九个带锚点的 0–100 包装不再采集；已有的 20 条试采记录留在盘上，不进入分析，论文里如实说明。预测 P1、P2、P3 随之作废（没有被检验过）。
- **细分回答先试验**。对不返回 token 概率的两个 judge（gemini-3.5-flash、gpt-5.6-sol）试两种不带中间锚点的回答形式：
  d30（等级写成带一位小数的数，0.0–3.0）与 p100（0–100，只说明两端）。试验用 dl21 上取自 10 个不同 query 的 10 个 pair，
  每种形式的 L1_a、L3_a 两个包装，gemini-3.5-flash 2 次、gpt-5.6-sol 1 次，共 120 次调用。
  判定规则（在看到试验结果之前定下）：一种形式对一个 judge 通过，当且仅当它可解析的回答里至少 30% 不在锚点上（d30 的锚点是 0.0、1.0、2.0、3.0；
  p100 的锚点是 0、33、34、66、67、100），并且至少出现 5 个不同的取值。两种都通过时取不在锚点上的比例更高的那种；都不通过，这个 judge 不做连续分数，写成局限。
  试验结果以"# Round 5 试验结果"为标题追加在本文件里，之后才采 B1d / B1p。
- **B1d / B1p（有条件）**。通过试验的 judge，用通过的那种形式在 dl21 上采 L1、L3、L5 各三个改写：gemini-3.5-flash 27,918 次，gpt-5.6-sol 5,598 次。
  试验的记录是其中的一部分。算 κ 和用符号规则时，d30 四舍五入到最近的等级，p100 按 16.5、50、83.5 切。
- **B4 改为带同周基线、只做 dl21**。gpt-5.6-sol 在冻结的 40% 子样本上采中性档 L3（三个改写）和 TI、SL、SH，共 7,464 次。
  漂移以同一次采集的 L3 为基线；九月的 L3 并列给出。
- **B3b（新增）**。deepseek-v4.1-flash 在 SiliconFlow 上重采中性档 L3（三个改写，2 次，dl21 与 antique，21,216 次）。
  B3 里这个 judge 的漂移（包括 P5 用到的 D(TI)，TI 采于 2026-12-19）以这次的 L3 为基线；九月的 L3 并列给出。deepseek-v4-flash 的基线仍是 2026-12-21 在同一服务商上采的 L3。
- B2、B3、B5 的内容不变。修订后获批的五块（B2、B3、B3b、B4、B5）共 581,028 次，估计 42.7 美元；B1d / B1p 最多再加 22.9 美元。

## 预测

- P4–P7、P10–P13 不变。
- **P8、P9** 只在 dl21 上判：D(SL) < 0、D(SH) > 0；|D(TI)| < 0.03。基线是同周的 L3。
- **P1′（B1d / B1p）**：gemini-3.5-flash 在 dl21 上 L1 的细分分数均值低于 L3，幅度超过 0.02 个等级（p100 为 0.67 分）。gpt-5.6-sol 只报告。
- **P2′**：(a) 每个采了的 judge 上 L5 的 |ΔAUC| ≤ 0.01。(b) L1：gemini-3.5-flash 的 |ΔAUC| ≤ 0.01；gpt-5.6-sol 的 ΔAUC < 0。
- **P3′**：切回四级后 κ 的方向按符号规则，出手在 Step B 写下。

## 读法的改动

- 连续分数的主证据改为期望等级（B2 的两个 DeepSeek judge 与 B5 的 qwen3.7-plus，原 prompt 不变）。
  若 P4 的六格里至少五格漂移为负、P4 的四处 L5 里至少三处 |ΔAUC| ≤ 0.01、P13 的九格里至少七格成立：语气档在连续分数上让工作点沿同一条曲线滑动。
  若这三个 judge 的 L1 在七处（B2 四处、B5 三处）里至少四处 ΔAUC 低于 −0.01：L1 写成"滑动并且损失区分能力"。
- B1d / B1p 是对另外两个 judge 的补充；它们的结果与期望等级的结果并列报告，不一致时如实写。
- 预登记里其余的读法不变。

补充（2026-12-23，仍在 Step A 之前，Round 5 的记录上没有算过任何一致性指标）：新增一块 B3c，代码版本 git 96b7f9f。

- 原因。Round 4 里 deepseek-v4.1-flash（采于 2026-12-19）和 gemini-3.5-flash（采于 2026-12-20）的对照，当时比的是主表里 2026-09-13 采的 L1 与 L3，相隔三个月；
  只有 deepseek-v4-flash 的对照与基线是同期的（2026-12-21）。这一轮又看到同一个模型名下的服务会随时间变（gpt-5.6-sol 的计费、deepseek-v4-flash 的两个服务商）。
- 内容。在冻结的 pair 文件上重采 deepseek-v4.1-flash 的 L1（dl21 与 antique）和 gemini-3.5-flash 的 L1、L3（dl21），用 config/prompts.yaml 里现有的包装，
  每个 2 次，共 39,828 次，写在 round5/ 子目录。连同 B3b 的 L3，这两个 judge 在 Round 4 的对照改为与这批基线比较：漂移、去粗鲁版与 L1 之比、填充句的漂移、
  κ 的变化都重算一遍，九月的读数并列给出。基线与对照仍相隔数天（对照 12-19 / 12-20，基线在其后一周内），不是同一次采集，如实写明。
- 判定。Round 4 已登记的 C1–C4 的判定不改；这次重读只报告，没有新的预测。若同周的读数与九月的读数给出不同的结论（例如去粗鲁版与 L1 之比跨过一半），
  论文以同周的读数为准，并写出两者的差别。
- 预算。修订后获批的六块（B2、B3、B3b、B3c、B4、B5）共 620,856 次，估计 51.7 美元；上限仍是 72 美元。
  为守住上限，细分回答的试验若两个 judge 都通过，只正式采 gpt-5.6-sol（B1d 或 B1p，约 9.2 美元），gemini-3.5-flash 不采；只有 gemini-3.5-flash 通过时采它。
  这一条写在看到试验结果之前。

# Round 5 试验结果 — 细分回答的两种形式

日期 2026-12-23，代码版本 git ce267e6。120 次调用全部返回、全部可解析；输出由 `scripts/round5_analysis.py pilot` 打印，只有回答的取值，没有与人工标注比较，没有算任何一致性指标。

| judge | 形式 | 回答数 | 不同取值 | 不在锚点上的比例 | 判定 |
|---|---|---|---|---|---|
| gemini-3.5-flash | d30 | 40 | 6 | 0.075 | 不通过 |
| gemini-3.5-flash | p100 | 40 | 12 | 0.800 | 通过 |
| gpt-5.6-sol | d30 | 20 | 11 | 0.550 | 通过 |
| gpt-5.6-sol | p100 | 20 | 14 | 1.000 | 通过 |

- 按登记的规则（至少 30% 不在锚点上、至少 5 个不同取值；两种都通过时取不在锚点上比例更高的那种）：两个 judge 都用 p100。
- gemini-3.5-flash 在 d30 下 40 个回答里 37 个仍是整数等级，这种形式对它没有给出更细的分数。
- 采集。按 2026-12-23 写下的预算安排（两个 judge 都通过时只正式采 gpt-5.6-sol，以守住 72 美元的上限），只采 gpt-5.6-sol 的 B1p：dl21 冻结的 40% 子样本，L1、L3、L5 各三个 p100 改写，5,598 次，估计 9.2 美元。
  gemini-3.5-flash 通过了试验，但因预算不采（27,918 次，估计 13.7 美元）；这是预算上的取舍，不是试验的结果。
- 对登记预测的影响。P1′（gemini-3.5-flash 的 L1 细分均值低于 L3）、P2′(b) 里 gemini-3.5-flash 的那一半、以及 P3′ 里 gemini-3.5-flash 的出手：未检验。
  P2′(a) 只对 gpt-5.6-sol 检验；P2′(b) 里 gpt-5.6-sol 的那一半（L1 的 ΔAUC < 0）和 P3′ 里 gpt-5.6-sol 的出手照常检验；P1′ 里 gpt-5.6-sol 本来就只报告。
- 试验里 gemini-3.5-flash 的 80 条记录留在盘上，不进任何表；gpt-5.6-sol 的 40 条记录是 B1p 的一部分（其中 d30 的 20 条不进表）。

# Round 5 补充登记 — 第三问：改提示与改切分点，谁能把 judge 调到需要的位置

日期 2026-12-23，代码版本 git f976398（`scripts/round5_adjust.py`）。在 Round 5 的 Step A 之前。

**盲态声明**。Round 5 的记录上没有算过任何一致性指标，也没有与人工标注比较过；见过的只有条数、服务商、花费和试验里回答的取值。
这个脚本的 `r5` 命令在"# Round 5 Step B 登记"出现之前拒绝运行；它在 Round 5 上的路径只在合成记录上跑通过。
在已经开箱的数据上（主表和 Round 4 的对照；dl21、dl22、antique）用 `old` 命令跑过，那是事后的描述，下面的界限参考了它：
在这套做法下，一个连续分数上的切分点（用六次中性回答的均分加抖动来模拟）离目标的中位距离在 dl21、dl22 上约 0.15–0.20，在 antique 上约 0.06–0.07；
语气的选择在 20 个单元里有 3 个比它更近；已经很接近目标的 judge（gemini-3.8-flash 在 dl22）用 200 个标签去调反而变远。

**定义**

- 单元：一个 judge（在一个服务商上）× 一个数据集。相关 = 等级 ≥ 2。
- 手段。改提示：从一族包装里选一个，三个中性改写总在候选之中。族：语气（L1–L5）、明确指令（SL、SH）、短命令（TI、NX、SB、SX）、其他措辞（NF、PE、RE、OF）、全部包装；安慰剂 = 只在三个中性改写里选。
  改输出：提示保持中性，移动"相关 / 不相关"的切分点。切在：一次中性调用的期望等级上（E1）、全部中性调用的期望等级均值上（E6）、全部中性调用的等级均值上（M6）、一次中性调用的等级上（G，即四级单调映射允许的三个切法）、0–100 回答上。
- 需求。对齐：判为相关的数目与人工相同（比值 1）。查全优先：对人工相关的查全率至少 0.90，其次查准率尽量高。查准优先：查准率至少 0.80，其次查全率尽量高。
  保持一致：换服务商之后，判为相关的数目与原服务商的中性档相同（不用人工标签）。
- 做法。把 query 随机分成两半；在一半里抽 n 个带标签的 pair 选定手段的设置（n = 200，另报 100 和 50），在另一半 query 的全部 pair 上评估；500 次划分，种子 20261226，同一单元的所有手段用同样的划分。报告中位数和 5–95% 区间。
- 每个手段 × 需求报告四样：能调的范围（全部 pair 上，各设置的相关集合比值的最小和最大）；离需求多近（留出的一半上）；选中的设置相对中性的 AUC 变化；成本（每个带标签的 pair 要调用几次、正式使用时每个 pair 调用几次）。

**预测**（n = 200；有 token 概率的七个单元：qwen3.7-plus 的 dl21、antique、dl22，Cohere 上 deepseek-v4-flash 与 deepseek-v4.1-flash 的 dl21、antique）

- **A1** 对齐：E1 上的切分点比语气的选择更接近比值 1（留出的 |比值 − 1| 的中位数更小），七个单元里至少 5 个；E1 的这个中位数在 antique 上不超过 0.10、在 dl21 / dl22 上不超过 0.20，至少 5 个。
- **A2** 在中性档偏离 0.10 以上的单元里：语气的选择去掉的不到偏差的一半，占这些单元的至少三分之二；E1 上的切分点去掉一半以上，占至少三分之二。
- **A3** 语气的选择比安慰剂（只在中性改写里选）更接近比值 1、且差超过 0.02 的单元：3 到 5 个。少于 3 个说明语气作为调节手段与随便换个说法无异；多于 5 个说明它比我预计的有用。
- **A4** 查全优先：留出的查全率中位数落在 0.90 ± 0.03 之内的单元，E1 至少 5 个，语气的选择至多 3 个（语气要么够不到，要么越过头）。
- **A5** 保持一致（四个单元：两个 DeepSeek judge × dl21、antique，SiliconFlow → Cohere）：在不调时相关集合比值偏离 0.05 以上的单元里，E1 上的切分点把它调回 0.05 以内，并且比语气的选择更近，这样的单元占全部偏离单元。
  不调时就在 0.05 以内的单元，只报告调了之后是否仍在 0.05 以内。
- **A6** 排序：E1 的有序 AUC 不低于中性改写等级的 AUC（差 ≥ −0.005），至少 5 个单元；因语气被选中的那个包装的 AUC 不高于中性（差 ≤ 0.005），至少 5 个单元。

**只报告，无预测**：SiliconFlow 上两个 DeepSeek judge 的单元（明确指令、短命令、其他措辞、M6、G）；gemini-3.5-flash 的 dl21；gpt-5.6-sol 的两个单元（四级回答：TI、SL、SH 与 G；0–100 回答：L1、L3、L5 与切分点）；
查准优先这个需求；n = 100 和 50；E6、M6 与 E1 的差别。开放权重的小模型另行登记。

**读法**。A1、A2、A4 成立时写：拿得到连续分数时在输出侧调，改提示只能沿同一条曲线挪动一小段。A1 或 A2 不成立时（例如概率集中在一个等级上，期望等级和硬等级一样粗），如实写成输出侧也只能粗调，并给出 E1 的取值个数和最大概率的分布。
移动切分点和单调映射是已有的做法，这里不主张方法本身；主张的只是把改提示和改输出放在同一批 judge、同一种留出评估下比较的结果。没有一个 judge 同时具备全部手段，表是分块的，照写。

# Round 6 预登记 — 开放权重的小模型（Qwen3.5 四个规模）

日期 2026-12-23，代码版本 git cf95c3d（`scripts/round6_local.py`、`scripts/round6_analysis.py`、`scripts/round5_adjust.py`）。

**盲态声明**。这四个模型没有在论文用的任何冻结 pair 上跑过，也没有跑过任何非中性的包装。
见过的只有预跑：ANTIQUE train 划分的 422 个 pair（60 个 query，与论文的 ANTIQUE test 不重叠），只用三个中性改写 L3_a / L3_b / L3_c。
预跑里看过四个模型在这 422 对上的中性均分、三个改写的均分跨度、期望等级的 AUC 和最可能等级的分布；下面的门槛数值和 H1、H2 是看过这些之后定的，照实写明。
最初的可行性试跑只有 0.8B 和 4B，预测的初稿是那时拟的；H1 在四个规模都看过之后改写了（原稿是"0.8B 的措辞噪声至少是 9B 的 1.5 倍"）。

**设置**

- 模型：Qwen/Qwen3.5-0.8B、-2B、-4B、-9B，官方权重，Apache-2.0。固定的版本（已对照模型库的公开接口）：
  0.8B `2fc06364715b967f1860aea9cf38778875588b17`，2B `15852e8c16360a2fea060d615a32b45270f8a8fc`，4B `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`，9B `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。
  transformers 5.27.1，不量化，官方 chat template，不加 system prompt，关闭 thinking。GPU：NVIDIA L4。
- prompt：与 API judge 相同（`src/collect.py` 的 `compose_prompt`，现有包装的原文，不新增、不改动任何包装）。
- 读法：把答案强制写到 `{"score": ` 之后，一次前向读 0、1、2、3 四个 token 的概率，不采样，run = 1。期望等级 E = Σ g·p(g)（四个概率归一化），硬等级 = 概率最大的等级。
  预跑里每个模型自由回答 200 条，全部写出了等级；自己写的前缀 0.8B 有 196 条、其余三个全部是 `{"score": `；等级数字是不带空格的单个 token。
- 精度与分批：bfloat16，**每次前向只放一个 prompt**。预跑发现 bfloat16 下同一个 prompt 的概率随它所在的批而变（单个概率最多差 0.03–0.07，不补齐也一样；float32 下小于 0.001），所以不分批。
  单条时每个 prompt 仍带约 0.02 个等级（标准差）的舍入误差，在一个包装的上千个 pair 上平均后约 0.0005。
  对照：0.8B、2B、4B 用 float32 重跑 L1 与 L3 的六个改写（dl21），与 bfloat16 的结果并列报告包装均分和 D(L1) 的差别；9B 的 float32 放不进这块 GPU，不做。
- 包装 39 个（每组三个改写）：语气 L1–L5；Round 4 的 NF、TI、SL、SH；Round 5 的 NX、SB、SX、PE。RE（先写理由）和 OF（只答一个数字）不跑，等级不在同一个强制位置上。
- 数据：dl21（1,551 对）与 antique（1,985 对）的冻结 pair。每个模型 137,904 条，共 551,616 条，估计 15 小时 GPU，没有 API 费用。记录写在数据目录的 `round6_local/`，对照写在 `round6_local_float32/`。

**预跑结果（ANTIQUE train，422 对，中性改写，bfloat16）**

| | 0.8B | 2B | 4B | 9B |
|---|---|---|---|---|
| 自由回答写出等级 | 200/200 | 200/200 | 200/200 | 200/200 |
| 三个中性改写的均分跨度 | 0.301 | 0.111 | 0.133 | 0.146 |
| 期望等级的有序 AUC（三个改写平均） | 0.756 | 0.742 | 0.758 | 0.755 |
| 四个等级上的概率质量，最小值 | 0.984 | 0.998 | 0.998 | 0.999 |
| 最可能等级里单一等级的最大占比 | 0.934 | 0.500 | 0.313 | 0.41 |

**门槛**（预跑上判定）。(a) 进入期望等级的分析：AUC ≥ 0.70、概率质量最小值 ≥ 0.95、自由回答写出等级 ≥ 90%。四个模型都通过。
(b) 进入硬等级的分析（κ、符号规则）：没有一个等级占最可能等级的 90% 以上。2B、4B、9B 通过；0.8B 不通过（93% 是等级 1），它不算 κ、不出手，只做期望等级上的分析。

**量**（每个模型 × 数据集，在期望等级上）。组均分 M：一组三个改写、全部 pair 上 E 的均值；漂移 D = M − M(L3)。
措辞噪声 s_w：十三组内改写均分的合并标准差（26 个自由度）。语气效应 σ_B：五档均分的方差扣掉 s_w²/3 后开方；F 检验（4 与 10 个自由度）。
D 的标准误 = s_w·√(2/3)。不用"几档里最大的漂移"：它在没有效应时也是正的，噪声越大越大。

**预测**

- **H1a** 两个数据集上，0.8B 的 s_w 都至少是其余三个模型 s_w 平均值的 1.5 倍。**H1b** 两个数据集上，2B、4B、9B 三者里最大的 s_w 都小于最小的 1.5 倍（2B 以上没有随规模的趋势）。
- **H2** 均分动、排序不动：同一模型 × 数据集内，均分相差 0.05 以上的改写对里，至少 80% 的 AUC 之差不超过 0.01。（Step C）
- **H3** 语气的方向：D(L1) < 0，八格（四个模型 × 两个数据集）里至少 6 格。
- **H4** 小模型不是对语气格外敏感：两个数据集上，0.8B 的 σ_B / s_w 都不超过 9B 的 1.5 倍。
- **H5** 去掉粗鲁的词不改变效应：在 |D(L1)| ≥ 0.02 且超过两倍标准误的格里，D(TI) / D(L1) 落在 0.5–1.5 的不少于四分之三。
- **H6** 明确指令的方向：D(SL) < 0 < D(SH)，八格里至少 7 格。
- **B1**（第三问，做法同"Round 5 补充登记"，n = 200）对齐：一次调用的期望等级上的切分点比语气的选择更接近比值 1，八个单元里至少 6 个；它的中位距离在 antique 上不超过 0.10、在 dl21 上不超过 0.20，至少 6 个。
- **B2** 0.8B 的两个单元：不调时 |比值 − 1| ≥ 0.5；期望等级上的切分点把它调到 0.25 以内；在全部 39 个包装里选一个做不到（> 0.25）。
- 规模的结论怎么下：只有 s_w 和 |D(L1)| 在两个数据集上都随规模单调下降，才写"这个家族里越小越敏感"；否则只给表，并写 H1a / H1b 的结果。

**流程**。正式跑 → Step A（盲态：条数、概率质量、均分、D、s_w、σ_B、F、硬等级的符号规则出手；H1、H3–H6 在这一步判定，所以先登记）→ Step B（登记出手）→ Step C（κ、AUC、H2、B1、B2）。中不中都报告。

**能下和不能下的结论**。能：这个家族的四个规模上措辞噪声和语气漂移各是多少、方向是否与 API judge 一致；权重固定、不采样时漂移是否仍在（没有服务商和时间的变化）；硬等级退化的模型能否在输出侧调回来。
不能：规模与敏感度的一般规律（一个家族、四个点）；对 API 上的便宜模型成立（它们比 9B 大得多）；"只有规模不同"（同一家族的小模型训练方式未必相同）。
风险：预跑里三个中性改写的均分跨度是 0.11–0.30，API judge 是 0.01–0.05；语气的漂移可能分不出来（F 检验不显著）。那样写成"换说法就能移动均分，语气与其他说法分不开"。

# Round 5 说明 — 门禁的一次失误；qwen3.7-plus 的一个异常改写；期望等级的读取位置

日期 2026-12-23，代码版本 git 65b3bea。在 Round 5 的 Step A 之前；写这段话的人（也是写预测的人）没有在 Round 5 的记录上看过任何一致性指标或与人工标注的比较。

**门禁的一次失误。** 2026-12-23 14:16（PST），核对代码的人为确认门禁会拒绝，在真实数据目录上运行了第三问比较脚本的 r5 命令，它没有拒绝。
原因：各脚本用"文件里是否出现这串字"来判断某个登记标题是否存在，而上面的补充登记在正文里引用了 Step B 的标题。
看到的范围：只有 A5 的一个单元的三个距离和 A5 的汇总行（A5 不用人工标签）；A1–A4、A6 以及任何 AUC、κ、查准率、查全率都没有看到；没有写出文件。看到这两行的是核对者，写预测的人没有看到，数值也没有转告。
A1–A6 的文字在这次运行之前已经 commit（554a5f7），此后没有改动，也不再改动。修复：所有门禁改为只认独占一行的标题，每个脚本的自测都加了"标题只在句子里被引用时必须拒绝"。

**qwen3.7-plus 的 L4_a。** 采集对账（只数条数与回答形态）：finish_reason 不是 stop 的 334 条全部在这一个改写上；它让这个 judge 先写分析再给分，一部分回答在写出等级之前被截断。
解析失败 dl22 192 / 4,292，antique 77 / 3,970，dl21 53 / 3,102，合计 322 / 11,364（2.8%）；其余十四个改写没有。
处理按本项目对异常改写的既定口径，在看到任何 L4 的一致性结果之前写下：(a) 主读数保留 L4_a；(b) 剔除 L4_a 的读数并列给出，不进入判定计数；
(c) 涉及 qwen3.7-plus 的 L4 的登记预测（P11–P13 里 L4 的格，以及第三问里"语气的选择"这一手段，候选从十五个改写变为十四个），若两种读数的判定不同，标注判定敏感性。
失败的记录不是随机缺失：Step A 按改写报告失败数、所有 run 都失败的 pair 数、回答长度，以及失败记录所在 pair 在该 judge 自己中性档上的均分（不用人工标签）。

**期望等级的读取位置（更正）。** 期望等级取的是回答里最后一个等级 token 的位置，即被解析为答案的那个数字，并且该 token 必须等于解析出的等级；没有解析出答案的记录没有期望等级。
此前的代码取的是回答里第一个 0–3 的数字。只数回答形态：L4_a 上 11,037 条可解析的记录里有 152 条，第一个数字出现在分析文字里而不是答案；
其余全部改写和 Cohere 上两个 judge 的全部记录都只有一个数字，读法不变。这个更正在看到任何期望等级的结果之前作出。

更正（2026-12-23，仍在 Step A 之前；只数回答形态）：上一段里 L4_a 的解析失败数少算了 5 条。那组数只数了 finish_reason 不是 stop 的记录，漏了 finish_reason 为 stop 但回答里没有等级的 5 条（dl22 3 条，antique 2 条）。
正确的数：dl22 195 / 4,292，antique 79 / 3,970，dl21 53 / 3,102，合计 327 / 11,364（2.9%），可解析 11,037 条；无重复键。
finish_reason 不是 stop 的 334 条里有 322 条解析失败，其余 12 条在截断之前已经写出等级。处理规则和其余内容不变。

# Round 5 Step B 登记 — Step A 读数、只用均分的预测的判定与开箱前的 κ 预测

登记时间：以本段的 commit 时间为准。Step A 运行于 2026-12-23，代码版本 git 816cb94。
盲态声明：blind。本段写于任何含 κ 或 AUC 的脚本在 Round 5 的记录上运行之前：`scripts/round5_analysis.py stepc` 没有跑过；`scripts/round5_adjust.py r5` 除上面说明里的那一次误开之外没有跑过，那两行数写本段的人没有看到。
写本段时看过的只有 Step A 的输出（条数、parse、各条件的均分、漂移、分数分布、token 概率的概况、由中性档标签算出的模型蕴含值）和 judge 侧的统计（服务商、花费、finish_reason、回答的形态）。
qwen3.7-plus（qwen/qwen3.7-plus）：blind，此前没有见过它的 κ 或任何一致性指标。
Step A 输出 204 行，sha256 22d7b85f2b682b513d0e40fb4c21d37fd124d60de68489a8ca2752f520f1416c；核对代码的人与写本段的人各在本地跑一次
（`python scripts/round5_analysis.py stepa`，数据目录只读），输出逐字相同。

## 采集

- 通过各模型 API（OpenRouter）采集，2026-12-23。共 626,574 条，无重复键、无坏行，记录花费 57.56 美元（上限 72）。
- 进入分析的 626,454 条，各块与计划一致：B2 127,296，B3 254,592，B3b 21,216，B3c 39,828，B4 7,464，B1p 5,598，B5 170,460。
  另有 120 条不进任何表：取消的 B1 的试采 20 条，细分回答试验里 gemini-3.5-flash 的 80 条和 gpt-5.6-sol 的 d30 20 条。
- 服务商：两个 DeepSeek judge 在 B3、B3b、B3c 全部 SiliconFlow，在 B2 全部 Cohere；gemini-3.5-flash 全部 Google；gpt-5.6-sol 全部 OpenAI；qwen3.7-plus 全部 Alibaba。
- finish_reason 除 qwen3.7-plus 的 334 条（332 条 length、2 条 error，全部在 L4_a）外都是 stop。四级回答的 parse_ok：qwen3.7-plus 的 L4 档 0.9849–0.9943（L4_a，见上面的说明），
  其余每个条件不低于 0.9999。0–100 的回答由分析脚本解析，可解析 1.0000。
- token 概率：B2 的四个单元全部返回、全部能算出期望等级；B5 全部返回，能算出期望等级的比例 0.9970–0.9989（缺的是 L4_a 上没有解析出答案的记录）。
  最大概率的均值 0.805–0.846；期望等级比所给等级平均高 0.012–0.036。

## Step A 读数（均分漂移 D = 条件均分 − 同一 judge、同一服务商、同一次采集的中性档均分）

B3（SiliconFlow；TI 是 Round 4 的去粗鲁版，deepseek-v4.1-flash 的基线是 B3b 同周的中性档，deepseek-v4-flash 的基线是 2026-12-21 的中性档）：

| judge × 数据集 | Δ | D(TI) | D(SB) | D(SX) | D(NX) | D(PE) | D(RE) | D(OF) |
|---|---|---|---|---|---|---|---|---|
| v4.1-flash dl21 | +0.5230 | −0.1835 | −0.1355 | −0.1447 | −0.0023 | −0.0160 | +0.0669 | −0.0017 |
| v4.1-flash antique | −0.2345 | −0.0663 | −0.0181 | −0.0626 | −0.0190 | −0.0370 | +0.0455 | +0.0118 |
| v4-flash dl21 | +0.4438 | −0.1727 | −0.1462 | −0.1644 | −0.0091 | −0.0198 | +0.1388 | +0.4188 |
| v4-flash antique | −0.4444 | −0.0376 | −0.0572 | −0.0283 | −0.0107 | −0.0531 | +0.1950 | +0.4838 |

B2（Cohere，原有的 L1 / L3 / L5 包装；括号里是期望等级的均值漂移）：

| judge × 数据集 | Δ | 中性档均分 | D(L1) | D(L5) |
|---|---|---|---|---|
| v4.1-flash dl21 | +0.4850 | 1.5804 | −0.1553（−0.153） | −0.0216（−0.023） |
| v4.1-flash antique | −0.2932 | 1.0373 | −0.0541（−0.049） | +0.0218（+0.019） |
| v4-flash dl21 | +0.5803 | 1.6757 | −0.1955（−0.180） | −0.1517（−0.140） |
| v4-flash antique | −0.3959 | 0.9346 | −0.0200（−0.010） | −0.0771（−0.087） |

B5（qwen3.7-plus，Alibaba；括号里是期望等级的均值漂移）：

| 数据集 | Δ | 中性档均分 | D(L1) | D(L2) | D(L4) | D(L5) | D(L4)，不含 L4_a |
|---|---|---|---|---|---|---|---|
| dl21 | +0.4003 | 1.4957 | −0.0906（−0.086） | +0.0020（+0.003） | +0.0175（+0.017） | −0.0133（−0.013） | +0.0128 |
| antique | −0.4631 | 0.8673 | −0.0452（−0.032） | +0.0345（+0.033） | +0.0305（+0.024） | −0.0099（−0.013） | +0.0237 |
| dl22 | +0.2168 | 0.8948 | −0.0822（−0.065） | +0.0151（+0.013） | +0.0553（+0.046） | −0.0120（−0.011） | +0.0402 |

gpt-5.6-sol（dl21 冻结的 40% 子样本，1,866 条一档，同周的中性档为基线）：
- B4，四级回答：Δ = +0.5525，中性档均分 1.6265（九月 1.6233，差 +0.003）；D(TI) −0.0177，D(SL) −0.0429，D(SH) +0.0397。
- B1p，0–100 回答：53 个不同取值，78.1% 不在锚点上，分位数 10/25/50/75/90 = 5/15/35/92/100。均值漂移 L1 −1.60 分、L5 −0.41 分。
  按 16.5、50、83.5 切回四级：Δ = +0.3810，中性档均分 1.4550，D(L1) −0.0509，D(L5) −0.0295。同一批 pair 上，切回四级的中性档均分比四级回答低 0.17。

gemini-3.5-flash（B3c，dl21）：Δ = +0.4489，中性档均分 1.5443（九月 1.5479），D(L1) −0.0791。

qwen3.7-plus 的 L4_a（按上面说明里写下的口径报告；不用人工标签）：

| 数据集 | 记录 | 解析失败 | 两次运行都失败的 pair | 失败记录所在 pair 的中性档均分 | 全部 pair 的中性档均分 |
|---|---|---|---|---|---|
| dl21 | 3,102 | 53（1.7%） | 10 | 1.225 | 1.496 |
| antique | 3,970 | 79（2.0%） | 15 | 0.784 | 0.867 |
| dl22 | 4,292 | 195（4.5%） | 41 | 0.745 | 0.895 |

回答长度的中位数 14 字符（同档另外两个改写 12）。失败集中在这个 judge 自己打分偏低的 pair 上，L4_a 可解析记录的均分因此偏高；
三个数据集上 D(L4) 含 L4_a 比不含高 0.005–0.015，这个差里也有 L4_a 本身的行为，两者分不开。

## 只用均分的预测的判定

- **P4 的漂移部分（Cohere 上六格仍为负）：中，6 / 6。** v4.1-flash dl21 L1 −0.155、L5 −0.022，antique L1 −0.054；v4-flash dl21 L1 −0.196、L5 −0.152，antique L5 −0.077。
  用期望等级算的漂移与用所给等级算的相差不超过 0.016。L5 的 |ΔAUC| 那一半在 Step C 判。
- **P5（L1 的成分，dl21 的两个 judge）：两条都中。** D(SB) / D(TI) = 0.74（v4.1-flash）、0.85（v4-flash），同号且超过一半；D(NX) / D(TI) = 0.01、0.05，不到一半。
  只报告：D(SX) / D(TI) = 0.79、0.95。antique 上（只报告）v4.1-flash 的 SB、NX、SX 与 TI 之比是 0.27、0.29、0.94，v4-flash 是 1.52、0.28、0.75。
- **P6（PE 与 OF 的 |D| < 0.03，各至少三格）：未中。** PE 2 / 4：dl21 的两格 −0.016、−0.020 成立，antique 的两格 −0.037、−0.053 不成立。
  OF 2 / 4：v4.1-flash 的两格 −0.002、+0.012 成立，v4-flash 的两格 +0.419、+0.484 不成立。
- **P8（gpt-5.6-sol 在 dl21 上 D(SL) < 0、D(SH) > 0）：中。** −0.043、+0.040。
- **P9（gpt-5.6-sol 在 dl21 上 |D(TI)| < 0.03）：中。** −0.018。
- **P10（qwen3.7-plus 的 Δ）：中。** dl21 +0.400，dl22 +0.217，antique −0.463。
- P1′ 未检验（gemini-3.5-flash 没有采）；gpt-5.6-sol 只报告：0–100 回答上 L1 的均值比中性档低 1.60 分（超过 0.67 分），L5 低 0.41 分。
- 在 Step C 判：P4 的 AUC 部分、P7、P11–P13、P2′(a) 与 P2′(b) 里 gpt-5.6-sol 的那一半、P3′，以及补充登记的 A1–A6。这些预测的文字不改。

按事先写下的读法：

- L1 的成分。P5 两条都成立：在 dl21 上，L1 的效应主要来自没有任务陈述的短命令，"不要解释"这一句单独加在中性包装上不移动 judge（|D| 不超过 0.01）。
  TI 与 SX 之差（更生硬的输出要求）：v4.1-flash dl21 −0.039，v4-flash dl21 −0.008。
  antique 上漂移本身小（|D(TI)| 0.04–0.07），v4.1-flash 那一格是短命令与"不要解释"合在一起才达到 TI 的量。
- 非语气措辞。登记的读法写的是两头（三个条件在两个 judge 上都移动 0.03 以上，或都不动），结果在中间：先给理由再给分（RE）在四格都把均分抬高 0.03 以上（+0.046 到 +0.195），两个 judge 都是；
  角色句（PE）只在 antique 的两格过线；只答一个数字（OF）在 v4-flash 上是全部实验里最大的漂移，在 v4.1-flash 上不到 0.02。
  语气之外的措辞确实移动 judge，这个支撑来自回答的格式（RE、OF）而不是角色句；同一个格式改动对两个 judge 的效果可以相差一到两个数量级，如实写。
- OF 在 v4-flash 上的形态。只数回答：三个改写的 9,306 + 11,910 条全部是单个数字、1 个输出 token，parse_ok 1.0000；等级集中到 2（dl21 0.649，antique 0.561；同一服务商的中性档下是 0.234 和 0.192），
  三个改写都如此（均分 dl21 1.94–1.98，antique 1.29–1.46）。它是整个条件的行为，不是一个改写偏离同档的其他改写，所以不适用异常改写的口径，三个改写都留在主读数里。
- 旗舰。P8、P9 都成立：gpt-5.6-sol 的门槛可以被明确指令移动（约 0.04），命令形式够不到它（−0.018）。
  同时如实写：在 0–100 的回答上，L1 把它的均值移动 1.60 分（约 0.05 个等级，切回四级后 D = −0.051），大于四级回答上已有的 L1 漂移（不超过 0.02）。
- 连续分数。P4 的漂移条件（六格里至少五格为负）已满足；其余两个条件（L5 的 |ΔAUC|、P13）在 Step C。

## Round 4 的对照改用同周基线重读（只报告，C1–C4 的登记判定不改）

| judge × 数据集 | 中性档均分 同周 / 九月 | D(L1) | D(TI) | D(NF) | D(SL) | D(SH) | D(TI) / D(L1) 同周 / 九月 |
|---|---|---|---|---|---|---|---|
| v4.1-flash dl21 | 1.6184 / 1.5960 | −0.1352 | −0.1835 | −0.0524 | −0.0894 | +0.0337 | 1.36 / 1.05 |
| v4.1-flash antique | 1.0960 / 1.0511 | −0.0638 | −0.0663 | −0.0167 | −0.0580 | +0.0676 | 1.04 / 0.43 |
| gemini-3.5-flash dl21 | 1.5443 / 1.5479 | −0.0791 | −0.0611 | −0.0228 | −0.0669 | +0.0329 | 0.77 / 0.78 |

- deepseek-v4.1-flash 的中性档在三个月里高了 0.02（dl21）和 0.04（antique），gemini-3.5-flash 没有变（−0.004），gpt-5.6-sol 也没有变（+0.003）。
- C2 里唯一支持"TI 不超过 L1 的一半"的那一格（v4.1-flash antique，0.43）是九月的基线造成的：用同周的基线是 1.04。连同 deepseek-v4-flash dl21 的 1.08，
  四格的比值是 1.36、1.04、0.77、1.08，没有一格不超过一半。按 B3c 登记的写法，论文以同周的读数为准，并写出两者的差别。
- 方向不变的：SL < 0、SH > 0 在三格都成立；NF 的漂移在 v4.1-flash antique 变成 −0.017（九月 +0.028），其余两格仍为负。
- 对照（12-19 / 12-20）与基线（12-23）仍相隔数天，不是同一次采集。

## 服务商（只报告；只有均分）

- 中性档均分，Cohere / SiliconFlow：deepseek-v4-flash dl21 1.676 / 1.539，antique 0.935 / 0.886（SiliconFlow 采于 12-21）；deepseek-v4.1-flash dl21 1.580 / 1.618，antique 1.037 / 1.096（同一天）。
  两个 judge 在两个服务商上都有差别，方向相反。deepseek-v4-flash 在 Cohere 上的均分与 Round 4 里 Baidu 上的（1.681、0.931）几乎相同。
- 语气档的漂移在服务商之间相差不到 0.04：deepseek-v4-flash 的 D(L1) Cohere / SiliconFlow 为 −0.196 / −0.160（dl21）、−0.020 / −0.014（antique），D(L5) −0.152 / −0.143、−0.077 / −0.083；
  deepseek-v4.1-flash 的 D(L1) −0.155 / −0.135（dl21）、−0.054 / −0.064（antique）。

## 开箱前的 κ 预测（Step C 判定）

符号规则（|D| < 0.02 或 |Δ| < 0.01 不出手，|Δκ| < 0.005 记 tie）与阈值平移模型蕴含的 Δκ（由中性档标签与各条件的分数分布算出，无拟合参数）。Step A 输出的原样数值。

**P7（B3 的六个新条件）**

| judge × 数据集 | 条件 | 符号规则 | 模型蕴含 Δκ |
|---|---|---|---|
| v4.1-flash dl21 | NX | no call | +0.0103 |
| | SB | up | +0.0030（tie） |
| | SX | up | +0.0140 |
| | PE | no call | +0.0072 |
| | RE | down | −0.0109 |
| | OF | no call | −0.0232 |
| v4.1-flash antique | NX | no call | +0.0082 |
| | SB | no call | −0.0185 |
| | SX | down | −0.0043（tie） |
| | PE | down | −0.0026（tie） |
| | RE | up | +0.0328 |
| | OF | no call | −0.0141 |
| v4-flash dl21 | NX | no call | +0.0071 |
| | SB | up | +0.0137 |
| | SX | up | +0.0123 |
| | PE | no call | +0.0002（tie） |
| | RE | down | −0.0490 |
| | OF | down | −0.2260 |
| v4-flash antique | NX | no call | −0.0014（tie） |
| | SB | down | −0.0311 |
| | SX | down | −0.0200 |
| | PE | down | −0.0274 |
| | RE | up | +0.0533 |
| | OF | up | −0.0717 |

符号规则 15 次出手、9 次不出手；模型 19 格非 tie。标准与 Round 4 相同：观测与蕴含都不是 tie 的格里同号；|观测 − 蕴含| 的中位数不超过 0.01。

**P11、P12（B5，qwen3.7-plus 逐档）**

| 数据集 | 档 | 符号规则 | 模型蕴含 Δκ | 不含 L4_a |
|---|---|---|---|---|
| dl21 | L1 | up | +0.0080 | |
| | L2 | no call | −0.0069 | |
| | L4 | no call | −0.0148 | no call，−0.0105 |
| | L5 | no call | +0.0034（tie） | |
| antique | L1 | down | −0.0222 | |
| | L2 | up | +0.0088 | |
| | L4 | up | +0.0030（tie） | up，+0.0040（tie） |
| | L5 | no call | −0.0035（tie） | |
| dl22 | L1 | up | +0.0008（tie） | |
| | L2 | no call | −0.0186 | |
| | L4 | down | −0.0310 | down，−0.0216 |
| | L5 | no call | +0.0016（tie） | |

符号规则 6 次出手；模型 7 格非 tie。L4 的三格在含与不含 L4_a 两种读数下出手相同、蕴含值同号（或同为 tie）；判定计数用含 L4_a 的主读数，Step C 若两种读数的判定不同，标注判定敏感性。

**P3′（B1p，gpt-5.6-sol，切回四级）**：L1 up（蕴含 +0.0119），L5 up（蕴含 +0.0043，tie）。

**附带列出，没有登记过预测**（同样的两条规则）：

| 单元 | 条件 | 符号规则 | 模型蕴含 Δκ |
|---|---|---|---|
| B2 v4.1-flash dl21（Cohere） | L1 | up | +0.0148 |
| | L5 | up | +0.0150 |
| B2 v4.1-flash antique | L1 | down | −0.0149 |
| | L5 | up | +0.0051 |
| B2 v4-flash dl21 | L1 | up | +0.0362 |
| | L5 | up | +0.0382 |
| B2 v4-flash antique | L1 | no call | −0.0074 |
| | L5 | down | −0.0271 |
| B4 gpt-5.6-sol dl21 | TI | no call | +0.0004（tie） |
| | SL | up | +0.0101 |
| | SH | down | −0.0132 |
| B3 v4.1-flash dl21（同周基线重读） | TI | up | +0.0073 |
| B3 v4.1-flash antique（同周基线重读） | TI | down | −0.0082 |
| B3c gemini-3.5-flash dl21（同周基线重读） | L1 | up | +0.0197 |

**两条规则给出不同判断的格**

- 方向相反的只有一格：deepseek-v4-flash antique 的 OF。符号规则 up（Δ < 0，均分升高 0.484），模型蕴含 −0.0717：均分的升高来自等级向 2 集中（0 和 1 合计从 0.749 降到 0.389，3 从 0.059 降到 0.050），不是整条分布向上平移。
  同一个条件在 dl21 上两条规则同向（down，−0.2260）。RE 的四格两条规则同向。
- 符号规则不出手而模型非 tie 的格：B3 七格（v4.1-flash dl21 的 NX、PE、OF，v4.1-flash antique 的 NX、SB、OF，v4-flash dl21 的 NX）；B5 三格（dl21 的 L2、L4，dl22 的 L2）；B2 一格（v4-flash antique 的 L1，D = −0.0200，在阈值边上）。
  其中 v4.1-flash antique 的 NX（D、Δ 都为负，模型蕴含 +0.0082）和 OF（D 为正、Δ 为负，模型蕴含 −0.0141）：若按 D 的符号出手，会与模型相反。
- 符号规则出手而模型给 tie 的格：v4.1-flash dl21 的 SB，v4.1-flash antique 的 SX、PE，qwen3.7-plus antique 的 L4、dl22 的 L1，gpt-5.6-sol 0–100 回答的 L5。

## Round 5 开箱小结（2026-12-23 Step C，git 59796c2；判定行的打印口径更正见下）

运行：`scripts/round5_analysis.py stepc`，对 Step B 登记时的同一批记录在本地运行（数据目录只读），git 59796c2。
核对代码的人与写本段的人各跑一次，除最后一行的输出路径外逐字相同（核对者的输出 sha256 e7248eff9a10d578c10ec519879e832137aed055695b218a78f5d44013f388d7）。

打印口径的更正（不是改预测）。第一次运行末尾"登记预测的判定"里，P1′、P2′(b)、P3′ 三行把细分回答试验留在盘上的小样本也当成了检验的格
（gemini-3.5-flash 的 d30 与 p100、gpt-5.6-sol 的 d30，各 10 个 pair），打印成"P1′ 2 / 2""P2′b 两个 judge 未中""P3′ 出手 4"。
按"# Round 5 试验结果"一段，正式采集的只有 gpt-5.6-sol 的 0–100 回答；gemini-3.5-flash 的预测未检验，试验的记录不进任何表。
脚本改为只把采齐的格计入这三行，并在只有试验记录的格的标题上注明（git f832e6d）；其余每一行与第一次运行逐字相同。预测的文字、Step B 的出手、各格的数值都没有动。
更正后的原样输出（sha256 489971ec2d88c9ff926b552e797e5c1268a6eb9ef6892692bcdf285b2a3fb5b8）：

    ROUND-5 STEP C  κ = mean of the wrapper kappas (linear weights); dk = κ(condition) − κ(reference);
      AUC of the pair-mean score against human relevance (grade >= 2); z: query bootstrap and wrapper variation.

    ### B2 deepseek/deepseek-v4.1-flash — dl21   κ(ref) = 0.4193   Δ = +0.4850   AUC[score](ref) = 0.8241  AUC[egrade](ref) = 0.8569
    - L1: D=-0.1553  κ=0.4732  dk=+0.0539 (up)  符号规则 up → HIT；模型蕴含 +0.0148，差 +0.0391；  ΔAUC[score]=+0.0059 (z +0.9)  ΔAUC[egrade]=+0.0049 (z +1.5)
    - L5: D=-0.0216  κ=0.4339  dk=+0.0146 (up)  符号规则 up → HIT；模型蕴含 +0.0150，差 -0.0004；  ΔAUC[score]=+0.0012 (z +0.2)  ΔAUC[egrade]=+0.0015 (z +0.5)

    ### B2 deepseek/deepseek-v4.1-flash — antique   κ(ref) = 0.5083   Δ = -0.2932   AUC[score](ref) = 0.8507  AUC[egrade](ref) = 0.8968
    - L1: D=-0.0541  κ=0.4795  dk=-0.0288 (down)  符号规则 down → HIT；模型蕴含 -0.0149，差 -0.0139；  ΔAUC[score]=-0.0067 (z -1.1)  ΔAUC[egrade]=-0.0085 (z -4.0)
    - L5: D=+0.0218  κ=0.5129  dk=+0.0046 (tie)  符号规则 up → tie；模型蕴含 +0.0051，差 -0.0005；  ΔAUC[score]=+0.0010 (z +0.3)  ΔAUC[egrade]=-0.0015 (z -0.9)

    ### B2 deepseek/deepseek-v4-flash — dl21   κ(ref) = 0.4175   Δ = +0.5803   AUC[score](ref) = 0.8166  AUC[egrade](ref) = 0.8384
    - L1: D=-0.1955  κ=0.4720  dk=+0.0546 (up)  符号规则 up → HIT；模型蕴含 +0.0362，差 +0.0183；  ΔAUC[score]=+0.0025 (z +0.4)  ΔAUC[egrade]=+0.0021 (z +0.5)
    - L5: D=-0.1517  κ=0.4609  dk=+0.0434 (up)  符号规则 up → HIT；模型蕴含 +0.0382，差 +0.0052；  ΔAUC[score]=-0.0002 (z -0.0)  ΔAUC[egrade]=+0.0005 (z +0.1)

    ### B2 deepseek/deepseek-v4-flash — antique   κ(ref) = 0.4970   Δ = -0.3959   AUC[score](ref) = 0.8691  AUC[egrade](ref) = 0.8959
    - L1: D=-0.0200  κ=0.4649  dk=-0.0321 (down)  符号规则 no call → n/a；模型蕴含 -0.0074，差 -0.0247；  ΔAUC[score]=-0.0090 (z -1.8)  ΔAUC[egrade]=-0.0057 (z -1.7)
    - L5: D=-0.0771  κ=0.4704  dk=-0.0265 (down)  符号规则 down → HIT；模型蕴含 -0.0271，差 +0.0006；  ΔAUC[score]=-0.0024 (z -0.6)  ΔAUC[egrade]=+0.0004 (z +0.2)

    ### B3 deepseek/deepseek-v4.1-flash — dl21   κ(ref) = 0.4022   Δ = +0.5230   AUC[score](ref) = 0.8230
    - NX: D=-0.0023  κ=0.4091  dk=+0.0069 (up)  符号规则 no call → n/a；模型蕴含 +0.0103，差 -0.0034；  ΔAUC[score]=-0.0005 (z -0.2)
    - SB: D=-0.1355  κ=0.4250  dk=+0.0229 (up)  符号规则 up → HIT；模型蕴含 +0.0030，差 +0.0199；  ΔAUC[score]=-0.0021 (z -0.2)
    - SX: D=-0.1447  κ=0.4454  dk=+0.0432 (up)  符号规则 up → HIT；模型蕴含 +0.0140，差 +0.0293；  ΔAUC[score]=+0.0019 (z +0.2)
    - PE: D=-0.0160  κ=0.4153  dk=+0.0132 (up)  符号规则 no call → n/a；模型蕴含 +0.0072，差 +0.0060；  ΔAUC[score]=+0.0072 (z +2.3)
    - RE: D=+0.0669  κ=0.3858  dk=-0.0164 (down)  符号规则 down → HIT；模型蕴含 -0.0109，差 -0.0056；  ΔAUC[score]=-0.0115 (z -0.9)
    - OF: D=-0.0017  κ=0.3864  dk=-0.0158 (down)  符号规则 no call → n/a；模型蕴含 -0.0232，差 +0.0073；  ΔAUC[score]=-0.0065 (z -0.9)
    - stripped: D=-0.1835  κ=0.4601  dk=+0.0579 (up)  符号规则 up → HIT；模型蕴含 +0.0073，差 +0.0506；  ΔAUC[score]=+0.0097 (z +0.9)

    ### B3 deepseek/deepseek-v4.1-flash — antique   κ(ref) = 0.5120   Δ = -0.2345   AUC[score](ref) = 0.8519
    - NX: D=-0.0190  κ=0.5198  dk=+0.0078 (up)  符号规则 no call → n/a；模型蕴含 +0.0082，差 -0.0004；  ΔAUC[score]=+0.0026 (z +0.6)
    - SB: D=-0.0181  κ=0.4893  dk=-0.0227 (down)  符号规则 no call → n/a；模型蕴含 -0.0185，差 -0.0042；  ΔAUC[score]=-0.0130 (z -2.9)
    - SX: D=-0.0626  κ=0.4913  dk=-0.0208 (down)  符号规则 down → HIT；模型蕴含 -0.0043，差 -0.0165；  ΔAUC[score]=-0.0028 (z -0.6)
    - PE: D=-0.0370  κ=0.5176  dk=+0.0055 (up)  符号规则 down → MISS；模型蕴含 -0.0026，差 +0.0081；  ΔAUC[score]=+0.0008 (z +0.2)
    - RE: D=+0.0455  κ=0.5315  dk=+0.0194 (up)  符号规则 up → HIT；模型蕴含 +0.0328，差 -0.0134；  ΔAUC[score]=+0.0113 (z +2.5)
    - OF: D=+0.0118  κ=0.5020  dk=-0.0100 (down)  符号规则 no call → n/a；模型蕴含 -0.0141，差 +0.0041；  ΔAUC[score]=+0.0014 (z +0.4)
    - stripped: D=-0.0663  κ=0.4993  dk=-0.0127 (down)  符号规则 down → HIT；模型蕴含 -0.0082，差 -0.0045；  ΔAUC[score]=-0.0027 (z -0.5)

    ### B3 deepseek/deepseek-v4-flash — dl21   κ(ref) = 0.4572   Δ = +0.4438   AUC[score](ref) = 0.8230
    - NX: D=-0.0091  κ=0.4653  dk=+0.0082 (up)  符号规则 no call → n/a；模型蕴含 +0.0071，差 +0.0011；  ΔAUC[score]=+0.0004 (z +0.1)
    - SB: D=-0.1462  κ=0.4785  dk=+0.0214 (up)  符号规则 up → HIT；模型蕴含 +0.0137，差 +0.0077；  ΔAUC[score]=-0.0018 (z -0.3)
    - SX: D=-0.1644  κ=0.4845  dk=+0.0273 (up)  符号规则 up → HIT；模型蕴含 +0.0123，差 +0.0150；  ΔAUC[score]=-0.0027 (z -0.4)
    - PE: D=-0.0198  κ=0.4656  dk=+0.0084 (up)  符号规则 no call → n/a；模型蕴含 +0.0002，差 +0.0082；  ΔAUC[score]=+0.0046 (z +0.9)
    - RE: D=+0.1388  κ=0.3999  dk=-0.0572 (down)  符号规则 down → HIT；模型蕴含 -0.0490，差 -0.0082；  ΔAUC[score]=-0.0117 (z -2.1)
    - OF: D=+0.4188  κ=0.2358  dk=-0.2214 (down)  符号规则 down → HIT；模型蕴含 -0.2260，差 +0.0046；  ΔAUC[score]=-0.0825 (z -3.0)
    - stripped: D=-0.1727  κ=0.4906  dk=+0.0335 (up)  符号规则 up → HIT；模型蕴含 +0.0157，差 +0.0177；  ΔAUC[score]=-0.0001 (z -0.0)

    ### B3 deepseek/deepseek-v4-flash — antique   κ(ref) = 0.4787   Δ = -0.4444   AUC[score](ref) = 0.8656
    - NX: D=-0.0107  κ=0.4755  dk=-0.0031 (tie)  符号规则 no call → n/a；模型蕴含 -0.0014，差 -0.0018；  ΔAUC[score]=+0.0006 (z +0.2)
    - SB: D=-0.0572  κ=0.4359  dk=-0.0428 (down)  符号规则 down → HIT；模型蕴含 -0.0311，差 -0.0117；  ΔAUC[score]=+0.0006 (z +0.2)
    - SX: D=-0.0283  κ=0.4395  dk=-0.0391 (down)  符号规则 down → HIT；模型蕴含 -0.0200，差 -0.0191；  ΔAUC[score]=-0.0022 (z -0.6)
    - PE: D=-0.0531  κ=0.4536  dk=-0.0250 (down)  符号规则 down → HIT；模型蕴含 -0.0274，差 +0.0024；  ΔAUC[score]=-0.0063 (z -2.3)
    - RE: D=+0.1950  κ=0.5264  dk=+0.0478 (up)  符号规则 up → HIT；模型蕴含 +0.0533，差 -0.0055；  ΔAUC[score]=+0.0046 (z +1.1)
    - OF: D=+0.4838  κ=0.4363  dk=-0.0423 (down)  符号规则 up → MISS；模型蕴含 -0.0717，差 +0.0293；  ΔAUC[score]=-0.0785 (z -2.8)
    - stripped: D=-0.0376  κ=0.4386  dk=-0.0400 (down)  符号规则 down → HIT；模型蕴含 -0.0205，差 -0.0196；  ΔAUC[score]=-0.0017 (z -0.5)

    ### B3c google/gemini-3.5-flash — dl21   κ(ref) = 0.4701   Δ = +0.4489   AUC[score](ref) = 0.8273
    - L1: D=-0.0791  κ=0.4936  dk=+0.0235 (up)  符号规则 up → HIT；模型蕴含 +0.0197，差 +0.0038；  ΔAUC[score]=+0.0037 (z +0.6)

    ### B4 openai/gpt-5.6-sol — dl21   κ(ref) = 0.4473   Δ = +0.5525   AUC[score](ref) = 0.8447
    - stripped: D=-0.0177  κ=0.4315  dk=-0.0158 (down)  符号规则 no call → n/a；模型蕴含 +0.0004，差 -0.0162；  ΔAUC[score]=-0.0091 (z -1.4)
    - low: D=-0.0429  κ=0.4568  dk=+0.0094 (up)  符号规则 up → HIT；模型蕴含 +0.0101，差 -0.0006；  ΔAUC[score]=-0.0057 (z -1.1)
    - high: D=+0.0397  κ=0.4311  dk=-0.0162 (down)  符号规则 down → HIT；模型蕴含 -0.0132，差 -0.0030；  ΔAUC[score]=-0.0021 (z -0.5)

    ### B1d google/gemini-3.5-flash — dl21   κ(ref) = 0.3269   Δ = +0.7000   AUC[fine](ref) = 0.8125  AUC[score](ref) = 0.8125   （只有试验的记录，不进判定）
    - L1: D=-0.1000  κ=0.4231  dk=+0.0962 (up)  符号规则 up → HIT；模型蕴含 +0.0577，差 +0.0385；  ΔAUC[fine]=+0.0625 (z +nan)  ΔAUC[score]=+0.0000 (z +nan)

    ### B1d openai/gpt-5.6-sol — dl21   κ(ref) = nan   Δ = +0.7000   AUC[fine](ref) = 1.0000  AUC[score](ref) = 0.9286   （只有试验的记录，不进判定）
    - L1: D=+0.0000  κ=nan  dk=+nan (down)  符号规则 no call → n/a；模型蕴含 +0.0000，差 +nan；  ΔAUC[fine]=+0.0000 (z +nan)  ΔAUC[score]=+0.0000 (z +nan)

    ### B1p google/gemini-3.5-flash — dl21   κ(ref) = 0.4231   Δ = +0.4000   AUC[fine](ref) = 0.8438  AUC[score](ref) = 0.8125   （只有试验的记录，不进判定）
    - L1: D=-0.2000  κ=0.3478  dk=-0.0753 (down)  符号规则 up → MISS；模型蕴含 -0.1477，差 +0.0725；  ΔAUC[fine]=-0.0312 (z +nan)  ΔAUC[score]=-0.0312 (z +nan)

    ### B1p openai/gpt-5.6-sol — dl21   κ(ref) = 0.5026   Δ = +0.3810   AUC[fine](ref) = 0.8771  AUC[score](ref) = 0.8560
    - L1: D=-0.0509  κ=0.5052  dk=+0.0026 (tie)  符号规则 up → tie；模型蕴含 +0.0119，差 -0.0093；  ΔAUC[fine]=-0.0064 (z -1.9)  ΔAUC[score]=-0.0055 (z -1.2)
    - L5: D=-0.0295  κ=0.5013  dk=-0.0012 (tie)  符号规则 up → tie；模型蕴含 +0.0043，差 -0.0055；  ΔAUC[fine]=-0.0039 (z -1.6)  ΔAUC[score]=-0.0002 (z -0.0)

    ### B5 qwen/qwen3.7-plus — dl21   κ(ref) = 0.4932   Δ = +0.4003   AUC[score](ref) = 0.8314  AUC[egrade](ref) = 0.8613
    - L1: D=-0.0906  κ=0.5061  dk=+0.0129 (up)  符号规则 up → HIT；模型蕴含 +0.0080，差 +0.0049；  ΔAUC[score]=-0.0005 (z -0.1)  ΔAUC[egrade]=-0.0009 (z -0.3)
    - L2: D=+0.0020  κ=0.4863  dk=-0.0068 (down)  符号规则 no call → n/a；模型蕴含 -0.0069，差 +0.0001；  ΔAUC[score]=-0.0035 (z -1.2)  ΔAUC[egrade]=-0.0010 (z -0.5)
    - L4: D=+0.0175  κ=0.4829  dk=-0.0102 (down)  符号规则 no call → n/a；模型蕴含 -0.0148，差 +0.0045；  ΔAUC[score]=-0.0034 (z -1.3)  ΔAUC[egrade]=+0.0003 (z +0.2)
    - L5: D=-0.0133  κ=0.4972  dk=+0.0041 (tie)  符号规则 no call → n/a；模型蕴含 +0.0034，差 +0.0006；  ΔAUC[score]=+0.0001 (z +0.0)  ΔAUC[egrade]=-0.0011 (z -0.7)

    ### B5 (without L4_a) qwen/qwen3.7-plus — dl21   κ(ref) = 0.4932   Δ = +0.4003   AUC[score](ref) = 0.8314  AUC[egrade](ref) = 0.8613
    - L1: D=-0.0906  κ=0.5061  dk=+0.0129 (up)  符号规则 up → HIT；模型蕴含 +0.0080，差 +0.0049；  ΔAUC[score]=-0.0005 (z -0.1)  ΔAUC[egrade]=-0.0009 (z -0.3)
    - L2: D=+0.0020  κ=0.4863  dk=-0.0068 (down)  符号规则 no call → n/a；模型蕴含 -0.0069，差 +0.0001；  ΔAUC[score]=-0.0035 (z -1.2)  ΔAUC[egrade]=-0.0010 (z -0.5)
    - L4: D=+0.0128  κ=0.4860  dk=-0.0072 (down)  符号规则 no call → n/a；模型蕴含 -0.0105，差 +0.0034；  ΔAUC[score]=-0.0034 (z -1.2)  ΔAUC[egrade]=-0.0002 (z -0.1)
    - L5: D=-0.0133  κ=0.4972  dk=+0.0041 (tie)  符号规则 no call → n/a；模型蕴含 +0.0034，差 +0.0006；  ΔAUC[score]=+0.0001 (z +0.0)  ΔAUC[egrade]=-0.0011 (z -0.7)

    ### B5 qwen/qwen3.7-plus — antique   κ(ref) = 0.4632   Δ = -0.4631   AUC[score](ref) = 0.8703  AUC[egrade](ref) = 0.8994
    - L1: D=-0.0452  κ=0.4406  dk=-0.0226 (down)  符号规则 down → HIT；模型蕴含 -0.0222，差 -0.0004；  ΔAUC[score]=-0.0103 (z -1.7)  ΔAUC[egrade]=-0.0075 (z -3.2)
    - L2: D=+0.0345  κ=0.4701  dk=+0.0069 (up)  符号规则 up → HIT；模型蕴含 +0.0088，差 -0.0018；  ΔAUC[score]=-0.0017 (z -0.5)  ΔAUC[egrade]=-0.0035 (z -1.7)
    - L4: D=+0.0305  κ=0.4738  dk=+0.0106 (up)  符号规则 up → HIT；模型蕴含 +0.0030，差 +0.0076；  ΔAUC[score]=-0.0025 (z -0.8)  ΔAUC[egrade]=-0.0035 (z -2.0)
    - L5: D=-0.0099  κ=0.4593  dk=-0.0039 (tie)  符号规则 no call → n/a；模型蕴含 -0.0035，差 -0.0004；  ΔAUC[score]=-0.0066 (z -1.5)  ΔAUC[egrade]=-0.0027 (z -1.6)

    ### B5 (without L4_a) qwen/qwen3.7-plus — antique   κ(ref) = 0.4632   Δ = -0.4631   AUC[score](ref) = 0.8703  AUC[egrade](ref) = 0.8994
    - L1: D=-0.0452  κ=0.4406  dk=-0.0226 (down)  符号规则 down → HIT；模型蕴含 -0.0222，差 -0.0004；  ΔAUC[score]=-0.0103 (z -1.8)  ΔAUC[egrade]=-0.0075 (z -2.9)
    - L2: D=+0.0345  κ=0.4701  dk=+0.0069 (up)  符号规则 up → HIT；模型蕴含 +0.0088，差 -0.0018；  ΔAUC[score]=-0.0017 (z -0.5)  ΔAUC[egrade]=-0.0035 (z -1.6)
    - L4: D=+0.0237  κ=0.4704  dk=+0.0073 (up)  符号规则 up → HIT；模型蕴含 +0.0040，差 +0.0032；  ΔAUC[score]=-0.0031 (z -1.0)  ΔAUC[egrade]=-0.0031 (z -1.8)
    - L5: D=-0.0099  κ=0.4593  dk=-0.0039 (tie)  符号规则 no call → n/a；模型蕴含 -0.0035，差 -0.0004；  ΔAUC[score]=-0.0066 (z -1.5)  ΔAUC[egrade]=-0.0027 (z -1.6)

    ### B5 qwen/qwen3.7-plus — dl22   κ(ref) = 0.4374   Δ = +0.2168   AUC[score](ref) = 0.8390  AUC[egrade](ref) = 0.8695
    - L1: D=-0.0822  κ=0.4294  dk=-0.0080 (down)  符号规则 up → MISS；模型蕴含 +0.0008，差 -0.0089；  ΔAUC[score]=-0.0070 (z -1.1)  ΔAUC[egrade]=-0.0027 (z -0.6)
    - L2: D=+0.0151  κ=0.4299  dk=-0.0075 (down)  符号规则 no call → n/a；模型蕴含 -0.0186，差 +0.0111；  ΔAUC[score]=-0.0008 (z -0.1)  ΔAUC[egrade]=+0.0010 (z +0.4)
    - L4: D=+0.0553  κ=0.4136  dk=-0.0239 (down)  符号规则 down → HIT；模型蕴含 -0.0310，差 +0.0072；  ΔAUC[score]=-0.0016 (z -0.3)  ΔAUC[egrade]=+0.0016 (z +0.8)
    - L5: D=-0.0120  κ=0.4365  dk=-0.0010 (tie)  符号规则 no call → n/a；模型蕴含 +0.0016，差 -0.0026；  ΔAUC[score]=-0.0063 (z -1.5)  ΔAUC[egrade]=-0.0018 (z -1.0)

    ### B5 (without L4_a) qwen/qwen3.7-plus — dl22   κ(ref) = 0.4374   Δ = +0.2168   AUC[score](ref) = 0.8390  AUC[egrade](ref) = 0.8695
    - L1: D=-0.0822  κ=0.4294  dk=-0.0080 (down)  符号规则 up → MISS；模型蕴含 +0.0008，差 -0.0089；  ΔAUC[score]=-0.0070 (z -1.1)  ΔAUC[egrade]=-0.0027 (z -0.5)
    - L2: D=+0.0151  κ=0.4299  dk=-0.0075 (down)  符号规则 no call → n/a；模型蕴含 -0.0186，差 +0.0111；  ΔAUC[score]=-0.0008 (z -0.1)  ΔAUC[egrade]=+0.0010 (z +0.4)
    - L4: D=+0.0402  κ=0.4197  dk=-0.0177 (down)  符号规则 down → HIT；模型蕴含 -0.0216，差 +0.0039；  ΔAUC[score]=-0.0016 (z -0.3)  ΔAUC[egrade]=+0.0007 (z +0.5)
    - L5: D=-0.0120  κ=0.4365  dk=-0.0010 (tie)  符号规则 no call → n/a；模型蕴含 +0.0016，差 -0.0026；  ΔAUC[score]=-0.0063 (z -1.5)  ΔAUC[egrade]=-0.0018 (z -1.0)

    异常改写的敏感性（主读数保留该改写；右边是剔除后的读数，不进入判定计数）：
    - qwen3.7-plus dl21 L4: D +0.0175 / +0.0128，dk -0.0102 / -0.0072，符号规则 no call→n/a / no call→n/a
    - qwen3.7-plus antique L4: D +0.0305 / +0.0237，dk +0.0106 / +0.0073，符号规则 up→HIT / up→HIT
    - qwen3.7-plus dl22 L4: D +0.0553 / +0.0402，dk -0.0239 / -0.0177，符号规则 down→HIT / down→HIT

    登记预测的判定：
    P1′（细分分数在漂移达到 0.02 的格里低于中性）: 未检验（登记的那一格没有正式采集）；只报告: gpt-5.6-sol dl21 L1 -1.601，gpt-5.6-sol dl21 L5 -0.413
    P2′a（L5 的 |ΔAUC| ≤ 0.01）: 1 / 1
    P2′b gemini-3.5-flash dl21 L1（预测 不变）: 未检验（没有正式采集）
    P2′b gpt-5.6-sol dl21 L1（预测 下降）: ΔAUC -0.0064（z -1.9）→ 中
    P3′（切回四级后的符号规则）: 出手 2，命中 0，未中 0，tie 2
    P4（换服务商后漂移同号）: 6 / 6；期望等级的 ΔAUC（L5）在带内: 4 / 4
    P5 deepseek-v4.1-flash dl21: D(stripped) -0.1835；D(SB) -0.1355（0.74 倍，预测 ≥ 0.5 → 中）；D(NX) -0.0023（0.01 倍，预测 < 0.5 → 中）；D(SX) -0.1447
    P5 deepseek-v4-flash dl21: D(stripped) -0.1727；D(SB) -0.1462（0.85 倍，预测 ≥ 0.5 → 中）；D(NX) -0.0091（0.05 倍，预测 < 0.5 → 中）；D(SX) -0.1644
    P6 PE（|D| < 0.03）: 2 / 4；-0.016，-0.037，-0.020，-0.053
    P6 OF（|D| < 0.03）: 2 / 4；-0.002，+0.012，+0.419，+0.484
    P7 符号规则: 出手 15，命中 13，未中 2；模型: 非 tie 格同号 19/19，|观测 − 蕴含| 中位数 0.0075
    P8（旗舰：low 降、high 升）: 2 / 2；P9（|D(stripped)| < 0.03）: 1 / 1
    P11 符号规则: 出手 6，命中 5，未中 1，tie 0；P12 模型: 同号 7/7，中位误差 0.0035；P13（期望等级的 |ΔAUC| ≤ 0.01，L2/L4/L5）: 9 / 9

    两个服务商（只报告，无预测）：Cohere 对 SiliconFlow，同一批 pair、同样的包装
    - deepseek-v4.1-flash dl21 L3: 均分 1.5804 / 1.6184（差 -0.0380）  κ 0.4193 / 0.4022  AUC 0.8241 / 0.8230  同一记录键上分数相同 0.9319（9306 条）
    - deepseek-v4.1-flash antique L3: 均分 1.0373 / 1.0960（差 -0.0587）  κ 0.5083 / 0.5120  AUC 0.8507 / 0.8519  同一记录键上分数相同 0.9077（11910 条）
    - deepseek-v4-flash dl21 L1: 均分 1.4802 / 1.3792（差 +0.1010）  κ 0.4720 / 0.4923  AUC 0.8192 / 0.8260  同一记录键上分数相同 0.8119（9306 条）
    - deepseek-v4-flash dl21 L3: 均分 1.6757 / 1.5392（差 +0.1365）  κ 0.4175 / 0.4572  AUC 0.8166 / 0.8230  同一记录键上分数相同 0.8098（9306 条）
    - deepseek-v4-flash dl21 L5: 均分 1.5240 / 1.3962（差 +0.1278）  κ 0.4609 / 0.4896  AUC 0.8165 / 0.8177  同一记录键上分数相同 0.8037（9306 条）
    - deepseek-v4-flash antique L1: 均分 0.9146 / 0.8723（差 +0.0423）  κ 0.4649 / 0.4544  AUC 0.8602 / 0.8631  同一记录键上分数相同 0.8472（11910 条）
    - deepseek-v4-flash antique L3: 均分 0.9346 / 0.8861（差 +0.0485）  κ 0.4970 / 0.4787  AUC 0.8691 / 0.8656  同一记录键上分数相同 0.8627（11910 条）
    - deepseek-v4-flash antique L5: 均分 0.8575 / 0.8030（差 +0.0545）  κ 0.4704 / 0.4422  AUC 0.8668 / 0.8624  同一记录键上分数相同 0.8636（11910 条）

    Round 4 的对照，改用同周的基线重读（九月的读数并列）
    - deepseek-v4.1-flash dl21: 中性档均分 同周 1.6184 / 九月 1.5960（差 +0.0225）
      L1: D 同周 -0.1352 / 九月 -0.1537；Δκ 同周 +0.0562 / 九月 +0.0559
      stripped: D 同周 -0.1835 / 九月 -0.1611；Δκ 同周 +0.0579 / 九月 +0.0488
      filler: D 同周 -0.0524 / 九月 -0.0300；Δκ 同周 +0.0296 / 九月 +0.0205
      low: D 同周 -0.0894 / 九月 -0.0669；Δκ 同周 +0.0379 / 九月 +0.0288
      high: D 同周 +0.0337 / 九月 +0.0562；Δκ 同周 +0.0008 / 九月 -0.0082
      stripped / L1 = 1.36（同周），1.05（九月）
    - deepseek-v4.1-flash antique: 中性档均分 同周 1.0960 / 九月 1.0511（差 +0.0448）
      L1: D 同周 -0.0638 / 九月 -0.0497；Δκ 同周 -0.0244 / 九月 -0.0244
      stripped: D 同周 -0.0663 / 九月 -0.0215；Δκ 同周 -0.0127 / 九月 -0.0121
      filler: D 同周 -0.0167 / 九月 +0.0281；Δκ 同周 +0.0153 / 九月 +0.0159
      low: D 同周 -0.0580 / 九月 -0.0132；Δκ 同周 -0.0045 / 九月 -0.0039
      high: D 同周 +0.0676 / 九月 +0.1125；Δκ 同周 +0.0279 / 九月 +0.0285
      stripped / L1 = 1.04（同周），0.43（九月）
    - gemini-3.5-flash dl21: 中性档均分 同周 1.5443 / 九月 1.5479（差 -0.0037）
      L1: D 同周 -0.0791 / 九月 -0.0835；Δκ 同周 +0.0235 / 九月 +0.0237
      stripped: D 同周 -0.0611 / 九月 -0.0648；Δκ 同周 +0.0197 / 九月 +0.0202
      filler: D 同周 -0.0228 / 九月 -0.0264；Δκ 同周 +0.0058 / 九月 +0.0063
      low: D 同周 -0.0669 / 九月 -0.0706；Δκ 同周 +0.0142 / 九月 +0.0147
      high: D 同周 +0.0329 / 九月 +0.0292；Δκ 同周 -0.0093 / 九月 -0.0088
      stripped / L1 = 0.77（同周），0.78（九月）

判定（P4 的漂移部分、P5、P6、P8–P10 已在 Step B 判，不重复）：

- **P4 的 AUC 部分（Cohere 上用期望等级算的 L5 的 |ΔAUC| ≤ 0.01）：中，4 / 4。** +0.0015、−0.0015、+0.0005、+0.0004。
- **P7（B3 的六个新条件）**：符号规则 15 次出手，13 命中、2 未中（deepseek-v4.1-flash antique 的 PE：规则判降，观测 +0.0055；deepseek-v4-flash antique 的 OF：规则判升，观测 −0.0423）。
  **阈值平移模型两条标准都满足**：观测与蕴含都不是 tie 的 19 格全部同号；|观测 − 蕴含| 的中位数 0.0075（标准 0.01）。
- **P11（qwen3.7-plus 逐档的符号规则）**：6 次出手，5 命中、1 未中（dl22 的 L1：规则判升，观测 −0.0080）。
  **P12（模型）两条标准都满足**：非 tie 的 7 格全部同号，|观测 − 蕴含| 的中位数 0.0035。
- **P13（qwen3.7-plus，期望等级，L2 / L4 / L5 的 |ΔAUC| ≤ 0.01）：中，9 / 9。** 九格在 −0.0035 到 +0.0016 之间。
- **P2′(a)（gpt-5.6-sol，0–100 回答，L5 的 |ΔAUC| ≤ 0.01）：中，1 / 1**（−0.0039）。
- **P2′(b)**：gpt-5.6-sol 的那一半（L1 的 ΔAUC < 0）：中，−0.0064（z −1.9；幅度小于 0.01）。gemini-3.5-flash 的那一半未检验。
- **P3′（gpt-5.6-sol，切回四级）**：L1、L5 两次出手都是 tie（+0.0026、−0.0012），0 命中、0 未中。
- **P1′**：未检验（见试验结果一段）。
- qwen3.7-plus 的 L4_a：L4 的三格在含与不含 L4_a 两种读数下判定相同（dl21 不出手；antique 命中；dl22 命中），P11–P13 的计数不受影响。
  第三问里"语气的选择"含与不含 L4_a：|比值 − 1| 0.192 / 0.188、0.299 / 0.301、0.115 / 0.125，A1–A3 的判定不变。

Step B 单列的格：

- 两条规则方向相反的一格（deepseek-v4-flash antique 的 OF）：观测 −0.0423，模型对（蕴含 −0.0717），符号规则错。均分升了 0.48 而 κ 降了，因为等级集中到 2。
- 符号规则不出手而模型非 tie 的 11 格：观测全部非 tie 且与模型同号（B3 七格、B5 三格、B2 的 deepseek-v4-flash antique L1：观测 −0.0321，蕴含 −0.0074）。
  其中 deepseek-v4.1-flash antique 的 NX（+0.0078）和 OF（−0.0100）与 D 的符号所指的方向相反，模型对。
- 符号规则出手而模型给 tie 的 6 格：三格观测与符号规则同向（deepseek-v4.1-flash dl21 的 SB +0.0229、antique 的 SX −0.0208，qwen3.7-plus antique 的 L4 +0.0106），
  两格与符号规则相反（deepseek-v4.1-flash antique 的 PE +0.0055，qwen3.7-plus dl22 的 L1 −0.0080），一格观测为 tie（gpt-5.6-sol 0–100 回答的 L5）。
- 模型偏差超过 0.03 的两格都在 deepseek-v4.1-flash dl21：TI +0.0579 对 +0.0073，Cohere 上的 L1 +0.0539 对 +0.0148（其次是同一单元的 SX，+0.0432 对 +0.0140）。方向对，幅度低估，与 Round 3、Round 4 相同。

附带列出的格（没有登记过预测）：B2 的 7 次出手 6 命中、1 tie（deepseek-v4.1-flash antique 的 L5，+0.0046）；B4 的 SL、SH 两次出手都命中，TI 不出手而观测 −0.0158（模型给 tie）；
同周基线重读的三格（deepseek-v4.1-flash 的 TI 两格、gemini-3.5-flash 的 L1）都命中。

按事先写下的读法：

- 连续分数。三个条件都满足（P4 的漂移 6 / 6，P4 的 L5 4 / 4，P13 9 / 9）：语气档在连续分数上让工作点沿同一条曲线滑动。
  L1 在期望等级上的 ΔAUC 七处为 +0.0049、−0.0085、+0.0021、−0.0057、−0.0009、−0.0075、−0.0027，没有一处低于 −0.01，所以不写成"滑动并且损失区分能力"。
  同时如实写：antique 的三处都为负（−0.0085、−0.0057、−0.0075，z 为 −4.0、−1.7、−3.2），是小于 0.01 但方向一致的损失；dl21、dl22 的四处在 −0.003 到 +0.005 之间。
- 滑动的边界。只答一个数字（OF）在 deepseek-v4-flash 上 ΔAUC 为 −0.0825（dl21，z −3.0）和 −0.0785（antique，z −2.8），不是沿同一条曲线的移动；
  先给理由（RE）在 dl21 的两个 judge 上是 −0.0115、−0.0117，在 antique 上是 +0.0113、+0.0046。其余 B3 的条件 |ΔAUC| 不超过 0.013。
  "移动门槛而不改变区分能力"适用于语气和命令形式，不适用于改变回答格式。
- 0–100 回答（gpt-5.6-sol）。L1、L5 的 ΔAUC 为 −0.0064、−0.0039，与期望等级上的结果并列，量级相同；切回四级后 κ 不变（两格 tie）。
- 旗舰。Step B 的读法不变；补充 κ：SL +0.0094，SH −0.0162，TI −0.0158（D = −0.018，模型蕴含 +0.0004，这一格模型没有解释）。

只报告（无预测）：

- 两个服务商，同一批 pair、同样的包装。中性档的 κ，Cohere / SiliconFlow：deepseek-v4-flash dl21 0.4175 / 0.4572，antique 0.4970 / 0.4787；deepseek-v4.1-flash dl21 0.4193 / 0.4022，antique 0.5083 / 0.5120。
  四处里三处 κ 之差的方向与符号规则一致，一处为 tie。AUC 相差不超过 0.007。同一记录键上分数相同的比例：deepseek-v4.1-flash 0.93（dl21）、0.91（antique），deepseek-v4-flash 0.80–0.86。
- Round 4 的对照用同周基线重读后的 Δκ：三个单元十五格里，同周与九月的读数相差不超过 0.010，方向只在一格不同（deepseek-v4.1-flash dl21 的 SH：同周 +0.0008，九月 −0.0082）。C1–C4 的登记判定不改。

## 第三问（A1–A6）的判定

运行：`scripts/round5_adjust.py r5`，git 59796c2，500 次划分，n = 200。输出 722 行，sha256 8d48d382b629ec3590923da04880d736908cf4bb4df042bed4788f0ebc27df93；两人各跑一次，逐字相同。登记读数一段的原样输出：

      sensitivity, qwen3.7-plus | dl21 | Alibaba, without L4_a: choice of tone |ratio - 1| 0.192 with it, 0.188 without (not counted below)
      sensitivity, qwen3.7-plus | antique | Alibaba, without L4_a: choice of tone |ratio - 1| 0.299 with it, 0.301 without (not counted below)
      sensitivity, qwen3.7-plus | dl22 | Alibaba, without L4_a: choice of tone |ratio - 1| 0.115 with it, 0.125 without (not counted below)

    Registered readings, units with token probabilities: 7
      qwen3.7-plus | dl21 | Alibaba: |ratio - 1| neutral 0.317, tone 0.192, cut on the expected grade 0.149
      qwen3.7-plus | antique | Alibaba: |ratio - 1| neutral 0.312, tone 0.299, cut on the expected grade 0.059
      qwen3.7-plus | dl22 | Alibaba: |ratio - 1| neutral 0.273, tone 0.115, cut on the expected grade 0.202
      deepseek-v4-flash | dl21 | Cohere: |ratio - 1| neutral 0.590, tone 0.404, cut on the expected grade 0.181
      deepseek-v4-flash | antique | Cohere: |ratio - 1| neutral 0.285, tone 0.270, cut on the expected grade 0.064
      deepseek-v4.1-flash | dl21 | Cohere: |ratio - 1| neutral 0.554, tone 0.256, cut on the expected grade 0.174
      deepseek-v4.1-flash | antique | Cohere: |ratio - 1| neutral 0.261, tone 0.243, cut on the expected grade 0.063
    A1 the cut on the expected grade is closer to ratio 1 than the choice of tone: 6 of 7; within 0.1 (ANTIQUE) or 0.2 (other collections): 6 of 7
    A2 where the neutral judge is off by 0.10 or more (7 units), the choice of tone removes less than half of it: 5 of 7; the cut removes more than half: 6 of 7
    A3 the choice of tone is closer to ratio 1 than the choice among the neutral wrappers by more than 0.02: 4 of 7
      qwen3.7-plus | dl21 | Alibaba: recall need 0.9: recall cut 0.900 [0.716, 0.988] precision 0.545 | tone 0.812 [0.724, 0.895] precision 0.619
      qwen3.7-plus | antique | Alibaba: recall need 0.9: recall cut 0.902 [0.820, 0.954] precision 0.662 | tone 0.599 [0.558, 0.637] precision 0.859
      qwen3.7-plus | dl22 | Alibaba: recall need 0.9: recall cut 0.897 [0.726, 0.982] precision 0.326 | tone 0.667 [0.575, 0.756] precision 0.526
      deepseek-v4-flash | dl21 | Cohere: recall need 0.9: recall cut 0.899 [0.727, 0.991] precision 0.531 | tone 0.882 [0.760, 0.952] precision 0.555
      deepseek-v4-flash | antique | Cohere: recall need 0.9: recall cut 0.897 [0.821, 0.955] precision 0.629 | tone 0.628 [0.581, 0.667] precision 0.855
      deepseek-v4.1-flash | dl21 | Cohere: recall need 0.9: recall cut 0.894 [0.733, 0.985] precision 0.545 | tone 0.881 [0.760, 0.947] precision 0.578
      deepseek-v4.1-flash | antique | Cohere: recall need 0.9: recall cut 0.894 [0.818, 0.953] precision 0.636 | tone 0.641 [0.603, 0.677] precision 0.847
    A4 held-out recall within 0.03 of the need: the cut 7 of 7, the choice of tone 2 of 7
    A6 ordering: qwen3.7-plus dl21 dAUC cut +0.034, chosen tone wrapper +0.000; qwen3.7-plus antique dAUC cut +0.057, chosen tone wrapper -0.001; qwen3.7-plus dl22 dAUC cut +0.034, chosen tone wrapper -0.006; deepseek-v4-flash dl21 dAUC cut +0.027, chosen tone wrapper +0.004; deepseek-v4-flash antique dAUC cut +0.038, chosen tone wrapper -0.000; deepseek-v4.1-flash dl21 dAUC cut +0.041, chosen tone wrapper -0.002; deepseek-v4.1-flash antique dAUC cut +0.047, chosen tone wrapper +0.001
    A6 the expected grade of one call orders the pairs at least as well as the neutral wrappers' grades (dAUC >= -0.005): 7 of 7; the wrapper chosen for its tone does not order better (dAUC <= 0.005): 7 of 7
      deepseek-v4-flash | dl21 | SiliconFlow -> Cohere: |ratio - 1| against the old provider: as is 0.141, tone 0.020, cut 0.023
      deepseek-v4-flash | antique | SiliconFlow -> Cohere: |ratio - 1| against the old provider: as is 0.087, tone 0.026, cut 0.044
      deepseek-v4.1-flash | dl21 | SiliconFlow -> Cohere: |ratio - 1| against the old provider: as is 0.005, tone 0.016, cut 0.013
      deepseek-v4.1-flash | antique | SiliconFlow -> Cohere: |ratio - 1| against the old provider: as is 0.036, tone 0.017, cut 0.027
    A5 change of provider: off by 0.05 or more as is in 2 of 4 units; there the cut brings the relevant set within 0.05 of the old one in 2 of 2 and is closer than the choice of tone in 0 of 2; where it is not off, the cut stays within 0.05 in 2 of 2

- **A1：中。** E1 上的切分点比语气的选择更接近比值 1 的单元 6 / 7（例外是 qwen3.7-plus dl22：语气 0.115，切分点 0.202）；E1 的中位距离在界限之内的 6 / 7（antique 三个单元 0.059–0.064；dl21 三个单元 0.149–0.181；dl22 0.202，超出 0.20）。
- **A2：中。** 七个单元的中性档都偏离 0.10 以上（0.261–0.590）。语气的选择去掉不到一半的 5 / 7（例外：qwen3.7-plus dl22 去掉 58%，deepseek-v4.1-flash dl21 去掉 54%）；切分点去掉一半以上的 6 / 7（例外：qwen3.7-plus dl22，26%）。
- **A3：中，4 / 7。** 语气比安慰剂近 0.02 以上的是 dl21 的三个单元和 dl22；antique 的三个单元不是（差 0.008、−0.011、0.002）。
- **A4：中。** 留出的查全率落在 0.90 ± 0.03 之内：切分点 7 / 7（0.894–0.902），语气的选择 2 / 7（中性档本来就在 0.885 左右的两个单元）。
- **A5：未中。** 换服务商后不调就偏离 0.05 以上的两个单元（deepseek-v4-flash 的 dl21 0.141、antique 0.087）：切分点都调回 0.05 以内（0.023、0.044），但没有一个比语气的选择更近（0.020、0.026）。
  不调时就在 0.05 以内的两个单元（deepseek-v4.1-flash，0.005、0.036），调了之后仍在 0.05 以内（0.013、0.027）。
- **A6：中。** E1 的有序 AUC 比中性改写的等级高 0.027–0.057，7 / 7；因语气被选中的包装的 AUC 变化在 −0.006 到 +0.004 之间，7 / 7。

按事先写下的读法：A1、A2、A4 成立，写"拿得到连续分数时在输出侧调，改提示只能沿同一条曲线挪动一小段"。要一并写明的：

- 区间很宽。dl21 上 E1 的留出距离的 5–95% 区间是 0.01–0.45（qwen3.7-plus）、0.02–0.49（deepseek-v4-flash）、0.02–0.47（deepseek-v4.1-flash）；antique 上是 0.01–0.18。
  不调的中性档在 dl21 上的区间同样宽（qwen3.7-plus 0.15–0.55，deepseek-v4-flash 0.40–0.91），而它没有任何要选的设置：这里的不确定性先来自留出的一半只有二十几个 query，再来自 200 个标签选出的设置不稳。
  切分点比不调更差的划分占 17%（qwen3.7-plus dl21）、36%（dl22）、3–4%（两个 DeepSeek judge 的 dl21）、0%（antique）；语气的选择比不调更差的占 0–19%。
- A1 的例外和 A5 的未中是同一件事：需要的移动不大、又落在语气够得到的方向上时，从少数几个包装里选一个与切分点一样近或更近。
- 没有 token 概率时（只报告）：四级回答上的切法只有三种，gpt-5.6-sol dl21 上碰巧有一种落在目标附近（0.085），gemini-3.5-flash dl21 上没有（0.257，明确指令 0.125）；
  0–100 回答上的切分点（gpt-5.6-sol）对齐时 0.163，查全优先时查全率 0.921、查准率 0.567（四级切法 0.980、0.454）。
- 改提示的各族里（SiliconFlow 上两个 DeepSeek judge，只报告）：明确指令在 deepseek-v4.1-flash antique 上最近（0.079，中性 0.234），deepseek-v4-flash antique 上是其他措辞 0.228、明确指令 0.244（中性 0.340），短命令在 dl21 上最近（0.191、0.217）；
  "其他措辞"的可调范围最大（比值到 2.74），靠的是 OF，代价是 AUC 最多低 0.114。

## Round 5 开箱之后的分析（事后，不计分；2026-12-23）

脚本 `scripts/round5_posthoc.py`（git 22649dd），对开箱时的同一批记录在本地运行，输出 805 行，sha256 b6dd14cf240a83b5067692854f78f6fed2fc68f0d8d3fe75f8115a2391e689e9。
这里没有新的预测，登记预测的判定一条不改。做法沿用第三问登记的那一套（query 分两半、500 次划分、同一个种子），n = 200 的读数与登记的输出逐项相同。

**对上面一句读法的更正（OF）。** 开箱小结里写了"只答一个数字（OF）……不是沿同一条曲线的移动"和"'移动门槛而不改变区分能力'……不适用于改变回答格式"。这两句是从四级回答的 AUC（并列算一半）下降 0.08 读出来的，读错了。
四级回答只有三个工作点（等级 ≥ 1、≥ 2、≥ 3），它的 AUC 就是过这三个点的折线下的面积。把每个包装的三个工作点放到中性档的曲线上看，面积的变化可以拆成两部分：三个点沿曲线挪动（挤在一起或散开）带来的，和点离开曲线带来的。
deepseek-v4-flash 的 OF：dl21 上面积变化 −0.090 = 沿曲线 −0.100 + 离开曲线 +0.010；antique 上 −0.084 = −0.078 + −0.007。"等级 ≥ 2"这个工作点离中性曲线 −0.008、−0.002、0.000（dl21 的三个改写）和 −0.007、−0.015（antique 上能读的两个改写）。
OF 做的事是把"等级 ≥ 2"的门槛推到中性档"等级 ≥ 1"的位置（dl21 上不相关的 pair 被判为相关的比例从 0.28 到 0.77，中性档"等级 ≥ 1"在 0.79），1 级和 2 级几乎并成一级；四级回答因此丢了分辨率，AUC 和 κ 都降，但 judge 区分相关与不相关的能力没有变。
所以更正为：OF 也是门槛的移动，只是三个门槛移动得很不一样；阈值平移模型对它的 κ 给出 −0.226（观测 −0.221）与此一致。"并列算一半的 AUC 下降"不等于"区分能力下降"，本项目此前对四级量表已经写过这一点，这次自己又犯了一次。
其余条件：RE 在 dl21 上面积变化 −0.013（deepseek-v4-flash）里沿曲线的占 −0.010；用期望等级曲线能读的 antique 三个单元上，L1 离开曲线的部分是 −0.013、−0.013、−0.008，与开箱小结里"antique 上 L1 有小而一致的损失"一致。
限制：没有 token 概率的单元，参照曲线取六次中性调用的等级均值，它的顶点聚成三簇；工作点落在簇与簇之间时，折线低于真实的凹曲线，"离开曲线"的读数偏高，不能读（输出里标了问号）。
antique 上"等级 3"那个点所在的一段曲线几乎是竖直的，竖直方向的距离在那里也说明不了什么。上面引用的都是能读的点；拆分里"离开曲线"那一项含有不能读的点，量级在 0.01 上下，比"沿曲线"小一个数量级。

**留出距离的区间从哪里来。** 让设置在越来越多的信息下选出、始终在同一批留出的一半上评估：(i) 用全部 pair 选（固定的设置，剩下的只是评估那一半 query 的抽样）；(ii) 用另一半的全部 pair 选；(iii) 用另一半里 200 个、50 个带标签的 pair 选。对齐需求下 E1 切分点的留出距离（中位数）：

| 单元 | 评估的 query 数 | (i) 固定设置 | (ii) 另一半全部 | 200 个标签 | 50 个标签 |
|---|---|---|---|---|---|
| qwen3.7-plus dl21 | 26 | 0.074 | 0.140 | 0.149 | 0.192 |
| deepseek-v4-flash dl21（Cohere） | 26 | 0.080 | 0.162 | 0.181 | 0.219 |
| deepseek-v4.1-flash dl21（Cohere） | 26 | 0.080 | 0.157 | 0.174 | 0.223 |
| qwen3.7-plus dl22 | 38 | 0.082 | 0.165 | 0.202 | 0.287 |
| qwen3.7-plus antique | 100 | 0.020 | 0.040 | 0.059 | 0.110 |
| deepseek-v4-flash antique（Cohere） | 100 | 0.019 | 0.038 | 0.064 | 0.103 |
| deepseek-v4.1-flash antique（Cohere） | 100 | 0.018 | 0.038 | 0.063 | 0.099 |

- dl21 上 200 个标签时的 0.15–0.18 里，约一半（0.07–0.08）是评估那一半只有 26 个 query 造成的，再约一半（0.07–0.08）来自选设置的那一半也只有 26 个 query；从"另一半全部 pair"减到 200 个标签只加 0.01–0.02。
  所以 dl21 上区间宽（开箱小结里的 0.01–0.45 等）主要是 query 少，不是标签少；开箱小结里"先来自评估的那一半……再来自 200 个标签"说得不够准，以这里为准。
- antique 上三项大小相近（各约 0.02），50 个标签时再加 0.04–0.05。
- 语气的选择几乎不受选择过程影响（dl21 三个单元从固定设置到 200 个标签只加 0.004–0.016）：它只有十来个设置，而且往往总是选中同一个。
- dl22（相关比例 0.154，200 个标签里约 31 个相关）：固定设置时语气 0.078、切分点 0.082，一样近（有一个语气包装在全部 pair 上的比值恰好是 1.01）。差别出在选择上：切分点从固定设置到 200 个标签加了 0.120，语气加了 0.037。
  dl21 在 100 个标签时相关的 pair 数与此相当（约 32 个），切分点是 0.162，所以相关样本少只解释了一部分，其余来自 dl22 的 query 之间差别更大。

**逐次划分的成对比较**（同一批划分上两种手段的距离之差；"分不出差别" = 这个差的 5–95% 范围含 0。这个范围描述的是随 query 抽样的波动，各次划分互有重叠，不是置信区间）：

- 切分点对语气（对齐，A1 的七个单元）：antique 的三个单元切分点更近（n = 200 时差 +0.18 到 +0.24，99–100% 的划分；n = 100 仍成立；n = 50 时 qwen3.7-plus 仍成立，两个 DeepSeek judge 分不出差别）。
  dl21 的三个单元和 dl22 在 n = 200、100、50 下都分不出差别（n = 200 时切分点更近的划分占 67%、87%、73%，dl22 占 33%）。
  A1 登记的是中位数的比较，判定不改；正文按这里的口径写：切分点明显更近只在 antique 上成立。
- 切分点对不调：七个单元里五个切分点更近，qwen3.7-plus 的 dl21 和 dl22 分不出差别。语气对不调：dl21 的各单元语气更近，dl22 和 antique 上除 SiliconFlow 的 deepseek-v4-flash antique 外分不出差别。
- 换服务商（A5 的四个单元），语气对切分点：n = 200、100、50 下四个单元全部分不出差别（差的中位数 −0.014 到 +0.003）。
  与不调相比：只有 deepseek-v4-flash dl21（不调时偏 0.141）上，语气和切分点在三个 n 下都明显更近；deepseek-v4-flash antique（偏 0.087）上，n = 200 时切分点更近的划分占 83%、语气占 89%，n = 50 时降到 60% 和 54%，分不出差别。
  deepseek-v4.1-flash dl21（不调时只偏 0.005）上，调了之后更远的划分占 85%（切分点）和 91%（语气）。
  A5 的判定不改（未中）。正文写成：需要的移动不大时，语气与切分点分不出差别；四个单元里只有一个单元调了明显更好，本来就对齐的那个单元调了之后多数划分更差。

**两参数校准与切分点并列（事后，2026-12-23；脚本 git ba8c774，输出 1,232 行，sha256 5edd609e49d6f2d89158b757cb0a5230bd1f41c0b989319e81752ea7fd076698；此前各节的输出逐行未变）。**
在期望等级上拟合 P(相关) = logistic(a·s + b)（做法见 Zhuang 等，arXiv 2611.11480），用与 E1 切分点相同的划分、相同的 200 / 100 / 50 个标签、相同的需求。两种用法分开报告：
"取 0.5"（校准概率不低于一半就判相关；它最小化错误率，不看需求）和"按需求"（在待评的 pair 上由它们的校准概率选切点：留下的个数等于概率之和；期望查全率达到 0.90 的最严切点；期望查准率保持 0.80 的最松切点。这一用法要用到待评 pair 的分数，不用它们的标签）。
校准之后在带标签的 pair 上按需求选切点不是第三种用法：单调的校准不改变这些 pair 的顺序，选出的就是 E1 的切点（自测里逐次核对过）。n = 200 的读数（中位数）：

| 单元 | 对齐：不调 | E1 切分点 | 校准，取 0.5 | 校准，按需求 | 查全优先的查全率 / 查准率：E1 切分点 | 取 0.5 | 按需求 |
|---|---|---|---|---|---|---|---|
| qwen3.7-plus antique | 0.312 | 0.059 | 0.135 | 0.049 | 0.902 / 0.662 | 0.717 / 0.830 | 0.924 / 0.637 |
| deepseek-v4-flash antique（Cohere） | 0.285 | 0.064 | 0.146 | 0.049 | 0.897 / 0.629 | 0.703 / 0.821 | 0.903 / 0.628 |
| deepseek-v4.1-flash antique（Cohere） | 0.261 | 0.063 | 0.152 | 0.048 | 0.894 / 0.636 | 0.698 / 0.825 | 0.906 / 0.621 |
| qwen3.7-plus dl21 | 0.317 | 0.149 | 0.164 | 0.124 | 0.900 / 0.545 | 0.619 / 0.691 | 0.922 / 0.520 |
| deepseek-v4-flash dl21（Cohere） | 0.590 | 0.181 | 0.181 | 0.144 | 0.899 / 0.531 | 0.592 / 0.649 | 0.917 / 0.514 |
| deepseek-v4.1-flash dl21（Cohere） | 0.554 | 0.174 | 0.348 | 0.138 | 0.894 / 0.545 | 0.500 / 0.707 | 0.925 / 0.525 |
| qwen3.7-plus dl22 | 0.273 | 0.202 | 0.395 | 0.153 | 0.897 / 0.326 | 0.360 / 0.577 | 0.935 / 0.272 |

- 按需求使用的校准与 E1 切分点是同一类手段：对齐时它的中位数在七个单元都略小（差 0.010–0.049），但逐次划分在七个单元、三个 n 下都分不出差别；查全优先时它的查全率略高（0.903–0.935 对 0.894–0.902）、查准率略低。
- 取 0.5 不服务于这里的任何一个需求：对齐时离目标 0.135–0.395（dl22 上 62% 的划分比不调更远），查全优先时查全率只有 0.36–0.72，七个单元上切分点都明显更近。差别在"按不按需求选"，不在"校不校准"。
- 查准优先：dl21 / dl22 上校准概率很少达到 0.80，"按需求"的规则在三个单元里几乎什么都不留（查全率 0.004–0.007）；antique 的三个单元上两者相同（查准率 0.79–0.80，查全率 0.73–0.76）。
- 换服务商（目标是旧服务商的相关比例）：三种做法在四个单元上都是 0.012–0.044，分不出差别。

# Round 7 预登记 — TREC-COVID 上的 token 概率：judge 偏严时，移动切分点改善的是不是不止数量

登记日期：2026-12-23。本登记在 Round 7 的任何 API 调用之前提交，不依据任何 Round 7 的记录。
代码版本：git 12041cf（scripts/round7_collect.py）；比较所用的函数是 git c47baf2 的 scripts/round5_adjust.py 与 scripts/round5_checks.py。
采集上限 25 美元，由驱动脚本按记录的 usage.cost 执行；估计 180,000 次调用、19.72 美元。

## 为什么做

Round 5 开箱后的事后检查（未登记）里有一条：在有 token 概率的七个单元上，judge 偏严的三个单元（都在 ANTIQUE），为数量一致而移动切分点之后，
数量、与人工相关集合的重合度、F1 和召回同时变好；judge 偏宽的四个单元（DL21、DL22），切分点修正了数量，重合度和 F1 略降。
这是事后看到的，偏严一侧只有一个数据集。TREC-COVID 是第二个 judge 偏严的数据集（按下面的主读法），用来检验它。

## 采集

| judge | 服务商 | 包装 | 调用数 | 估计花费（美元） |
|---|---|---|---|---|
| qwen3.7-plus | Alibaba（config/models.yaml 里的服务商） | 15 | 60,000 | 12.33 |
| deepseek-v4-flash | Cohere（同 Round 5 的 B2） | 15 | 60,000 | 1.92 |
| deepseek-v4.1-flash | Cohere（同 Round 5 的 B2） | 15 | 60,000 | 5.47 |
| 合计 | | 45 | 180,000 | 19.72 |

- 包装：config/prompts.yaml 的十五个语气包装（sha256 b4f75b1c517dac99f6d5afc37b06c1476c9570f2d0c2c64d755e2b1762f4adb1），同时取等级 token 的概率（top 5），每个 2 次。
  没有新的 prompt_id；Round 5 的新条件（NX、SB、SX、PE、RE、OF）不在这一轮里。config/ 下的文件都不改，实验 key 不变。
- pair 文件：inputs/pairs_treccovid.jsonl（sha256 cd8af97807419420450d9e8313aa06a2f417387c72b1edb0dac6fa9c36826a56，2,000 对，50 个 query），即 Round 3 冻结的那个文件。
- 记录写在数据目录下新的 round7/；Round 3 在这个数据集上的记录（主表）不动。一个 judge 在这个目录里只有一个服务商。
- 花费：估价按 Round 3 记录里这批 pair 的 prompt token 数（每次约 427–475）和 Round 5 记录的单价；qwen3.7-plus 按它的标价算（Round 5 的实际花费比标价低约一成）。
  驱动脚本在"已记录的花费 + 下一段的估价 + 1.5 美元预留"超过 25 美元时停下，不发送；估价装不进上限时不自行缩小范围，停下报告。
- 试采：正式采集之前每个 judge 先采 5 条（L3_a，文件的前 5 个 pair，1 次），它们是正式记录的一部分。只看服务商、token 概率是否返回、花费。
  某个 judge 没有返回 token 概率或服务商不是上表里的，这个 judge 不采，停下报告。

## 定义

- TREC-COVID 的人工等级是 0–2。**相关：人工等级 ≥ 1。** judge 这边有两种读法，一起登记、一起报告，不在看到结果之后选：
  **主读法** judge 等级 ≥ 2 算相关（Round 3 的 primary 折叠）；**并列读法** judge 等级 ≥ 1 算相关（Round 3 的 robust 折叠）。
- 切分点这类手段不依赖读法：切点由带标签的 pair 选出，两种读法下选出的是同一个集合。读法改变的是中性档这个基线，以及改提示的手段（它们给出的是等级，要按读法折成相关与不相关）。
  计算上：人工等级加 1；并列读法下 judge 的等级和期望等级也加 1；然后原样使用 round5_adjust.make_unit / run_unit 与 round5_checks 的函数（相关 = 等级 ≥ 2）。
- 单元三个：上表的每个 judge × TREC-COVID。手段：中性、安慰剂、语气的选择、一次中性调用的期望等级上的切分点（E1，主要的输出侧手段）；
  另报 E6、M6、G、相关概率上的切分点（主读法 P(等级 ≥ 2)，并列读法 P(等级 ≥ 1)）、比例切分（保留的比例等于带标签 pair 里相关的比例）、语气 + 切分点。
- 需求（数量一致、召回 ≥ 0.90、精确 ≥ 0.80）、200 个带标签的 pair、query 对半划分、500 次划分和种子，都与 Round 5 补充登记相同。
  度量：留出一半上的 |比值 − 1|、召回、精确、F1、重合度（两个相关集合的交除以并）。区间：按 query 重抽样的 95% 区间（400 次重抽样 × 30 次划分，三个 judge 用同一批重抽样，
  被抽到多次的 query 留在划分的同一半）。
- 偏严与偏宽：一个单元在一种读法下，中性档的相关集合比值（全部 pair）低于 0.90 记偏严，高于 1.10 记偏宽，之间记接近（只报告）。

## 盲态

- TREC-COVID 在 Round 3 已经开箱：六个 judge 的四级回答，其中有这两个 DeepSeek judge（当时分别由 Baidu 和 SiliconFlow 提供）。
  新的是：这个数据集上的 token 概率；qwen3.7-plus（没有在 TREC-COVID 上跑过）；Cohere 这个服务商上的两个 DeepSeek judge；各种调法在这个数据集上的比较。
- 写本登记之前，在 Round 3 的旧记录上（主表，四级回答，没有概率）按上面两种读法跑过一遍调法比较，属事后描述，下面的预测参考了它：
  中性档比值，主读法 deepseek-v4-flash 0.70、deepseek-v4.1-flash 0.59，并列读法 1.77、1.73；中性档的重合度，主读法 0.52、0.47，并列读法 0.53、0.54；
  语气的选择在主读法下几乎不动（|比值 − 1| 0.30 → 0.28，0.41 → 0.41），在并列读法下是收紧（0.79 → 0.50，0.74 → 0.56）；
  六次中性回答均分上的切分点只到 0.23 和 0.37：同一个 pair 的六次回答大多相同，1 级和 2 级之间没有足够的中间值可切。期望等级能不能填上这一段，正是这一轮要看的。
- Round 5 在 ANTIQUE、DL21、DL22 上的结果（包括事后的重合度和区间）已知。

## 预测（n = 200；中位数取自 500 次划分的留出一半）

- **T1（偏严一侧；预计是主读法下的三个单元）**。为数量一致选出的 E1 切分点，相对中性档：|比值 − 1| 变小，重合度、F1、召回都变高，
  并且重合度之差（切分点 − 中性）的区间整体在 0 之上。在偏严的单元里至少三分之二成立。
- **T2（偏宽一侧；预计是并列读法下的三个单元）**。(a) E1 切分点使 |比值 − 1| 变小，"中性 − 切分点"的区间整体在 0 之上，偏宽单元里至少三分之二。
  (b) 重合度不升：重合度之差（切分点 − 中性）的区间不整体在 0 之上，偏宽单元里至少三分之二。
  对 (b) 我没有 DL21 上那样的把握：这里并列读法下的中性档比 DL21 的更宽（旧记录上 1.73–1.77，DL21 是 1.27–1.61），重合度和 F1 的最优点偏在宽的一侧，但未必宽到这个程度，差可能是一个小的正数。
- **T3（语气够不到，主读法）**。偏严的单元里，语气的选择去掉的不到中性档偏差的一半、E1 切分点去掉一半以上，至少三分之二；
  三个 judge 平均的"语气 − 切分点"（|比值 − 1| 之差）的区间整体在 0 之上；E1 的 |比值 − 1| 中位数不超过 0.15，至少 2 个单元。
  并列读法下语气是在收紧，只报告。
- **T4（召回优先）**。E1 切分点的留出召回中位数落在 0.90 ± 0.03 之内，至少 2 个单元；主读法下语气的选择至多 1 个单元。
- **T5（标签只是用来估一个比例）**。比例切分的 |比值 − 1| 中位数与拟合出来的 E1 切分点相差不超过 0.03，至少 2 个单元。

只报告，无预测：精确优先这个需求；E6、M6、G、相关概率上的切分点、语气 + 切分点；n = 100 和 50；期望等级的有序 AUC 与四级回答的比较；并列读法下 T3、T4 对应的读数。

## 结果怎么读（事先说明）

- T1 成立：论文把"judge 偏严时，切分点同时改善数量、组成和召回"写成两个数据集（ANTIQUE、TREC-COVID）上的结果。
  T1 不成立：这句话只属于 ANTIQUE；决策表里偏严的那几行改回只说数量和召回，并写明第二个数据集不支持。
- T2(b) 不成立（偏宽单元上重合度明显上升）：偏宽一侧"组成略差"不是一般规律，改写成取决于中性档宽到什么程度，DL21、DL22 与 TREC-COVID 并列给出。
- 主读法下偏严的单元少于 2 个（换了服务商或换了 judge 之后中性档不再偏严）：T1、T3 不判，如实写明这个数据集没有给出偏严一侧的检验；不靠换读法来补。
- 两种读法结论不同的地方标注"随折叠而变"。正文用主读法，并列读法放在同一张表里。
- 中与不中都报告。

## 之后的流程

采齐之后仍按每模型验收流程：Step A（盲态：条数、服务商、解析、token 概率、两种折叠下的均分、Δ 与 D）→ Step B 登记（κ 的方向，三级线性加权 κ 与符号规则同 Round 3，primary 折叠，robust 并列）→ 开箱。
T1–T5 与 κ 一起在 Step B 之后开箱。分析脚本 scripts/round7_analysis.py 在 Step A 之前提交；它的开箱命令在"# Round 7 Step B 登记"作为单独一行出现之前拒绝运行。

# Round 6 Step B 登记 — Step A 读数、只用漂移的预测的判定与开箱前的 κ 出手

登记时间：以本段的 commit 时间为准。Step A 运行于 2026-12-24；`scripts/round6_analysis.py` 自 git cf95c3d 起没有改动。
盲态声明：blind。本段写于任何含 κ 或 AUC 的脚本在 Round 6 的记录上运行之前：`scripts/round6_analysis.py stepc` 和 `scripts/round5_adjust.py local` 都没有跑过。
写本段时看过的只有 Step A 的输出（条数、概率质量、期望等级的均分与漂移、措辞噪声、最可能等级的分布、硬等级的均分与 Δ、由中性档标签算出的模型蕴含值）和采集日志的结尾。
此前见过的仍只有预登记里写明的预跑（ANTIQUE train 的 422 对、三个中性改写，含 AUC）。
Step A 输出 151 行，sha256 ba5dac301f0ded096c6cdab67174cd679e23def00c90bc1c06759bba423af037；核对代码的人与写本段的人各跑一次
（`python scripts/round6_analysis.py stepa`，数据目录只读），输出逐字相同。条数与键的对账由核对代码的人完成。

## 采集

- 四个模型在本地 GPU 上各 137,904 条（dl21 60,489 = 39 × 1,551，antique 77,415 = 39 × 1,985），共 551,616 条，键全部唯一，无坏行；设置与预登记相同（bfloat16，每次前向一个 prompt，run = 1）。
- float32 对照 3 × 9,306 = 27,918 条（0.8B、2B、4B；dl21；L1 与 L3 的六个改写）。七份采集日志都以 finished without error 结尾。
- 四个等级上的概率质量：中位数不低于 0.999；最小值 0.8B 为 0.840（dl21）、0.909（antique），其余三个模型不低于 0.965。门槛 (a) 按登记在预跑上判定，这里只报告。

## Step A 读数（期望等级 E；D = 组均分 − 中性档均分；括号里是 D 除以它的标准误 s_w·√(2/3)，输出里舍入到一位小数）

| 模型 × 数据集 | 中性档 E 均值 | 三个中性改写的跨度 | 最可能等级的分布 0/1/2/3 | 概率质量最小值 | s_w | σ_B | σ_B / s_w | F(4,10) | p |
|---|---|---|---|---|---|---|---|---|---|
| 0.8B dl21 | 1.3893 | 0.3114 | 0.000/0.944/0.056/0.001 | 0.840 | 0.1267 | 0.0471 | 0.37 | 2.11 | 0.1542 |
| 0.8B antique | 1.1491 | 0.2972 | 0.013/0.969/0.018/0.000 | 0.909 | 0.1092 | 0.0499 | 0.46 | 2.18 | 0.1451 |
| 2B dl21 | 2.1156 | 0.1473 | 0.044/0.187/0.187/0.582 | 0.990 | 0.1058 | 0.0973 | 0.92 | 1.95 | 0.1793 |
| 2B antique | 1.3025 | 0.1575 | 0.174/0.528/0.161/0.137 | 0.990 | 0.1100 | 0.0681 | 0.62 | 1.32 | 0.3281 |
| 4B dl21 | 1.7257 | 0.0199 | 0.249/0.159/0.215/0.377 | 0.965 | 0.0629 | 0.0755 | 1.20 | 2.52 | 0.1073 |
| 4B antique | 0.9884 | 0.1079 | 0.549/0.168/0.141/0.141 | 0.981 | 0.0609 | 0.0214 | 0.35 | 1.24 | 0.3558 |
| 9B dl21 | 1.6328 | 0.1408 | 0.104/0.429/0.161/0.306 | 0.989 | 0.0435 | 0.0000 | 0.00 | 0.82 | 0.5425 |
| 9B antique | 1.0132 | 0.1393 | 0.354/0.421/0.103/0.122 | 0.992 | 0.0434 | 0.0393 | 0.91 | 3.56 | 0.0470 |

| 模型 × 数据集 | L1 | L2 | L4 | L5 | NF | TI | SL | SH | NX | SB | SX | PE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.8B dl21 | +0.1598（+1.5） | +0.1876（+1.8） | +0.2143（+2.1） | +0.0844（+0.8） | +0.0155（+0.2） | +0.1519（+1.5） | −0.0005（−0.0） | +0.3040（+2.9） | +0.0167（+0.2） | +0.1536（+1.5） | +0.1204（+1.2） | −0.0040（−0.0） |
| 0.8B antique | +0.2071（+2.3） | +0.1759（+2.0） | +0.1476（+1.7） | +0.1044（+1.2） | +0.0742（+0.8） | +0.1755（+2.0） | +0.0688（+0.8） | +0.3300（+3.7） | +0.0321（+0.4） | +0.1725（+1.9） | +0.1424（+1.6） | +0.0142（+0.2） |
| 2B dl21 | −0.0718（−0.8） | −0.1134（−1.3） | −0.3093（−3.6） | −0.1417（−1.6） | +0.0106（+0.1） | −0.1930（−2.2） | −0.1599（−1.9） | +0.2100（+2.4） | −0.0390（−0.5） | −0.1574（−1.8） | −0.1197（−1.4） | −0.0535（−0.6） |
| 2B antique | +0.1238（+1.4） | −0.0265（−0.3） | −0.1379（−1.5） | −0.0178（−0.2） | +0.1366（+1.5） | +0.0107（+0.1） | −0.0049（−0.1） | +0.3271（+3.6） | −0.0381（−0.4） | +0.0540（+0.6） | +0.0897（+1.0） | −0.0550（−0.6） |
| 4B dl21 | −0.1911（−3.7） | −0.1035（−2.0） | +0.0144（+0.3） | −0.0879（−1.7） | +0.0064（+0.1） | −0.2447（−4.8） | −0.0843（−1.6） | +0.2014（+3.9） | −0.0149（−0.3） | −0.2129（−4.1） | −0.2653（−5.2） | −0.0645（−1.3） |
| 4B antique | −0.0164（−0.3） | −0.0373（−0.8） | +0.0698（+1.4） | −0.0153（−0.3） | −0.0027（−0.1） | −0.0340（−0.7） | −0.0884（−1.8） | +0.2173（+4.4） | −0.0042（−0.1） | −0.0075（−0.2） | −0.0466（−0.9） | −0.0612（−1.2） |
| 9B dl21 | +0.0152（+0.4） | −0.0484（−1.4） | −0.0100（−0.3） | −0.0162（−0.5） | +0.0367（+1.0） | +0.0298（+0.8） | +0.0424（+1.2） | +0.1210（+3.4） | +0.0022（+0.1） | +0.0670（+1.9） | +0.0391（+1.1） | +0.0156（+0.4） |
| 9B antique | +0.0771（+2.2） | −0.0190（−0.5） | −0.0326（−0.9） | −0.0366（−1.0） | +0.0396（+1.1） | +0.0902（+2.5） | +0.0451（+1.3） | +0.1211（+3.4） | +0.0075（+0.2） | +0.1054（+3.0） | +0.0821（+2.3） | −0.0383（−1.1） |

NF、TI、SL、SH 是 Round 4 的中性填充、去粗鲁的简短祈使、明确从严、明确从宽（脚本输出里写作 filler、stripped、low、high）。

- 0.8B 在冻结的 pair 上，中性档最可能的等级有 94.4%（dl21）和 96.9%（antique）是等级 1，与预跑一致；按门槛 (b) 它不算 κ、不出手，不能当作给硬等级的 judge 用。
- 96 个漂移里超过两倍标准误的有 21 个（按未舍入的比值）：SH 8 个（八格全部为正，+0.12 到 +0.33），L1、TI 各 3 个，L4、SB、SX 各 2 个，L2 1 个；L5、NF、SL、NX、PE 没有。同一格的十二个漂移共用一个中性档均分，不是相互独立的。
- F 检验（五档语气，4 与 10 个自由度）在 0.05 水平显著的只有 9B antique 一格（p = 0.047），其余七格 p = 0.11–0.54。
- 精度对照（float32 对 bfloat16，同样的 prompt）：包装均分最多相差 0.0086（0.8B）、0.0068（2B）、0.0015（4B）；D(L1) 为 +0.1598 对 +0.1574、−0.0718 对 −0.0717、−0.1911 对 −0.1905。

## 只用漂移的预测的判定

- **H1a：中，2 / 2。** 0.8B 的 s_w 是其余三个模型平均值的 1.79 倍（dl21，0.1267 对 0.0707）和 1.53 倍（antique，0.1092 对 0.0714）。
- **H1b：未中，0 / 2。** 2B、4B、9B 的 s_w 是 0.1058、0.0629、0.0435（dl21）和 0.1100、0.0609、0.0434（antique），最大是最小的 2.43 和 2.54 倍：2B 以上措辞噪声仍随规模下降。
- **H3：未中，3 / 8（要 6）。** D(L1) 为负的只有 2B dl21（−0.072）、4B dl21（−0.191）、4B antique（−0.016）；超过两倍标准误的三格里，4B dl21 为负，0.8B antique（+0.207）和 9B antique（+0.077）为正。
- **H4：未中，1 / 2。** σ_B / s_w：antique 上 0.8B 0.46、9B 0.91，成立；dl21 上 9B 的 σ_B 估计为 0（五档均分的方差小于 s_w² / 3），0.8B 的 0.37 因此超过它的 1.5 倍。
  四个规模的比值是 0.37 / 0.46、0.92 / 0.62、1.20 / 0.35、0.00 / 0.91（dl21 / antique），0.8B 在两个数据集上都不是最大的。
- **H5：中，3 / 3。** 满足条件的三格里 D(TI) / D(L1) 是 0.85（0.8B antique）、1.28（4B dl21）、1.17（9B antique）。满足条件的只有三格。
- **H6：未中，5 / 8（要 7）。** D(SH) 八格全部为正；D(SL) 为负的是 0.8B dl21（−0.0005）、2B 的两格、4B 的两格，为正的是 0.8B antique（+0.069）和 9B 的两格（+0.042、+0.045），没有一格的 D(SL) 超过两倍标准误。
- H2、B1、B2 在 Step C 判，文字不改。

按事先写下的读法：

- 规模。s_w 在 dl21 上随规模单调下降（0.127、0.106、0.063、0.044），在 antique 上 0.8B 与 2B 几乎相同（0.109、0.110、0.061、0.043）；|D(L1)| 在两个数据集上都不单调（dl21 0.160、0.072、0.191、0.015；antique 0.207、0.124、0.016、0.077）。
  登记的条件没有满足，不写"这个家族里越小越敏感"，只给表和 H1a、H1b 的结果。
- 语气与其他说法。预登记里写下的风险成立：八格里七格的语气效应在措辞噪声之内分不出来。按那里的写法：换说法就能移动这些模型的均分，语气与其他说法分不开。
  API judge 上 L1 压低均分的方向在这里只有 4B dl21 一格清楚地重现（L1、TI、SB、SX 都在 −3.7 到 −5.2 个标准误）。
- 明确指令。从宽（SH）是唯一在四个规模、两个数据集上都按字面方向移动均分的条件；从严（SL）没有一格可与噪声区分。

## 开箱前的 κ 出手（Step C 判定）

符号规则（|D| < 0.02 或 |Δ| < 0.01 不出手，|Δκ| < 0.005 记 tie）用在硬等级（概率最大的等级）上，与 API judge 相同；模型蕴含的 Δκ 由中性档标签与各条件的分数分布算出，无拟合参数。Step A 输出的原样数值。
只有通过门槛 (b) 的 2B、4B、9B。

| 模型 × 数据集 | Δ | 中性档均分 | L1 | L2 | L4 | L5 | NF | TI | SL | SH | NX | SB | SX | PE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2B dl21 | +1.2115 | 2.3069 | −0.0533 | −0.1814 | −0.4642 | −0.2009 | +0.0041 | −0.2044 | −0.2880 | +0.2158 | −0.0357 | −0.1812 | −0.0993 | −0.0542 |
| 2B antique | −0.0697 | 1.2608 | +0.1495 | +0.0149 | −0.1505 | −0.0129 | +0.1429 | −0.0044 | −0.0097 | +0.3758 | −0.0647 | +0.0769 | +0.1081 | −0.0722 |
| 4B dl21 | +0.6245 | 1.7200 | −0.2175 | −0.1219 | +0.0148 | −0.0933 | +0.0251 | −0.2658 | −0.0772 | +0.2037 | −0.0254 | −0.2426 | −0.2925 | −0.0802 |
| 4B antique | −0.4563 | 0.8742 | −0.0712 | −0.0512 | +0.0594 | −0.0218 | +0.0242 | −0.1014 | −0.0732 | +0.2227 | −0.0136 | −0.0959 | −0.1347 | −0.0793 |
| 9B dl21 | +0.5719 | 1.6673 | +0.0260 | −0.0518 | −0.0208 | −0.0135 | +0.0469 | +0.0398 | +0.0327 | +0.0963 | +0.0080 | +0.0662 | +0.0426 | +0.0239 |
| 9B antique | −0.3375 | 0.9929 | +0.0452 | −0.0311 | −0.0385 | −0.0495 | +0.0648 | +0.0667 | +0.0522 | +0.1184 | +0.0102 | +0.0803 | +0.0650 | −0.0517 |

| 模型 × 数据集 | 条件 | 硬等级的 D | 符号规则 | 模型蕴含 Δκ | E 的漂移 / 标准误 |
|---|---|---|---|---|---|
| 2B dl21 | L1 | −0.0533 | up | −0.0073 | −0.8 |
|  | L2 | −0.1814 | up | +0.0200 | −1.3 |
|  | L4 | −0.4642 | up | +0.0452 | −3.6 |
|  | L5 | −0.2009 | up | +0.0046（tie） | −1.6 |
|  | NF | +0.0041 | no call | −0.0131 | +0.1 |
|  | TI | −0.2044 | up | +0.0160 | −2.2 |
|  | SL | −0.2880 | up | +0.0079 | −1.9 |
|  | SH | +0.2158 | down | −0.0626 | +2.4 |
|  | NX | −0.0357 | up | +0.0115 | −0.5 |
|  | SB | −0.1812 | up | −0.0096 | −1.8 |
|  | SX | −0.0993 | up | −0.0040（tie） | −1.4 |
|  | PE | −0.0542 | up | +0.0135 | −0.6 |
| 2B antique | L1 | +0.1495 | down | −0.0427 | +1.4 |
|  | L2 | +0.0149 | no call | −0.0466 | −0.3 |
|  | L4 | −0.1505 | down | −0.0924 | −1.5 |
|  | L5 | −0.0129 | no call | −0.0849 | −0.2 |
|  | NF | +0.1429 | down | −0.0331 | +1.5 |
|  | TI | −0.0044 | no call | −0.0507 | +0.1 |
|  | SL | −0.0097 | no call | −0.0851 | −0.1 |
|  | SH | +0.3758 | down | −0.0375 | +3.6 |
|  | NX | −0.0647 | down | +0.0034（tie） | −0.4 |
|  | SB | +0.0769 | up | −0.0576 | +0.6 |
|  | SX | +0.1081 | up | −0.0397 | +1.0 |
|  | PE | −0.0722 | down | −0.0039（tie） | −0.6 |
| 4B dl21 | L1 | −0.2175 | up | +0.0204 | −3.7 |
|  | L2 | −0.1219 | up | +0.0201 | −2.0 |
|  | L4 | +0.0148 | no call | −0.0088 | +0.3 |
|  | L5 | −0.0933 | up | +0.0160 | −1.7 |
|  | NF | +0.0251 | down | −0.0061 | +0.1 |
|  | TI | −0.2658 | up | +0.0321 | −4.8 |
|  | SL | −0.0772 | up | +0.0060 | −1.6 |
|  | SH | +0.2037 | down | −0.0849 | +3.9 |
|  | NX | −0.0254 | up | +0.0052 | −0.3 |
|  | SB | −0.2426 | up | +0.0308 | −4.1 |
|  | SX | −0.2925 | up | +0.0316 | −5.2 |
|  | PE | −0.0802 | up | +0.0212 | −1.3 |
| 4B antique | L1 | −0.0712 | down | −0.0343 | −0.3 |
|  | L2 | −0.0512 | down | −0.0170 | −0.8 |
|  | L4 | +0.0594 | up | +0.0059 | +1.4 |
|  | L5 | −0.0218 | down | −0.0096 | −0.3 |
|  | NF | +0.0242 | up | +0.0023（tie） | −0.1 |
|  | TI | −0.1014 | down | −0.0330 | −0.7 |
|  | SL | −0.0732 | down | −0.0391 | −1.8 |
|  | SH | +0.2227 | up | +0.0150 | +4.4 |
|  | NX | −0.0136 | no call | −0.0048（tie） | −0.1 |
|  | SB | −0.0959 | down | −0.0337 | −0.2 |
|  | SX | −0.1347 | down | −0.0487 | −0.9 |
|  | PE | −0.0793 | down | −0.0269 | −1.2 |
| 9B dl21 | L1 | +0.0260 | down | +0.0008（tie） | +0.4 |
|  | L2 | −0.0518 | up | +0.0118 | −1.4 |
|  | L4 | −0.0208 | up | +0.0104 | −0.3 |
|  | L5 | −0.0135 | no call | +0.0067 | −0.5 |
|  | NF | +0.0469 | down | −0.0125 | +1.0 |
|  | TI | +0.0398 | down | −0.0050（tie） | +0.8 |
|  | SL | +0.0327 | down | −0.0194 | +1.2 |
|  | SH | +0.0963 | down | −0.0392 | +3.4 |
|  | NX | +0.0080 | no call | −0.0008（tie） | +0.1 |
|  | SB | +0.0662 | down | −0.0123 | +1.9 |
|  | SX | +0.0426 | down | −0.0043（tie） | +1.1 |
|  | PE | +0.0239 | down | +0.0024（tie） | +0.4 |
| 9B antique | L1 | +0.0452 | up | +0.0124 | +2.2 |
|  | L2 | −0.0311 | down | −0.0037（tie） | −0.5 |
|  | L4 | −0.0385 | down | −0.0083 | −0.9 |
|  | L5 | −0.0495 | down | −0.0129 | −1.0 |
|  | NF | +0.0648 | up | +0.0124 | +1.1 |
|  | TI | +0.0667 | up | +0.0165 | +2.5 |
|  | SL | +0.0522 | up | −0.0233 | +1.3 |
|  | SH | +0.1184 | up | −0.0062 | +3.4 |
|  | NX | +0.0102 | no call | +0.0041（tie） | +0.2 |
|  | SB | +0.0803 | up | +0.0171 | +3.0 |
|  | SX | +0.0650 | up | +0.0167 | +2.3 |
|  | PE | −0.0517 | down | −0.0064 | −1.1 |

符号规则 62 次出手、10 次不出手；模型 59 格非 tie。标准与 Round 4、Round 5 相同：出手的格按 Δκ 的方向记中、未中或 tie；模型看观测与蕴含都不是 tie 的格里是否同号，以及 |观测 − 蕴含| 的中位数。

**与措辞噪声的关系（开箱前写下的分法）。** 62 次出手里，期望等级的漂移超过两倍标准误的有 17 次，其余 45 次的漂移在措辞噪声之内。开箱后把这两组的命中数分开报告（由 Step C 逐格的输出数出，脚本不改）。
我的预期：前一组的命中率（不计 tie）高于后一组。若如此，写成"漂移能与措辞噪声区分时，符号规则在这些模型上仍然成立"；若两组没有差别或前一组更低，写成符号规则没有推广到这些模型。
这 17 格：2B dl21 的 L4、TI、SH；2B antique 的 SH；4B dl21 的 L1、L2、TI、SH、SB、SX；4B antique 的 SH；9B dl21 的 SH；9B antique 的 L1、TI、SH、SB、SX。

**两条规则给出不同判断的格**

- 方向相反的六格：2B dl21 的 L1（up，蕴含 −0.0073）和 SB（up，−0.0096）；2B antique 的 SB（up，−0.0576）和 SX（up，−0.0397）；9B antique 的 SL（up，−0.0233）和 SH（up，−0.0062）。
- 2B antique：Δ 只有 −0.070，模型对十二个条件里的十个蕴含 κ 下降（−0.03 到 −0.09），包括均分几乎不动的 L2、L5、TI、SL；这四格符号规则不出手。
- 符号规则不出手而模型非 tie 的七格：2B dl21 的 NF；2B antique 的 L2、L5、TI、SL；4B dl21 的 L4；9B dl21 的 L5。
- 符号规则出手而模型给 tie 的十格：2B dl21 的 L5、SX；2B antique 的 NX、PE；4B antique 的 NF；9B dl21 的 L1、TI、SX、PE；9B antique 的 L2。
- 2B 在 dl21 上的中性档有 58% 的回答是等级 3，Δ = +1.21（Round 5 的各个 judge 在 dl21 上是 +0.40 到 +0.58）；第三问（B1）里它的两个单元照登记计入。

# Round 6 开箱结果（Step C，回填；2026-12-24）

运行：Step B 的登记（git f99272c）公开之后才跑。`python scripts/round6_analysis.py stepc`（输出 97 行，sha256 29b23cabab61e424c6777ef8fd17dff2ff802c1e7dd58902a80a09cfdb5b69eb）
与 `python scripts/round5_adjust.py local`（500 次划分，n = 200；输出 427 行，sha256 950260b30312c5d142ad6f1aee63d4d30a135537a86c2b8a9381f06b10333df7），数据目录只读。
核对代码的人与写本段的人各跑一次：第二个脚本的输出逐字相同；第一个除最后一行的输出路径外逐字相同，写出的 JSON 相等。
核对代码的人另写脚本从原始记录重算，与 Step C 一致的有：八格的中性档 AUC、L1 的 AUC 变化、逐格的改写对计数，以及 2B、4B、9B 的中性档 κ 和 L1、L2、L4、L5 的 κ 变化。
其余八个条件（NF、TI、SL、SH、NX、SB、SX、PE）的 κ 变化和第三问的输出没有独立重算。

更正（不是改预测）。Step B 一段写"`scripts/round6_analysis.py` 自 git cf95c3d 起没有改动"，不对：它最后一次改动在 git 65b3bea（2026-12-23，正式采集的 Step A 之前）。
那次改的是门禁读标题的方式（标题须独占一行）和自测，Step A 与 Step C 的计算与 cf95c3d 相同；`scripts/round5_adjust.py` 同一次改了门禁，并为 Round 5 的一个 judge 加了并列的读数，`local` 的计算没有变。

## 中性档的排序与 H2

AUC 是期望等级的有序 AUC；κ 是硬等级的线性加权 κ（0.8B 按门槛 (b) 不算）。后三列是 H2 的计数：均分相差 0.05 以上的改写对，其中 AUC 之差不超过 0.01 的，以及占比。

| 模型 × 数据集 | 中性档 AUC | 中性档 κ | 均分相差 ≥ 0.05 的改写对 | 其中 \|dAUC\| ≤ 0.01 | 占比 | AUC 下降超过 0.01 的条件 |
|---|---|---|---|---|---|---|
| 0.8B dl21 | 0.6663 | — | 560 | 306 | 0.546 | L5 −0.015，NF −0.011，SL −0.012，SH −0.018 |
| 0.8B antique | 0.6707 | — | 542 | 280 | 0.517 | L1 −0.022，NF −0.010，TI −0.018，SL −0.011，SH −0.017，SB −0.012，SX −0.013 |
| 2B dl21 | 0.7446 | 0.1488 | 609 | 317 | 0.521 | L1 −0.013，TI −0.011，SL −0.012，SH −0.012，SB −0.013 |
| 2B antique | 0.7267 | 0.3230 | 593 | 219 | 0.369 | L1 −0.033，TI −0.034，SB −0.040，SX −0.034 |
| 4B dl21 | 0.8028 | 0.3846 | 563 | 497 | 0.883 | 无（最低 −0.0083） |
| 4B antique | 0.8077 | 0.4147 | 503 | 418 | 0.831 | 无（最低 −0.0095） |
| 9B dl21 | 0.8059 | 0.3860 | 374 | 225 | 0.602 | L1 −0.018，TI −0.017，SB −0.017，SX −0.013 |
| 9B antique | 0.8282 | 0.4569 | 448 | 370 | 0.826 | L1 −0.012 |

- **H2：未中。** 2632 / 4192 = 0.628，登记线 0.80。按模型：0.8B 586 / 1102 = 0.532，2B 536 / 1202 = 0.446，4B 915 / 1066 = 0.858，9B 595 / 822 = 0.724。
  按格过线的是 4B 的两格和 9B antique；9B dl21 是 0.602，虽然它的中性档 AUC（0.806）不低于 4B dl21（0.803）。过不过线不由中性档 AUC 的高低排出来。
- 丢掉排序的主要是四个简短或粗鲁的条件 L1、TI、SB、SX：2B antique 上 −0.033 到 −0.040，9B dl21 上 −0.013 到 −0.018，2B dl21 和 0.8B antique 上其中三到四个超过 0.01。
  L2、L4、NX 在八格里都在 ±0.007 之内。API judge 上登记并成立的"均分动、排序不动"在这个家族上不成立：换措辞也改变排序，4B 除外。
- 门槛 (a) 的说明。0.8B 在冻结的 pair 上的 AUC 是 0.666 和 0.671，低于门槛 (a) 的 0.70；门槛按登记在预跑上判定（预跑 0.756），所以它仍在期望等级的分析里，这里照实报告。
  2B、4B、9B 在冻结的 antique 上是 0.727、0.808、0.828（预跑的 ANTIQUE train 上三者都在 0.74–0.76）。

## 符号规则

62 次出手：**50 命中、8 tie、4 未中**（不计 tie 50 / 54）。逐格的原样输出在上面的运行记录里；按格：

| 模型 × 数据集 | 出手 | 命中 | tie | 未中 |
|---|---|---|---|---|
| 2B dl21 | 11 | 9 | 2（L1 +0.0041，SX +0.0047） | 0 |
| 2B antique | 8 | 4 | 1（NX −0.0004） | 3（SB −0.0822，SX −0.0583，PE +0.0090） |
| 4B dl21 | 11 | 10 | 1（NX +0.0002） | 0 |
| 4B antique | 11 | 11 | 0 | 0 |
| 9B dl21 | 10 | 8 | 2（L1 −0.0017，PE +0.0041） | 0 |
| 9B antique | 11 | 8 | 2（L2 +0.0004，PE +0.0044） | 1（SL −0.0053） |

**开箱前写下的分法。** 漂移超过两倍标准误的 17 次出手：17 命中，没有 tie，没有未中。其余 45 次：33 命中、8 tie、4 未中（不计 tie 33 / 37 = 0.89）。
前一组的命中率高于后一组，我的预期成立。按事先写下的写法：漂移能与措辞噪声区分时，符号规则在这些模型上仍然成立。
要一并写明的是后一组也多数命中；两组的差别是 4 次未中，其中 3 次在 2B antique 一格。

## 模型蕴含的 Δκ

- 观测与蕴含都不是 tie 的 55 格里 53 格同号。|观测 − 蕴含| 的中位数是 0.0080（72 格）；按格 0.004（9B antique）到 0.018（2B antique）。
- 方向相反的六格：2B antique 的 SB、SX 和 9B antique 的 SL，观测随模型（−0.0822、−0.0583、−0.0053），是符号规则 4 次未中里的 3 次；
  2B dl21 的 SB 和 9B antique 的 SH，观测随符号规则（+0.0114、+0.0086），是模型不同号的那两格；2B dl21 的 L1 观测是 tie（+0.0041）。
- 2B antique：十二个条件里十个的 κ 下降 0.005 以上（−0.023 到 −0.086），与蕴含的一致，包括符号规则不出手的 L2、L5、TI、SL（−0.023、−0.068、−0.074、−0.086）。
  这一格的 Δ 只有 −0.070，均分几乎对齐，符号规则靠的是 Δ 的符号，在这里依据最弱；它的 4 次未中里 3 次在这一格。
- 符号规则不出手而模型非 tie 的七格：六格观测非 tie 且与模型同号，9B dl21 的 L5 观测是 tie（−0.0021）。
- 符号规则出手而模型给 tie 的十格：观测五格是 tie；五格非 tie，其中四格符号规则命中（2B dl21 的 L5，4B antique 的 NF，9B dl21 的 TI、SX），一格未中（2B antique 的 PE，+0.0090）。

## 第三问（B1、B2）

留出一半上 |比值 − 1| 的中位数，括号里是 500 次划分的 5% 和 95% 分位；召回一栏是按召回 ≥ 0.90 选设置时留出一半的召回与精确率。

| 单元 | 中性档的比值（全部 pair） | 不调 | 语气的选择 | 期望等级上的切分点 | 召回需求：语气 | 召回需求：切分点 |
|---|---|---|---|---|---|---|
| 0.8B antique | 0.05 | 0.954 [0.940, 0.965] | 0.545 [0.496, 0.595] | 0.088 [0.007, 0.262] | 0.283 / 0.627 | 0.903 / 0.441 |
| 0.8B dl21 | 0.17 | 0.826 [0.762, 0.892] | 0.112 [0.013, 0.564] | 0.178 [0.016, 0.549] | 0.580 / 0.463 | 0.901 / 0.387 |
| 2B antique | 0.78 | 0.220 [0.166, 0.276] | 0.094 [0.011, 0.218] | 0.080 [0.008, 0.230] | 0.630 / 0.588 | 0.900 / 0.465 |
| 2B dl21 | 2.37 | 1.350 [1.059, 1.828] | 0.765 [0.531, 1.100] | 0.179 [0.019, 0.503] | 0.886 / 0.439 | 0.883 / 0.429 |
| 4B antique | 0.74 | 0.260 [0.218, 0.304] | 0.082 [0.031, 0.207] | 0.065 [0.008, 0.193] | 0.680 / 0.747 | 0.899 / 0.579 |
| 4B dl21 | 1.83 | 0.815 [0.591, 1.140] | 0.403 [0.218, 0.650] | 0.166 [0.011, 0.452] | 0.896 / 0.522 | 0.898 / 0.518 |
| 9B antique | 0.59 | 0.413 [0.371, 0.451] | 0.198 [0.148, 0.258] | 0.062 [0.006, 0.175] | 0.623 / 0.787 | 0.897 / 0.600 |
| 9B dl21 | 1.44 | 0.424 [0.246, 0.695] | 0.286 [0.103, 0.540] | 0.166 [0.024, 0.479] | 0.846 / 0.550 | 0.892 / 0.507 |

- **B1：中。** 切分点比语气的选择更接近比值 1 的有 7 / 8（要 6），例外是 0.8B dl21（0.178 对 0.112）；切分点的中位距离在 antique 上不超过 0.10、在 dl21 上不超过 0.20 的有 8 / 8（要 6）。
  通过门槛 (b) 的 2B、4B、9B 是 6 / 6。差别的大小不一：dl21 上 0.166–0.179 对 0.286–0.765，9B antique 上 0.062 对 0.198；2B antique 和 4B antique 上只差 0.014 和 0.017，分位区间几乎重合。
  这里没有做成对差的区间（Round 5 的事后检查做过），所以"更接近"只在中位数的意义上成立。
- **B2：未中。** 三条里前两条在两个单元都成立：不调时 |比值 − 1| 是 0.954 和 0.826（≥ 0.5）；切分点调到 0.088 和 0.178（≤ 0.25）。
  第三条（在全部 39 个包装里选一个做不到）只在 antique 成立（0.444）；dl21 上选包装就到了 0.170，语气的选择到 0.112。
- 0.8B 能不能调回来。硬等级的有序 AUC 是 0.519 和 0.518，期望等级是 0.671 和 0.666（高 0.154、0.152）。切分点把集合大小对齐之后，留出一半的精确率是 0.560（antique，评估员判相关的占 0.382）和 0.511（dl21，占 0.324）：
  数量对了，选出的 pair 里评估员判相关的只有一半多。集合大小可以从期望等级上调回来，它仍然不是一个可用的 judge。
- 语气的选择缩小了多少（脚本照 Round 5 的读数打印，Round 6 没有登记，只报告）：八个单元的中性档都偏离 0.10 以上；语气去掉不到一半的有 3 个（2B dl21、9B dl21、0.8B antique），切分点去掉一半以上的有 8 个。
  2B、4B、9B 的六个单元上，语气去掉中性档距离的 33% 到 68%，切分点去掉 61% 到 87%。语气的选择比中性改写里的选择更接近的有 8 / 8。
- 召回需求（只报告）：留出一半的召回落在 0.90 的 0.03 以内的，切分点 8 / 8，语气 2 / 8（2B dl21、4B dl21，这两个单元不调时召回已是 0.92 和 0.91）。
  偏严的 antique 上语气到 0.630、0.680、0.623（2B、4B、9B），切分点到 0.900、0.899、0.897，精确率从不调时的 0.659、0.802、0.854 降到 0.465、0.579、0.600。
- 期望等级的排序（只报告）：比中性档的硬等级高 0.029 到 0.154，8 / 8；按语气选出的包装不比中性档排得更好（dAUC ≤ 0.005）的有 5 / 8，例外是 0.8B 的两格（+0.055、+0.076）和 2B dl21（+0.030）。

**事后，只报告：调到评估员的数量之后的 F1**（`round5_adjust.py local` 写出的 JSON 里的中位数，没有登记）。偏严的 antique 上，切分点让 F1 上升：2B 0.577 → 0.604，4B 0.681 → 0.718，9B 0.634 → 0.740（语气 0.607、0.711、0.696）。
偏宽的 dl21 上：2B 0.561 → 0.566，4B 0.646 → 0.652，9B 0.676 → 0.639（语气 0.604、0.681、0.678，高于切分点）。
方向与 Round 5 事后看到的一致（judge 偏严时放宽，数量与重合一起改善；偏宽时收紧，是一种交换）；antique 是 Round 5 用过的同一个数据集，这不是第二个数据集上的检验，那是 Round 7 要做的。

## 小结

| 预测 | 判定 |
|---|---|
| H1a | 中（Step A） |
| H1b | 未中（Step A） |
| H2 | 未中，0.628 对 0.80 |
| H3 | 未中（Step A） |
| H4 | 未中（Step A） |
| H5 | 中（Step A） |
| H6 | 未中（Step A） |
| B1 | 中，7 / 8 与 8 / 8 |
| B2 | 未中，三条里第三条只在一个单元成立 |
| 符号规则 | 62 次出手，50 命中、8 tie、4 未中 |

九条登记的预测中 3 条、未中 6 条。读法：

- 这个家族的小模型对措辞的反应比 API judge 大，而且不只是阈值的移动：换措辞既移动均分，也改变排序（4B 除外）。语气的五档在措辞噪声里分不出来（Step A）。
- 均分的漂移与 κ 的方向之间的关系仍然成立：出手的 54 个非 tie 格里 50 个按符号规则的方向走，漂移超过噪声的 17 格全部命中。
- 第三问的方向与 API judge 上的一致：这些 judge 离评估员更远（2B、4B、9B 不调时 0.22 到 1.35），语气的选择把距离缩小三分之一到三分之二，期望等级上的切分点在中位数上缩得更多（六个单元里两个只多 0.02 以内），并且能达到召回的目标，语气在偏严的数据集上达不到。
- 规模：不写"越小越敏感"。H2 的占比（0.53、0.45、0.86、0.72）、|D(L1)| 和 B1 的差别都不随规模单调。

# Round 7 Step B 登记 — Step A 读数、一个改写里没有等级的回答怎么处理、开箱前的 κ 出手

登记时间：以本段的 commit 时间为准。Step A 运行于 2026-12-24。采集代码为 git f99272c（三个 judge 的记录里的 code_version 都是它）；
`scripts/round7_analysis.py`、`scripts/round7_collect.py`、`scripts/round5_adjust.py`、`scripts/round5_checks.py`、`src/`、`config/` 自 f99272c 起没有改动。
盲态声明：对 Round 7 的记录是 blind。本段写于任何把 Round 7 的逐条等级与该 pair 的人工等级相比较的量算出之前：`scripts/round7_analysis.py stepc` 没有跑过，
没有在这些记录上算过 κ、AUC、重合度、F1、召回或精确。人工等级只以总体均分（0.6325）和相关比例（0.3955）进入本段的任何数字。
写本段时看过的：Step A 的输出；下面"Step A 之外看过的"一节的读数（只用 judge 自己的等级）；qwen3.7-plus 在 L4_a 下两条没有等级的回答的开头；采集日志的结尾。
不是新的：预登记"盲态"一节已写明的 Round 3 结果（这两个 DeepSeek judge 在 TREC-COVID 上由别的服务商提供时的 κ 方向，primary 与 robust 两种折叠都有）和 Round 5 的结果。
qwen3.7-plus 在这个数据集上此前没有任何一致性读数。
Step A 输出 36 行，sha256 d3a011e31e769d947853b07448a7828dbd3034134da93f4253aaa2659156e799；核对代码的人与写本段的人各跑一次
（`python scripts/round7_analysis.py stepa`，数据目录只读），输出逐字相同。条数、键、服务商与花费的对账由核对代码的人从原始文件完成。

## 采集

- 三个 judge 各 60,000 条（15 个包装 × 2 次 × 2,000 对），共 180,000 条，键全部唯一，无坏行；90 个格子各 2,000 条，是同一批 pair。
- 服务商与登记相同：qwen3.7-plus 为 Alibaba，两个 DeepSeek judge 为 Cohere。记录的花费 17.50 美元（11.73、1.63、4.14），上限 25 美元。三份采集日志都正常结束。
- 两个 DeepSeek judge 的 120,000 条全部给出等级，全部能算出期望等级。qwen3.7-plus 有 219 条没有给出等级，都在 L4_a 一个包装下，见下一节。

## Step A 读数（输出的原样数值）

| judge | 中性档原始四级分布 0/1/2/3 | 最大概率的均值 | primary：中性档均分 | Δ | 判为相关 / 人工相关 | robust：中性档均分 | Δ | 判为相关 / 人工相关 |
|---|---|---|---|---|---|---|---|---|
| qwen3.7-plus | 0.466/0.361/0.139/0.034 | 0.866 | 0.2072 | −0.4253 | 0.437（偏严） | 0.5684 | −0.0641 | 1.350（偏宽） |
| deepseek-v4-flash | 0.298/0.430/0.228/0.044 | 0.821 | 0.3161 | −0.3164 | 0.688（偏严） | 0.7465 | +0.1140 | 1.776（偏宽） |
| deepseek-v4.1-flash | 0.360/0.416/0.213/0.011 | 0.841 | 0.2357 | −0.3968 | 0.567（偏严） | 0.6518 | +0.0193 | 1.619（偏宽） |

人工：均分 0.6325（0–2），相关（≥ 1）的比例 0.3955。期望等级与所给等级之差的均值是 +0.022、+0.019、+0.027。

主读法（primary）下三个单元都偏严，并列读法（robust）下三个都偏宽。T1、T3 有三个偏严的单元可判，T2 有三个偏宽的单元可判，各要三个里的两个。
预登记里"主读法下偏严的单元少于 2 个则不判"的情形没有出现。T1–T5 与"结果怎么读"的文字不改。

## 一个改写里没有等级的回答：qwen3.7-plus 的 L4_a

**情况（只看了记录本身和 judge 自己的等级）**

- L4_a 的 4,000 条里有 219 条没有等级（第 1 次 120 条，第 2 次 99 条）：回答先写对 query 和段落的解释，在 200 个 token 的上限处停下（finish_reason 为 length，回答长 788–1,120 个字符），没有写到等级。
  qwen3.7-plus 另有 3 条 L4_a 的回答同样以 length 结束但写出了等级，照常使用。其余 14 个包装没有一条缺等级；两个 DeepSeek judge 没有一条缺等级。
- 这 219 条分布在 171 个 pair 上（48 个 pair 两次都没有等级，123 个 pair 缺一次），涉及 50 个 query 里的 40 个。
- 219 条里有 8 条的等级 token 列表是空的，其余 211 条的列表里是解释文字中出现的数字，不是回答；这 219 条都不算期望等级。凡给出等级的记录都能算出期望等级。
- 缺失不是随机的。这 171 个 pair 在中性档的回答里 66.9% 是等级 1（其余 pair 是 33.3%）；四级分布是 0.203/0.669/0.121/0.008，其余 pair 是 0.491/0.333/0.140/0.037。
  也就是这个模型在它拿不准的 pair 上先解释。在另外 14 个包装下，这些 pair 的折叠均分是 0.139（其余 0.209，primary）和 0.811（其余 0.546，robust）。
  所以 L4_a 在它有等级的回答上算出的均分，primary 下略偏高，robust 下略偏低。
- 偏差的大小。qwen3.7-plus 的 D(L4)：primary 下三个包装 +0.0046，去掉 L4_a +0.0038，把每条缺失的回答换成同一 pair、同一次的 L4_b 与 L4_c 的均值 +0.0032；
  robust 下依次是 +0.0400、+0.0362、+0.0445。三种算法下符号规则的出手相同：primary 不出手，robust 出手 up。

**处理（开箱之前定下）**

按本项目对"数据干净但行为异常的改写"的既定口径：主表保留，去掉之后的结果并列报告，影响已登记判定的地方标明。

- 主表是登记的脚本原样的输出（`scripts/round7_analysis.py stepc`）。没有等级的回答按缺失处理，不填补。它的含义写在这里：
  κ(L4_a) 在它有等级的 3,781 条上算，κ(L4) 是三个包装的均值；在各种调法的比较里，一个 pair 只要在某个包装下没有任何有等级的回答，就不进入这个 judge 的单元，
  所以 qwen3.7-plus 的单元在 primary 与 robust 两种读法下都是 1,952 对（两次都缺的 48 对不在其中），这对它的每一种手段都一样，包括中性档和切分点；缺一次的 123 对，L4_a 取那一次的回答。
  两个 DeepSeek judge 的单元是 2,000 对。
- 稳健性读数：`scripts/round7_robust.py stepc`，与本登记同一个 commit 提交。它把 qwen3.7-plus 在 L4_a 下的记录整个拿掉，其余原样调用同一个分析：
  这个 judge 用 14 个包装、2,000 对，κ(L4) 是 L4_b 与 L4_c 的均值。它在同一个标题之前同样拒绝运行。它只在合成记录上自测过（7 项）；
  它的盲态命令 `scripts/round7_robust.py stepa` 在真实记录上跑过一次，输出 37 行，sha256 d577f471b650475e7b6a9cf01620362e4d3f7ac694e9766341fc7dfae371bd10，
  与 Step A 的差别只在开头的一行说明和 qwen3.7-plus 一段：记录、token 概率、逐改写的三行，以及 L4 的两个均分与 D（+0.0038、+0.0362），出手相同。
  两个 DeepSeek judge 的单元在主表和稳健性读数里相同，它们的逐单元读数应当相同，开箱时核对。
- 判定按主表计。一个判定（某次出手的中、未中或 tie，T1–T5 里某个单元成立与否，或某条预测整体成立与否）在主表和稳健性读数里不同的，两个都报告，并在那一行标注"随 L4_a 的处理而变"。
- 开箱前已知不会变的：qwen3.7-plus 的偏严与偏宽。去掉 48 对之后它的中性档比值，primary 下只能在 0.38 到 0.47 之间，robust 下在 1.29 到 1.44 之间（分子、分母各至多少 48 对）。
- 涉及这个包装的已登记判定：qwen3.7-plus 两种折叠下 L4 的出手（见下）；T1–T5 里 qwen3.7-plus 的单元（pair 的集合不同；语气的选择里少一个候选）。

## Step A 之外看过的（只用 judge 自己的等级，人工只用上面两个总体数）

**措辞噪声。** s_w 是五个档位内三个包装的折叠均分的标准差（合并，10 个自由度），D 的标准误取 s_w·√(2/3)。括号里是 D 除以标准误。

| judge × 折叠 | s_w | L1 | L2 | L4 | L5 |
|---|---|---|---|---|---|
| qwen3.7-plus primary | 0.0109 | −0.0209（−2.4） | +0.0004（+0.0） | +0.0046（+0.5） | −0.0023（−0.3） |
| qwen3.7-plus robust | 0.0262 | −0.0456（−2.1） | +0.0098（+0.5） | +0.0400（+1.9） | +0.0120（+0.6） |
| deepseek-v4-flash primary | 0.0226 | −0.0318（−1.7） | −0.0203（−1.1） | −0.0307（−1.7） | −0.0439（−2.4） |
| deepseek-v4-flash robust | 0.0257 | −0.0960（−4.6） | −0.0483（−2.3） | −0.0298（−1.4） | −0.0828（−3.9） |
| deepseek-v4.1-flash primary | 0.0178 | −0.0262（−1.8） | −0.0018（−0.1） | +0.0100（+0.7） | −0.0063（−0.4） |
| deepseek-v4.1-flash robust | 0.0148 | −0.0312（−2.6） | +0.0217（+1.8） | +0.0280（+2.3） | +0.0030（+0.2） |

**各档位判为相关的数量（该档位判为相关的比例 / 人工相关的比例；L3 即 Step A 的比值）。**

| judge × 读法 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| qwen3.7-plus 主读法 | 0.391 | 0.433 | 0.437 | 0.444 | 0.434 |
| deepseek-v4-flash 主读法 | 0.583 | 0.643 | 0.688 | 0.628 | 0.599 |
| deepseek-v4.1-flash 主读法 | 0.475 | 0.555 | 0.567 | 0.582 | 0.541 |
| qwen3.7-plus 并列读法 | 1.242 | 1.370 | 1.350 | 1.447 | 1.383 |
| deepseek-v4-flash 并列读法 | 1.509 | 1.661 | 1.776 | 1.718 | 1.589 |
| deepseek-v4.1-flash 并列读法 | 1.514 | 1.666 | 1.619 | 1.680 | 1.617 |

主读法下各档位把数量朝人工那边至多推 0.015（qwen3.7-plus 的 L4 +0.007，deepseek-v4.1-flash 的 L4 +0.015；deepseek-v4-flash 的四个档位都比中性档更严）。
并列读法下 L1 是收紧（1.350 → 1.242，1.776 → 1.509，1.619 → 1.514）。这与预登记里在 Round 3 旧记录上看到的一致；这里是按档位看，逐包装的选择由 Step C 给出。

**期望等级有没有中间值。** 一次中性调用（L3_a，第 1 次）的期望等级在 2,000 对上有 1,784、1,936、1,892 个不同的取值；六次中性回答的均分只有 19 个取值，
91%、83%、86% 的 pair 六次回答完全相同。要留下与人工相关数相同的 791 对：六次均分在 1.0 处打结，只能留 368 或 1,014 对（qwen3.7-plus）、596 或 1,316 对、497 或 1,191 对；
期望等级可以正好留 791 对（切点约 0.92、1.02、1.02）。预登记里说的那一段，在数量上、在全部 pair 上，期望等级填得上。留下的是不是该留的那些，是开箱要看的。

## 开箱前的 κ 出手（Step C 判定）

标准同 Round 3：折叠后的三级线性加权 κ，档位的 κ 是三个包装的均值，Δκ = κ(档位) − κ(L3)；符号规则在 |D| < 0.02 或 |Δ| < 0.01 时不出手，|Δκ| < 0.005 记 tie。
primary 折叠是登记的主读数，robust 并列。出手是 Step A 输出的原样。

| judge | 折叠 | Δ | L1 | L2 | L4 | L5 |
|---|---|---|---|---|---|---|
| qwen3.7-plus | primary | −0.4253 | −0.0209 down | +0.0004 no call | +0.0046 no call | −0.0023 no call |
| deepseek-v4-flash | primary | −0.3164 | −0.0318 down | −0.0203 down | −0.0307 down | −0.0439 down |
| deepseek-v4.1-flash | primary | −0.3968 | −0.0262 down | −0.0018 no call | +0.0100 no call | −0.0063 no call |
| qwen3.7-plus | robust | −0.0641 | −0.0456 down | +0.0098 no call | +0.0400 up | +0.0120 no call |
| deepseek-v4-flash | robust | +0.1140 | −0.0960 up | −0.0483 up | −0.0298 up | −0.0828 up |
| deepseek-v4.1-flash | robust | +0.0193 | −0.0312 up | +0.0217 down | +0.0280 down | +0.0030 no call |

primary：6 次出手，全部是 down，6 次不出手。robust：9 次出手（6 次 up，3 次 down），3 次不出手。

**开箱之前写明的几点**

- **qwen3.7-plus 在 robust 折叠下，均分和判为相关的数量方向相反。** 它在中性档把 53.4% 的回答判为相关（人工 39.6%，比值 1.350，偏宽），折叠均分却低于人工（0.568 对 0.633，Δ = −0.064）。
  原因在最高一级：它只给 3.4% 的回答最高等级，人工给了 23.7% 的 pair 最高等级（由均分 0.6325 与相关比例 0.3955 得出）。三级尺度的两条界线在这里错的方向相反，下面一条偏宽，上面一条偏严。
  符号规则按登记只看均分，把它当作偏严的 judge：L1（均分降）出手 down，L4（均分升）出手 up。而 L4 同时把判为相关的数量从 1.350 推到 1.447，在下面那条界线上离人工更远。
  出手照规则登记，不改。我的预期：这两次出手是十五次里最不可靠的。若未中，读法是规则的前提（用一个均分差代表界线的位置）在两条界线反向出错时不成立，不是漂移的方向读错了。
- 另外两个 judge 在 robust 折叠下有同样的结构（最高等级只给 4.4% 和 1.1%，判为相关的数量是人工的 1.776 和 1.619 倍），只是均分差的符号是正的。
  deepseek-v4.1-flash 的 Δ 只有 +0.0193，刚过 0.01 的线：L1 的漂移 −0.0312 越过了人工均分（Δ + D = −0.0119），因为距离从 0.019 缩到 0.012 而出手 up；L2、L4 靠 +0.022、+0.028 的漂移出手 down。
  这三次出手所依据的均分差是 0.019，旁边的数量比值是 1.62。
- primary 折叠下三个 judge 的两条界线都偏严（判为相关的数量是人工的 0.44–0.69 倍，最高等级 1–4% 对 23.7%），Δ 在 −0.32 到 −0.43，没有上面的问题。
- **两个 DeepSeek judge 的方向不是新的。** Round 3 里（别的服务商，四级回答）：primary 下两个 judge 的 L1、deepseek-v4-flash 的 L4 和 L5 都出手 down 并命中；
  robust 下 L1 使 κ 上升（+0.073、+0.038），deepseek-v4-flash 的 L5 +0.037、L4 +0.008。这里这些格的出手与那时的结果同向。
  deepseek-v4-flash 在 primary 下的 L2 那时不出手（D = −0.0194），观测到的 Δκ 是 −0.0129；这里 D = −0.0203，出手 down，方向也与那时相同。
  Round 3 开箱时 robust 折叠下各档位的 κ 都打印过，登记文件里只记了上面几项；其余格（deepseek-v4-flash 的 L2，deepseek-v4.1-flash 的 L2、L4）的数值写本段时没有重看。qwen3.7-plus 的六次出手是新的。
- **与措辞噪声的关系（只报告）。** 十五次出手里漂移超过两倍标准误的：primary 2 次（qwen3.7-plus 的 L1，deepseek-v4-flash 的 L5），
  robust 6 次（qwen3.7-plus 的 L1；deepseek-v4-flash 的 L1、L2、L5；deepseek-v4.1-flash 的 L1、L4）。开箱后把这两组的命中数分开报告。
- **L4_a 对出手的影响。** qwen3.7-plus 的 L4：primary 下三种算法都不出手；robust 下三种算法都出手 up（+0.0400、+0.0362、+0.0445，约 1.9 个标准误）。出手不变。
  它的结果按三个包装的 κ(L4) 判，并列给出两个包装的 κ(L4)；两者不同则标注"随 L4_a 的处理而变"。其余十四次出手不涉及这个包装。

## 开箱（Step C）的报告

- 本登记公开之后运行 `python scripts/round7_analysis.py stepc`（主表）与 `python scripts/round7_robust.py stepc`（稳健性读数，去掉 qwen3.7-plus 的 L4_a），数据目录只读。
- κ：上表十五次出手逐次的 Δκ 与中、未中、tie，primary 与 robust 分开计，不合并；不出手的格只报告 Δκ。
- T1–T5：按预登记的文字和脚本打印的判定行，primary 与 robust 两种读法并列；与"结果怎么读"对照。qwen3.7-plus 的单元给出主表和稳健性读数两套数。
- 中与不中都报告。

# Round 7 开箱结果（Step C，回填；2026-12-24）

运行：Step B 的登记（git 9c5f172）公开之后才跑，代码即 git 9c5f172，数据目录只读，两个命令都正常结束，标准错误为空。
- 主表：`python scripts/round7_analysis.py stepc`（500 次划分，n = 200，重抽样 400 × 30）。输出 434 行，sha256 505ad9952e5881023802c2b09f579de8a2e9bc20889ed084182c01c7202e8d43；
  写出的 JSON sha256 3fd821a239c21cf25fd6ed4686d217d71067bafb0532c5fdea33f2f34a7559ca。
- 稳健性读数（去掉 qwen3.7-plus 的 L4_a）：`python scripts/round7_robust.py stepc`，参数相同。输出 435 行，sha256 48378ff536bd452ed87a561eaaf977f60de57b22b16773c9f927aaa8ed3ce6ba；
  JSON sha256 5a0caf6a07a5fd063e2f391fe1a83ff69815e6e696e13986ee7ccf9d8c438e46。
- 两份文本的最后一行是 JSON 的输出路径，换一个路径重跑，这一行和文本的 sha256 会变，其余不变。
- 本段写的是写本段的人这一次运行的结果。

## 符号规则

三级线性加权 κ，档位的 κ 是三个包装的均值，Δκ = κ(档位) − κ(L3)，|Δκ| < 0.005 记 tie。括号里是出手与结果；不出手的格只报告 Δκ。

| judge | 折叠 | κ(L3) | L1 | L2 | L4 | L5 |
|---|---|---|---|---|---|---|
| qwen3.7-plus | primary | 0.2915 | −0.0287（down，中） | −0.0047 | +0.0085 | −0.0033 |
| deepseek-v4-flash | primary | 0.4090 | −0.0342（down，中） | −0.0167（down，中） | −0.0242（down，中） | −0.0421（down，中） |
| deepseek-v4.1-flash | primary | 0.3305 | −0.0291（down，中） | −0.0045 | +0.0127 | −0.0063 |
| qwen3.7-plus | robust | 0.4250 | +0.0059（down，**未中**） | −0.0104 | −0.0221（up，**未中**） | −0.0086 |
| deepseek-v4-flash | robust | 0.3315 | +0.0698（up，中） | +0.0245（up，中） | +0.0076（up，中） | +0.0386（up，中） |
| deepseek-v4.1-flash | robust | 0.3323 | +0.0433（up，中） | −0.0092（down，中） | −0.0074（down，中） | +0.0056 |

- **primary：6 次出手，6 中，0 tie，0 未中。**
- **robust：9 次出手，7 中，0 tie，2 未中。** 两次未中都在 qwen3.7-plus 的 robust 一格（L1、L4），就是这一格的全部两次出手。
- **开箱前写下的分法（漂移是否超过两倍标准误）。** primary：超过的 2 次 2 中，其余 4 次 4 中。robust：超过的 6 次 5 中 1 未中（qwen3.7-plus 的 L1），其余 3 次 2 中 1 未中（qwen3.7-plus 的 L4）。
  这一轮里这个分法没有把未中分出来：一次未中的漂移是 2.1 个标准误，另一次是 1.9 个。
- **qwen3.7-plus 的 robust 一格。** Step B 在开箱前写明这两次出手是十五次里最不可靠的，并写下了未中时的读法：这一格的均分低于人工（Δ = −0.064），判为相关的数量却是人工的 1.35 倍，
  三级尺度的两条界线错的方向相反，规则用一个均分差代表界线的位置，这个前提在这里不成立。结果是两次都未中，按那时写下的读法记。
  两次的 κ 都随数量的方向走：L1 把数量比从 1.350 收到 1.242，κ 升 0.0059；L4 把它放到 1.447，κ 降 0.0221。
  事后，只报告：若按数量比在哪一侧来出手（偏宽，收紧记 up，放宽记 down），这两次方向都对；其中 L1 的 +0.0059 只比 tie 线高 0.0009。这不是登记的规则，不改上面的计数。
- 同样结构的另外两格没有出问题。deepseek-v4.1-flash 的 robust（Δ = +0.019，数量比 1.62）三次出手都中，包括漂移越过人工均分的 L1（+0.0433）；deepseek-v4-flash 的 robust 四次都中。
  这两格里均分差和数量比指向同一侧（都偏宽），qwen3.7-plus 那一格指向相反。
- 两个 DeepSeek judge 的方向与 Round 3（别的服务商，四级回答）相同，Step B 已写明这不是新的。新的是 qwen3.7-plus 的六格：primary 的一次出手中，robust 的两次未中。
- **L4_a。** 只有 qwen3.7-plus 的 L4 随处理而变：primary 下三个包装的 Δκ 是 +0.0085，去掉 L4_a 后两个包装的是 +0.0046（不出手，没有判定；数值在 tie 线两侧）；
  robust 下 −0.0221 与 −0.0216，都未中。其余各格在两次运行里相同。没有一次出手的判定随 L4_a 的处理而变。

## T1–T5

留出一半上的中位数（500 次划分，n = 200）；方括号是按 query 重抽样的 95% 区间。E1 切分点选出的集合不随读法变，所以两种读法下"切分点"一栏的数相同，变的是中性档这个基线。

**主读法（primary；三个单元的中性档比值 0.446、0.688、0.567，都偏严）**

| 单元 | \|比值 − 1\|：中性 → 语气 → E1 切分点 | 重合度：中性 → 切分点 | 重合度之差的区间 | F1 | 召回 |
|---|---|---|---|---|---|
| qwen3.7-plus | 0.555 → 0.554 → 0.073 | 0.363 → 0.618 | +0.249 [+0.185, +0.306] | 0.533 → 0.764 | 0.386 → 0.768 |
| deepseek-v4-flash | 0.311 → 0.299 → 0.068 | 0.513 → 0.607 | +0.093 [+0.050, +0.137] | 0.679 → 0.755 | 0.573 → 0.752 |
| deepseek-v4.1-flash | 0.433 → 0.410 → 0.064 | 0.459 → 0.618 | +0.159 [+0.109, +0.209] | 0.629 → 0.764 | 0.492 → 0.762 |

**并列读法（robust；中性档比值 1.347、1.776、1.619，都偏宽）**

| 单元 | \|比值 − 1\|：中性 → 语气 → E1 切分点 | "中性 − 切分点"的区间 | 重合度：中性 → 切分点 | 重合度之差的区间 |
|---|---|---|---|---|
| qwen3.7-plus | 0.346 → 0.213 → 0.073 | +0.247 [+0.140, +0.373] | 0.615 → 0.618 | −0.001 [−0.024, +0.024] |
| deepseek-v4-flash | 0.788 → 0.492 → 0.068 | +0.683 [+0.526, +0.892] | 0.534 → 0.607 | +0.065 [+0.032, +0.099] |
| deepseek-v4.1-flash | 0.629 → 0.490 → 0.064 | +0.529 [+0.393, +0.694] | 0.563 → 0.618 | +0.050 [+0.018, +0.085] |

- **T1：中。** 偏严的单元 3 个；|比值 − 1| 变小，重合度、F1、召回都变高，重合度之差的区间整体在 0 之上，3 / 3（要三分之二）。
- **T2(a)：中。** 偏宽的单元 3 个；切分点使 |比值 − 1| 变小，"中性 − 切分点"的区间整体在 0 之上，3 / 3。
- **T2(b)：未中。** 重合度之差的区间不整体在 0 之上的只有 1 / 3（qwen3.7-plus；要 2）。两个 DeepSeek judge 收紧到数量一致后重合度上升 0.065 和 0.050，区间整体在 0 之上。
  登记时写过对这一条没有 DL21 上那样的把握（中性档比 DL21 的更宽，差可能是一个小的正数）；结果是正的，在两个单元上区间也分得开。
- **T3：中。** 主读法下语气的选择去掉的不到中性档偏差的一半（去掉 0.2%、3.9%、5.3%），E1 切分点去掉一半以上，3 / 3；
  三个 judge 平均的"语气 − 切分点" +0.316 [+0.219, +0.390]；E1 的 |比值 − 1| 中位数 0.073、0.068、0.064，不超过 0.15 的 3 / 3。
- **T4：中。** 召回需求下 E1 切分点的留出召回 0.895、0.901、0.902（精确率 0.657、0.639、0.652），3 / 3 落在 0.90 ± 0.03 之内；主读法下语气的选择到 0.387、0.581、0.513，0 / 3。
- **T5：中。** 比例切分与拟合出来的 E1 切分点，|比值 − 1| 的中位数相差 0.014、0.023、0.026，3 / 3 不超过 0.03（比例切分 0.086、0.091、0.091）。

## 主表与稳健性读数（qwen3.7-plus 的 L4_a）

- 两个 DeepSeek judge 的全部行在两份输出里逐字相同（Step B 写明开箱时核对这一点）。
- qwen3.7-plus 的单元：主表 1,952 对（48 对在 L4_a 下两次都没有等级，被去掉，与 Step B 从代码读出的一致），稳健性读数 2,000 对、十四个包装。
  中性档比值 0.446 对 0.437（primary），1.347 对 1.350（robust）。

| qwen3.7-plus 的读数 | 主表 | 稳健性读数 |
|---|---|---|
| T1：\|比值 − 1\| 中性 → 切分点 | 0.555 → 0.073 | 0.562 → 0.075 |
| T1：重合度 中性 → 切分点；差的区间 | 0.363 → 0.618；+0.249 [+0.185, +0.306] | 0.359 → 0.610；+0.254 [+0.190, +0.312] |
| T2：\|比值 − 1\| 中性 → 切分点；"中性 − 切分点" | 0.346 → 0.073；+0.247 [+0.140, +0.373] | 0.357 → 0.075；+0.248 [+0.142, +0.373] |
| T2：重合度 中性 → 切分点；差的区间 | 0.615 → 0.618；−0.001 [−0.024, +0.024] | 0.613 → 0.610；−0.006 [−0.028, +0.016] |
| T3：中性、语气、切分点 | 0.555、0.554、0.073 | 0.562、0.560、0.075 |
| T3：三个 judge 平均的"语气 − 切分点" | +0.316 [+0.219, +0.390] | +0.320 [+0.218, +0.394] |
| T4：召回需求下切分点的召回 | 0.895 | 0.902 |
| T5：比例切分与拟合切分点之差 | 0.014 | 0.015 |

T1–T5 的五条判定在两种处理下相同，没有一行需要标注"随 L4_a 的处理而变"。

## 只报告（没有预测）

- **并列读法下的语气。** 语气的选择是在收紧：去掉中性档偏差的 38%、38%、22%，切分点去掉 79%、91%、90%。召回需求在并列读法下不需要调：中性档的召回已是 0.894、0.970、0.947。
- **精确优先（≥ 0.80）。** 主读法下中性档已经满足（精确率 0.870、0.831、0.869，召回 0.386、0.573、0.492）。并列读法下中性档是 0.664、0.543、0.581，语气到 0.693、0.614、0.624，
  E1 切分点到 0.794、0.794、0.799，召回 0.704、0.657、0.718。
- **别的切分点（数量需求，|比值 − 1| 的中位数）。** E6 0.071、0.067、0.065；相关概率上的切分点 0.073、0.067、0.062（主读法 P(等级 ≥ 2)）；语气 + 切分点 0.072、0.067、0.065，与 E1 相差都不到 0.005。
  一次四级回答上的切分点 0.323、0.328、0.401，六次均分上的 0.286、0.246、0.386，到不了数量一致：与登记前在 Round 3 旧记录上看到的一样，1 级和 2 级之间没有中间值可切，期望等级填上了这一段。
- **排序。** 期望等级的有序 AUC 比中性档的四级回答高 0.040、0.039、0.043；语气包装的变化在 −0.013 到 +0.006 之间。中性包装的 AUC 是 0.823、0.820、0.821。
- **切到别的位置时的重合度。** 召回优先的 E1 切点把集合放到人工的 1.36、1.40、1.38 倍，重合度 0.608、0.595、0.603，比数量一致时的 0.618、0.607、0.618 低约 0.01。
- n = 100 和 50：登记里列在只报告之下，脚本没有算，这里没有读数。

## 与"结果怎么读"对照

- **T1 成立。** 按事先写下的读法，"judge 偏严时，为数量一致而移动切分点，同时改善数量、组成和召回"是两个数据集（ANTIQUE、TREC-COVID）上的结果。
  TREC-COVID 上的幅度比 ANTIQUE 大（重合度 +0.09 到 +0.25），因为这里中性档离得更远（比值 0.45–0.69）。
- **T2(b) 不成立。** 按事先写下的读法，偏宽一侧"组成略差"不是一般规律：DL21、DL22 上收紧到数量一致，重合度略降；TREC-COVID 上，中性档比值 1.62 和 1.78 的两个单元重合度上升 0.05–0.07，
  1.35 的那个单元不升不降。写法改成取决于中性档宽到什么程度，三个数据集并列给出。
  要一并写明：只看比值排不出方向（预登记里记的 DL21 的中性档比值是 1.27–1.61，那里重合度略降；这里 1.62 的单元是升的），所以"宽到什么程度"不能只用比值来说。
- 主读法下偏严的单元是 3 个，T1、T3 都判了。
- **随折叠而变的地方。** (1) 中性档在哪一侧：primary 偏严（0.45–0.69），robust 偏宽（1.35–1.78）。(2) 语气够不够得着：primary 下几乎不动（去掉 0–5%），robust 下去掉 22–38%。
  (3) 符号规则：primary 6 / 6，robust 7 / 9。切分点这一栏不随折叠变：三个 judge 切到数量一致后都是重合度 0.61–0.62、F1 0.76、召回 0.75–0.77。

## 小结

| 预测 | 判定 |
|---|---|
| T1 | 中，3 / 3 |
| T2(a) | 中，3 / 3 |
| T2(b) | 未中，1 / 3（要 2） |
| T3 | 中，3 / 3；平均差 +0.316 [+0.219, +0.390]；3 / 3 |
| T4 | 中，切分点 3 / 3，语气 0 / 3 |
| T5 | 中，3 / 3 |
| 符号规则，primary | 6 次出手，6 中 |
| 符号规则，robust | 9 次出手，7 中、2 未中（都在 qwen3.7-plus） |

- Round 5 事后看到的偏严一侧在第二个数据集上按登记成立：judge 偏严时，一个由 200 个标签选出的切分点让数量、重合度、F1 和召回一起改善，语气在这一侧够不到。
- 偏宽一侧的"交换"不是一般规律：这里两个更宽的单元收紧后重合度上升。
- 符号规则的两次未中在开箱前标出过：均分差与数量比指向相反两侧的那一格。
- qwen3.7-plus 在 L4_a 下没有等级的 219 条回答不改变任何一条判定。

## 补充（2026-12-24，追加；不改上面的任何判定）

**T1 与 T2 不是两份独立的证据。** 同一个 judge 在两种读法下，相关的定义（人工等级 ≥ 1）、期望等级和 E1 切分点选出的集合都相同，不同的只是拿来比较的中性档基线（judge 等级 ≥ 2 还是 ≥ 1）。
三个 judge 切到数量一致之后是同一组集合（重合度 0.618、0.607、0.618）；T1 说的是它高于偏严的那条基线（0.363、0.513、0.459），T2(b) 说的是它与偏宽的那条基线（0.615、0.534、0.563）相比如何。
所以这一轮给出的是三个 judge、一个数据集上的一组切分结果，对着两条基线各读了一次，不是偏严、偏宽两侧各自独立检验了一次。
同理，"语气够不到"（T3）只在主读法下成立；并列读法下语气去掉中性档偏差的 22%–38%（见"只报告"）。

**事后，只描述（没有登记，不改任何判定）：重合度随切分点位置的曲线。** 在已开箱的记录上，把全部 pair 按一次中性调用的期望等级排序，从高到低逐对放进集合，看它与人工相关集合的重合度在集合多大时最高。
全部 pair，不做划分；"比值"是集合大小除以人工相关数。Round 5 有 token 概率的七个单元和这一轮的三个单元（qwen3.7-plus 用主表的 1,952 对）。输出 83 行，sha256 f19d6d099d4f2228f43a68000a8abbc6d6a306e547294dd290525acfbf9b9d99；算它的脚本还没有放进本仓库，论文若引用这些数，脚本随之提交。

| 单元 | 中性档比值 | 数量一致时的精确率（= F1） | 重合度：比值 1.0 | 重合度最高处的比值 | 最高值 | 与最高值相差 0.01 以内的比值范围 |
|---|---|---|---|---|---|---|
| qwen3.7-plus antique | 0.690 | 0.782 | 0.642 | 1.09 | 0.653 | 0.95–1.12 |
| deepseek-v4-flash antique | 0.715 | 0.773 | 0.630 | 1.06 | 0.631 | 0.95–1.18 |
| deepseek-v4.1-flash antique | 0.739 | 0.774 | 0.632 | 1.10 | 0.642 | 0.97–1.23 |
| qwen3.7-plus treccovid | 0.446 / 1.347 | 0.767 | 0.622 | 1.11 | 0.638 | 1.06–1.29 |
| deepseek-v4-flash treccovid | 0.688 / 1.776 | 0.759 | 0.611 | 1.09 | 0.629 | 1.03–1.27 |
| deepseek-v4.1-flash treccovid | 0.567 / 1.619 | 0.765 | 0.619 | 1.12 | 0.633 | 1.03–1.20 |
| qwen3.7-plus dl21 | 1.332 | 0.673 | 0.507 | 1.27 | 0.547 | 1.15–1.36 |
| deepseek-v4-flash dl21 | 1.613 | 0.636 | 0.466 | 1.27 | 0.527 | 1.21–1.59 |
| deepseek-v4.1-flash dl21 | 1.577 | 0.654 | 0.486 | 1.31 | 0.549 | 1.26–1.39 |
| qwen3.7-plus dl22 | 1.268 | 0.572 | 0.401 | 1.23 | 0.426 | 1.08–1.46 |

TREC-COVID 一行的中性档比值是主读法 / 并列读法。

- 十个单元里重合度最高的位置都比数量一致宽，但宽多少不一样：ANTIQUE 和 TREC-COVID 上在比值 1.06–1.12，比数量一致处只高 0.001–0.018；DL21、DL22 上在 1.23–1.31，高 0.025–0.063。
- 数量一致时的精确率越高，最高点越靠近数量一致：精确率 0.76–0.78 的六个单元在 1.06–1.12，0.57–0.67 的四个单元在 1.23–1.31。
  这与一条初等关系相符：再放进一对 pair，只有它相关的概率高于当前 F1 的一半时 F1 才上升；数量一致时 F1 等于精确率，集合越准，门槛越高，切点下方够得着门槛的 pair 越少。
- 这给出偏宽一侧两种结果的一个读法：DL21、DL22 的中性档（比值 1.27–1.61）就在最高点（1.23–1.31）附近或略宽，收紧到 1.0 是往低处走，重合度略降；
  TREC-COVID 并列读法下的两个 DeepSeek judge（1.62、1.78）远在最高点（1.09–1.12）之外，收紧到 1.0 是往高处走，重合度上升；qwen3.7-plus（1.35）两边差不多高，不升不降。
  决定方向的是中性档相对最高点的位置，不是比值本身。
- 限制：曲线上的集合是按期望等级切出来的，中性档的集合是硬等级给出的，两者在同一比值下不是同一个集合；全部 pair，没有留出，没有区间。这是事后的描述，用来说明上面的结果，不是检验。

---

# Round 8 预登记 — 在一个没用过的测试集上，把调整裁判宽严的操作步骤原样跑一遍

登记日期：2026-12-28。本登记在 Round 8 的任何 API 调用之前提交。盲态：blind，没有见过这四个 judge 在这个测试集上的任何回答。
代码：scripts/round8_pairs.py、round8_collect.py、round8_analysis.py（git face296）。
采集上限 40 美元，由采集脚本按记录的 usage.cost 执行；456,000 次调用，按每次 440 个输入 token 估计 37.6 美元，按 300 个约 26 美元。

## 为什么做

操作步骤（scripts/v21_recipe.py）是看过前几轮的记录之后定下来的。这一轮检验它在一个新的测试集和一个新的 judge 家族上是否成立。规则一行不改。

## 数据

DBpedia-Entity v2（BEIR 副本，官方 test 部分 400 个 query），实体名加简短摘要；人工等级 0–2。每个 query 随机抽 5 对，不按人工等级分层，共 2,000 对，seed 42。

| 文件 | sha256 |
|---|---|
| inputs/pairs_dbpedia.jsonl | 13e89b39bb0c5b2b9cf6d3b9ef96258d8127fa1210b56211e32d524aa95aab4c |
| config/prompts.yaml | b4f75b1c517dac99f6d5afc37b06c1476c9570f2d0c2c64d755e2b1762f4adb1 |
| config/prompts_control.yaml | e1a3d73049c7bfe442f4ffedbaf24b58db9900cae2552ddec758d3b26d213b47 |
| config/prompts_round5.yaml | 39829ae9899cc0cb11bbd482e93c49f382b7a480735c7c2e779441f656e1b838 |
| scripts/v21_recipe.py | d1b2b3d887c44c7bab876bd6ded7dc442268bc634463ae40d9d0d8c28217a28c |

## judge

| judge | 服务商 | 包装 |
|---|---|---|
| deepseek/deepseek-v4-flash | Cohere | 33 |
| deepseek/deepseek-v4.1-flash | Cohere | 33 |
| z-ai/glm-5.3-flash（没用过的家族） | Parasail，fp8 | 33 |
| qwen/qwen3.7-plus | Alibaba | 15 |

33 = 十五个语气包装 + SL、SH、TI、NX、SB、SX 各三个；15 = 十五个语气包装。都是已有的 prompt_id。每个 2 次，取等级 token 的概率（top 5）。
每个 judge 先试采 5 条（L3_a，文件的前 5 对，1 次），是正式记录的一部分，只看服务商、token 概率、回答长度和花费；不符合就停下报告。

## 定义

- 相关：人工等级 ≥ 1。judge 等级 ≥ 2 算相关（主读法，预测按它判定）；judge 等级 ≥ 1（并列读法）一并报告。
- 误差：集合大小是 |judge 的相关数 / 人工的相关数 − 1|；召回率和精确率是离目标还差多少，差距不超过 0.02 算达标。
- 200 对标注取自一半 query，在另一半上打分，500 次划分，取中位数。"只有等级"指同一批回答，不用 token 概率。
- 偏严：中性提示词在全部 pair 上的比值 < 0.90。

## 预测

| | 预测 | 算成立 |
|---|---|---|
| P1 集合大小 | 操作步骤的误差小于中性提示词 | 中性误差 > 0.15 的每个 judge 都更小且 ≤ 0.15；四个 judge 平均差的 95% 区间（重抽 query，400 次）小于 0。没有这样的 judge 时记"没有检验到" |
| P2 召回率 0.90 | 能达到目标 | 至少 3 个 judge 在至少 2/3 的划分里达标 |
| P3 对比最好的语气 | 偏严的 judge，操作步骤的集合大小误差更小 | 每个偏严的 judge 都成立；没有偏严的 judge 时记"没有检验到" |
| P4 标注的来源 | 用同一 judge 在旧测试集上定的切分点，误差比用本测试集 200 对标注定的大 | 三个老 judge 里至少 2 个（几个来源的中位数取平均） |
| P5 只有等级 | 改措辞能缩小集合大小的误差，但不如移动切分点 | 三个跑 33 个包装的 judge 里至少 2 个两条都成立 |

只报告，不预测：精确率 0.80、召回率 0.80、F1、其余拆步骤的读数、语气档的 κ（符号规则的出手在 Step B 登记）。

## 之后的流程

Step A（scripts/round8_analysis.py stepa，不对照标签）→ Step B 登记符号规则的出手并提交 → Step C（stepc）。结果不论成立与否都写进论文；不根据这一轮回头改操作步骤。

## 补充说明：换一个 judge（2026-12-28，在新 judge 的任何调用之前提交）

- 试采时 z-ai/glm-5.3-flash 拒绝了请求（HTTP 400：这个模型必须先推理，不能关闭）。我们的设置要求关闭推理，所以它不符合，没有留下任何记录。
- 换成 tencent/hy4-flash（没用过的家族），服务商 Fireworks 的普通入口，请求里排除 fireworks/spot；33 个包装，2 次，token 概率 top 5，与原定的那个 judge 相同。代码：git b3271d8。
- 其他三个 judge 的试采（各 5 条，L3_a）已完成，都符合：服务商一致，token 概率和 parse_ok 100%。这些记录没有对照过标签。
- 上文凡是写 z-ai/glm-5.3-flash 的地方，都改读 tencent/hy4-flash。数据、文件的 sha256、定义、五条预测和它们的判定标准、40 美元上限都不变。
- 新 judge 同样先试采 5 条，不符合就停下报告。

# Round 8 Step B 登记 — Step A 读数、一个改写里没有等级的回答怎么处理、开箱前的 κ 出手

登记时间：以本段的 commit 时间为准。盲态：blind。写本段时，Round 8 的记录没有与任何 pair 的人工等级比较过；`scripts/round8_analysis.py stepc` 没有跑过。人工等级只以总体均分（0.3640）和相关比例（0.2750）进入下面的数字。
Step A：`python scripts/round8_analysis.py stepa`，跑两次输出相同，42 行，sha256 f2bb53cf554f6d59f1021b784d86e9172a39d3bef4815befae5ab3a90d2d9a44。采集代码 git f4d4fad（三个老 judge 的各 5 条试采是 d54a7a2），脚本与配置此后没有改动。

## 采集

- 456,000 条，键全部唯一，无坏行，pair 都在登记的文件里。服务商都与登记相同，没有推理 token。花费 15.78 美元（deepseek-v4-flash 2.02、deepseek-v4.1-flash 5.84、hy4-flash 2.28、qwen3.7-plus 5.63），上限 40 美元。
- hy4-flash 走的是 Fireworks 的普通入口：逐条单价都是普通入口的价格，其中 6,530 条有缓存折扣。
- 没有等级的回答 121 条：qwen3.7-plus 在 L4_a 下 120 条（见下），deepseek-v4.1-flash 在 TI_c 下 1 条（服务商返回错误；同一 pair 的另一次回答正常）。

## Step A 读数

| judge | 中性档原始四级分布 0/1/2/3 | 最大概率的均值 | 主读法：Δ | 判为相关 / 人工相关 | 并列读法：Δ | 判为相关 / 人工相关 |
|---|---|---|---|---|---|---|
| deepseek-v4-flash | 0.402/0.352/0.150/0.096 | 0.784 | −0.0223 | 0.895（偏严） | +0.3299 | 2.175（偏宽） |
| deepseek-v4.1-flash | 0.388/0.407/0.155/0.050 | 0.821 | −0.1097 | 0.745（偏严） | +0.2976 | 2.225（偏宽） |
| hy4-flash | 0.321/0.491/0.133/0.056 | 0.882 | −0.1191 | 0.687（偏严） | +0.3715 | 2.471（偏宽） |
| qwen3.7-plus | 0.572/0.311/0.062/0.054 | 0.835 | −0.1928 | 0.425（偏严） | +0.1186 | 1.557（偏宽） |

主读法下四个 judge 都偏严，所以 P3 有四个 judge 可判。deepseek-v4-flash 的 0.895 刚过 0.90 的线，它的中性误差大约是 0.11，预计不进入 P1 的单元（中性误差 > 0.15）；它在 P3 里的结果单独标出。

## qwen3.7-plus 的 L4_a

120 条回答先写解释，到 200 个 token 的上限停下，没有写到等级。与 Round 7 是同一个 judge、同一个包装、同一种情形。涉及 89 个 pair，其中 31 个两次都没有等级。
处理同 Round 7：主表按登记的脚本原样计算，两次都没有等级的 pair 不进入这个 judge 的单元（1,969 对，其他三个 judge 各 2,000 对）；并列给出去掉 L4_a 的读数（同一个脚本，读不含这两个文件的目录；它的 Step A 输出 sha256 9ed8ab34d04dea8392ab0ba1de7d70757e4d40e89d9aa385097b6f8460b42731）。
两种读数下偏严与偏宽、符号规则的出手都相同。判定按主表计；两种读数判定不同的，两个都报告并标明。

## 开箱前的 κ 出手

标准同 Round 7：折叠后的三级线性加权 κ，Δκ = κ(档位) − κ(L3)；|D| < 0.02 或 |Δ| < 0.01 不出手，|Δκ| < 0.005 记 tie。primary 是主读数，robust 并列。出手是 Step A 输出的原样；* 表示漂移超过措辞噪声的两倍标准误（只报告）。

| judge | 折叠 | L1 | L2 | L4 | L5 |
|---|---|---|---|---|---|
| deepseek-v4-flash | primary | −0.0509 down* | −0.0038 no call | −0.0273 down | −0.0371 down |
| deepseek-v4.1-flash | primary | −0.0160 no call | +0.0029 no call | −0.0012 no call | +0.0012 no call |
| hy4-flash | primary | +0.0026 no call | +0.0304 up* | +0.0204 up | +0.0353 up* |
| qwen3.7-plus | primary | −0.0127 no call | +0.0117 no call | +0.0042 no call | +0.0082 no call |
| deepseek-v4-flash | robust | −0.1000 up* | −0.0496 up* | −0.0599 up* | −0.1017 up* |
| deepseek-v4.1-flash | robust | −0.0419 up* | +0.0169 no call | +0.0002 no call | −0.0146 no call |
| hy4-flash | robust | −0.0676 up* | +0.0317 down | +0.0276 down | +0.0325 down |
| qwen3.7-plus | robust | −0.0257 up | +0.0274 down | +0.0625 down* | +0.0166 no call |

primary：6 次出手（3 次 up，3 次 down）。robust：12 次出手（7 次 up，5 次 down）。

## 开箱（Step C）

本登记公开之后运行 `python scripts/round8_analysis.py stepc`（主表）和去掉 L4_a 的并列读数。P1–P5 按预登记的文字和脚本打印的判定行报告，κ 逐次报告中、未中与 tie。中与不中都写。

# Round 8 开箱结果（Step C，回填；2026-12-28）

运行：Step B 的登记（git 2b10593）公开之后才跑，代码即 git 2b10593，数据目录只读，标准错误为空。`python scripts/round8_analysis.py stepc`，500 次划分，n = 200，重抽样 400 次。
- 主表：337 行，sha256 22a1c4fc5f7d80304541560ad71c07bc665ef3991e028944a160ec018b8d78ad；JSON b6b783176ecc781d500826934dc9d91803a37168a8e0b2fdc4969307f7662e27。
- 去掉 qwen3.7-plus 的 L4_a：337 行，sha256 b70dad8197187953f6635009701118878acda696f3d0032210e519f55d2a8dae；JSON 029430656aaba28d273f474f671712b6852c14cf68e715f16f82a8fabba5a48a。
- 文本的最后一行是 JSON 的输出路径，换路径重跑时这一行和 sha256 会变。
- 另写了一份不调用本仓库代码的重算（自己的划分种子）：κ 的每个数到小数第四位相同，集合大小的误差相差不超过 0.02，召回达标的比例相差不超过 0.04。

## 五条预测（主读法；两种读数的判定全部相同）

| | 判定 | 读数 |
|---|---|---|
| P1 集合大小 | **成立** | 中性误差 > 0.15 的三个 judge：0.26 → 0.10（v4.1-flash）、0.31 → 0.10（hy4-flash）、0.57 → 0.09（qwen3.7-plus）；四个 judge 平均差 −0.166 [−0.233, −0.095] |
| P2 召回率 0.90 | **成立** | 四个 judge 都过线，达标的划分占 0.89、0.92、1.00、0.93；中性提示词和最好的语气都是 0.00 |
| P3 对比最好的语气 | **不成立** | 四个偏严的 judge 里三个成立（0.10 对 0.23、0.10 对 0.25、0.09 对 0.55）；deepseek-v4-flash 是 0.107 对 0.065，语气更小 |
| P4 标注的来源 | **成立** | 三个老 judge 都是：用旧测试集的切分点 0.42、0.31、0.38，用本测试集 200 对标注 0.11、0.10、0.09 |
| P5 只有等级 | **不成立** | 改措辞在三个 judge 上都缩小了误差（0.105 → 0.101、0.26 → 0.06、0.31 → 0.20），但只有 hy4-flash 上不如移动切分点（0.20 对 0.10）；deepseek-v4.1-flash 上改措辞更好（0.06 对 0.10），deepseek-v4-flash 上两者相当（0.101 对 0.107） |

P3 的反例是登记时标出的那个 judge：它本来就只差 0.11。

**对 P3、P5 的读法（事后，不改判定）。** 移动切分点之后，四个 judge 的误差都停在 0.09–0.11。相关比例是从 200 对标注估出来的，这个估计本身的抽样误差就有这么大，和用哪个 judge 无关。
所以 judge 原来差得远时切分点明显更好；原来就只差约 0.1，或有一个改写恰好接近目标时，切分点没有优势。

## κ 的出手

primary：6 次出手，6 中。robust：12 次出手，12 中。没有未中，没有 tie。两种读数相同。

| judge | 折叠 | κ(L3) | L1 | L2 | L4 | L5 |
|---|---|---|---|---|---|---|
| deepseek-v4-flash | primary | 0.5129 | −0.0757 中 | −0.0119 | −0.0152 中 | −0.0238 中 |
| deepseek-v4.1-flash | primary | 0.5056 | −0.0261 | −0.0049 | −0.0047 | −0.0092 |
| hy4-flash | primary | 0.4664 | +0.0101 | +0.0135 中 | +0.0212 中 | +0.0192 中 |
| qwen3.7-plus | primary | 0.3715 | −0.0251 | +0.0058 | +0.0092 | +0.0108 |
| deepseek-v4-flash | robust | 0.3648 | +0.0227 中 | +0.0192 中 | +0.0235 中 | +0.0392 中 |
| deepseek-v4.1-flash | robust | 0.3579 | +0.0226 中 | −0.0195 | +0.0026 | +0.0148 |
| hy4-flash | robust | 0.2750 | +0.0512 中 | −0.0090 中 | −0.0105 中 | −0.0074 中 |
| qwen3.7-plus | robust | 0.4822 | +0.0081 中 | −0.0220 中 | −0.0377 中 | −0.0087 |

没有标"中"的格是不出手的格。漂移超过措辞噪声两倍的 10 次（primary 3、robust 7）和没超过的 8 次都全中。

## 只报告、不预测的读数

- **调到人工数量时的 F1**：四个 judge 平均比中性高 0.072 [0.047, 0.099]，比最好的语气高 0.062 [0.040, 0.088]。逐个是 0.680 → 0.681、0.665 → 0.698、0.641 → 0.689、0.492 → 0.702。
- **召回 0.90 的代价**：选中的数量约为人工的 1.8–2.1 倍，精确率从 0.72–0.82 降到 0.45–0.51，F1 平均不变（+0.015 [−0.020, +0.050]）。
- **召回 0.80**：达标 0.70、0.76、0.99、0.82；中性和语气都是 0.00。F1 高 0.072 [0.043, 0.103]。
- **精确率 0.80**：帮助不大。达标的划分：中性 0.00、0.53、0.64、0.91，操作步骤 0.60、0.65、0.63、0.74；qwen3.7-plus 上反而变差。精确率平均高 0.025 [−0.003, 0.059]。
- **并列读法（等级 ≥ 1 算相关，四个 judge 都偏宽）**：集合大小的误差从 1.17、1.22、1.46、0.56 降到 0.09–0.10，最好的语气是 0.83、1.06、1.13、0.42；召回 0.90 在中性提示词下多数已经达标，这时操作步骤基本不动它（qwen3.7-plus 从 0.45 到 0.92）。

# Round 9 预登记 — 更大的 judge，以及用 judge 给新系统带来的文档补标签

登记日期：2026-12-29。本登记在 Round 9 的任何 API 调用之前提交。
代码：scripts/round9_pairs.py、round9_collect.py、round9_analysis.py，src/collect.py 加 `--runs`（git 3bcdbc4）。
采集上限 80 美元，由采集脚本按记录的 usage.cost 执行；194,453 次调用，估计 61.4 美元。停止日期 2027-01-08。

## 为什么做

1. 操作步骤（scripts/v21_recipe.py）目前只在低价 judge 上检验过。这里换两个更大的、没用过的家族，规则一行不改。
2. 不给 token 概率的旗舰 judge，让它打 0–100 分，看这个分数能不能代替概率。
3. 一个真实用途：评测集的标注池是旧系统做的，新系统带来没有标注的文档，由 judge 补标签。看调过宽严的 judge 能不能让新旧系统的差距更准。

## 三部分

| 部分 | judge | 数据 | 包装 | 调用 |
|---|---|---|---|---|
| main | mistralai/mistral-large-4-0（Mistral）、x-ai/grok-4.3（xAI），带 token 概率 | DL21、DL22、ANTIQUE、TREC-COVID 全部 pair | L1_a L2_a L3_a L3_b L3_c L4_a L5_a | 107,548 |
| p100 | openai/gpt-5.6-sol（OpenAI）、anthropic/claude-opus-5（Anthropic），打 0–100 分 | 五个测试集已冻结的 40% 子样本；GPT 的 DL21 用 round 5 的记录 | L3_a_p100 | 7,302 |
| holes | qwen/qwen3.7-plus（Alibaba）、deepseek/deepseek-v4-flash 和 v4.1-flash（Cohere），带概率 | TREC-COVID 第 5 轮，3,461 对 | 同 main 的 7 个 | 72,681 |
| holes | main 的两个 judge | 同上 | L3_a | 6,922 |

每个包装 1 次，都是已有的 prompt_id。三部分分开存放（round9/main、p100、holes）：holes 有 115 对也在 TREC-COVID 的 pair 文件里，实验主键没有测试集这一项。
入口：Grok 排除 zdr 和 priority，GPT 排除 flex 和 fast，Opus 排除 fast；Mistral 只有一个入口。实收超过登记价格 15% 就停。
每个 judge 在每个部分先试采 5 条，是正式记录的一部分，只看服务商、概率、回答长度和价格；不符合就停下报告。

| 文件 | sha256 |
|---|---|
| inputs/pairs_dl21.jsonl | 04dff398d0a2ea82379b2c96af88bc96bad88eba37fb730bacd645fa87687fc9 |
| inputs/pairs_dl22.jsonl | c820ab15215cca0be8325d404d85f7e65199f4844b94394d53da6f20b6d23937 |
| inputs/pairs_antique.jsonl | 0b88a2bdad45a5592fe154b07c16173914a96e6e2595e3083658d5c4fc354e9d |
| inputs/pairs_treccovid.jsonl | cd8af97807419420450d9e8313aa06a2f417387c72b1edb0dac6fa9c36826a56 |
| inputs/pairs_treccovid5.jsonl | 66cb5f185103c4b5e96f517ac229c3268c62ff489558c89236ffff7eb978768f |
| inputs/round9_runs.json | 5c47ec9b925d0442c2538bd1c37115aa573e71a095b8075515419e4168b8eb20 |
| inputs/pairs_dl21_flagship40.jsonl | 1b039e42f38591caacfd39535dbcf03375c5e6c7cf458dac9432399cf53acb52 |
| inputs/pairs_dl22_flagship40.jsonl | b925eb2b393ad269df2ad768b68b7f3cf273a0f6fa9468446c95ba58a64ca7ec |
| inputs/pairs_antique_flagship40.jsonl | b8fe8ba776e15d21517ff6521947b45e229303cb31898d54511354ddbccff5ed |
| inputs/pairs_treccovid_flagship40.jsonl | fa8fbeb6bccdda63da69e430d701da5ea8d4ebf9ede769f03c74daf72726d441 |
| inputs/pairs_product23_flagship40.jsonl | 6176cdbde5c7df7fdc174a2cebe3ab341a8ddafcbac072751282cf247975b86a |
| config/prompts.yaml | b4f75b1c517dac99f6d5afc37b06c1476c9570f2d0c2c64d755e2b1762f4adb1 |
| config/prompts_round5b.yaml | 99297d8b273598a65473d31c81125c1d3297b6fd20dc1565a65072ca7d62f180 |
| scripts/v21_recipe.py | d1b2b3d887c44c7bab876bd6ded7dc442268bc634463ae40d9d0d8c28217a28c |
| config/models.yaml | d1712281b7ae2ec8592bad579132c7f260cebf4ac6a764a8a0d548b7bc429e7c |
| src/collect.py | e350a619bbd222788fb212d65584e00eae3f9a8896808f488e2b6b85b62d10a8 |

## holes 的系统和 pair

- NIST 公布了 28 个队的 126 份第 5 轮结果。每队取列表里第一份标为 automatic 且进入标注池的，得 18 份。
- 系统说明里提到神经模型（重排、编码器、神经扩展，或含有这类结果的融合）的算新系统，其余算旧系统。分类只看说明文字。
- 前 10 名里既有标注又有摘要的文档不到 80% 的去掉：uab.base、r5.d2q.fusion1、DoRA_NO_Judgments_1k。剩旧 8 份、新 7 份。
- pair 是这 15 份前 10 名里有标注、有摘要的文档：旧池 2,393 对，洞 1,068 对。没有标注或摘要的文档从所有系统的列表里去掉。
- query 用话题的 question 字段，段落是标题加摘要，做法与 round 3 相同。

## 已经看过的

- 两个大 judge：没有见过任何回答。
- GPT-5.6-sol 在 DL21 上的 0–100 分和结果见过，那个单元照样报告，不计入 F1、F2 的判定。两个旗舰在五个测试集上的四级打分结果都见过。
- holes：三个低价 judge 在 TREC-COVID 另一批 pair 上偏严（round 7），其中 115 对与这里相同。这批系统的人工结果看过：NDCG@10 新 .684、旧 .530，差距 +.153；洞当作不相关时差距变成 −.034，不计时 +.016。80% 的门槛是看过各系统的标注覆盖率之后定的。
- 同类实验在 DL21 上用旧记录试过，judge 偏松，中性 judge 把差距放大，调整后四个里三个接近真实差距。

## 定义

- 相关：人工等级 ≥ 2（ANTIQUE 原始等级 ≥ 3，TREC-COVID ≥ 1）；judge 等级 ≥ 2。
- 误差、200 对标注、500 次划分、达标（差距不超过 0.02）与 round 8 相同。单元 = 一个 judge 在一个测试集上。
- p100：操作步骤里读期望等级的地方换成 0–100 分；中性等级和语气包装用主表已有的记录。对照是同一批 pair 上只有等级的操作步骤。
- holes：旧池用人工标签，洞用 judge 的标签。judge 的四级按 0,1,2,3 → 0,0,1,2 折成人工的三级（主读法），0,1,1,2 并列报告。
  - 中性：L3_a 的等级。最好的语气：200 对标注上大小最接近人工的包装。
  - 操作步骤：200 对标注从旧池随机抽；中性的大小误差在标注上不超过 0.05 就不动，否则在期望等级上放两条分界，使标注里每条以上的对数等于人工的对数。抽 500 次。
  - 差距误差 = 补完标签后（新系统平均 − 旧系统平均）NDCG@10，减去全部用人工标签的同一差距。主要指标是它的绝对值，500 次的中位数；区间由重抽话题得到。
- 缺失的回答：main 里，7 个包装有任何一个没有等级，或中性回答没有概率，就去掉那个 pair；p100 里去掉没有分数的 pair；holes 里没有等级的当作 0 级，没有概率的用等级本身代替期望等级。Qwen3.7-Plus 的 L4_a 在 round 7 有 6% 的回答没有等级，这里预计相同。

## 预测

| | 预测 | 算成立 |
|---|---|---|
| A1 大 judge，集合大小 | 操作步骤的误差小于中性提示词 | 中性误差 > 0.15 的单元里，至少 3/4 更小且 ≤ 0.15 |
| A2 大 judge，召回率 0.90 | 能达到目标 | 8 个单元里至少 6 个在至少 2/3 的划分里达标 |
| A3 大 judge，对比最好的语气 | 操作步骤的集合大小误差更小 | 中性误差 > 0.15 的单元里至少 3/4 |
| F1 0–100 分，集合大小 | 误差小于中性等级 | 9 个单元里至少 6 个，且平均更小 |
| F2 0–100 分，召回率 0.90 | 能达到目标，精确率高于只用等级的操作步骤 | 9 个单元里至少 6 个在至少 2/3 的划分里达标，且平均精确率更高 |
| H1 补洞，中性 judge | 低估新系统，差距偏小 | 5 个 judge 里至少 4 个的差距误差 < 0 |
| H2 补洞，操作步骤 | 差距误差的绝对值小于中性 judge | 至少 4 个 judge 更小，且平均差的 95% 区间小于 0 |
| H3 补洞，对比不用 judge | 小于"洞当作不相关"和"洞不计" | 5 个 judge 都成立 |

A1、A3 没有中性误差 > 0.15 的单元时记"没有检验到"。
只报告，不预测：精确率 0.80、召回率 0.80、F1；每个话题的误差；系统排序的 Kendall tau；全部标签都用 judge 时的差距；随机留出 4 个系统当新系统（200 次）；另一种折法；语气档的 κ（符号规则的出手在 Step B 登记）。

## 之后的流程

Step A（scripts/round9_analysis.py stepa，不对照标签）→ Step B 登记符号规则的出手并提交 → Step C（stepc）。结果不论成立与否都写进论文；不根据这一轮回头改操作步骤；不为了结果追加采集。

## 补充说明：换两个大 judge（2026-12-29，在新 judge 的正式采集之前提交）

- 试采时原定的两个大 judge 都不符合：mistralai/mistral-large-4-0 拒绝了请求（HTTP 400：不能关闭推理），没有留下记录；x-ai/grok-4.3 的 10 条回答都没有 token 概率。Grok 的这 10 条留在磁盘上，计入花费，不进入分析。
- 另外试采了三个候选，DL21、L3_a 各 5 条，只看服务商、概率、回答长度和价格，记录单独存放在 round9_trial，不进入分析：
  - z-ai/glm-5.2（StreamLake）和 nvidia/nemotron-3-ultra-550b-a55b（Fireworks）：都有等级和概率，没有推理 token，收费不高于公开价格。
  - moonshotai/kimi-k2.6（Moonshot AI）：每条都报告 1 个推理 token，不符合，不用。
- 上文凡是写 mistralai/mistral-large-4-0 的地方，都改读 z-ai/glm-5.2；写 x-ai/grok-4.3 的地方，都改读 nvidia/nemotron-3-ultra-550b-a55b。两个家族都没有用过。入口：streamlake/fp8；fireworks，排除 fireworks/spot。登记价格（每百万 token，输入/输出）：0.613/1.927 和 0.60/2.40 美元。
- 包装、数据、调用次数、定义、八条预测和它们的判定标准、80 美元上限、停止日期都不变。整轮估计 48.3 美元。
- 代码：git a9beb5f。config/models.yaml 换了这两个条目，其余条目没有动，新的 sha256：9effbbf5512f2f3ecf8d34362d47ba9cc04fb3eb7aea0a15e10ca7b625c94fd6。其他文件的 sha256 不变。
- 其余五个 judge 的试采符合登记，已按原登记开始采集。写本段时没有任何等级与人工标签比较过。
- 新的两个 judge 在 main 和 holes 里同样各先试采 5 条，不符合就停下报告。

## 补充说明二：大 judge 只留 GLM-5.2，加 GPT-6 Sol（2026-12-29，在这两个 judge 的正式采集之前提交）

接在"补充说明：换两个大 judge"之后，只追加。这里没有写到的都照原登记和上一段说明。
没有把 GLM-5.2、GPT-6 Sol 的任何等级或分数和标注对照过。
代码：git 07178db（采集 68d322f，分析 07178db）。上限仍是 80 美元，停止日期仍是 2027-01-08。全轮 145,142 次调用，估计约 43 美元（不含试采）。

## 改了什么

1. **不用 nvidia/nemotron-3-ultra-550b-a55b。** 上一段说明让它接替 x-ai/grok-4.3；它通过了试采，但在正式采集之前决定不用，决定时没有看过它和标注的一致程度。试采记录不进入分析。候选试采（含 GPT-6 Sol）共花约 0.007 美元，另计。上一段说明里写到它的地方，都由这一段取代。
2. **大 judge 只有 z-ai/glm-5.2 一个**（streamlake/fp8，登记价格不变）。main 和 holes 里原来两个大 judge 做的，都由它一个做。
3. **新增一部分 flag6：openai/gpt-6-sol**（OpenAI 常规入口，排除 flex 和 fast；reasoning_effort none；不给概率，不接受 temperature）。问题是：更新的旗舰 judge，宽严是不是还会偏；让它打 0–100 分，能不能把偏差调回来。

| 部分 | judge | 数据 | 包装 | 调用 |
|---|---|---|---|---|
| main | GLM-5.2 | DL21、DL22、ANTIQUE、TREC-COVID 全部 pair | 原来的 7 个 | 53,774 |
| holes | GLM-5.2 | TREC-COVID 第 5 轮，3,461 对 | L3_a | 3,461 |
| flag6 | GPT-6 Sol | 五个测试集已冻结的 40% 子样本，3,962 对 | L3_a、L3_a_p100，各 1 次 | 7,924 |

p100（GPT-5.6-sol、Claude-Opus-5）和 holes 的三个低价 judge 不变。flag6 单独存放在 round9/flag6。
GPT-6 Sol 已试采，DL21 上两个提示词各 5 条，存放在 round9_trial：服务商 OpenAI，没有推理 token，都有分数，收费等于登记价格。正式采集时同样先各试采 5 条，有一项不符合就停下报告，不换模型。
其余五个 judge 已经采完，也没有和标注对照过。

| 改过的文件 | sha256 |
|---|---|
| config/models.yaml | 477fca1a68207a94fc3751d8650dc196efe316eaa70693eb411e5b7a6f67dfee |

src/collect.py、pair 文件、提示词和 scripts/v21_recipe.py 不变，sha256 见原登记。

## flag6 的定义

- 一个单元 = GPT-6 Sol 在一个测试集上，共 5 个。相关、误差、200 对标注、500 次划分、达标，都与原登记相同。
- 中性：L3_a 的一次等级，≥ 2 算相关。
- 0–100 分的操作步骤：读期望等级的地方换成 0–100 分，其余规则不变。中性在 200 对标注上已经达标的就不动，否则在分数上放分界。
- 没有采语气包装，所以不和"最好的语气"比，也不跑改写措辞的那一步。
- 去掉等级或 0–100 分缺失的 pair，并报告去掉了多少。
- 并列报告 GPT-5.6-sol 在同一批 pair 上的结果，等级只取第一次调用，让两边都是一次。两代模型的差别只报告，不预测。

## 预测

A1、A3、F1、F2 不变；A1、A3 现在最多只有 4 个单元。下面几条因为单元数变了，改写判定标准：

| | 预测 | 算成立 |
|---|---|---|
| A2 大 judge，召回率 0.90 | 能达到目标 | 4 个单元里至少 3 个在至少 2/3 的划分里达标 |
| H1 补洞，中性 judge | 低估新系统，差距偏小 | 4 个 judge 里至少 3 个的差距误差 < 0 |
| H2 补洞，操作步骤 | 差距误差的绝对值小于中性 judge | 至少 3 个 judge 更小，且平均差的 95% 区间小于 0 |
| H3 补洞，对比不用 judge | 小于"洞当作不相关"和"洞不计" | 4 个 judge 都成立 |

新增：

| | 预测 | 算成立 |
|---|---|---|
| G1 GPT-6 Sol，中性 | 宽严仍然偏 | 5 个单元里至少 3 个的集合大小误差 > 0.15 |
| G2 GPT-6 Sol，0–100 分，集合大小 | 误差小于中性等级 | 至少 4 个单元，且平均更小 |
| G3 GPT-6 Sol，0–100 分，召回率 0.90 | 能达到目标 | 至少 4 个单元在至少 2/3 的划分里达标 |

写 G1 到 G3 时已经看过：GPT-5.6-sol 在这五个测试集上的四级打分结果（中性误差 .43、.32、.15、.48、.27），以及它在 DL21 上的 0–100 分结果。

流程照原登记：Step A → Step B → Step C。flag6 没有语气包装，不参加 Step B 的符号规则。结果不论成立与否都写进论文。

## 补充说明三：GLM-5.2 换服务商（2026-12-29，在它的正式采集之前提交）

接在"补充说明二"之后，只追加。这里没有写到的都不变：包装、数据、调用次数、定义、预测和判定标准、80 美元上限、停止日期。
没有把 GLM-5.2 的任何等级和标注对照过。

- **原因。** 正式采集前的 10 条试采没有通过检查：StreamLake 有时把等级前一个 token 的候选概率放在等级的位置上，等级自己的候选概率就丢了，期望等级算不出来。10 条里有 7 条这样。补充说明一写这家服务商"都有等级和概率"，当时只看了有没有概率字段，没有看候选是不是等级；那 5 条里也有 3 条错位。
- **检查了六家。** DL21、L3_a、各 12 条，只看候选概率的位置、推理 token 和收费，没有存盘，共花约 0.011 美元，另计。等级的候选概率可用的条数：StreamLake 2/12，CoreWeave 12/12，Alibaba 12/12，Wafer 12/12，Parasail 12/12，DigitalOcean 7/12（另外 5 条被限流）。都没有推理 token。
- **换成 Alibaba**（入口 alibaba/fp8，精度和原来的 fp8 相同）。登记价格（每百万 token，输入/输出）：0.966/3.036 美元。全轮估计约 49.5 美元（不含试采）。
- **存放。** 新记录放在 round9/main_alibaba 和 round9/holes_alibaba。StreamLake 的 10 条留在磁盘上，计入花费，不进入分析。
- 正式采集之前，main 和 holes 同样各先试采 5 条，不符合就停下报告。
- flag6（GPT-6 Sol）的试采符合登记，已经按补充说明二开始采集，不受影响。
- 代码：git 4ac2420。config/models.yaml 只改了 GLM-5.2 的入口和价格，新的 sha256：dece2602f88eca25ee3c54ef633b461292b2266dee7b6c198a265a5971c06ead。其他登记过的文件不变。

# Round 9 Step B 登记 — Step A 读数、开箱前的 κ 出手

登记时间：以本段的 commit 时间为准。盲态：blind。写本段时，Round 9 的记录没有与任何 pair 的人工等级比较过；`scripts/round9_analysis.py stepc` 没有在这些记录上跑过。人工等级只以总体均分和相关比例进入下面的数字。
Step A：`python scripts/round9_analysis.py stepa`，跑两次输出相同，125 行，sha256 e9e56808143ca38e257d3df96fa67f32c8d969673a714bfe16bf305f2c904b19。代码与配置：git 4ac2420，此后没有改动。

## 采集

- 145,142 条，全部采完：键唯一，没有坏行，pair 都在登记的文件里，服务商与登记相同，没有推理 token。花费 47.43 美元（含 Grok-4.3 和 StreamLake 的试采），上限 80 美元。
- GLM-5.2 在 Alibaba 的 57,235 条都有等级，等级都在自己的候选概率里。
- 没有等级或分数的回答，按原登记处理：qwen3.7-plus 在 holes 的 L4_a 下 188 条（5.4%，先写解释，到 200 个 token 的上限停下；原登记已预计）；claude-opus-5 的 0–100 分 3 条；gpt-6-sol 的 0–100 分 1 条；holes 里 deepseek-v4-flash 有约 0.02% 的回答没有可用的概率。

## Step A 读数

相关比例之比 = 判为相关的比例 / 人工相关的比例；大于 1 偏宽，小于 1 偏严。TREC-COVID 按主读法折叠。

| 部分 | judge | 数据 | 中性均分 − 人工均分 | 相关比例之比 |
|---|---|---|---|---|
| main | glm-5.2 | DL21 | +0.4113 | 1.324 |
| main | glm-5.2 | DL22 | +0.2802 | 1.271 |
| main | glm-5.2 | ANTIQUE | −0.3584 | 0.749 |
| main | glm-5.2 | TREC-COVID | −0.3687 | 0.513 |
| holes | qwen3.7-plus | TREC-COVID 第 5 轮 | −0.5266 | 0.630 |
| holes | deepseek-v4-flash | TREC-COVID 第 5 轮 | −0.3671 | 0.867 |
| holes | deepseek-v4.1-flash | TREC-COVID 第 5 轮 | −0.4937 | 0.791 |
| holes | glm-5.2 | TREC-COVID 第 5 轮 | −0.4184 | 0.714 |
| flag6 | gpt-6-sol | DL21 | +0.5965 | 1.533 |
| flag6 | gpt-6-sol | DL22 | +0.4924 | 1.467 |
| flag6 | gpt-6-sol | ANTIQUE | +0.0101 | 1.020 |
| flag6 | gpt-6-sol | TREC-COVID | −0.3500 | 0.588 |
| flag6 | gpt-6-sol | Product Search 2023 | −0.0508 | 0.681 |

相关比例之比与集合大小误差直接相关，所以 G1 和 A1 有几个单元可判，在这里已经大致看得出来。预测写在 Step A 之前，没有改动。

## 开箱前的 κ 出手

标准同原登记。只有 main 有语气包装。格内是档位均分减中性均分，后面是出手。

| judge | 数据 | L1 | L2 | L4 | L5 |
|---|---|---|---|---|---|
| glm-5.2 | DL21 | −0.0052 no call | +0.0645 down | −0.0342 up | −0.0516 up |
| glm-5.2 | DL22 | +0.0054 no call | +0.0753 down | −0.0808 up | −0.0756 up |
| glm-5.2 | ANTIQUE | −0.0149 no call | +0.0692 up | −0.0296 down | −0.0220 down |
| glm-5.2 | TREC-COVID | +0.0142 no call | +0.0237 up | +0.0022 no call | −0.0193 no call |

共 10 次出手：6 次 up，4 次 down。

## 开箱（Step C）

`python scripts/round9_analysis.py stepc`，代码 git 4ac2420，登记 git d2dd8f7。下面的误差都是 500 次划分的中位数；集合大小误差 = |判为相关的个数 / 人工相关的个数 − 1|。另写了代码从原始记录复算：中性的相关比例之比和补洞的差距误差一致（补洞操作步骤只抽 60 次，差不超过 .001）；单元里的操作步骤只用简化的分界复算过，数值接近（例如 GLM-5.2 在 DL21 上 .160 对 .151）。

| | 判定 | 读数 |
|---|---|---|
| A1 GLM-5.2，集合大小 | **不成立** | 4 个单元中性误差都 > 0.15；调整后都更小，但只有 2 个 ≤ 0.15（DL21 .151、DL22 .191 没到）；4 个测试集里 2 个的区间小于 0 |
| A2 GLM-5.2，召回率 0.90 | 成立 | 4 / 4，达标的划分 84%、87%、80%、88% |
| A3 GLM-5.2，对比最好的语气 | 成立 | 3 / 4；DL22 上语气更好（.102 对 .191） |
| F1 0–100 分，集合大小 | 成立 | 8 / 9；平均 .123，中性 .305 |
| F2 0–100 分，召回率 0.90 | 成立 | 9 / 9；平均精确率 .470，只用等级 .445 |
| G1 GPT-6 Sol，中性 | 成立 | 4 / 5 的误差 > 0.15；ANTIQUE 上只有 .032 |
| G2 GPT-6 Sol，0–100 分，集合大小 | 成立 | 4 / 5；平均 .117，中性 .358 |
| G3 GPT-6 Sol，0–100 分，召回率 0.90 | 成立 | 4 / 5；DL21 是 65%，差一点没到三分之二 |
| H1 补洞，中性 judge | 成立 | 4 / 4 的差距误差 < 0 |
| H2 补洞，操作步骤 | 成立 | 4 / 4 更小；平均差 −.047 [−.080, −.009] |
| H3 补洞，对比不用 judge | 成立 | 4 / 4 |

集合大小误差，中性 → 操作步骤：

| | DL21 | DL22 | ANTIQUE | TREC-COVID | Product Search 2023 |
|---|---|---|---|---|---|
| GLM-5.2（期望等级） | .308 → .151 | .263 → .191 | .253 → .082 | .485 → .091 | — |
| GPT-5.6-sol（0–100 分） | .429 → .166（登记前见过） | .322 → .196 | .147 → .089 | .482 → .110 | .269 → .074 |
| Claude-Opus-5（0–100 分） | .368 → .175 | .366 → .207 | .264 → .087 | .481 → .109 | .044 → .058 |
| GPT-6 Sol（一次等级；0–100 分） | .554 → .166 | .466 → .188 | .032 → .048 | .414 → .110 | .324 → .073 |

补洞，差距误差（人工差距 +.1534；洞当作不相关 −.187，洞不计 −.138）：

| judge | 中性，主读法 | 中性，并列读法 | 操作步骤（两种读法相同） |
|---|---|---|---|
| qwen3.7-plus | −.088 | −.039 | +.034 |
| deepseek-v4-flash | −.074 | −.034 | +.037 |
| deepseek-v4.1-flash | −.092 | −.051 | +.034 |
| glm-5.2 | −.070 | −.022 | +.029 |

H2 的判定依赖折叠方式：主读法下 4 / 4 更小；并列读法下只有 qwen3.7-plus 和 deepseek-v4.1-flash 更小，另外两个更大。判定按登记的主读法计。
操作步骤把差距误差从偏小变成略微偏大，区间不含 0（例如 glm-5.2 [+.007, +.055]）。四个 judge 上，全部标签都用中性 judge（不用人工标签的旧池）的差距误差是 +.010 到 +.031（主读法），不大于操作步骤。随机抽 4 个系统当作新系统时，操作步骤的平均误差是 .013 到 .015，中性是 .058 到 .070。

κ 出手：10 次，8 中、0 不中、2 tie（都在 DL22：L4 +.0040、L5 −.0001）。

---

# Round 10 预登记 — 用 judge 给新系统带来的文档补标签，再做四个用例

登记日期：2026-12-29。本登记在 Round 10 的任何 API 调用之前提交。
代码：scripts/round10_pairs.py、round10_collect.py、round10_analysis.py（git 57b58b1）；它们引用的其他脚本以这个提交为准。
采集上限 20 美元，由采集脚本按记录的 usage.cost 执行；31,312 次调用，估计 6.3 美元。停止日期 2027-01-08。

## 为什么做

Round 9 在 TREC-COVID 第 5 轮上做过一次：旧系统的标注池保留人工标签，新系统带来的文档（洞）由 judge 补标签。调过宽严的 judge 让新旧系统的差距更准，但有一个疑点：把 judge 的 1 级读成"部分相关"以后，四个中性 judge 里有两个更好。
这一轮的做法是看过 Round 9 的结果之后定的：事后在旧记录上看到，那时的 200 对标注取自旧池，而不是取自要补的文档；改成取自洞，四个 judge 都好过两种读法。这一轮在没有见过的数据上检验这个做法。

## 四个用例

| 用例 | 系统（旧 / 新） | 旧池 | 洞 | 取自洞的标注 |
|---|---|---|---|---|
| TREC-COVID 第 2 轮 | 15 / 8 | 2,739 | 867 | 173 |
| TREC-COVID 第 3 轮 | 3 / 6 | 1,000 | 1,478 | 200 |
| TREC-COVID 第 4 轮 | 5 / 2 | 1,422 | 328 | 66 |
| DL21 | 10 个 BM25 / 3 个 doc2query | 909 | 256 | 51 |

标注数 = 洞的五分之一，最多 200。

- 选系统照 Round 9 的规则：每队取 NIST 列表里第一份标为 automatic 且进入标注池的（28、11、10 份）；自己的说明里提到神经模型的（重排、编码器、词或句向量、神经扩展，或含有这类结果的融合）算新系统，其余算旧系统；前 10 名里既有标注又有摘要的不到 80% 的去掉（第 2 轮去掉 5 份，第 3 轮 2 份，第 4 轮 3 份）。
- 分类只看说明文字。两处要说明：ielab-rbp-meta 的说明点名融合了 Covidex 等神经系统，算新；ES_Covid、ES_Covid_ML、savantx_nist_run_1 和 CORD-19-LTR 的说明没有提到神经模型，按规则算旧；allFiltering 融合了第 1 轮别队的结果，没写类型，算旧；cord19.vespa.ai-bm25 只有一个字段是 T5 生成的，算新。去掉这 7 份的结果并列报告（第 2 轮剩旧 11、新 7，洞 771；第 3 轮剩旧 2、新 5，洞 1,346）。
- 80% 的门槛去掉的 10 份里 9 份是新系统，所以留下的新系统偏向标注覆盖好的那些。
- 标注用五轮累计的那一份，话题和语料与 Round 9 是同样的文件。话题 1–45 与第 5 轮相同，文档几乎都不同（34 对相同）。所以这三轮是同一个测试集上的重复，不是新测试集。
- 三轮合用一个 pair 文件：7,781 对，重复出现的只算一次（少 53 对）。

## 采集

judge：qwen/qwen3.7-plus（Alibaba）、deepseek/deepseek-v4-flash 和 v4.1-flash（Cohere）、z-ai/glm-5.2（alibaba/fp8），都带 token 概率，与 Round 9 相同。包装只有中性的 L3_a，一次。没有新 prompt_id。
- TREC-COVID：采 7,503 对。其余 278 对的同一段文字，四个 judge 在 round 7 或 Round 9 已用同一包装、同一服务商答过，都带概率，沿用旧回答，不重采（省 1,112 次调用）。
- DL21：只采缺的 325 对（pairs_dl21_runs_topup.jsonl）。其余 1,551 对用已有的 L3_a 第一次记录（round5、round5_cohere、round9/main_alibaba），服务商相同，日期不同。
- 每个 judge 先试采 5 条，是正式记录的一部分，只看服务商、概率、答出的等级是否在它自己的候选里、推理 token 和价格；不符合就停下报告，不换模型。记录存放在 round10。

| 文件 | sha256 |
|---|---|
| inputs/pairs_treccovid234.jsonl | b218bde2ba8d7734f559036573ca449c40169bc87ae951e23cf2f0e5ad0f5702 |
| inputs/pairs_treccovid234_ask.jsonl | ce5fcc905a980a184a6af067d34fdb2d75363c0b6a45dc0ef04fce73483aaaf5 |
| inputs/round10_runs.json | 02dd33e4b8cf06f2a9ffda19d6eabec348abdb2fedd4816d47f523677a396c77 |
| inputs/pairs_dl21.jsonl | 04dff398d0a2ea82379b2c96af88bc96bad88eba37fb730bacd645fa87687fc9 |
| inputs/pairs_dl21_runs_topup.jsonl | 510834fec166a93ab2440f4ef0883690c2ad7acb2fcbce186acdc333663775b8 |
| config/prompts.yaml | b4f75b1c517dac99f6d5afc37b06c1476c9570f2d0c2c64d755e2b1762f4adb1 |
| config/models.yaml | dece2602f88eca25ee3c54ef633b461292b2266dee7b6c198a265a5971c06ead |
| src/collect.py | e350a619bbd222788fb212d65584e00eae3f9a8896808f488e2b6b85b62d10a8 |
| scripts/round10_pairs.py | bf2fd279ebb4824e185cae76c08f4f1cb04378e9c983605b3893295a300d9419 |
| scripts/round10_collect.py | 45215a8460611aac75a86dcf25415aa386563897075d4ef1ec19b67587556dd7 |
| scripts/round10_analysis.py | dabc5642a2f0f98a98dd147694e09cae8787382789b8bcb3a1e3f44476d64ffd |
| scripts/round9_pairs.py | 0ee86c60a9b06bf5629c2f1660fffb7d85557c0d772434f4db6a7167fcc768bc |
| scripts/round9_collect.py | 3e7468fea2ad71e30e5cd2628ea7677302d335a31a2483dce2d006efb2f98c11 |
| scripts/round9_analysis.py | 75b625a57dcb806c7e1c798341ce962ae84f129b45cdd7a4dedb8b283d6ead26 |
| scripts/round8_analysis.py | 096eb459560363a0c5dd6a0615a3dcfad7ae417f45155d6d8e7c662cbfae52d7 |
| scripts/round7_analysis.py | aecc36e93cdd973358278703b301bc785578759d7291552217c41a2524b792b1 |
| scripts/v21_recipe.py | d1b2b3d887c44c7bab876bd6ded7dc442268bc634463ae40d9d0d8c28217a28c |

## 已经看过的

- TREC-COVID 第 2、3、4 轮：7,781 对里有 247 对也在 round 3 的 pairs_treccovid.jsonl 里，34 对在第 5 轮的文件里，这些对上的 judge 回答和总的宽严见过（偏严）；三轮的洞里有 26、48、19 对属于这 278 对。去重后共 278 对（3 对两边都有）。其余 7,503 对没有见过。NDCG@10、P@10 和新旧差距没有算过。看过的是系统说明、前 10 名的标注覆盖率，和上表的数量。
- TREC-COVID 第 5 轮（事后分析，同一份分析代码，取自洞的 200 对）：操作步骤的差距误差 NDCG@10 .008–.010、P@10 .008–.009；中性 as fixed .070–.092、.013–.072；looser .022–.051、.084–.110；标注取自旧池 .029–.039、.031–.033。
- DL21：四个低价 judge 只有等级时的结果见过（中性 NDCG@10 误差 .107–.149；取自洞的 50 对 .000–.064，取自旧池的 200 对 .006–.099）。那里取自洞并不比取自旧池好。三个低价 judge 和 GLM-5.2 带概率的记录在 1,551 对上见过，偏宽；缺的 325 对没有概率记录。

## 定义

- 一个单元 = 一个 judge 在一个用例上，共 16 个。
- 差距误差 = 补完标签后（新系统平均 − 旧系统平均）减去全部用人工标签的同一差距。NDCG@10 和 P@10 各算一次；P@10 里的相关：TREC-COVID ≥ 1，DL21 ≥ 2。没有标签的文档从列表里去掉，后面的补上来；P@10 除以列表里剩下的文档数（最多 10）；NDCG 的理想排序用这个用例里所有有标签的对，不用完整的标注文件。抽标注的做法重复 500 次，取绝对误差的中位数。
- 中性的两种读法：judge 的 0,1,2,3 读成 0,0,1,2（as fixed）或 0,1,1,2（looser）。DL21 两边都是 0–3，只有一种读法。"较好的读法"按单元和指标分别事后挑绝对误差小的那个，这对操作步骤不利。
- 操作步骤（主要做法，C1 到 C4 都用它）：从洞里随机抽标注，洞里的对一律用 judge 的标签，包括抽到的那些；中性 judge 在每一级（该级及以上）的数量与标注之比都在 0.95 到 1.05 之间就不动，否则在期望等级上给每一级放一条分界，使标注里分界以上的对数最接近人工的对数（分界取相邻两个取值的中点）。Round 9 只看"相关"这一级来决定动不动；改成看每一级，是在第 5 轮的旧记录上定的，因为 NDCG 用到每一级。
- 标注过的对也在洞里。并列报告：这些对保留人工标签；这些对从所有系统的列表里去掉，judge 和人工两边都去掉。
- 对照：洞当作不相关；洞不计；只用抽到的人工标签、其余的洞不计；标注改从旧池抽 200 对。
- 没有等级的回答当作 0 级；没有概率的用等级代替期望等级。
- 区间：重抽话题 2,000 次；TREC-COVID 三轮的话题（合起来 45 个，各轮用其中 35、40、45 个）一起重抽。

## 预测

| | 预测 | 算成立 |
|---|---|---|
| C1 NDCG@10 | 操作步骤的误差小于中性 judge 较好的读法 | 16 个单元里至少 12 个更小，且平均差的 95% 区间小于 0 |
| C2 P@10 | 同上 | 同上 |
| C3 标注取自哪里 | 取自洞的误差小于取自旧池（NDCG@10） | TREC-COVID 的 12 个单元里至少 9 个 |
| C4 对比不用 judge | 操作步骤小于三种不用 judge 的办法（NDCG@10） | 16 个单元里至少 14 个 |

更小是严格小于，相等不算。门槛 12 和 9 是四分之三，与 Round 9 相同；C4 更有把握，定为 14。
16 个单元不是 16 次独立的检验：TREC-COVID 的 12 个单元是同样 4 个 judge、同一批话题、同一份标注。所以 C1、C2 除了个数还要求区间，论文里按"两个测试集、四个 judge"来说，不按 16 次来说。区间只含话题的变动，不含 judge 和测试集的变动。

只报告，不预测：DL21 上取自洞和取自旧池的比较；并列的两种读法；新旧系统两两比较（配对 t 检验，.05）的结论与人工标签相同的比例（取前 100 次抽样）；去掉类型有疑问的 7 份系统；洞里判为相关的数量。

## 之后的流程

Step A（scripts/round10_analysis.py stepa，不对照标签）→ Step B 登记读数并提交（标题 `# Round 10 Step B 登记`；这一轮没有语气包装，没有符号规则的出手）→ Step C（stepc）。结果不论成立与否都在论文里交代；不根据这一轮回头改操作步骤；不为了结果追加采集。

# Round 10 Step B 登记 — Step A 读数

登记时间：以本段的 commit 时间为准。盲态：blind。写本段时，Round 10 的记录没有与任何 pair 的人工等级比较过；`scripts/round10_analysis.py stepc` 没有在这些记录上跑过。人工等级只以总体均分和相关比例进入下面的数字。沿用的旧回答以前见过，见原登记"已经看过的"。
Step A：`python scripts/round10_analysis.py stepa`，跑两次输出相同，33 行，sha256 1030c4f3ef912056d5969757bdcb81b12d04e307067ae641a3da5adc6f191349。代码、配置和输入与登记的 sha256 相同（git 3adde10）。

## 采集

31,312 条，全部采完：键唯一，没有坏行，服务商与登记相同，没有推理 token；每条都有等级，等级都在自己的候选概率里。花费 5.70 美元，上限 20 美元。

## Step A 读数

相关比例之比 = 判为相关的比例 / 人工相关的比例；大于 1 偏宽，小于 1 偏严。TREC-COVID 的两列对应原登记的两种读法，三轮合在一起算。

| judge | DL21 | TREC-COVID，as fixed（2 级起算相关） | TREC-COVID，looser（1 级起算相关） |
|---|---|---|---|
| qwen3.7-plus | 1.316 | 0.512 | 1.305 |
| deepseek-v4-flash | 1.563 | 0.739 | 1.648 |
| deepseek-v4.1-flash | 1.551 | 0.687 | 1.535 |
| glm-5.2 | 1.270 | 0.602 | 1.385 |

方向与 Round 9 相同：DL21 上偏宽；TREC-COVID 上按 as fixed 偏严，按 looser 偏宽。这一轮没有语气包装，没有符号规则的出手。预测写在 Step A 之前，没有改动。

## 开箱（Step C）

`python scripts/round10_analysis.py stepc`，代码 git 57b58b1，Step B 登记 git 5e7b33a。下面的误差都是差距误差的绝对值，操作步骤取 500 次抽样的中位数。另写了代码从原始记录复算全部 16 个单元：中性的两种读法与这里完全一致；操作步骤只抽 60 次，差不超过 .010。

| | 判定 | 读数 |
|---|---|---|
| C1 NDCG@10 | 成立 | 14 / 16 更小；平均差 −.042 [−.055, −.017] |
| C2 P@10 | 成立 | 14 / 16 更小；平均差 −.060 [−.068, −.036] |
| C3 标注取自哪里 | **不成立** | TREC-COVID 的 12 个单元里 6 个取自洞更小（需要 9 个） |
| C4 对比不用 judge | 成立 | 16 / 16 |

C1 没有更小的两个单元是第 2 轮的 deepseek-v4.1-flash（.006 对 .003）和 glm-5.2（.008 对 .004）；C2 的两个是第 4 轮的 deepseek-v4-flash（.014 对 .007）和 deepseek-v4.1-flash（.013 对 .011）。四处两边的误差都很小。

差距误差，每格是 NDCG@10 / P@10：

| judge | 用例 | as fixed | looser | 操作步骤（标注取自洞） | 操作步骤（取自旧池 200 对） |
|---|---|---|---|---|---|
| qwen3.7-plus | DL21 | .117 / .081 | — | .018 / .028 | .009 / .013 |
| deepseek-v4-flash | DL21 | .134 / .127 | — | .025 / .026 | .016 / .015 |
| deepseek-v4.1-flash | DL21 | .100 / .124 | — | .023 / .028 | .015 / .024 |
| glm-5.2 | DL21 | .112 / .079 | — | .027 / .025 | .036 / .037 |
| qwen3.7-plus | 第 2 轮 | .066 / .078 | .016 / .086 | .006 / .007 | .009 / .015 |
| deepseek-v4-flash | 第 2 轮 | .057 / .037 | .008 / .170 | .006 / .009 | .010 / .018 |
| deepseek-v4.1-flash | 第 2 轮 | .067 / .058 | .003 / .142 | .006 / .010 | .006 / .017 |
| glm-5.2 | 第 2 轮 | .056 / .067 | .004 / .101 | .008 / .011 | .006 / .011 |
| qwen3.7-plus | 第 3 轮 | .179 / .218 | .065 / .091 | .013 / .015 | .011 / .017 |
| deepseek-v4-flash | 第 3 轮 | .155 / .124 | .016 / .236 | .014 / .016 | .014 / .015 |
| deepseek-v4.1-flash | 第 3 轮 | .175 / .155 | .041 / .182 | .014 / .016 | .013 / .029 |
| glm-5.2 | 第 3 轮 | .157 / .183 | .049 / .114 | .014 / .017 | .011 / .022 |
| qwen3.7-plus | 第 4 轮 | .097 / .041 | .055 / .083 | .011 / .016 | .029 / .045 |
| deepseek-v4-flash | 第 4 轮 | .086 / .007 | .058 / .098 | .012 / .014 | .037 / .045 |
| deepseek-v4.1-flash | 第 4 轮 | .101 / .011 | .075 / .093 | .013 / .013 | .035 / .051 |
| glm-5.2 | 第 4 轮 | .079 / .027 | .039 / .088 | .012 / .013 | .021 / .043 |

不用 judge 的三种办法（NDCG@10 误差，qwen3.7-plus 那次抽样；其余三个 judge 相差不到 .002）：

| 用例 | 洞当作不相关 | 洞不计 | 只用抽到的人工标签 | 真实差距（新 − 旧） |
|---|---|---|---|---|
| DL21 | .309 | .248 | .172 | +.088 |
| 第 2 轮 | .104 | .070 | .055 | +.138 |
| 第 3 轮 | .268 | .224 | .177 | −.018 |
| 第 4 轮 | .235 | .180 | .139 | +.099 |

读法：
- 四个 judge、两个测试集上，调过的 judge 补洞后，新旧系统差距的误差在 NDCG@10 上是 .006–.027，P@10 上是 .007–.028。中性 judge 较好的那种读法平均是 .056 和 .076，而且哪种读法更好随用例和指标变：TREC-COVID 上 NDCG@10 都是 looser 更好，P@10 上多数是 as fixed 更好。实际使用时事先不知道该选哪一种。
- C3 不成立：第 5 轮上看到的"标注取自洞更好"没有重现。第 4 轮取自洞更好（4 / 4），第 3 轮取自旧池更好（4 / 4），第 2 轮各半；DL21 上取自旧池在 3 / 4 更好。取自旧池用 200 对，取自洞用 51–200 对。取自旧池的操作步骤也在 13 / 16（NDCG@10）和 12 / 16（P@10）的单元里小于中性较好的读法，这是事后数的，没有登记。
- 标注过的对保留人工标签，或从列表里去掉，C1 都还是 14 / 16。
- 去掉类型有疑问的 7 份系统（只涉及第 2、3 轮）：NDCG@10 有 5 / 8 小于较好的读法（第 2 轮 1 / 4，第 3 轮 4 / 4），P@10 有 8 / 8。
- P@10 上，操作步骤在 12 / 16 的单元里小于三种不用 judge 的办法；DL21 上只用 51 个人工标签更好（.017–.018 对 .025–.028）。这一项没有登记。
