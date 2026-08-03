# 实验计划：无稀有类假设的自监督 Attention 超图分类

**Problem**：在不把幻觉预设为少数离群点、不向训练入口暴露回答或 token 标签的条件下，直接从 RAGTruth attention 超图中学习正确/幻觉两种行为模式。

**Method Thesis**：用 masked incidence-weight reconstruction 训练超图编码器，再在回答与 token embedding 上拟合自由混合比例的二成分 GMM；类别边界由无标签数据学习，仅用 response-history reliance 这一项未标注图统计给两个分量定向。

**Date**：2026-08-03

## 任务与指标粒度

- 之前 `directional_unsupervised` 的 AUROC/AUPR 是 response-level：每条回答一个 94 维汇总向量和一个分数。
- 本计划的主指标仍是 response-level AUROC/AUPR，因为最终任务是回答分类。
- 新增 token-level AUROC/AUPR 和连续 span 输出。token 标签只能在训练完成后的 evaluation 命令中，从独立 sidecar 读取。
- 不允许把 response label 复制给所有 response token；没有真实 span 标签时 token 指标必须标记为 `not_applicable`。

## Claim Map

| Claim | 为什么重要 | 最小可信证据 | Blocks |
|---|---|---|---|
| C1：attention 超图存在可无监督学习的两种行为模式 | 回答模式分类不应依赖“幻觉很少” | 三个 seed 上自由比例 mixture 的 response AUROC/AUPR 稳定超过随机，cluster weight 不被固定为 0.5 或 0.05 | B1、B3 |
| C2：超图关系本身有贡献 | 否则 94 维统计或普通 MLP 已足够 | 同输入、同隐藏维度、同训练目标下，message passing 稳定优于 `layers=0` | B2、B3 |

**Anti-claims to rule out**：性能只来自回答长度、任务/生成器差异、标签泄漏、人工 94 维属性、固定异常比例、或在 test 标签上选择 cluster 方向。

## 数据协议

1. 从 partial cache 的 `attention_*.pt` 独立验证并构建稀疏超图；不要求不完整 `manifest.json` 声称 complete。
2. 按 `source_id` 固定哈希切分 train/validation/test，同一 source 的回答不得跨 split。
3. `prepared/graphs/*.pt` 仅保存模型输入和未标注 semantic anchor，不保存 `y_token`、`response_label`、`quality`。
4. `prepared/evaluation_labels.jsonl` 单独保存 response/token 标签，仅允许 evaluation 子命令读取。
5. 训练代码只接收 label-free graph index；validation early stopping 只看 reconstruction/consistency loss。

## 模型输入与目标

### 原始输入

- token node：layer/head attention diagonal、prompt/response 类型、归一化位置；
- hyperedge：每个 layer/head/response-query 对应一条超边；
- incidence：历史 token 和中心 response token；
- incidence weight：原始 attention weight；
- 不输入 member count、prompt fraction、lag、concentration、cohesion 等 94 维人工属性。

### 自监督目标

随机遮蔽 incidence weight，编码两次独立视图：

`L = L_masked_weight + lambda_consistency * L_view_consistency + lambda_variance * L_variance`

- `L_masked_weight`：从 token/edge embedding 重建被遮蔽 attention weight；
- `L_view_consistency`：同一回答两种遮蔽视图的回答 embedding 保持一致；
- `L_variance`：防止所有回答 embedding 坍缩。

### 无监督分类

- 在 train response embedding 上拟合 `GaussianMixture(n_components=2)`，mixture weight 自由学习；
- 在 train response-token embedding 上独立拟合二成分 GMM；
- 以 component 的平均 `response_history_mass / history_mass` 较高者命名为 hallucination-like；该 anchor 不参与 encoder/GMM 拟合；
- posterior `P(hallucination-like | embedding)` 是分类分数，不使用 top-5% quantile。

## Experiment Blocks

### B0：数据与泄漏审计

- **Claim tested**：C1/C2 的前提。
- **Compared systems**：无。
- **Metrics**：文件数、source overlap、空图率、token/edge/incidence 分布、训练图 label-key 扫描。
- **Success criterion**：split source overlap 为 0；所有训练图无标签键；cache CSR/因果顺序验证通过。
- **Failure interpretation**：停止训练并修复数据协议。
- **Priority**：MUST-RUN。

### B1：回答与 token 双模式 pilot

- **Claim tested**：C1。
- **Dataset**：当前 2,075 条 partial cache，60/20/20 source-disjoint exploratory split。
- **System**：2-layer weighted hypergraph encoder + masked reconstruction + free-prior GMM。
- **Metrics**：response AUROC/AUPR、ARI、NMI、cluster weights；token AUROC/AUPR、span precision/recall/F1（若 span 标签有效）。
- **Setup**：hidden 128，embedding 64，30 epochs，patience 5，3 seeds；先用 100 样本、2 epochs smoke。
- **Success criterion**：三个 seed 方向一致；response AUROC > 0.5；至少一个图模型 seed 超过 directional pilot 0.641，正式主张需要均值和 CI 支持。
- **Failure interpretation**：若 reconstruction 收敛但分类随机，attention 图重建目标没有对齐幻觉模式。
- **Priority**：MUST-RUN。

### B2：图结构必要性消融

- **Claim tested**：C2。
- **Compared systems**：`layers=0` no-message-passing、1-layer、2-layer；同输入与 embedding 维度。
- **Metrics**：B1 指标、参数量、GPU 时间、峰值显存。
- **Success criterion**：message passing 在多数 seed 上优于 layers=0，且不是只改善 reconstruction loss。
- **Failure interpretation**：若 layers=0 相当或更好，不能声称超图关系有必要；保留简单 attention encoder。
- **Priority**：MUST-RUN。

### B3：稳健性与混杂诊断

- **Claim tested**：C1/C2。
- **Runs**：tau 可行范围、task_type、generator、prompt/response length 分层；3 seeds bootstrap CI。
- **Metrics**：分层 AUROC/AUPR、cluster weight、cluster assignment ARI、长度相关系数。
- **Success criterion**：主要方向不由单一长度层、task 或 generator 决定。
- **Failure interpretation**：收缩主张为特定协议下的 attention 行为聚类。
- **Priority**：MUST-RUN after B1/B2 gate。

## Run Order and Milestones

| Milestone | Goal | Runs | Decision Gate | 估计成本 | 风险 |
|---|---|---|---|---|---|
| M0 | 数据和梯度 sanity | 100 graphs, 2 epochs, seed 42 | loss 有限、参数更新、无标签键 | <15 GPU min | 空图/OOM |
| M1 | 单 seed 主方法 | full partial, 2 layers | response AUROC 明显非随机 | 约 0.5–2 GPU h | reconstruction 不对齐 |
| M2 | 必要性消融 | layers 0/1/2, seed 42 | 2 layers 优于 0 layers | 约 1.5–6 GPU h | no-MP 已足够 |
| M3 | 稳定性 | 最佳两配置 × 3 seeds | 均值/方差可接受 | 约 3–12 GPU h | seed 敏感 |
| M4 | 分层和 span | frozen checkpoints | 排除长度/来源捷径 | CPU/GPU <2 h | 小分层 CI 宽 |

## 第一批运行

1. `smoke`：100 样本、2 epochs、hidden 64、layers 1。
2. `main_seed42`：全 partial cache、layers 2。
3. `no_mp_seed42`：全 partial cache、layers 0。

## Risks and Mitigations

- **标签和 cache 共文件**：prepare 阶段立即写入独立 label-free graph store 与 evaluation sidecar；训练 CLI 不接受 cache 或 sidecar 路径。
- **幻觉为多数类**：GMM mixture weight 自由学习，不使用 one-class contamination 或 quantile threshold。
- **cluster label permutation**：只用预注册的 response-history reliance 定向，不读取 correctness。
- **attention cache 稀疏截断**：报告 cache floor/tau；只允许 `tau >= floor`。
- **模型学到长度/来源**：分层报告并比较 no-message-passing ablation。
- **token 聚类过于碎片化**：首版输出连续段但不加人工稀有先验；后续仅在 token 信号存在时加入无监督转移模型。

## Final Checklist

- [ ] 主表包含 directional baseline、layers=0、layers=1/2
- [ ] 三个 seed 与 bootstrap CI
- [ ] 训练入口无标签，评价 sidecar 独立
- [ ] response 与 token 指标明确区分
- [ ] mixture weight 自由学习
- [ ] 图结构必要性被消融验证
- [ ] 分层诊断排除长度/task/generator 捷径
