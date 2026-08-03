# 基于当前 RAGTruth 图属性结果的无监督方案

## 方法结论

当前 partial-cache 审计支持三个方向一致的回答级信号：

1. `attention_dispersion`：幻觉回答的 response attention 对角线在 token、层和头之间更均一；
2. `grounding_balance`：prompt 关联下降，previous-response 关联上升；
3. `concentration_locality`：保留超边更小、更局部，但成员 attention 更集中。

`directional-robust-ensemble` 将三个视图等权组合。它不使用长度、原始超边数，
也不重复使用与 `member_count.mean` 等价的 `incidences_per_hyperedge`。

## 无标签拟合和评分

固定配方包含每组四个特征。方向 `s_j` 在开发审计后冻结为 `-1`（较低更可疑）
或 `+1`（较高更可疑）。fit 阶段只读取无标签特征矩阵：

```text
location_j = median(X_fit[:, j])
scale_j    = 1.4826 * MAD(X_fit[:, j])
z_ij       = max(0, s_j * (x_ij - location_j) / scale_j)
group_i    = sqrt(mean_j_in_group(z_ij^2))
score_i    = mean_group(group_i)
```

阈值只在独立、无标签 calibration split 上按分位数确定。`fit`、`calibrate` 和
`score` 都不读取 `response_label` 或 `y_token`；标签只在最后的
`compare-scores` 入口用于事后 AUROC/AUPR。

当前冻结配方为 `ragtruth-attention-pattern-v1`：

| 视图 | 特征 | 可疑方向 |
|---|---|---|
| dispersion | `diagonal.response_head_means.std` | lower |
| dispersion | `diagonal.response_values.std` | lower |
| dispersion | `depth.response_minus_prompt_mean.d5` | lower |
| dispersion | `depth.response_mean.d5` | lower |
| grounding | `topology.prompt_member_incidence_fraction` | lower |
| grounding | `topology.historical_response_member_fraction` | higher |
| grounding | `cache.retained_response_history_mass.q50` | higher |
| grounding | `cache.prompt_fraction_of_retained_mass.q50` | lower |
| locality | `hyperedge.member_attention_mean.q50` | higher |
| locality | `hyperedge.member_count.q50` | lower |
| locality | `topology.normalized_causal_lag_mean` | lower |
| locality | `cache.retained_history_density.q50` | lower |

## 直接运行当前 partial pilot

这个入口复用已有 pilot 的 `frozen_input`，不要求原始 attention cache 已完成。
它按 `source_id` 无标签划分 fit/calibration/test，并明确把结果标记为 exploratory：

```bash
cd /share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph
git pull --ff-only

PILOT_DIR=outputs/feature_audit/partial_cache_pilot_ragtruth_partial_cache_20260802T165711Z \
PYTHON_BIN="$(command -v python)" \
bash ./run_partial_directional_unsupervised_pilot.sh
```

可选参数：

```bash
REFERENCE_SPLIT_SEED=20260803     # source-group split
CALIBRATION_FRACTION=0.20
TEST_FRACTION=0.20
CALIBRATION_QUANTILE=0.95         # 只影响 is_anomaly，不影响 AUROC
SPLIT_FILE_MODE=hardlink          # 跨文件系统时改为 copy
OUTPUT_DIR=/path/to/new/output
```

终端会打印 overall 和三个 component 的 AUROC/AUPR。主要输出为：

- `exploratory_split.json`：三路 source-group 数量和 exploratory 警告；
- `split_integrity.json`：样本、group 和内容互斥检查；
- `detector.pt` / `detector.calibrated.pt`：不含标签的检测器；
- `test.scores.jsonl`：总异常分和三个 component 分数；
- `test.score_comparison.json`：最后才连接标签的 AUROC/AUPR。

## 完整缓存上的正式运行

缓存完成后，在真正隔离的 train/test 上使用原有正式入口：

```bash
TRAIN_INPUT_DIR=/path/to/completed_attention_cache/train \
TEST_INPUT_DIR=/path/to/completed_attention_cache/test \
REFERENCE_ASSUMPTION=mostly-normal \
INPUT_KIND=cache \
FEATURE_SCHEMA=cache_enriched_v1 \
ATTENTION_TAU=0.01 \
DETECTOR=directional-robust-ensemble \
CALIBRATION_FRACTION=0.20 \
CALIBRATION_QUANTILE=0.95 \
bash ./run_unsupervised_feature_audit.sh
```

正式入口不会自动读取测试标签。评分后再运行：

```bash
python -m unsupervised_feature_learning compare-scores \
  --scores outputs/feature_audit/RUN/test.scores.jsonl \
  --features outputs/feature_audit/RUN/test.features.pt \
  --index outputs/feature_audit/RUN/test.features.index.jsonl \
  --input-dir /path/to/completed_attention_cache/test \
  --label-semantics hallucination \
  --output outputs/feature_audit/RUN/test.score_comparison.json
```

## 结果判定

当前最佳单特征的开发集 separability AUC 是 `0.7367`。继续研究至少应满足：

1. directional overall 在未参与配方选择的新 test 上稳定优于该单特征；
2. 至少两个 component 方向一致，而不是只靠一个视图；
3. 按 task、generator、source 和长度分层后方向不反转；
4. 改变 `tau` 或缓存规模后排名与方向基本稳定；
5. 与 length-only、全特征 robust-diagonal 和单视图配方一起报告。

当前 partial snapshot 的标签已经参与了配方选择，因此即使重新 source-split，结果仍只能
用于调试和估计，不是无偏的确认性 test。论文级结论必须固定本配方后，在未参与当前
Top-20 审计的后续缓存、正式 test 或另一数据集上评价。

另外，v1 仍沿用当前 schema 的代理定义：incidence fraction 的分母包含超边中心，
`member_attention_mean` 也包含中心 token 的对角线值。因此 v1 只能称为可复现的
attention-hypergraph 代理分数，不能解释为纯历史边权或真实 reasoning chain。后续
schema 应增加“排除中心后的 history attention 均值”和“仅在历史成员间归一化的
prompt share”，并在独立开发集重新冻结 v2 配方。
