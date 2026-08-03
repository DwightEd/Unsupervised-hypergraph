# 无监督特征审计模块

这个目录先回答一个比“再换什么 loss”更基础的问题：当前保存的 attention
超图里到底有哪些可学习信号，以及在不读取幻觉标签的条件下，最简单的异常分数能否
工作。

它是独立的 response-level 审计基线，不替代现有 HyperCHARM 训练器，也不导入
`torch_geometric`。如果这些低容量基线在控制长度、模型、数据集和题型后都没有信号，
继续增加 GNN 消息传递通常只会增加捷径和方差。

## 数据边界

正式超图可精确读取：

- `x[T, L*H]`：每个 token 在每层、每头的 attention 对角线；
- `he_incidence_index[2, K]`：token 到超边的关联；
- `he_attr[E, 3]`：成员 attention 均值、最大值、归一化 head 编号；
- `he_mark[E, 2]`：是否跨越 prompt 边界；
- `he_member_counts[E]` 和 `response_idx`。

稀疏 attention cache 还可读取超过 `attention_floor` 的 response-query 历史
attention。它只能支持 retained mass、prompt/response retained mass 和未解析质量上界。
它不能恢复阈值以下各 token 的权重，所以不能精确计算完整 attention entropy、
KL-to-uniform 或原版 Lookback Lens 分母。

下列信号必须重新抽取，当前 `.pt` 中不存在：

- GHOST/Mahalanobis 所需的中层 hidden states；
- token logits、概率和 log-probability；
- EigenScore 所需的同一问题多次采样 hidden states；
- attention head output activation 和 FFN/residual contribution。

特征路径只显式读取张量白名单。`y_token`、`response_label`、样本 ID、split、
生成模型名和文件路径不会进入特征矩阵。路径只写入单独的 `*.index.jsonl`，`fit`
命令不读取该 sidecar。

## 三个固定维度 schema

`graph_core_v1`（52 维）包括 4 个边界/长度审计量、20 个 response attention
对角线统计、15 个超边统计和 13 个结构统计。结构部分包括 prompt-crossing、
incidence 类型、活跃 head、边计数熵和因果距离。

`graph_depth6_v1`（64 维）在 core 上增加 6 个归一化深度点的 response
attention 均值，以及相对 prompt 的 6 个层深轨迹。不同 `L/H` 的模型仍输出相同
维度；`L/H` 只用于 reshape 和验证，不作为数值特征。

`cache_enriched_v1`（94 维）重建相同的 64 维图特征，再增加六组 `S5 =
[mean, population_std, q10, q50, q90]`：retained history density、历史质量、
prompt 质量、response-history 质量、prompt retained fraction 和未解析 attention
质量上界。

`tau` 使用严格的 `value > tau`，必须不低于 cache 的 `attention_floor`，并进入
schema hash。改变阈值的特征不能误送给旧 detector。

长度特征主要用于暴露捷径，并不天然代表幻觉。正式比较必须做 length-matched 或
在分层结果中排除长度解释。

## 两个 one-class 基线

- `robust-diagonal`：逐维 median/MAD 标准化距离；
- `shrinkage-mahalanobis`：收缩协方差 + Cholesky 距离，支持 `N < D`、常数列和
  奇异经验协方差。

两者的 `fit` API 只有 `X`，没有 `y`。但“没有负类标签”不等于没有假设：

- `clean-reference` 表示 fit 集是一批可信正确响应。这是 one-class novelty
  detection，不是任意混合池上的完全无监督；
- `mostly-normal` 表示 fit 集可能污染，但正常模式占主导；
- 不支持 `prevalence-free` 声明。没有正常参考、没有多数/稀有性假设、没有外部
  证据时，观测分布本身无法告诉算法哪个簇在事实语义上是错误的。

CLI 强制把前两种假设之一写进 detector artifact。阈值必须用独立 calibration
目录的无标签分数分位数拟合。`shrinkage-mahalanobis` 只接受
`clean-reference`；污染参考应先使用 `robust-diagonal`，并报告污染敏感性。

正式模式还要求每个图目录有完成的 `manifest.json`，图目录另需通过的
`validation_report.json`；cache manifest 必须有逐文件 `cache_files_sha256`。
完整 extraction spec 会重新计算 fingerprint，cache 每一行还会验证 floor、因果顺序和
`retained_mass + diagonal <= 1`。由 cache 构建的每张图还绑定实际 cache 文件的
SHA-256；断点续跑会同时核对文件哈希和精确构图重放。构图/observer compatibility
contract、index SHA-256 和有序原文件内容摘要会绑定到 feature 与 detector；
calibration/test 协议不同会直接停止。旧图或合成 smoke data 只能显式加
`--allow-legacy-artifacts`。

## 一次运行

正式图模式可以直接接收 builder 已有的 `train` 与 `test` 目录。脚本会在 run 目录内
按 `source_id` 的固定哈希把 train 无标签地物化成 fit/calibration；默认用 hardlink，
不复制大体积 `.pt` 内容，并为两个子集重建带哈希的 manifest/validation report：

```bash
cd /path/to/Unsupervised-hypergraph

TRAIN_INPUT_DIR=/path/to/formal_hypergraphs/train \
TEST_INPUT_DIR=/path/to/held_out_test \
REFERENCE_ASSUMPTION=mostly-normal \
INPUT_KIND=graph \
FEATURE_SCHEMA=graph_depth6_v1 \
CALIBRATION_FRACTION=0.20 \
REFERENCE_SPLIT_SEED=20260802 \
PYTHON_BIN="$(command -v python)" \
bash ./run_unsupervised_feature_audit.sh
```

如果已经有独立的正式 fit/calibration 目录，也可以不设 `TRAIN_INPUT_DIR`，改设
`FIT_INPUT_DIR` 与 `CALIBRATION_INPUT_DIR`。脚本先解析目录真实路径，再检查
`response_id`、`source_id`、可用的 `pair_id/group_id`、原文件哈希，以及排除
ID/标签后的模型输入语义摘要两两无重叠。提取后还会把三份 feature 的有序样本摘要
与预检查报告二次对账，结果写入 `split_integrity.json`。数据 adapter 仍必须保证这些
group ID 的语义正确。

从 cache 重建并增加 retained-mass 特征：

```bash
TRAIN_INPUT_DIR=/path/to/formal_attention_cache/train \
TEST_INPUT_DIR=/path/to/cache_test \
REFERENCE_ASSUMPTION=clean-reference \
INPUT_KIND=cache \
FEATURE_SCHEMA=cache_enriched_v1 \
ATTENTION_TAU=0.01 \
DETECTOR=shrinkage-mahalanobis \
bash ./run_unsupervised_feature_audit.sh
```

输出包括三份 feature artifact/index、fit 特征分布报告、未校准/已校准 detector 和
`test.scores.jsonl`。这里不读取测试标签，也不声称当前方法已经有效；AUROC/AUPR
必须由隔离的评估阶段事后连接标签计算。

要在评分完成后查看真实错误对应哪些 feature 偏移，可单独运行 evaluation-only
比较。这个命令会读取原图中的 `response_label`；cache 没有该字段时只在评估入口由
response 部分 `y_token.any()` 派生。标签不写回 feature/detector artifact，
也不会被 `fit`、`calibrate` 或 `score` 调用：

```bash
python -m unsupervised_feature_learning compare \
  --features outputs/feature_audit/RUN/test.features.pt \
  --index outputs/feature_audit/RUN/test.features.index.jsonl \
  --input-dir /path/to/held_out_test \
  --label-semantics hallucination \
  --output outputs/feature_audit/RUN/test.feature_comparison.json
```

报告逐特征给出两类均值、中位数差、标准化均值差和单特征 AUROC，用于发现潜在
错误模式及长度/构图捷径；它是描述性事后分析，不参与方法选择时必须使用真正的
held-out audit split。

基于 RAGTruth partial-cache 属性审计冻结的三视图方向稳健集成器、partial snapshot
直接运行脚本和正式缓存协议见
[DIRECTIONAL_UNSUPERVISED_PILOT.md](../DIRECTIONAL_UNSUPERVISED_PILOT.md)。

逐条命令可用：

```bash
python -m unsupervised_feature_learning --help
python -m unsupervised_feature_learning materialize-reference-splits --help
python -m unsupervised_feature_learning check-splits --help
python -m unsupervised_feature_learning verify-split-features --help
python -m unsupervised_feature_learning extract --help
python -m unsupervised_feature_learning inspect --help
python -m unsupervised_feature_learning compare --help
python -m unsupervised_feature_learning compare-scores --help
python -m unsupervised_feature_learning fit --help
python -m unsupervised_feature_learning calibrate --help
python -m unsupervised_feature_learning score --help
python -m unsupervised_feature_learning materialize-exploratory-splits --help
```

方法选择、公开论文协议和后续 HaluEval QA/BoolQ 研究顺序见
[RESEARCH.md](RESEARCH.md)。
