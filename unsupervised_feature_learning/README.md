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
目录的无标签分数分位数拟合。

## 一次运行

正式图模式：

```bash
cd /path/to/Unsupervised-hypergraph

FIT_INPUT_DIR=/path/to/reference_fit \
CALIBRATION_INPUT_DIR=/path/to/reference_calibration \
TEST_INPUT_DIR=/path/to/held_out_test \
REFERENCE_ASSUMPTION=mostly-normal \
INPUT_KIND=graph \
FEATURE_SCHEMA=graph_depth6_v1 \
PYTHON_BIN="$(command -v python)" \
bash ./run_unsupervised_feature_audit.sh
```

从 cache 重建并增加 retained-mass 特征：

```bash
FIT_INPUT_DIR=/path/to/cache_fit \
CALIBRATION_INPUT_DIR=/path/to/cache_calibration \
TEST_INPUT_DIR=/path/to/cache_test \
REFERENCE_ASSUMPTION=clean-reference \
INPUT_KIND=cache \
FEATURE_SCHEMA=cache_enriched_v1 \
ATTENTION_TAU=0.01 \
bash ./run_unsupervised_feature_audit.sh
```

输出包括三份 feature artifact/index、fit 特征分布报告、未校准/已校准 detector 和
`test.scores.jsonl`。这里不读取测试标签，也不声称当前方法已经有效；AUROC/AUPR
必须由隔离的评估阶段事后连接标签计算。

要在评分完成后查看真实错误对应哪些 feature 偏移，可单独运行 evaluation-only
比较。这个命令会读取原图中的 `response_label`，但不写回 feature/detector artifact，
也不会被 `fit`、`calibrate` 或 `score` 调用：

```bash
python -m unsupervised_feature_learning compare \
  --features outputs/feature_audit/RUN/test.features.pt \
  --index outputs/feature_audit/RUN/test.features.index.jsonl \
  --input-dir /path/to/held_out_test \
  --output outputs/feature_audit/RUN/test.feature_comparison.json
```

报告逐特征给出两类均值、中位数差、标准化均值差和单特征 AUROC，用于发现潜在
错误模式及长度/构图捷径；它是描述性事后分析，不参与方法选择时必须使用真正的
held-out audit split。

逐条命令可用：

```bash
python -m unsupervised_feature_learning --help
python -m unsupervised_feature_learning extract --help
python -m unsupervised_feature_learning inspect --help
python -m unsupervised_feature_learning compare --help
python -m unsupervised_feature_learning fit --help
python -m unsupervised_feature_learning calibrate --help
python -m unsupervised_feature_learning score --help
```

方法选择、公开论文协议和后续 HaluEval QA/BoolQ 研究顺序见
[RESEARCH.md](RESEARCH.md)。
