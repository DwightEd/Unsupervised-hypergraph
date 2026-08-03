# 直接 Attention 超图自监督分类

这个目录实现的是直接图学习，而不是在 94 维人工属性上训练分类器。

## 指标粒度

此前 `directional_unsupervised` 输出的 `AUROC=0.6410` 以及 component AUROC 都是 **response-level**：每条回答只有一个分数，不是 token-level。

本管线同时输出：

- `response`：每条回答一个 mixture posterior；
- `token`：每个 response token 一个独立 mixture posterior；
- `segments`：把 posterior `>=0.5` 的连续 token 合并成候选 span。

回答与 token 指标分别计算，禁止把回答标签复制到所有 token。

## 目录职责

```text
hypergraph_ssl/
├── data.py        partial cache → label-free weighted hypergraph
├── batch.py       变长图的 disjoint batching
├── model.py       token → hyperedge → token message passing
├── objective.py   masked incidence-weight reconstruction
├── training.py    GPU 训练和无标签 validation early stopping
├── embedding.py   response/token embedding 抽取
├── mixture.py     自由比例二成分 diagonal GMM
├── pipeline.py    mixture fitting 与 prediction
├── evaluation.py  唯一允许连接标签的事后评价层
├── artifacts.py   checkpoint 契约
└── cli.py         分阶段命令行入口
```

配置位于 `configs/hypergraph_ssl/partial_pilot.env`，启动脚本为 `run_partial_hypergraph_ssl.sh`。

## 模型实际读取什么

训练输入只有：

- 每个 token 的原始 layer/head attention diagonal；
- token 类型（prompt/response）与相对位置；
- token–hyperedge incidence；
- 每个 incidence 的原始 attention weight；
- hyperedge 对应的 layer、head、response center。

模型不读取 `member_count`、prompt fraction、lag、concentration、cohesion 等人工图属性。`response-history reliance` 只在 GMM 拟合完成后解决 cluster 0/1 的命名置换，不参与 encoder 或 GMM 的输入。

## 无稀有类别假设

模型不再使用 contamination、LOF、Deep SVDD 或 95% quantile。回答和 token embedding 分别拟合：

```text
GaussianMixture(n_components=2, covariance_type="diag")
```

两个 component 的 mixing weight 由 train embedding 自由学习，所以幻觉模式可以是多数类。分类分数是定向后的 component posterior。

## 远端运行

### 1. 更新代码

```bash
cd /share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph
git pull --ff-only
```

### 2. 先跑 100 样本 smoke

```bash
PILOT_DIR=/share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph/outputs/feature_audit/partial_cache_pilot_ragtruth_partial_cache_20260802T165711Z \
MAX_SAMPLES=100 \
EPOCHS=2 \
PATIENCE=2 \
HIDDEN_DIM=64 \
EMBEDDING_DIM=32 \
MESSAGE_PASSING_STEPS=1 \
PYTHON_BIN="$(command -v python)" \
bash ./run_partial_hypergraph_ssl.sh
```

smoke 必须满足：prepare 完成、每个 epoch loss 有限、checkpoint/mixture/prediction/evaluation 全部生成。smoke 指标不用于研究结论。

### 3. 全量主方法

```bash
PILOT_DIR=/share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph/outputs/feature_audit/partial_cache_pilot_ragtruth_partial_cache_20260802T165711Z \
RUN_ID=mp2_seed42 \
SEED=42 \
MESSAGE_PASSING_STEPS=2 \
PYTHON_BIN="$(command -v python)" \
bash ./run_partial_hypergraph_ssl.sh
```

### 4. 同预算 no-message-passing 消融

```bash
PILOT_DIR=/share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph/outputs/feature_audit/partial_cache_pilot_ragtruth_partial_cache_20260802T165711Z \
RUN_ID=mp0_seed42 \
SEED=42 \
MESSAGE_PASSING_STEPS=0 \
PYTHON_BIN="$(command -v python)" \
bash ./run_partial_hypergraph_ssl.sh
```

只有 `mp2` 稳定优于 `mp0`，才能说明超图 message passing 有贡献。

如果不使用 feature pilot 的 frozen snapshot，也可以直接指定不完整 cache；代码逐文件验证，不要求其 manifest complete：

```bash
CACHE_DIR=/share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph/outputs/attention_cache/fresh_attention_c8847872bedf_20260731T074520Z_p876/train \
OUTPUT_PARENT=/share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph/outputs/hypergraph_ssl \
RUN_ID=direct_partial_mp2_seed42 \
bash ./run_partial_hypergraph_ssl.sh
```

## 输出

每次运行使用全新目录：

```text
hypergraph_ssl_RUN_ID/
├── prepared/
│   ├── graphs/*.pt                 # 无标签训练图
│   ├── index.jsonl                 # source-disjoint split
│   ├── evaluation_labels.jsonl     # 独立评价 sidecar
│   └── manifest.json
├── encoder.pt
├── mixture.json
├── test.predictions.jsonl
└── test.evaluation.json
```

`mixture.json` 中的 `weights` 是模型学到的类别比例。`test.evaluation.json` 中 response/token 的 AUROC、AUPR、ARI、NMI 和 F1 必须分开解释。

当前 partial cache 已经用于发现行为方向，所以该实验仍是 exploratory。看到 test 后再改模型时，应换新的 frozen test 或其他数据集做最终确认。
