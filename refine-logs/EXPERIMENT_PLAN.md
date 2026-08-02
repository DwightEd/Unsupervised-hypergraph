# 实验计划：HaluEval QA、BoolQ 与无监督幻觉检测

**问题**：在不使用幻觉标签训练或选择模型的前提下，判断 mid-layer hidden-state geometry 与 attention hypergraph 是否真正捕获模型生成错误，而不是数据集长度、文体、答案极性或来源差异。

**方法主张**：先建立来源可追踪、无组间泄漏、带捷径控制的数据协议，再在完全相同的模型输出与缓存特征上比较 GHOST-like 几何、经典 one-class/reconstruction 和 HyperCHARM；只有超图在受控错误类型上提供稳定增益时，才继续重构超图算法。

**日期**：2026-07-31

## 当前已核验事实

- [HaluEval QA 官方数据](https://github.com/RUCAIBox/HaluEval/blob/main/data/qa_data.json)是 10,000 行 JSONL。每行同时包含 `knowledge`、`question`、HotpotQA 的短 `right_answer` 和 ChatGPT 合成的 `hallucinated_answer`，没有官方 split、样本 ID、span 标签或逐样本错误类型。
- 官方 HaluEval QA 评估代码随机从每对答案中抽一个，且 QA prompt 只使用 `Question + Answer`，没有使用 `knowledge`。因此 `Q+A` 与 `K+Q+A` 必须视为两个不同任务。
- 对官方 QA 文件的初步词面审计显示：正确答案平均约 2.22 个空格词，幻觉答案约 10.99 个词，95.79% 的幻觉答案更长；这是严重的长度与生成风格捷径，不能把原始数据上的高 AUROC 直接解释为“幻觉几何”。
- [BoolQ 官方定义](https://aclanthology.org/N19-1300/)是 passage + question 到 Yes/No 的阅读理解任务。`answer=false` 表示正确答案为 No，不表示幻觉。公开有标签数据为 train 9,427、dev 3,270；官方 test 3,245 的标签隐藏。
- 目前只有用户给出的未公开 GHOST 摘要，没有公开代码或完整协议。六层位置、token pooling、协方差正则、层聚合、clean calibration 的选择、prompt、解码和 BoolQ 错误样本构造均未知。因此当前只能实现“透明、可配置的 GHOST-like baseline”，不能宣称精确复现论文的 0.9561/0.9977。
- 当前仓库只抽取 all-layer/all-head attention，不保存 hidden states；训练使用 median/MAD 的对角稳健距离，不是 full-covariance Mahalanobis。现有数据、validator、split 和 evaluator 都与 RAGTruth 强耦合。

## Claim Map

| Claim | 为什么重要 | 最小可信证据 | 关联实验块 |
|---|---|---|---|
| C1：受控后仍存在的内部表示异常才可称为错误相关信号 | 原始 HaluEval 和 BoolQ 都可能产生极强捷径 | 在长度/文体/极性分层、同模型生成正负样本和 prompt 控制后，hidden geometry 相对简单捷径与置信度基线仍有稳定优势；报告 bootstrap CI 和分错误类型结果 | B0、B1、B2、B4 |
| C2：超图只有在关系性错误上超越同特征的非图方法才有必要 | 避免把复杂消息传递当成默认贡献 | 固定 backbone、输入、缓存、校准预算与 scorer，HyperCHARM 在至少两个预注册关系/grounding 错误类型上稳定优于 pooled hidden-state/attention-summary 基线，并能跨数据协议保持方向一致 | B3、B4 |

**需要排除的 anti-claim**：高分仅来自答案长度、完整句风格、否定词、Yes/No token、类别比例、已知正确样本选择、测试标签选层/调参，或 HaluEval 正负答案来自不同生成器。

## 数据与标签隔离协议

### 统一样本结构

先新增独立 dataset adapter，输出 canonical JSONL；不要继续向 RAGTruth builder 堆条件分支。至少保存：

```text
sample_id, group_id, pair_id
dataset, dataset_version, original_split
context, question, prompt_messages, response, reference_answer
response_origin, generator_model, generator_revision, decoding_config
response_label, label_granularity, error_spans
source_record_hash, prompt_template_hash
```

- `response_label/error_spans/error_type` 放在独立 evaluation sidecar；特征抽取和训练入口只能读取无标签白名单。
- 所有 split 按 `group_id/pair_id` 做确定性 hash 切分；同一问题的正确/错误答案不可跨 calibration/test。
- 所有输出记录数据文件 SHA256、模型 revision、chat template、tokenizer revision、prompt hash、解码参数与 seed。

### HaluEval QA

- 固定官方 QA 文件版本：提交 `207f479c555a68b8d2431631a95083b84b2accbe`，原始字节 SHA256 预期为 `89ed139ec5e3a3169a0b30e45569ac1283846f76f27f7bb5e908ee6deed57e88`。
- 每行生成稳定 `pair_id`，展开为 `right_answer (y=0)` 与 `hallucinated_answer (y=1)` 两条记录；20,000 条记录仍只有 10,000 个独立 group。
- 分开运行：
  - `HE-QA-closed`：`Q+A`，对应官方 closed-book recognition 形式。
  - `HE-QA-grounded`：`K+Q+A`，检验给定证据下的 grounded detection。
- 原始 paired 版本仅用于复现与捷径诊断。主结论必须增加：
  - 长度匹配；
  - 正确答案改写为同样句式；
  - 去除/分层显式否定词；
  - 同一目标模型自然生成并经独立标注的正确与错误回答。
- 官方文件没有错误 span，因此只能报告 response-level 指标。除非新增可靠人工 span 标注，否则 token-level 指标为 `not_applicable`。

### BoolQ

- 从 [Google 的 BoolQ Hugging Face 镜像](https://huggingface.co/datasets/google/boolq)下载 train/validation；保存 Parquet 原始文件和校验和。官方 GCS 当前不可依赖，官方 test 标签也不可用于本地 AUROC。
- 固定 official train 用于 calibration/development，official validation 只作 held-out test；在结果中明确“validation-as-test”，绝不写成官方隐藏 test。
- 必须让目标 LLM 实际生成回答，再用 gold bool 生成仅供评估的错误标签：
  - `BQ-short`：强制仅生成 Yes/No，用作单 token 几何和极性捷径诊断。
  - `BQ-rationale`：生成 Yes/No + 简短证据说明，用作文本 confabulation 诊断；它是衍生协议，不能与原始 BoolQ 分数混称。
- 单独登记无法解析、拒答和多答案输出。`gold=false` 不是负样本；人工翻转答案只能作为 controlled polarity probe，不能当真实模型幻觉。
- 按 gold Yes/No、predicted Yes/No、正确/错误四格报告。若总体 AUROC 很高而极性分层 AUROC 崩溃，则判定为 token/类别捷径。

### 两种“无监督”轨道

- **U-track（真正 unlabeled-contaminated）**：使用目标模型自然生成的 calibration 输出，训练时完全隐藏 correctness；错误比例按自然发生率保留。
- **OC-track（clean-reference one-class）**：只用已核验正确输出拟合中心/协方差。选择正确样本已经使用 correctness 信息，因此必须称为 one-class/clean-reference calibration，不能称为完全无监督。
- 两条轨道分别报告，禁止混表后只给最佳值。任何依赖 validation/test AUROC 的选层、超参、方向选择或 early stopping 都属于标签监督，必须禁止或显式降级为 oracle 分析。

## 负样本错误模式

先建立多标签 taxonomy，再决定图如何重构。建议主类别：

1. `contradiction`：与上下文明确冲突；
2. `unsupported_addition`：上下文没有支持的新事实；
3. `entity_attribute`：实体、属性、地点、人物错配；
4. `number_date`：数字、日期、数量错误；
5. `relation_multihop`：关系反转、多跳桥接或推理链错误；
6. `negation_polarity`：否定、Yes/No 或比较方向错误；
7. `specificity`：过宽、过窄或模糊替代；
8. `omission_partial`：遗漏关键条件或只回答部分问题；
9. `irrelevant_refusal_parse`：无关、拒答或格式无法解析；
10. `benchmark_issue`：原标签错误、等价改写或无法判定。

另存 `error_provenance`：`natural_model_error`、`synthetic_hallucination`、`human_distractor`、`controlled_counterfactual`。HaluEval 先抽 500 条双人复核 20%；若一致性和类别覆盖不足，再扩至 1,000 条。BoolQ 对 pilot 中全部错误及等量正确回答复核。

BoolQ 额外沿官方推理类型分层：Paraphrasing、By Example、Factual Reasoning、Implicit、Missing Mention、Other Inference。

## Paper Storyline

- Main paper 必须证明：
  - 原始 benchmark 与受控 benchmark 的差异；
  - GHOST-like 几何是否在不看标签选层/调参时有效；
  - 超图相对同预算非图表示是否有增益；
  - 结果是否依赖错误来源与错误类型。
- Appendix 可以支持：
  - pooling、六层位置、协方差 shrinkage、聚合规则；
  - 多 seed、不同 calibration 大小与 contamination；
  - 全部错误样例和额外 backbone。
- 暂时删去：
  - 在协议未通过前的大规模超图全量提取；
  - 大量 GNN 架构搜索；
  - 没有 span 标注的数据集 token-level 指标；
  - 将人为翻转 BoolQ 当成真实 hallucination 的主结果。

## Experiment Blocks

### B0：数据协议、泄漏与质量审计

- **Claim tested**：C1 的前提；结果不是由 split 或数据构造捷径决定。
- **Why this block exists**：HaluEval 正负来源不同，BoolQ 不是幻觉数据集，现有仓库又按文件随机拆分。
- **Dataset / split / task**：HaluEval 10,000 pairs；BoolQ train/dev；按 group hash 划分，生成 overlap report。
- **Compared systems**：
  - 只用长度、标点、否定词、extractiveness 的固定分数；
  - TF-IDF/character n-gram 的监督 diagnostic probe（明确不属于无监督竞争方法）；
  - 随机分数与 label permutation sanity。
- **Metrics**：AUROC、AUPR、paired score difference、组间重复数、各特征效应量、bootstrap 95% CI。
- **Setup details**：不抽 GPU 特征；先做 500 条人工错误类型复核；保存所有规则版本。
- **Success criterion**：split 无 group 泄漏；标签/来源定义无误；能够量化捷径强度并据此建立受控子集。
- **Failure interpretation**：若简单词面 probe 接近后续内部表示方法，原始 benchmark 不能支持内部几何主张，只能作为 artifact stress test。
- **Table / figure target**：主文 Table 1（数据/捷径审计），Figure 1（来源与长度分布）。
- **Priority**：MUST-RUN。

### B1：透明的 GHOST-like hidden-state geometry

- **Claim tested**：C1。
- **Why this block exists**：先验证更简单的 mid-layer geometry，再决定是否需要超图。
- **Dataset / split / task**：HE-QA-closed、HE-QA-grounded、BQ-short、BQ-rationale；U-track 与 OC-track 分开。
- **Compared systems**（baseline family 1）：
  - generation logit margin/entropy；
  - final-layer 与固定 mid-layer hidden norm/cosine；
  - coordinate-wise median/MAD diagonal distance；
  - shrinkage Mahalanobis；六层分数采用预注册聚合，不按测试标签选最佳层。
- **Metrics**：AUROC、AUPR、FPR@95TPR、bootstrap CI、HaluEval paired accuracy/score delta、BoolQ 极性分层指标、calibration-size stability。
- **Setup details**：
  - hidden states 与 attention 分开缓存；
  - 明确 last-token、answer-token mean、response mean 三种 pooling，但主配置在 pilot 后用无标签稳定性准则冻结；
  - `d >> n` 时禁止裸样本协方差，必须使用 shrinkage/low-rank/diagonal；
  - detector 不训练 probe，不读取标签。
- **Success criterion**：受控子集和极性/长度分层后仍显著优于置信度与简单对角距离，方向在两个数据协议上稳定。
- **Failure interpretation**：若仅 raw HaluEval 或 BoolQ 总体分数高，则更可能是 benchmark shortcut；若 diagonal 与 shrinkage 相当，则无需复杂 full covariance。
- **Table / figure target**：主文 Table 2，逐层曲线 Figure 2。
- **Priority**：MUST-RUN。

### B2：错误类型与捷径压力测试

- **Claim tested**：C1。
- **Why this block exists**：确定检测器识别的是 confabulation、事实冲突、推理错误，还是格式与极性。
- **Dataset / split / task**：人工审计子集、长度匹配 HaluEval、同风格 HaluEval、BoolQ 四格与推理类型。
- **Compared systems**：B1 最佳的预注册几何配置、logit baseline、词面 diagnostic。
- **Metrics**：per-type AUROC/AUPR、paired delta、FP/FN 数、层效应量、长度/极性条件化结果。
- **Setup details**：错误类型是评估 sidecar；不得反馈给 detector 训练或选层。
- **Success criterion**：明确至少哪些错误模式具有稳定内部几何信号，并确认该信号不随长度/答案极性消失。
- **Failure interpretation**：若仅 synthetic/长答案有效，则论文结论必须收缩为数据来源检测，不得称一般幻觉检测。
- **Table / figure target**：主文 Figure 3（error-type heatmap），Appendix 样例表。
- **Priority**：MUST-RUN。

### B3：经典 one-class/reconstruction 与超图必要性

- **Claim tested**：C2。
- **Why this block exists**：比较“简单表示异常”与“图关系异常”，决定是否值得继续设计图 loss。
- **Dataset / split / task**：只在 B0/B1 通过的两个主要协议上运行；优先 HE-QA-grounded 与 BQ-rationale。
- **Compared systems**：
  - baseline family 2：kNN/PCA residual、Isolation Forest 或小型 autoencoder（统一输入与校准预算）；
  - baseline family 3：attention summary 无图、HyperCHARM 无 corruption、仅 feature corruption、仅 structure corruption、当前完整 objective；
  - 同参数量 pooled-MLP/no-message-passing 删除实验。
- **Metrics**：B1 指标，加训练稳定性、方差、参数量、抽取/训练时长、per-error-type 增益。
- **Setup details**：复用同一 frozen backbone 和样本；超图不得读取 sidecar；三个 seeds；先 1,000 样本 pilot。
- **Success criterion**：HyperCHARM 相对最佳同特征非图方法在预注册关系/grounding 类型上有 CI 支持的稳定增益，而非只在 raw HaluEval 上增益。
- **Failure interpretation**：若简单 Mahalanobis/PCA 相当或更好，停止复杂图重构，保留简洁方法；若 corruption 只识别人造扰动，则删除该 objective。
- **Table / figure target**：主文 Table 3（必要性/删除实验）。
- **Priority**：MUST-RUN，但必须通过 B1 gate 后才启动。

### B4：跨协议、跨数据来源与校准鲁棒性

- **Claim tested**：C1、C2。
- **Why this block exists**：排除只记住单一 benchmark 生成器或 clean calibration 特权。
- **Dataset / split / task**：raw→controlled HaluEval、HaluEval→BoolQ、Q+A→K+Q+A；相同 backbone 下测试。
- **Compared systems**：B1 与 B3 中冻结的最多三个最终系统。
- **Metrics**：零重调 AUROC/AUPR、score distribution shift、threshold transfer、不同 contamination/calibration size 下的性能曲线。
- **Setup details**：不允许根据目标测试标签重新定方向、选层或设阈值；必要时仅用无标签目标分布做预注册归一化。
- **Success criterion**：至少一个内部表示方法在自然模型错误上保持方向一致，并且不是只对 ChatGPT 合成风格有效。
- **Failure interpretation**：跨来源失败说明方法是 benchmark/domain detector，主张必须限制在特定生成机制。
- **Table / figure target**：主文 Table 4 或 Appendix（取决于 B3 是否成立）。
- **Priority**：MUST-RUN。

## Run Order and Milestones

| Milestone | Goal | Runs | Decision Gate | Cost | Risk |
|---|---|---|---|---|---|
| M0 Sanity | 固定数据、schema、split、标签隔离和捷径审计 | R001–R005 | pair/group 泄漏为 0；HaluEval/BoolQ 语义测试全部通过；否则不抽特征 | CPU 数小时；人工复核约 0.5–2 天 | 数据版本、编码、标签语义错误 |
| M1 Baseline | 生成 BoolQ pilot，测 hidden-state-only 吞吐并跑 GHOST-like pilot | R006–R010 | BoolQ 至少获得足够真实错误；几何结果不是极性/长度单独解释 | 先测 100 条再外推；预计显著低于 all-attention | 错误样本太少、GHOST 协议未知 |
| M2 Diagnosis | 完成错误 taxonomy、捷径控制与几何对照 | R011–R012 | 受控后仍有可解释信号才进入图实验 | 主要为 CPU/人工；复用 hidden cache | 原始高分在控制后消失 |
| M3 Graph decision | 1,000 样本运行非图 reconstruction 与 HyperCHARM 删除实验 | R013–R014 | 图对关系错误有稳定增益才批准全量抽取 | 按现有 22.7 秒/样本日志，1,000 条约 6.3 GPU 小时 | full attention 构图昂贵、人造 corruption 不匹配真实错误 |
| M4 Polish | 全量、三 seeds、跨协议/来源鲁棒性 | R015 | 主张与 CI、失败边界一致；不按测试集重调 | 由 M1/M3 实测速率决定 | 全量 HaluEval 20,000 responses 可能成本过高 |

## 计算与数据预算

- 数据下载本身小于约 15 MB；原始数据不提交 Git，只提交下载脚本、hash、adapter、manifest 和统计报告。
- 用户当前 RAGTruth 日志约为 22.7 秒/样本的 full-attention 构图速度。按此外推，10,000 条约 63 GPU 小时，20,000 条约 126 GPU 小时。因此禁止在 B0/B1 通过前全量构图。
- GHOST-like 只需六层 hidden states，不应开启 all-layer/all-head attention；先用 100 条实测速率、显存和缓存大小，再确定全量预算。
- BoolQ 若目标模型正确率很高，先扩大自然生成样本，而不是用人工翻转补足“负样本”。pilot gate 建议至少 100 个真实错误后才计算稳定分层指标。
- 人工审核：首批 HaluEval 500 条，20% 双人复核；BoolQ 审核全部 pilot 错误与等量正确样本。若错误类别长尾明显，再扩到 1,000 条。
- 最大瓶颈是 attention 提取而非 detector 训练；hidden cache、attention cache、图缓存必须解耦。

## 代码实施边界

1. 新增 dataset adapters 与 canonical schema；保留现有 RAGTruth adapter。
2. 新增独立 hidden-state extractor 和 GHOST-like scorer，不能复用 attention cache 冒充 hidden states。
3. evaluator 支持 response-only 标签；无 span 数据的 token metrics 返回 `not_applicable`。
4. split/overlap 检查同时验证 `sample_id` 和 `group_id/pair_id`。
5. 错误类型与 gold labels 使用独立 sidecar，训练 loader 维持严格白名单。
6. HyperCHARM 只在 B1 gate 通过后参数化接入 canonical samples；不要先把 HaluEval/BoolQ伪装成 RAGTruth 做正式结果。

## 风险与缓解

- **GHOST 无公开协议**：实现所有未知项为显式配置；结果只称 GHOST-like；拿到论文/代码后再锁定 reproduction profile。
- **HaluEval 长度与文体泄漏**：raw 与 matched/rewritten/natural-generation 三套结果分开；词面 diagnostic 必须先跑。
- **BoolQ 单 token 捷径**：按 gold/predicted polarity 分层；加入 prompt-only、answer-token-only、passage shuffle 和 rationale 协议。
- **clean-reference 不是完全无监督**：U-track 与 OC-track 分表，并记录 clean 样本如何获得。
- **协方差不可逆**：使用 shrinkage、low-rank 或 diagonal；报告 calibration size 与 feature dimension。
- **pair 泄漏**：确定性 group split，构建前后都断言 overlap=0。
- **自然错误不足**：扩大真实生成量或选择更困难的预注册子集；不把人工反转当主结果。
- **图方法成本高**：100→1,000→全量逐级 gate，缓存一次复用全部 scorer。
- **许可**：HaluEval 仓库为 MIT，但 QA 派生自 HotpotQA（CC BY-SA 4.0）；BoolQ 为 CC BY-SA 3.0。保存 attribution，不把原始数据推到项目仓库。

## Final Checklist

- [ ] 主文表格覆盖核心主张
- [ ] novelty 由同特征、同预算删除实验隔离
- [ ] 简单 hidden geometry 与复杂图方法被公平比较
- [ ] GHOST-like 与正式 GHOST reproduction 清楚区分
- [ ] raw benchmark 与 artifact-controlled benchmark 分开
- [ ] U-track 与 OC-track 分开
- [ ] label sidecar 未进入训练
- [ ] pair/group 泄漏为 0
- [ ] BoolQ 的 `false` 未被误作幻觉标签
- [ ] 无 span 数据未虚报 token-level 检测
- [ ] MUST-RUN 与 NICE-TO-HAVE 已分离

## 一手来源

- [HaluEval 论文（EMNLP 2023）](https://aclanthology.org/2023.emnlp-main.397/)
- [HaluEval 官方仓库](https://github.com/RUCAIBox/HaluEval)
- [HaluEval QA 官方数据](https://github.com/RUCAIBox/HaluEval/blob/main/data/qa_data.json)
- [BoolQ 论文（NAACL 2019）](https://aclanthology.org/N19-1300/)
- [BoolQ 官方仓库](https://github.com/google-research-datasets/boolean-questions)
- [Google BoolQ Hugging Face 镜像](https://huggingface.co/datasets/google/boolq)
