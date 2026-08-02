# 实验追踪表：HaluEval QA、BoolQ 与无监督幻觉检测

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics / Checks | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| R001 | M0 | 固定原始数据版本 | HaluEval QA pinned commit；BoolQ Google HF mirror | raw | row count、SHA256、license、schema | MUST | TODO | 原始数据不提交 Git |
| R002 | M0 | 统一数据接口 | CanonicalSample adapters + label sidecar | all | schema validation、source hash、prompt hash | MUST | TODO | HaluEval 展开后保留 pair_id |
| R003 | M0 | 防止组间泄漏 | deterministic group/pair split | calibration/dev/test | sample/group overlap 必须为 0 | MUST | TODO | 替换当前按文件随机拆分 |
| R004 | M0 | 量化 HaluEval 捷径 | length/punctuation/negation/extractiveness + TF-IDF diagnostic | HE-QA raw | AUROC、AUPR、effect size、95% CI | MUST | TODO | diagnostic probe 不算无监督 baseline |
| R005 | M0 | 建立错误 taxonomy | 500 条 HaluEval；BoolQ pilot 全部错误 + 等量正确 | audit subset | 类别分布、20% 双标一致性、benchmark issue rate | MUST | TODO | 标注只进入 evaluation sidecar |
| R006 | M1 | 固定 BoolQ 生成协议 | BQ-short 与 BQ-rationale，200 条 dry run | BoolQ train pilot | parse rate、accuracy、error count、length | MUST | TODO | `gold=false` 不是负样本 |
| R007 | M1 | 形成 BoolQ 自然错误集 | frozen target model + frozen decoding | BoolQ train/validation | true model errors、四格分层、provenance | MUST | TODO | 至少 100 个真实错误后再做稳定分层 |
| R008 | M1 | 测量 hidden extraction | 六层 hidden-state cache，100 条 | all protocols pilot | sec/sample、VRAM、bytes/sample、hash | MUST | TODO | 不开启 all-layer attention |
| R009 | M1 | 最简 GHOST-like baseline | median/MAD diagonal distance | U-track / OC-track | AUROC、AUPR、FPR95、paired delta、CI | MUST | TODO | 不按 test 标签选层 |
| R010 | M1 | 协方差几何比较 | shrinkage/low-rank Mahalanobis + fixed six-layer aggregation | U-track / OC-track | 同 R009 + calibration-size stability | MUST | TODO | 保存每层原始分数 |
| R011 | M2 | 排除信心与 token 捷径 | logit margin/entropy、answer-token-only、polarity strata | held-out | 分层 AUROC/AUPR、shuffle sanity | MUST | TODO | BoolQ 总体与 Yes/No 分层同时报告 |
| R012 | M2 | 构造 artifact-controlled 测试 | HaluEval length-matched、same-style、natural-generation | held-out group split | paired delta、per-type 指标、CI | MUST | TODO | raw 与 controlled 不能混表取最好值 |
| R013 | M3 | 比较经典 one-class/reconstruction | kNN/PCA residual、Isolation Forest 或 small AE | 1,000-sample pilot | AUROC/AUPR、稳定性、训练/推理成本 | MUST | TODO | 使用与 R009/R010 相同缓存和预算 |
| R014 | M3 | 判断超图是否必要 | no-MP、no-corruption、feature-only、structure-only、full HyperCHARM | 1,000-sample pilot | per-type delta、3 seeds、成本、CI | MUST | TODO | 只有 gate 通过才批准全量 attention |
| R015 | M4 | 验证跨协议/来源鲁棒性 | 冻结后的最多 3 个最终系统 | raw→controlled；HaluEval↔BoolQ | zero-retune AUROC/AUPR、threshold transfer、distribution shift | MUST | TODO | 目标测试标签不得用于归一化/选层 |

## Gate 记录

| Gate | 通过条件 | 结论 | 日期 |
|---|---|---|---|
| G0 数据正确性 | 数据 hash/schema 正确；pair/group overlap=0；标签 sidecar 隔离 | PENDING | |
| G1 几何信号 | 受控与分层后仍有超越简单捷径/置信度的信号 | PENDING | |
| G2 图必要性 | 关系/grounding 错误上稳定优于同特征非图系统 | PENDING | |
| G3 主张可推广 | 自然模型错误与跨协议测试方向一致 | PENDING | |
