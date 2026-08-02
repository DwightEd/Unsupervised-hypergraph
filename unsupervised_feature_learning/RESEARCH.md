# 无监督幻觉检测的可识别性、现有特征与研究路线

调研日期：2026-08-02

## 结论先行

当前最合理的入手点不是继续制造人工负样本，而是先测量真实正确/错误响应在三类
观测上的差异：response attention 对角线轨迹、prompt-grounding/response-history
关系、超边结构分布。训练阶段保持标签隔离，标签只在事后审计中用于判断这些信号
是否与真实错误相关，而不是只与长度、文体、模型来源或构图阈值相关。

不存在一种仅凭任意无标签混合分布、既不使用正常参考又不假设异常稀少、还能确定
哪个簇是“事实错误”的通用算法。GraphMAE/TriCL 一类方法可以无标签预训练表示，
但把重构残差或视图不一致解释为幻觉分数时，仍重新引入“错误模式稀有、没被模型
学会”这一假设。

如果能提供一小批可信正确响应，收缩 Mahalanobis、Deep SVDD 等方法不要求测试池
多数正常；但这应准确称为 clean-reference one-class/novelty detection。知道样本
“正确”本身已经提供了正常类信息。

## 公开方法的真实协议

| 方法 | 实际特征与训练 | 正确归类 | 对本项目的意义 |
|---|---|---|---|
| MIND | 从 Wikipedia 实体续写规则制造正负伪标签，取 hidden state 后以 BCE 训练 MLP | 伪监督，不是无目标 one-class | 可能学到实体复现/生成格式，不能证明识别自然幻觉 |
| Lookback Lens | 每层/头计算 context 与已生成 token attention 比，使用幻觉 span 标签训练 logistic regression | 标准监督 probe | 原始 ratio 值可做无标签描述量，但当前稀疏 cache 不能精确恢复完整分母 |
| EigenScore/INSIDE | 同一问题采样多个回答，取中层 hidden state，计算协方差谱/log-det | detector-label-free，但多回答、多次生成 | 当前单回答 cache 无法实现；稳定且一致地答错仍可能低分 |
| RAUQ | 动态选择 attention head，将前一 token attention 与生成概率递归聚合 | label-free、single-response | 当前 cache 没有生成概率，只能做 attention-only 消融；重复、长度和 tokenization 仍是捷径 |
| Token Mahalanobis | 用高质量/正确回答 hidden embeddings 拟合密度；公开主方法还用线性回归组合层分数与概率 | clean-reference + 监督组合 | 不能把强结果改写为完全无监督；适合做透明的 one-class 消融 |
| Deep SVDD/OCGNN | 正常参考嵌入到 hypersphere | one-class | 可不依赖测试比例，但需要 normal-only 或污染上界 |
| GraphMAE | 掩码节点属性并做 scaled cosine reconstruction | 自监督表示学习 | layer/head block masking 比逐元素随机噪声更合理，但残差作异常分数仍需分布假设 |
| HypeBoy | 从超边其余成员预测被遮成员 | 超图自监督表示学习 | 应保留中心 token，并对候选负例做位置/层/head 匹配，防止只学因果规则 |
| GOOD-D/GLocalKD | 多视图一致性或固定 teacher 的局部—全局蒸馏误差 | graph-level OOD/异常检测 | 与“每个 response 是一张图”更匹配，但原方法仍依赖 ID/mostly-normal 参考 |

一手来源：

- [MIND，Findings of ACL 2024](https://aclanthology.org/2024.findings-acl.854/)；[官方代码](https://github.com/oneal2000/MIND)
- [Lookback Lens，EMNLP 2024](https://aclanthology.org/2024.emnlp-main.84/)；[官方代码](https://github.com/voidism/Lookback-Lens)
- [INSIDE/EigenScore，ICLR 2024 预印本](https://arxiv.org/abs/2402.03744)；[官方代码](https://github.com/D2I-ai/eigenscore)
- [RAUQ 预印本](https://arxiv.org/abs/2505.20045)；[官方代码](https://github.com/mbzuai-nlp/rauq-hallucination-detection)
- [Token-Level Mahalanobis，NAACL 2025](https://aclanthology.org/2025.naacl-long.113/)；[官方代码](https://github.com/ArtemVazh/token_mahalanobis_distance)
- [Deep SVDD，ICML 2018](https://proceedings.mlr.press/v80/ruff18a.html)
- [OCGNN 论文](https://arxiv.org/abs/2002.09594)
- [GraphMAE 论文](https://doi.org/10.1145/3534678.3539321)；[官方代码](https://github.com/THUDM/GraphMAE)
- [HypeBoy，ICLR 2023](https://openreview.net/forum?id=DZUzOKE6og)；[官方代码](https://github.com/kswoo97/hypeboy)
- [TriCL，AAAI 2023](https://ojs.aaai.org/index.php/AAAI/article/view/26019)；[官方代码](https://github.com/wooner49/TriCL)
- [GOOD-D 论文](https://arxiv.org/abs/2211.04208)；[官方代码](https://github.com/yixinliu233/G-OOD-D)
- [GLocalKD 论文](https://arxiv.org/abs/2112.10063)；[官方代码](https://github.com/RongrongMa/GLocalKD)
- [DOMINANT，SDM 2019](https://epubs.siam.org/doi/abs/10.1137/1.9781611975673.67)
- [CoLA，IEEE TNNLS](https://doi.org/10.1109/TNNLS.2021.3068344)
- [SL-GAD，IEEE TKDE](https://doi.org/10.1109/TKDE.2021.3119326)
- [跨任务/合成到自然幻觉 probe 的负迁移证据，Findings of ACL 2024](https://aclanthology.org/2024.findings-acl.260/)

用户提供的精确题名 “The Final Layer Lies: Unsupervised Hallucination Detection via
Mid-Layer Hidden State Geometry in Large Language Models”、GHOST 名称及
0.9561/0.9977 数字，截至本次检索没有找到可公开核验的论文正文或官方代码。因此
不能声称已经知道其六层位置、池化、协方差估计、阈值和数据划分。摘要中的 “small
set of unlabeled correct examples” 若确实预先知道这些样本正确，应归为
clean-reference one-class calibration，而非完全未知类别的无监督学习。

## 当前文件中真正可学的信号

### 1. 节点/attention 对角线

`x[t, l*h] = A[l,h,t,t]` 可分析 response token、head 和 layer 三个尺度的分布，
prompt 与 response 的相对变化、中层到末层的固定深度轨迹，以及异常是否集中在
少数 token/head/layer。attention 对角线不是完整 attention 分布，也不能单独说明
事实正确；它首先是待检验的几何/动态代理变量。

### 2. 超边属性与拓扑

incidence、超边 head 身份、成员统计和 prompt-crossing 标记可分析：response 是否
持续连接 prompt 证据、response-history 自回馈是否异常增强、超边基数和活跃 head
分布、历史成员到中心 token 的因果距离。

这些统计可能主要反映长度、题型和构图 `tau`，所以必须保持相同构图协议并做长度
匹配。旧式普通图 `edge_index[1]` 是目标 node，不是 hyperedge ID；模块明确拒绝把
它当 incidence。

### 3. 稀疏 cache retained mass

对每个 layer/head/response-query row，可精确计算保留条目的数量和质量、其中指向
prompt/历史 response 的质量，以及 `1 - diagonal - retained_mass`。最后一项只是
阈值以下未解析质量的上界/代理，不是完整熵。

不能由当前 cache 精确得到：完整 Lookback ratio、attention entropy、KL、低权重
距离分布、hidden-state Mahalanobis、logit uncertainty 或语义错误类型。

## 为什么先实现低容量 response-level 基线

DOMINANT、CoLA、SL-GAD 等经典方法通常在一张大属性图里寻找异常 node。本仓库是
“每个回答一张独立超图”，任务是 graph/response-level anomaly，直接照搬 node
anomaly loss 会改变问题定义。

当前模块先把每张图映射成固定维度统计，再比较 robust diagonal distance、
shrinkage Mahalanobis，后续再加入 PCA residual 和 kNN。只有这些输入在真实错误上
存在稳定信号后，才应比较相同输入下 no-message-passing 与 HyperCHARM
message-passing 的净增益。

这一步不是最终算法，而是必要的 falsification gate：若简单特征只预测长度/来源，
更复杂模型也很可能放大同一捷径。

## 真实错误模式的分析协议

训练路径保持完全标签盲，但研究阶段必须用标签做事后诊断，否则无法知道异常分数
对应真实错误还是别的离群因素。建议报告：

- 每项特征在正/负样本的分布、稳健 effect size 和 bootstrap CI；
- 长度、task、generator、question/source 分层后的差异；
- answer-only/text-only、长度、平均 token logprob 等捷径基线；
- organic 与 synthetic 错误分开；
- corruption-vs-clean AUROC 和 real-hallucination-vs-correct AUROC 并列；
- label shuffle、多个 seed、跨模型和跨数据集迁移。

模块的 `compare` 子命令实现了第一层描述性审计：它只在特征已经冻结后读取 held-out
原图的 `response_label`，输出逐特征两类均值、中位数差、标准化差和单变量 AUROC。
该入口与 `extract/fit/calibrate/score` 分离，标签不会进入 feature 或 detector
artifact。调用者还必须显式声明标签代表 `hallucination` 还是
`model-response-incorrect`；原始 BoolQ 的 Yes/No gold polarity 不能直接作为该标签。

若模型很会区分人工扰动但真实幻觉接近随机，应直接判定 corruption objective 没有
学到真实错误模式，而不是继续调大 loss 权重。

## HaluEval QA 与 BoolQ

HaluEval QA 的 right/hallucinated answer 可能存在明显长度、文体和生成来源差异。
同一问题的 paired answers 必须进入同一 split；需要 answer-only、长度匹配、
`Q+A` 与 `knowledge+Q+A` 分协议报告。原始 paired benchmark 的高 AUROC 不能直接
解释为一般 confabulation geometry。

BoolQ 是 passage-question 的 Yes/No 阅读理解数据，不天然提供“模型生成幻觉”标签。
gold false 只表示正确答案是 No。应固定目标模型和生成模板，收集它实际生成的正确/
错误回答；按 question 分组切分，并分层审计 polarity、prompt-only、passage-only、
choice position 和 rationale 长度。

公开来源：

- [HaluEval 官方仓库与 QA 数据](https://github.com/RUCAIBox/HaluEval)
- [BoolQ 原始论文，NAACL 2019](https://aclanthology.org/N19-1300/)

## 后续实现优先级

1. 在现有 RAGTruth 正式图/cache 上运行本模块；先把正式 train 按 `source_id`
   的固定哈希物化成互斥 fit/calibration（逐文件 hash 与父 manifest 绑定），只用
   fit/reference 建模、独立 calibration 定阈值、held-out test 评分。
2. 事后按长度、task、generator 分层连接标签，先判断 52/64/94 维信号是否超过
   简单捷径。
3. 为 HaluEval QA 和 BoolQ 建立 canonical data adapter、group split 与标签
   sidecar；不把数据原文件提交 Git。
4. 若要检验 GHOST 类假设，新建轻量 hidden-state extractor，预注册六个归一化中层，
   保存 response mean 和 last-token hidden；比较 diagonal MD、shrinkage MD、PCA+
   MD 和 kNN，并做 calibration contamination 0/5/10/20% 敏感性。
5. 若基础信号稳定，再以相同 encoder 比较 layer/head block masking、causal
   hyperedge filling、无扰动 feature/structure consistency 和局部—全局蒸馏。
6. 最后才判断 CHARM 消息传递相对 pooled feature baseline 是否有可复现净增益。

文献链接均指向论文发布页/预印本或作者官方代码；本地 `research-lit` 自动文献核验
helper 在当前环境不可用，因此没有把自动核验状态伪报为通过。
