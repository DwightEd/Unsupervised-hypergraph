# Experiment Tracker

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| R000 | M0 | 数据契约 smoke | prepare only, max 100 | source 60/20/20 | overlap、label-key、图规模 | MUST | TODO | CPU |
| R001 | M0 | 梯度与重建 smoke | HG-SSL, layers=1, hidden=64, epochs=2 | source 60/20/20 | train/val SSL loss | MUST | TODO | GPU <15 min |
| R002 | M1 | 主方法单 seed | HG-SSL, layers=2, seed=42 | source 60/20/20 | response/token AUROC/AUPR、ARI/NMI | MUST | TODO | exploratory test |
| R003 | M2 | 无消息传递消融 | HG-SSL, layers=0, seed=42 | same split | 同 R002 | MUST | TODO | 同参数预算 |
| R004 | M2 | 一层消融 | HG-SSL, layers=1, seed=42 | same split | 同 R002 | MUST | TODO | 深度曲线 |
| R005 | M3 | 主方法 seed 17 | best graph config | frozen split | 同 R002 | MUST | TODO | 不按 test 选配置 |
| R006 | M3 | 主方法 seed 29 | best graph config | frozen split | 同 R002 | MUST | TODO | 不按 test 选配置 |
| R007 | M3 | no-MP seed 17 | layers=0 | frozen split | 同 R002 | MUST | TODO | 必要性 CI |
| R008 | M3 | no-MP seed 29 | layers=0 | frozen split | 同 R002 | MUST | TODO | 必要性 CI |
| R009 | M4 | task/generator 分层 | frozen best checkpoints | held-out test | 分层 AUROC/AUPR | MUST | TODO | 检查来源捷径 |
| R010 | M4 | 长度分层 | frozen best checkpoints | held-out test | 长度层 AUROC、score correlation | MUST | TODO | 检查长度混杂 |
| R011 | M4 | tau 稳定性 | feasible tau sweep | frozen protocol | response/token metrics | NICE | TODO | tau 不得低于 cache floor |
