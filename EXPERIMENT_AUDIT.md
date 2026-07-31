# Experiment Audit Report

> Historical audit snapshot. Its recorded source hashes describe the audited
> commit only and do not cover later dependency-removal changes. Run a new
> audit against the result-producing commit before using it as current
> experiment evidence.

**Date**: 2026-07-31

**Auditor**: GPT-5.6-Sol ultra (fresh same-family agent, read-only, provisional)

**Project**: Unsupervised HyperCHARM Hallucination Detection

## Overall Verdict: WARN

## Integrity Status: warn

The formal pipeline has no remaining mandatory code-integrity defect. The
warning is retained because the full remote CUDA experiment has not yet run,
no numerical result artifact exists, and the documented experiment covers one
observer, one generator, and one seed.

## Checks

### A. Ground Truth Provenance: PASS

`build_ragtruth_hypergraphs.py:110-177` loads and joins the released RAGTruth
files, selects `quality == "good"`, and maps every released annotation span to
tokens. Ground truth is not generated from observer or detector outputs.
`evaluate_unsupervised_predictions.py:736-768` re-derives the response label
from the held-out response-token labels.

### B. Score Normalization: PASS

`train_unsupervised_hypergraph.py:91-213` fits feature normalization on the
unlabeled fit subset only. `unsupervised_hypergraph.py:223-255` uses robust
median/MAD one-class distances, and `hypergraph_anomaly_scoring.py:26-44`
aggregates raw anomaly scores without dividing by prediction maxima.

Formal evaluation reconstructs the original model and replays every graph
(`evaluate_unsupervised_predictions.py:157-355`). Metrics are computed from
those replayed values, not from tolerated serialized values
(`evaluate_unsupervised_predictions.py:911-955,1132-1155`).

### C. Result File Existence: WARN

The one-command path reaches and atomically writes `evaluation_metrics.json`
and `evaluation_report.txt` (`run_ragtruth_train_test.sh:141-175`;
`evaluate_unsupervised_predictions.py:1307-1386`). No completed remote
manifest, checkpoint, prediction, or metric artifact was present during this
audit, so no AUROC/AUPR number is currently supported.

### D. Dead Code Detection: PASS

Response/token AUROC and average precision are implemented and invoked by the
formal evaluator (`evaluate_unsupervised_predictions.py:551-610,675-685,
887-908`). The shell runner invokes extraction, validation, label-free
training, prediction, and evaluation in sequence.

### E. Scope Assessment: WARN

`REMOTE_RUN_RAGTRUTH.md:11-23` and `run_ragtruth_train_test.sh:19` define one
Meta-Llama observer, one Llama-2 generator, all three RAGTruth tasks, and seed
42. Results from this command must be described at exactly that scope.
Multi-seed or cross-model robustness claims require additional runs.

### F. Evaluation Type: real_gt

Training is label-free one-class learning; evaluation is post-hoc `real_gt`
evaluation against released RAGTruth span labels. Labels are physically
removed from normalization, training, checkpoint selection, calibration, and
prediction (`train_unsupervised_hypergraph.py:65-88`).

## Additional Integrity Findings

- Static extraction semantics match the original all-layer/all-head
  `processed_hypergraph.py` rule: diagonal node features, strict
  `attention > tau`, response-centered hyperedges, center inclusion,
  mean/max/global-head attributes, and prompt-crossing marks.
- Tokenization has no `truncation` or `max_length`; an over-context example
  aborts rather than being shortened (`build_ragtruth_hypergraphs.py:188-267`).
- Exact file inventories, full token IDs, labels, graph hashes, model/data
  hashes, builder hash, dependency versions, and Git commit are validated
  before training.
- Train and test extraction specifications must be identical except for
  `split`, and response IDs must be disjoint
  (`train_unsupervised_hypergraph.py:807-882`).
- The original `train_hypergraph.py` Git blob is unchanged from
  `supervised-origin/master` (`f799bcd72e2f821f471a7e10e5c25ff8aa3ec124`).
- Local verification completed with `57 passed, 1 skipped`; the opt-in
  original-HyperCHARM checkpoint-replay integration test also passed.

## Action Items

- Commit and push the audited source snapshot so the clean-tree runner can
  start.
- Run the full remote command and accept results only if both validation
  reports pass with nonzero exact inventories, zero invalid/truncated graphs,
  and checkpoint replay reports `metrics_score_source=checkpoint_replay`.
- Run additional seeds/generators before making robustness or generality
  claims.

## Claim Impact

- C1: “The code implements label-free training while preserving the original
  HyperCHARM model” — **supported**.
- C2: “The code performs complete, non-truncated all-layer/all-head
  construction with fail-closed validation” — **supported by code and local
  integration tests; remote execution still required**.
- C3: “The method achieves a particular AUROC/AUPR” — **unsupported until the
  remote result files exist and pass replay validation**.
- C4: “The result generalizes across seeds or models” — **unsupported by the
  current single-scope experiment**.
