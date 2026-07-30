# Unsupervised HyperCHARM Hallucination Detection

This repository converts the original supervised token-level HyperCHARM
detector into a label-free graph anomaly detector **without changing the
original HyperCHARM model implementation**.

## What is preserved

- `train_hypergraph.py::HyperCharm`
- `train_hypergraph.py::HyperCHARM`
- the original node → hyperedge → node message passing
- the original hypergraph fields and input contract

`train_unsupervised_hypergraph.py` imports that original class directly.
`HyperCHARMEmbeddingAdapter` only observes the final message-passing output
through a read-only PyTorch forward hook. It does not define another encoder.

## What changed

The supervised response-token BCE and label-selected checkpoint are replaced
with a robust one-class objective:

1. fit global feature normalization on the unlabeled fit split;
2. estimate a fixed coordinate-wise median/MAD reference in the original
   HyperCHARM embedding space;
3. compact the lowest-distance `(1 - contamination)` response tokens around
   that reference;
4. create label-free contextual/structural corruptions and rank their
   one-class distance above the clean distance;
5. add consistency and variance-floor regularization;
6. select checkpoints by unlabeled validation loss;
7. estimate token and response thresholds on a separate unlabeled calibration
   split.

The corruption uses degree/position-matched response-token feature donors and
causal degree-preserving incidence swaps. It does not create impossible
future-token incidences.

The implementation follows the one-class principle of
[Deep SVDD](https://proceedings.mlr.press/v80/ruff18a.html) and the use of
label-free graph corruption for anomaly learning in
[GraphCAD-pre](https://arxiv.org/abs/2108.07516), while retaining the project's
original hypergraph backbone.

## Label isolation

The unsupervised loader exposes only:

- `x`
- `he_incidence_index`
- `he_attr`
- `he_mark`
- `he_member_counts`
- `response_idx`

Fields such as `y_token`, `response_label`, and `quality` are discarded before
normalization, model input, splitting, loss, checkpoint selection, calibration,
and prediction. Labels may be stored in test graph artifacts solely for the
separate post-hoc evaluator.

## Install

Install a PyTorch 2.1+ build appropriate for the machine first, then:

```bash
pip install -r requirements-ragtruth.txt
```

`torch-geometric` is required because the unchanged original HyperCHARM class
inherits its `MessagePassing` base.

## Train and predict

The trainer accepts hypergraphs produced by the original project as long as
the six label-free fields above are present:

```bash
python train_unsupervised_hypergraph.py \
  --train-dir /path/to/hypergraphs/train \
  --test-dir /path/to/hypergraphs/test \
  --output-dir unsupervised_hypergraph_outputs \
  --device cuda \
  --hidden-dim 128 \
  --num-layers 2 \
  --epochs 30 \
  --contamination 0.10 \
  --corruption-ratio 0.15 \
  --incidence-swap-ratio 0.25 \
  --response-mode topk_mean
```

Important defaults:

- fit / validation / calibration: approximately 80% / 10% / 10% when enough
  files are available;
- token threshold: unlabeled calibration quantile 0.99;
- response threshold: unlabeled calibration quantile 0.95;
- response decision uses only the calibrated response score;
- token threshold is used only for token and contiguous-segment explanations.

For very small datasets, the splitter always preserves at least one fit file.
If no validation split remains, checkpoint selection uses fit loss. If no
calibration split remains, the run stops by default; only the explicit
`--allow-calibration-fallback` smoke-test option permits thresholding on
validation and then fit. The selected source is recorded in `config.json`.

Outputs:

- `model.pt`: original HyperCHARM weights, fixed reference, normalization, and
  label-free training history;
- `config.json`: model/objective configuration and fixed thresholds;
- `predictions.jsonl`: token, hyperedge, segment, and response anomaly scores.
- `evaluation_metrics.json`: machine-readable held-out response/token AUROC,
  AUPR, and thresholded metrics;
- `evaluation_report.txt`: compact overall and per-task AUROC/AUPR report.

For raw RAGTruth attention extraction and the optional post-hoc label
evaluation, see [REMOTE_RUN_RAGTRUTH.md](REMOTE_RUN_RAGTRUTH.md). For the exact
loss and score definitions, see
[UNSUPERVISED_HYPERGRAPH.md](UNSUPERVISED_HYPERGRAPH.md).
