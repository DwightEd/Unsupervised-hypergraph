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

The formal RAGTruth builder also preserves the original construction rule:
all decoder layers and all attention heads are flattened in layer-major order,
then each head independently creates response-centered hyperedges from
`attention > tau`. It does not select one layer, average heads, apply top-k, or
truncate the prompt/response.

The extractor can persist one reusable attention cache per response. Each
cache stores every layer/head diagonal plus a sparse CSR representation of
response-query attention above a recorded floor. It does not store redundant
prompt-to-prompt squares or dense near-zero entries. A later graph rebuild
loads these `.pt` files and does not run teacher forcing again, provided its
`tau` is not below the saved floor. Cache provenance is fingerprinted from the
dataset, observer, tokenizer, full-context policy, forward/cache dtype, and
floor, but is independent of the detector loss.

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

## Fresh end-to-end run

For a completely new RAGTruth run, use `run_fresh_ragtruth_train_test.sh`.
It creates unique Git/UTC/process-tagged attention-cache, hypergraph, and
training/evaluation directories, then invokes the complete extraction,
validation, label-free training, held-out prediction, and post-hoc evaluation
pipeline:

```bash
LOG_FILE="$(mktemp "$PWD/run_full_unsupervised_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXXXX.log")"
PYTHON_BIN="$(command -v python)" CUDA_VISIBLE_DEVICES=0 \
  nohup bash ./run_fresh_ragtruth_train_test.sh \
  > "$LOG_FILE" 2>&1 &
RUN_PID=$!
printf 'PID=%s\nLOG=%s\n' "$RUN_PID" "$LOG_FILE"
printf 'FOLLOW: tail -n 200 -F %q\n' "$LOG_FILE"
```

The PID printed by the shell only confirms that a background process was
created. Check the printed `LOG=` path; a real run has started when it prints
`Extracting train hypergraphs`.

## Train and predict

The formal RAGTruth run first requires a complete `manifest.json` and a passing
`validation_report.json` in both graph directories:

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

For synthetic unit tests or legacy graphs without provenance metadata,
`--allow-unvalidated-artifacts` is available as an explicit bypass. It is not
used by the formal RAGTruth pipeline.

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

- `outputs/attention_cache/.../{train,test}/attention_*.pt`: project-local,
  reusable per-response attention caches;
- `model.pt`: original HyperCHARM weights, fixed reference, normalization, and
  label-free training history;
- `config.json`: model/objective configuration and fixed thresholds;
- `predictions.jsonl`: token, hyperedge, segment, and response anomaly scores.
- `evaluation_metrics.json`: machine-readable held-out response/token AUROC,
  AUPR, and thresholded metrics;
- `evaluation_report.txt`: compact overall and per-task AUROC/AUPR report.

Formal evaluation also reloads `model.pt`, reconstructs the imported original
HyperCHARM, and replays all held-out scores before accepting the metrics.
Metrics use the replayed scores rather than the serialized prediction values.
The one-command example is a single observer/generator/seed experiment;
broader claims require additional generators and seeds.

For the single-command raw RAGTruth extraction, validation, training, and
post-hoc AUROC/AUPR evaluation, see
[REMOTE_RUN_RAGTRUTH.md](REMOTE_RUN_RAGTRUTH.md). For the exact
loss and score definitions, see
[UNSUPERVISED_HYPERGRAPH.md](UNSUPERVISED_HYPERGRAPH.md).
