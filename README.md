# Unsupervised HyperCHARM Hallucination Detection

Before attributing gains to higher-order structure, run the ordinary attributed-graph control in [`ATTRIBUTE_GRAPH_PILOT.md`](ATTRIBUTE_GRAPH_PILOT.md). It compares the same six prior-driven node attributes with and without pairwise response-graph propagation; only a later gain beyond this control can support a hypergraph-specific claim.

The direct weighted-hypergraph SSL experiment that does not assume a rare
hallucination class is documented in
[`hypergraph_ssl/README.md`](hypergraph_ssl/README.md).

The hierarchical v2 architecture, full multi-seed ablations, resume workflow,
and one-command remote run are documented in
[`HYPERGRAPH_SSL_V2.md`](HYPERGRAPH_SSL_V2.md).

This repository converts the original supervised token-level HyperCHARM
detector into a label-free graph anomaly detector while preserving its
node-to-hyperedge-to-node equations, parameterization, and checkpoint state
schema.

## What is preserved

- `train_hypergraph.py::HyperCharm`
- `train_hypergraph.py::HyperCHARM`
- the original node → hyperedge → node message passing
- the original parameter names and tensor shapes
- the original hypergraph fields and input contract

`train_unsupervised_hypergraph.py` imports that original class directly.
`HyperCHARMEmbeddingAdapter` only observes the final message-passing output
through a read-only PyTorch forward hook. It does not define another encoder.
The unused `torch_geometric.nn.MessagePassing` base was replaced with
`torch.nn.Module`; the forward equations continue to use the original
PyTorch `index_add_` implementation.

## Relationship to the supervised repository

The source baseline is
[`DwightEd/hypergraph-hallucination`](https://github.com/DwightEd/hypergraph-hallucination)
at `master@2b79a321`. This repository was initialized with a separate root
commit instead of preserving that repository's Git ancestry. Consequently,
GitHub presents the copied files as newly added even when their contents are
identical. That history split is not required by the method.

The method change is broader than replacing `BCEWithLogitsLoss`: the original
trainer also uses labels for class weighting, validation splitting, early
stopping, and hyperparameter selection. The formal unsupervised path therefore
adds a label-free loader, random fit/validation/calibration splits, a one-class
objective, label-free checkpoint selection, and score-threshold calibration.
RAGTruth joining, attention extraction, graph validation, caching, provenance,
checkpoint replay, and shell orchestration are experiment infrastructure, not
part of the loss itself.

The formal RAGTruth builder uses a normalized construction policy derived from
the original scripts: all decoder layers and all attention heads are flattened
in layer-major order, then each head independently creates response-centered
hyperedges from `attention > tau`. This is intentionally not a literal
loss-only reproduction: the legacy `processed_hypergraph.py` has an
unconditional first-head `break` and a top-k fallback, while the formal builder
uses every head and no fallback. It also does not truncate the prompt/response.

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

## Feature-first research module

Before adding another graph loss, the independent
[`unsupervised_feature_learning`](unsupervised_feature_learning/README.md)
package audits what the persisted hypergraphs and sparse attention caches can
actually support. It extracts fixed-width, label-isolated response features,
fits robust diagonal or shrinkage-Mahalanobis one-class baselines, calibrates
on a separate reference split, and scores held-out files without importing
PyG or reading annotation fields. A detector must record either a
`clean-reference` or `mostly-normal` assumption; the package does not claim
prevalence-free semantic anomaly identification. The runner can deterministically
materialize source-group-disjoint fit/calibration directories from an existing
formal train directory, so the current train/test builder output is directly
runnable without inventing a third upstream split.

Run the complete feature audit with
[`run_unsupervised_feature_audit.sh`](run_unsupervised_feature_audit.sh). The
literature audit, exact cache limitations, and HaluEval QA/BoolQ controls are
documented in
[`unsupervised_feature_learning/RESEARCH.md`](unsupervised_feature_learning/RESEARCH.md).

An attention extraction does not have to finish before an exploratory feature
comparison. The partial-cache pilot freezes the currently completed `.pt`
files with hard links, extracts the 94-dimensional cache schema, and only then
joins response labels for a descriptive correct-versus-hallucinated report:

```bash
ATTENTION_CACHE_DIR=/path/to/in_progress_attention_cache/train \
PYTHON_BIN="$(command -v python)" \
bash ./run_partial_attention_feature_pilot.sh
```

The source cache can continue growing while this command runs. Its output is
explicitly marked exploratory and is not a replacement for the completed,
held-out audit. The main formal runner intentionally continues to require a
complete content-bound manifest. The pilot defaults to the cache's recorded
attention floor; `ATTENTION_TAU` may override it but cannot go below that floor.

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
python -m pip install -r requirements-ragtruth.txt
```

The formal RAGTruth extraction, graph construction, unsupervised training, and
checkpoint replay pipeline does not require `torch-geometric`. Legacy
supervised utilities such as `train_charm_grid.py`,
`train_charm_response.py`, and `train_hyper_newresponse.py` still require PyG
when run directly.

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

Formal evaluation also reloads `model.pt`, reconstructs the original
HyperCHARM forward computation and state schema, and replays all held-out
scores before accepting the metrics. Metrics use the replayed scores rather
than the serialized prediction values.
The one-command example is a single observer/generator/seed experiment;
broader claims require additional generators and seeds.

For the single-command raw RAGTruth extraction, validation, training, and
post-hoc AUROC/AUPR evaluation, see
[REMOTE_RUN_RAGTRUTH.md](REMOTE_RUN_RAGTRUTH.md). For the exact
loss and score definitions, see
[UNSUPERVISED_HYPERGRAPH.md](UNSUPERVISED_HYPERGRAPH.md).

For the label-free, group-balanced detector derived from the current RAGTruth
partial-cache graph-property audit, including a script that runs before the
cache is complete, see
[DIRECTIONAL_UNSUPERVISED_PILOT.md](DIRECTIONAL_UNSUPERVISED_PILOT.md).
