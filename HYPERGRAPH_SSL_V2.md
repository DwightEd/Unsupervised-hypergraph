# Hierarchical Hypergraph SSL v2

This experiment learns directly from cached attention hypergraphs. It does not use
the 94 manually audited graph attributes as encoder or clustering inputs.

## What changed from the smoke baseline

The smoke baseline was intentionally minimal: incidence-weight reconstruction,
graph-view consistency, and a two-component GMM. Version 2 retains that baseline
but fixes and extends the representation learning path:

1. A bounded history queue makes variance/covariance regularization active when
   the incidence budget forces one graph per micro-batch.
2. The encoder pools prompt tokens, response tokens, and hyperedges separately,
   after weighted token-hyperedge-token message passing.
3. Each response-token representation contains its local state, prompt context,
   response context, and local-minus-response residual.
4. A local-global contrastive objective trains token projections directly. The
   earlier token projection received no direct token-level learning signal.
5. Incidence aggregation is chunked and the decoder reconstructs only masked
   incidences, reducing peak GPU memory without changing the objective.
6. Training logs include effective batch size, singleton-batch fraction, queue
   usage, optimizer steps, gradient norm, and parameter-update norm.

The learned response/token embeddings are still classified by a free-proportion
two-component diagonal GMM. This is deliberate: a simple classifier makes it
possible to attribute gains to the learned hypergraph representation. GMM mixing
weights are learned and do not assume that hallucinations are rare.

## Label isolation

`prepare`, `train`, `fit-mixture`, and `score` do not read correctness labels.
Labels are stored in a separate sidecar and enter only in the final `evaluate`
stage. Splits are source-disjoint and fixed before training.

## Full remote experiment

The default full experiment uses every `attention_*.pt` file in the supplied
snapshot. It prepares graphs once and runs 3 seeds for 4 variants (12 training
runs total):

- `main`: hierarchical message passing plus all SSL objectives;
- `no_message_passing`: removes incidence-based propagation;
- `no_local_global`: removes the token-to-response contrastive objective;
- `no_noncollapse`: removes variance and covariance regularization.

```bash
cd /share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph
git pull --ff-only

PILOT_DIR=/share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph/outputs/feature_audit/partial_cache_pilot_ragtruth_partial_cache_20260802T165711Z \
RUN_ID=hierarchical_ssl_v2_full \
PYTHON_BIN="$(command -v python)" \
bash ./run_full_hypergraph_ssl.sh
```

To run only the three-seed main method first:

```bash
PILOT_DIR=/share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph/outputs/feature_audit/partial_cache_pilot_ragtruth_partial_cache_20260802T165711Z \
RUN_ID=hierarchical_ssl_v2_main \
VARIANTS=main \
SEEDS="42 43 44" \
bash ./run_full_hypergraph_ssl.sh
```

To resume an interrupted full run, reuse its exact output directory:

```bash
OUTPUT_DIR=/absolute/path/to/hypergraph_ssl_full_hierarchical_ssl_v2_full \
PILOT_DIR=/share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph/outputs/feature_audit/partial_cache_pilot_ragtruth_partial_cache_20260802T165711Z \
RESUME=1 \
bash ./run_full_hypergraph_ssl.sh
```

For the original incomplete cache directory, replace `PILOT_DIR` with:

```bash
CACHE_DIR=/share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph/outputs/attention_cache/fresh_attention_c8847872bedf_20260731T074520Z_p876/train
```

No complete cache manifest is required; each available attention file is
validated independently.

## Outputs

```text
hypergraph_ssl_full_RUN_ID/
|-- prepared/                       # one shared, label-isolated graph store
|-- runs/
|   |-- main/seed_42/
|   |   |-- encoder.pt
|   |   |-- mixture.json
|   |   |-- test.predictions.jsonl
|   |   |-- test.evaluation.json
|   |   `-- *.log
|   `-- <ablation>/seed_<seed>/...
|-- summary.json                    # mean/std grouped by variant
`-- summary.log                     # compact comparison table
```

Important fields:

- `train_variance` should no longer remain exactly zero after queue warm-up.
- `train_singleton_batch_fraction` shows whether the memory budget produced
  singleton micro-batches.
- `parameter_update_l2 > 0` and `optimizer_steps > 0` prove parameter updates.
- `orientation_free_auroc` is `max(AUROC, 1-AUROC)` and diagnoses whether two
  unlabeled modes separate even when their semantic cluster naming flips.
- `orientation_margin` measures how clearly response-history reliance resolves
  the two GMM component names. A very small margin means oriented metrics are
  unstable and permutation-invariant metrics should be inspected alongside them.

Response and token metrics must be interpreted separately. This partial cache was
already used for exploratory analysis, so it is suitable for method development,
not a final confirmatory claim. Freeze a new untouched test split or use another
dataset before reporting a final paper result.
