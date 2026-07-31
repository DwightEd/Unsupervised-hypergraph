# Remote run: complete RAGTruth extraction and unsupervised evaluation

The one-command pipeline uses these defaults:

- project:
  `/share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph`
- RAGTruth:
  `/share/home/tm902089733300000/a903202310/lys/data/RAGTruth/dataset`
- observer:
  `/share/home/tm902089733300000/a903202310/lys/models/Meta-Llama-3.1-8B-Instruct`
- evaluated generator:
  `llama-2-7b-chat`
- tasks:
  `QA`, `Summary`, and `Data2txt`
- detector seed:
  `42`

The environment is not installed or changed by the script.
This command is one experiment scope: one observer, one evaluated generator,
all three tasks, and one seed. Multi-seed or cross-generator conclusions
require separate runs with new tags.

Attention caches default to the project-local directory
`outputs/attention_cache/$ATTENTION_CACHE_TAG/{train,test}`. The first run
performs teacher forcing and saves one `attention_*.pt` file per response.
Later runs can rebuild hypergraphs with a new `EXTRACTION_TAG` or a different
`ATTENTION_TAU` from those files without another model forward, as long as
`ATTENTION_TAU >= ATTENTION_CACHE_FLOOR` (both default to `0.01`).

## Run

Use the fresh launcher for a new end-to-end experiment. It creates a unique
UTC/Git/process-tagged attention cache, hypergraph extraction, and
training/evaluation directory, then delegates to
`run_ragtruth_train_test.sh`. No old attention or graph artifact is reused.

```bash
(
  set -euo pipefail
  cd /share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph
  git pull --ff-only origin main
  LOG_FILE="$(mktemp "$PWD/run_full_unsupervised_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXXXX.log")"
  PYTHON_BIN="$(command -v python)" CUDA_VISIBLE_DEVICES=0 \
  nohup bash ./run_fresh_ragtruth_train_test.sh \
  > "$LOG_FILE" 2>&1 &
  RUN_PID=$!
  printf 'PID=%s\nLOG=%s\n' "$RUN_PID" "$LOG_FILE"
  printf 'FOLLOW: tail -n 200 -F %q\n' "$LOG_FILE"
)
```

To follow progress, copy the exact command printed after `FOLLOW:`.

The printed number is only the background PID. The run has started
successfully only when the log reaches `Extracting train hypergraphs`.
Jupyter `.ipynb_checkpoints/` directories and `*.log` files are ignored by
Git and do not trip the clean-tree guard.

A fresh run intentionally creates another full attention cache and can consume
substantial disk space. Use the documented resume or cache-rebuild paths when
fresh teacher forcing is not required.

## What the script guarantees

`run_fresh_ragtruth_train_test.sh` combines the checked-out Git commit, a UTC
timestamp, and its shell process ID into a fresh run ID. It derives new
`ATTENTION_CACHE_TAG`, `EXTRACTION_TAG`, and `RUN_TAG` values, clears inherited
artifact-path overrides, forces `RESUME_EXTRACTION=0`, and then executes the
complete pipeline. A non-empty train/test graph directory still aborts rather
than mixing artifacts.

For every official `quality == "good"` response matching the requested split,
generator, and task, the extractor:

1. renders the original system/user chat prompt;
2. appends the complete response;
3. tokenizes the complete text without `truncation` or `max_length`;
4. runs Meta-Llama-3.1 with eager attention;
5. consumes every decoder layer and every attention head;
6. applies the normalized per-head `attention > tau` policy with no cross-head
   averaging, no top-k, and no fallback; unlike the executable legacy script,
   it processes every head;
7. atomically saves the reusable attention subset and one compact graph.

The saved attention subset contains `[layers, heads, tokens]` diagonals for
node attributes and CSR-encoded response-query values strictly above
`ATTENTION_CACHE_FLOOR` for hyperedges. It omits unused prompt-query rows and
dense near-zero entries, avoiding the prohibitive size of full
`[layers, heads, tokens, tokens]` tensors. It reconstructs any graph whose
`tau` is at least the recorded floor.

For Meta-Llama-3.1-8B-Instruct, the expected node feature dimension is normally
`32 layers × 32 heads = 1024`. The exact values are read from `config.json` and
verified rather than hard-coded.

There is no automatic shortening. If a sample exceeds the model context or a
full eager attention layer does not fit GPU memory, the split fails and writes
a failed manifest. It does not skip or truncate that sample.

Each split then runs `validate_ragtruth_hypergraphs.py`. Training starts only
when all of the following agree:

- raw dataset hashes;
- observer config, tokenizer, and weight hashes;
- builder source hash and extraction fingerprint;
- exact response-ID and filename inventories;
- every graph-file SHA-256;
- freshly recomputed full token IDs and RAGTruth token labels;
- all-layer/all-head tensor dimensions;
- `invalid == 0`, `truncated == 0`, and exact expected file count.

Train and test response IDs must also be disjoint.
Their extraction specifications must be identical except for `split`, including
the dataset/model hashes, builder, tokenizer, layer/head counts, dtype, and
attention threshold.

## Outputs

At startup the script prints the effective `HG_ROOT`, `RUN_ROOT`, and Git
commit, together with `ATTENTION_CACHE_ROOT`. With the default output
variables, the final files are:

- `$ATTENTION_CACHE_ROOT/train/attention_*.pt`
- `$ATTENTION_CACHE_ROOT/train/manifest.json`
- `$ATTENTION_CACHE_ROOT/test/attention_*.pt`
- `$ATTENTION_CACHE_ROOT/test/manifest.json`
- `$HG_ROOT/train/manifest.json`
- `$HG_ROOT/train/validation_report.json`
- `$HG_ROOT/test/manifest.json`
- `$HG_ROOT/test/validation_report.json`
- `$RUN_ROOT/model.pt`
- `$RUN_ROOT/config.json`
- `$RUN_ROOT/predictions.jsonl`
- `$RUN_ROOT/evaluation_metrics.json`
- `$RUN_ROOT/evaluation_report.txt`

The last report contains response- and token-level AUROC/AUPR. The evaluator
rejects missing predictions, mixed thresholds, inconsistent response labels or
decisions, and graph/prediction/checkpoint provenance mismatches. Before
reporting metrics, it loads `model.pt`, reconstructs the original HyperCHARM
forward computation and state schema, and reproduces every saved test score
within fixed numerical tolerances. The formal pipeline uses the torch-native
`nn.Module` base and does not require `torch-geometric`. AUROC/AUPR and
thresholded metrics are computed from those replayed scores; serialized
prediction scores are consistency diagnostics only.

These AUROC/AUPR values are additional ranking metrics over RAGTruth's released
human span labels. They are not presented as directly comparable to the
official repository's case-level precision/recall/F1 baseline.

## Run extraction and training as independent stages

`run_ragtruth_train_test.sh` is the all-stage wrapper. It runs
`run_ragtruth_extract_validate.sh` first and
`run_ragtruth_train_evaluate.sh` second. The two stage scripts can also be
launched independently.

To rebuild a new graph directory from an existing full-context attention
cache, pass both absolute roots explicitly. `HG_ROOT` must be new and empty;
`ATTENTION_CACHE_ROOT` must contain the compatible `train/` and `test/`
attention caches:

```bash
ATTENTION_CACHE_ROOT=/absolute/path/to/full_context_attention_cache \
HG_ROOT=/absolute/path/to/new_empty_hypergraph_root \
RESUME_EXTRACTION=0 \
PYTHON_BIN="$(command -v python)" \
CUDA_VISIBLE_DEVICES=0 \
nohup bash ./run_ragtruth_extract_validate.sh \
> extract_validate_from_cache.log 2>&1 & echo $!
```

If that graph rebuild is interrupted, reuse the same two roots and opt in to
validated graph resume:

```bash
ATTENTION_CACHE_ROOT=/absolute/path/to/full_context_attention_cache \
HG_ROOT=/absolute/path/to/new_empty_hypergraph_root \
RESUME_EXTRACTION=1 \
PYTHON_BIN="$(command -v python)" \
CUDA_VISIBLE_DEVICES=0 \
nohup bash ./run_ragtruth_extract_validate.sh \
> extract_validate_resume.log 2>&1 & echo $!
```

After both split manifests and validation reports are complete, train and
evaluate without invoking extraction again:

```bash
HG_ROOT=/absolute/path/to/new_empty_hypergraph_root \
RUN_ROOT=/absolute/path/to/new_empty_training_run_root \
TRAIN_BATCH_SIZE=4 \
MAX_BATCH_INCIDENCES=200000 \
PYTHON_BIN="$(command -v python)" \
CUDA_VISIBLE_DEVICES=0 \
nohup bash ./run_ragtruth_train_evaluate.sh \
> train_evaluate.log 2>&1 & echo $!
```

The formal launcher batches up to four disjoint hypergraphs per optimizer
step, while capping the clean-side incidence total at 200,000. No padding or
cross-graph message passing is introduced. A single graph is never split, so
one graph larger than the cap still runs alone and can still exhaust CUDA
memory. Lower `MAX_BATCH_INCIDENCES` or set `TRAIN_BATCH_SIZE=1` if CUDA
memory is tight; the latter preserves the original one-graph-per-step training
trajectory.

Cache reuse is fail-closed: every loaded cache is checked against the current
dataset, observer, tokenizer, full-context policy, dtype, floor, split, token
IDs, labels, and layer/head dimensions. `RESUME_EXTRACTION=1` controls reuse of
already-built graph files; cache reuse is controlled by the explicit
`ATTENTION_CACHE_ROOT`.

## Resume only an interrupted extraction

The fresh launcher prints its exact attention-cache, hypergraph, and run tags
at the top of the log. The following form is valid only when the interruption
happened during train/test graph extraction and that `RUN_ROOT` still contains
no training output. Copy the three exact tag values from the failed log:

```bash
ATTENTION_CACHE_TAG=<printed-attention-cache-tag> \
EXTRACTION_TAG=<printed-hypergraph-tag> \
RUN_TAG=<printed-training-eval-tag> \
RESUME_EXTRACTION=1 \
PYTHON_BIN="$(command -v python)" \
CUDA_VISIBLE_DEVICES=0 \
nohup bash ./run_ragtruth_train_test.sh \
> run_full_unsupervised_resume.log 2>&1 & echo $!
```

Resume is not a filename-only skip: every existing graph must match the current
extraction fingerprint, full tokenization, labels, dimensions, and metadata.
Use a new `EXTRACTION_TAG` if any extraction setting or code changed. If
training already created files in `RUN_ROOT`, the runner intentionally refuses
to overwrite them; choose a new `RUN_TAG` before reusing the validated graph
extraction.

## Rebuild graphs from saved attention

After the first completed extraction, choose fresh graph/run tags while
keeping the same attention cache tag:

```bash
ATTENTION_CACHE_TAG=llama31_llama2_ragtruth_all_layers_all_heads_full_context_v1 \
ATTENTION_CACHE_FLOOR=0.01 \
EXTRACTION_TAG=original_rebuild_tau005 \
RUN_TAG=unsupervised_original_rebuild_tau005_seed42 \
ATTENTION_TAU=0.05 \
CUDA_VISIBLE_DEVICES=0 \
nohup bash ./run_ragtruth_train_test.sh > rebuild_from_attention.log 2>&1 & echo $!
```

The extractor validates each attention-cache fingerprint and builds the new
graphs offline. A cache mismatch fails closed instead of silently rerunning or
mixing artifacts. Changing the dataset, observer, tokenizer, full-context
tokenization contract, model forward dtype, cache dtype, or cache floor
requires a new `ATTENTION_CACHE_TAG`. Requesting `ATTENTION_TAU` below the
saved floor fails with an explicit error. Existing hypergraphs created before
this cache feature do not contain the response attention rows, so they cannot
retroactively produce the cache; one new teacher-forcing extraction is
required once.
