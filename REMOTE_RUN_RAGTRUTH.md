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

## Run

```bash
cd /share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph
git pull --ff-only origin main
PYTHON_BIN="$(command -v python)" CUDA_VISIBLE_DEVICES=0 \
  nohup bash ./run_ragtruth_train_test.sh > run_full_unsupervised.log 2>&1 & echo $!
```

Follow the single log:

```bash
tail -f /share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph/run_full_unsupervised.log
```

## What the script guarantees

The default `EXTRACTION_TAG` contains the checked-out Git commit. Therefore a
new code revision has a new output directory. A non-empty train/test graph
directory aborts the default run; old caches are never silently skipped.

For every official `quality == "good"` response matching the requested split,
generator, and task, the extractor:

1. renders the original system/user chat prompt;
2. appends the complete response;
3. tokenizes the complete text without `truncation` or `max_length`;
4. runs Meta-Llama-3.1 with eager attention;
5. consumes every decoder layer and every attention head;
6. applies the original per-head `attention > tau` hyperedge rule with no
   cross-head averaging, no top-k, and no fallback;
7. saves one compact graph atomically.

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
commit. The defaults shown above are absolute; explicit environment overrides
are printed as supplied. With the default output variables, the final files
are:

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
reporting metrics, it loads `model.pt`, reconstructs the unchanged original
HyperCHARM path, and reproduces every saved test score within fixed numerical
tolerances. AUROC/AUPR and thresholded metrics are computed from those replayed
scores; serialized prediction scores are consistency diagnostics only.

These AUROC/AUPR values are additional ranking metrics over RAGTruth's released
human span labels. They are not presented as directly comparable to the
official repository's case-level precision/recall/F1 baseline.

## Resume only an interrupted extraction

The default is a fresh extraction. The following command is valid only when
the interruption happened during train/test graph extraction and `RUN_ROOT`
still contains no training output:

```bash
RESUME_EXTRACTION=1 CUDA_VISIBLE_DEVICES=0 nohup bash ./run_ragtruth_train_test.sh > run_full_unsupervised_resume.log 2>&1 & echo $!
```

Resume is not a filename-only skip: every existing graph must match the current
extraction fingerprint, full tokenization, labels, dimensions, and metadata.
Use a new `EXTRACTION_TAG` if any extraction setting or code changed. If
training already created files in `RUN_ROOT`, the runner intentionally refuses
to overwrite them; choose a new `RUN_TAG` before reusing the validated graph
extraction.
