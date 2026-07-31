#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -n "$(git status --porcelain --untracked-files=normal)" ]]; then
  printf 'Refusing a dirty or untracked code state:\n' >&2
  git status --short >&2
  printf 'Commit/stash intended files and remove unexpected files first.\n' >&2
  exit 1
fi

GIT_REV="$(git rev-parse --short=12 HEAD)"
EXTRACTION_TAG="${EXTRACTION_TAG:-original_all_layers_all_heads_full_context_v1_${GIT_REV}}"
RUN_TAG="${RUN_TAG:-llama2_all_tasks_unsupervised_${EXTRACTION_TAG}_seed42}"
HG_ROOT="${HG_ROOT:-/share/home/tm902089733300000/a903202310/lys/data/RAGTruth/hypergraphs/${EXTRACTION_TAG}}"
RUN_ROOT="${RUN_ROOT:-/share/home/tm902089733300000/a903202310/lys/outputs/unsupervised_hypergraph/${RUN_TAG}}"
LOG_ROOT="${LOG_ROOT:-$SCRIPT_DIR/logs/$RUN_TAG}"
METRICS_PATH="${METRICS_PATH:-$RUN_ROOT/evaluation_metrics.json}"
REPORT_PATH="${REPORT_PATH:-$RUN_ROOT/evaluation_report.txt}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"
MAX_BATCH_INCIDENCES="${MAX_BATCH_INCIDENCES:-1000000}"
export CUDA_VISIBLE_DEVICES

if ! [[ "$TRAIN_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  printf 'TRAIN_BATCH_SIZE must be a positive integer, got %s\n' \
    "$TRAIN_BATCH_SIZE" >&2
  exit 1
fi
if ! [[ "$MAX_BATCH_INCIDENCES" =~ ^[1-9][0-9]*$ ]]; then
  printf 'MAX_BATCH_INCIDENCES must be a positive integer, got %s\n' \
    "$MAX_BATCH_INCIDENCES" >&2
  exit 1
fi

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN=python
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN=python3
  else
    printf 'No Python interpreter was found in PATH.\n' >&2
    exit 1
  fi
fi

for required_file in \
  "$HG_ROOT/train/manifest.json" \
  "$HG_ROOT/train/validation_report.json" \
  "$HG_ROOT/test/manifest.json" \
  "$HG_ROOT/test/validation_report.json"; do
  if [[ ! -f "$required_file" ]]; then
    printf 'Missing validated graph artifact: %s\n' "$required_file" >&2
    printf 'Run run_ragtruth_extract_validate.sh first.\n' >&2
    exit 1
  fi
done

if [[ -d "$RUN_ROOT" ]] && find "$RUN_ROOT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
  printf 'Fresh training refused: run directory is not empty: %s\n' "$RUN_ROOT" >&2
  printf 'Choose a new RUN_ROOT or RUN_TAG so results cannot mix with an old run.\n' >&2
  exit 1
fi

mkdir -p "$RUN_ROOT" "$LOG_ROOT"

printf 'Resolved project: %s\n' "$SCRIPT_DIR"
printf 'Git commit:       %s\n' "$(git rev-parse HEAD)"
printf 'Validated graphs: %s\n' "$HG_ROOT"
printf 'Run outputs:      %s\n' "$RUN_ROOT"
printf 'Graph batch size: %s (incidence cap: %s)\n' \
  "$TRAIN_BATCH_SIZE" "$MAX_BATCH_INCIDENCES"

"$PYTHON_BIN" - <<'PY'
import sys
import torch
from train_unsupervised_hypergraph import build_original_hypercharm

print("python:", sys.executable)
print("torch:", torch.__version__)
model = build_original_hypercharm(
    node_dim=4,
    hyperedge_dim=3,
    hidden_dim=8,
    num_layers=1,
    dropout=0.0,
    residual_mp=True,
)
print("hypercharm:", f"{type(model).__module__}.{type(model).__name__}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available")
print("gpu:", torch.cuda.get_device_name(0))
PY

printf 'Training the label-free detector and scoring the held-out test split ...\n'
"$PYTHON_BIN" -u train_unsupervised_hypergraph.py \
  --train-dir "$HG_ROOT/train" \
  --test-dir "$HG_ROOT/test" \
  --output-dir "$RUN_ROOT" \
  --device cuda \
  --seed 42 \
  --epochs 30 \
  --patience 5 \
  --hidden-dim 128 \
  --num-layers 2 \
  --batch-size "$TRAIN_BATCH_SIZE" \
  --max-batch-incidences "$MAX_BATCH_INCIDENCES" \
  --contamination 0.10 \
  --corruption-ratio 0.15 \
  --feature-noise-scale 0.10 \
  --incidence-swap-ratio 0.25 \
  --core-loss-weight 1.0 \
  --ranking-loss-weight 1.0 \
  --consistency-loss-weight 0.1 \
  --variance-loss-weight 0.1 \
  --node-quantile 0.99 \
  --response-quantile 0.95 \
  --response-mode topk_mean \
  --min-segment-length 1 \
  2>&1 | tee "$LOG_ROOT/train_unsupervised.log"

printf 'Computing AUROC/AUPR from the fixed predictions ...\n'
"$PYTHON_BIN" -u evaluate_unsupervised_predictions.py \
  --graph-dir "$HG_ROOT/test" \
  --predictions "$RUN_ROOT/predictions.jsonl" \
  --output "$METRICS_PATH" \
  --report-output "$REPORT_PATH" \
  2>&1 | tee "$LOG_ROOT/evaluate_unsupervised.log"

printf 'Predictions:       %s\n' "$RUN_ROOT/predictions.jsonl"
printf 'Metrics JSON:      %s\n' "$METRICS_PATH"
printf 'AUROC/AUPR report: %s\n\n' "$REPORT_PATH"
cat "$REPORT_PATH"
