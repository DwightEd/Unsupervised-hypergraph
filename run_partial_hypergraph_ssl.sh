#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
CONFIG_FILE="${CONFIG_FILE:-$PROJECT_ROOT/configs/hypergraph_ssl/partial_pilot.env}"
[[ -f "$CONFIG_FILE" ]] || {
  printf 'Missing config: %s\n' "$CONFIG_FILE" >&2
  exit 2
}
# shellcheck source=configs/hypergraph_ssl/partial_pilot.env
source "$CONFIG_FILE"

if [[ -z "${CACHE_DIR:-}" ]]; then
  PILOT_DIR="${PILOT_DIR:?Set PILOT_DIR or CACHE_DIR}"
  PILOT_DIR="$(cd "$PILOT_DIR" && pwd -P)"
  CACHE_DIR="$PILOT_DIR/frozen_input"
fi
CACHE_DIR="$(cd "$CACHE_DIR" && pwd -P)"
[[ -d "$CACHE_DIR" ]] || {
  printf 'Missing partial attention cache: %s\n' "$CACHE_DIR" >&2
  exit 2
}

RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ -z "${OUTPUT_PARENT:-}" ]]; then
  if [[ -n "${PILOT_DIR:-}" ]]; then
    OUTPUT_PARENT="$PILOT_DIR"
  else
    OUTPUT_PARENT="$PROJECT_ROOT/outputs/hypergraph_ssl"
  fi
fi
mkdir -p "$OUTPUT_PARENT"
OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_PARENT/hypergraph_ssl_$RUN_ID}"
[[ ! -e "$OUTPUT_DIR" ]] || {
  printf 'Refusing to overwrite OUTPUT_DIR: %s\n' "$OUTPUT_DIR" >&2
  exit 2
}
mkdir -p "$OUTPUT_DIR"

PREPARED_DIR="$OUTPUT_DIR/prepared"
CHECKPOINT="$OUTPUT_DIR/encoder.pt"
MIXTURE="$OUTPUT_DIR/mixture.json"
PREDICTIONS="$OUTPUT_DIR/test.predictions.jsonl"
EVALUATION="$OUTPUT_DIR/test.evaluation.json"

printf 'Direct hypergraph SSL pilot\ncache=%s\noutput=%s\n' \
  "$CACHE_DIR" "$OUTPUT_DIR"
printf 'tau=%s seed=%s mp_steps=%s device=%s\n' \
  "$TAU" "$SEED" "$MESSAGE_PASSING_STEPS" "$DEVICE"

prepare_args=(
  --input-dir "$CACHE_DIR"
  --output-dir "$PREPARED_DIR"
  --tau "$TAU"
  --validation-fraction "$VALIDATION_FRACTION"
  --test-fraction "$TEST_FRACTION"
  --seed "$SPLIT_SEED"
)
if [[ -n "$MAX_SAMPLES" ]]; then
  prepare_args+=(--max-samples "$MAX_SAMPLES")
fi
"$PYTHON_BIN" -m hypergraph_ssl prepare "${prepare_args[@]}"

"$PYTHON_BIN" -m hypergraph_ssl train \
  --prepared-dir "$PREPARED_DIR" \
  --output "$CHECKPOINT" \
  --device "$DEVICE" \
  --seed "$SEED" \
  --epochs "$EPOCHS" \
  --patience "$PATIENCE" \
  --batch-size "$BATCH_SIZE" \
  --max-batch-incidences "$MAX_BATCH_INCIDENCES" \
  --learning-rate "$LEARNING_RATE" \
  --weight-decay "$WEIGHT_DECAY" \
  --hidden-dim "$HIDDEN_DIM" \
  --embedding-dim "$EMBEDDING_DIM" \
  --message-passing-steps "$MESSAGE_PASSING_STEPS" \
  --dropout "$DROPOUT" \
  --aggregation-chunk-size "$AGGREGATION_CHUNK_SIZE" \
  --mask-probability "$MASK_PROBABILITY" \
  --consistency-weight "$CONSISTENCY_WEIGHT" \
  --variance-weight "$VARIANCE_WEIGHT" \
  --covariance-weight "$COVARIANCE_WEIGHT" \
  --local-global-weight "$LOCAL_GLOBAL_WEIGHT" \
  --local-global-temperature "$LOCAL_GLOBAL_TEMPERATURE" \
  --variance-queue-size "$VARIANCE_QUEUE_SIZE" \
  --gradient-clip "$GRADIENT_CLIP"

"$PYTHON_BIN" -m hypergraph_ssl fit-mixture \
  --prepared-dir "$PREPARED_DIR" \
  --checkpoint "$CHECKPOINT" \
  --output "$MIXTURE" \
  --device "$DEVICE" \
  --seed "$SEED" \
  --batch-size "$BATCH_SIZE" \
  --max-batch-incidences "$MAX_BATCH_INCIDENCES" \
  --n-init "$GMM_N_INIT" \
  --reg-covar "$GMM_REG_COVAR" \
  --max-fit-tokens "$MAX_FIT_TOKENS"

"$PYTHON_BIN" -m hypergraph_ssl score \
  --prepared-dir "$PREPARED_DIR" \
  --checkpoint "$CHECKPOINT" \
  --mixture "$MIXTURE" \
  --partition test \
  --output "$PREDICTIONS" \
  --device "$DEVICE" \
  --batch-size "$BATCH_SIZE" \
  --max-batch-incidences "$MAX_BATCH_INCIDENCES" \
  --threshold "$CLASSIFICATION_THRESHOLD"

# Labels enter for the first time here, after encoder, mixture, and scores freeze.
"$PYTHON_BIN" -m hypergraph_ssl evaluate \
  --predictions "$PREDICTIONS" \
  --evaluation-labels "$PREPARED_DIR/evaluation_labels.jsonl" \
  --output "$EVALUATION"

"$PYTHON_BIN" - "$EVALUATION" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
def metric(value):
    return "NA" if value is None else f"{value:.4f}"

for level in ("response", "token"):
    metrics = report[level]
    print(
        f"{level}: samples={metrics['samples']} positive={metrics['positive_count']} "
        f"AUROC={metric(metrics['auroc'])} "
        f"AUPR={metric(metrics['average_precision'])} "
        f"F1@0.5={metric(metrics['f1_at_0_5'])}"
    )
PY

printf 'Hypergraph SSL pilot complete: %s\n' "$OUTPUT_DIR"
