#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
CONFIG_FILE="${CONFIG_FILE:-$PROJECT_ROOT/configs/attribute_graph/pilot.env}"
[[ -f "$CONFIG_FILE" ]] || {
  printf 'Missing config: %s\n' "$CONFIG_FILE" >&2
  exit 2
}
# shellcheck source=configs/attribute_graph/pilot.env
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
    OUTPUT_PARENT="$PROJECT_ROOT/outputs/attribute_graph"
  fi
fi
mkdir -p "$OUTPUT_PARENT"
OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_PARENT/attribute_graph_$RUN_ID}"
[[ ! -e "$OUTPUT_DIR" ]] || {
  printf 'Refusing to overwrite OUTPUT_DIR: %s\n' "$OUTPUT_DIR" >&2
  exit 2
}
mkdir -p "$OUTPUT_DIR"

PREPARED_DIR="$OUTPUT_DIR/prepared"
MODEL="$OUTPUT_DIR/node_mixtures.json"

printf 'Attributed-graph node pilot\ncache=%s\noutput=%s\n' \
  "$CACHE_DIR" "$OUTPUT_DIR"
printf 'tau=%s seed=%s fit=free-proportion-diagonal-GMM-EM\n' \
  "$TAU" "$SEED"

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
"$PYTHON_BIN" -m attribute_graph prepare "${prepare_args[@]}"

"$PYTHON_BIN" -m attribute_graph fit \
  --prepared-dir "$PREPARED_DIR" \
  --output "$MODEL" \
  --seed "$SEED" \
  --n-init "$GMM_N_INIT" \
  --reg-covar "$GMM_REG_COVAR" \
  --response-temperature "$RESPONSE_TEMPERATURE"

for variant in attention_only attribute_graph; do
  predictions="$OUTPUT_DIR/${variant}.test.predictions.jsonl"
  evaluation="$OUTPUT_DIR/${variant}.test.evaluation.json"
  "$PYTHON_BIN" -m attribute_graph score \
    --prepared-dir "$PREPARED_DIR" \
    --model "$MODEL" \
    --variant "$variant" \
    --partition test \
    --output "$predictions"

  # Correctness/span labels enter only after both mixtures and scores are frozen.
  "$PYTHON_BIN" -m attribute_graph evaluate \
    --predictions "$predictions" \
    --evaluation-labels "$PREPARED_DIR/evaluation_labels.jsonl" \
    --output "$evaluation"
done

"$PYTHON_BIN" - "$OUTPUT_DIR" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])

def metric(value):
    return "NA" if value is None else f"{value:.4f}"

for variant in ("attention_only", "attribute_graph"):
    report = json.loads(
        (root / f"{variant}.test.evaluation.json").read_text(encoding="utf-8")
    )
    response = report["response"]
    token = report["token"]
    print(
        f"{variant}: response AUROC={metric(response['auroc'])} "
        f"AUPR={metric(response['average_precision'])}; "
        f"token AUROC={metric(token['auroc'])} "
        f"AUPR={metric(token['average_precision'])}"
    )
PY

printf 'Attributed-graph pilot complete: %s\n' "$OUTPUT_DIR"
