#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
FIT_INPUT_DIR="${FIT_INPUT_DIR:?Set FIT_INPUT_DIR to the fit-reference graph/cache directory}"
CALIBRATION_INPUT_DIR="${CALIBRATION_INPUT_DIR:?Set CALIBRATION_INPUT_DIR to a separate calibration directory}"
TEST_INPUT_DIR="${TEST_INPUT_DIR:?Set TEST_INPUT_DIR to the held-out directory}"
REFERENCE_ASSUMPTION="${REFERENCE_ASSUMPTION:?Set clean-reference or mostly-normal}"

INPUT_KIND="${INPUT_KIND:-graph}"
FEATURE_SCHEMA="${FEATURE_SCHEMA:-graph_depth6_v1}"
DETECTOR="${DETECTOR:-shrinkage-mahalanobis}"
SHRINKAGE="${SHRINKAGE:-0.10}"
CALIBRATION_QUANTILE="${CALIBRATION_QUANTILE:-0.95}"
ATTENTION_TAU="${ATTENTION_TAU:-}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs/feature_audit/$RUN_ID}"

if [[ "$REFERENCE_ASSUMPTION" != "clean-reference" && "$REFERENCE_ASSUMPTION" != "mostly-normal" ]]; then
  echo "REFERENCE_ASSUMPTION must be clean-reference or mostly-normal" >&2
  exit 2
fi
if [[ "$FIT_INPUT_DIR" == "$CALIBRATION_INPUT_DIR" ]]; then
  echo "FIT_INPUT_DIR and CALIBRATION_INPUT_DIR must be separate" >&2
  exit 2
fi
if [[ "$INPUT_KIND" == "cache" ]]; then
  if [[ "$FEATURE_SCHEMA" != "cache_enriched_v1" || -z "$ATTENTION_TAU" ]]; then
    echo "cache mode requires FEATURE_SCHEMA=cache_enriched_v1 and ATTENTION_TAU" >&2
    exit 2
  fi
elif [[ "$INPUT_KIND" != "graph" ]]; then
  echo "INPUT_KIND must be graph or cache" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"

extract_split() {
  local split_name="$1"
  local input_dir="$2"
  local -a command=(
    "$PYTHON_BIN" -m unsupervised_feature_learning extract
    --input-dir "$input_dir"
    --kind "$INPUT_KIND"
    --schema "$FEATURE_SCHEMA"
    --output "$OUTPUT_DIR/$split_name.features.pt"
    --index-output "$OUTPUT_DIR/$split_name.features.index.jsonl"
  )
  if [[ "$INPUT_KIND" == "cache" ]]; then
    command+=(--tau "$ATTENTION_TAU")
  fi
  "${command[@]}"
}

extract_split fit "$FIT_INPUT_DIR"
extract_split calibration "$CALIBRATION_INPUT_DIR"
extract_split test "$TEST_INPUT_DIR"

"$PYTHON_BIN" -m unsupervised_feature_learning inspect \
  --features "$OUTPUT_DIR/fit.features.pt" \
  --output "$OUTPUT_DIR/fit.feature_summary.json"

"$PYTHON_BIN" -m unsupervised_feature_learning fit \
  --features "$OUTPUT_DIR/fit.features.pt" \
  --detector "$DETECTOR" \
  --shrinkage "$SHRINKAGE" \
  --reference-assumption "$REFERENCE_ASSUMPTION" \
  --output "$OUTPUT_DIR/detector.pt"

"$PYTHON_BIN" -m unsupervised_feature_learning calibrate \
  --detector "$OUTPUT_DIR/detector.pt" \
  --features "$OUTPUT_DIR/calibration.features.pt" \
  --quantile "$CALIBRATION_QUANTILE" \
  --output "$OUTPUT_DIR/detector.calibrated.pt"

"$PYTHON_BIN" -m unsupervised_feature_learning score \
  --detector "$OUTPUT_DIR/detector.calibrated.pt" \
  --features "$OUTPUT_DIR/test.features.pt" \
  --index "$OUTPUT_DIR/test.features.index.jsonl" \
  --output "$OUTPUT_DIR/test.scores.jsonl"

printf 'Feature audit complete: %s\n' "$OUTPUT_DIR"
