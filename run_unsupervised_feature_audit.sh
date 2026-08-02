#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
TRAIN_INPUT_DIR="${TRAIN_INPUT_DIR:-}"
FIT_INPUT_DIR="${FIT_INPUT_DIR:-}"
CALIBRATION_INPUT_DIR="${CALIBRATION_INPUT_DIR:-}"
TEST_INPUT_DIR="${TEST_INPUT_DIR:?Set TEST_INPUT_DIR to the held-out directory}"
REFERENCE_ASSUMPTION="${REFERENCE_ASSUMPTION:?Set clean-reference or mostly-normal}"

INPUT_KIND="${INPUT_KIND:-graph}"
FEATURE_SCHEMA="${FEATURE_SCHEMA:-graph_depth6_v1}"
DETECTOR="${DETECTOR:-robust-diagonal}"
SHRINKAGE="${SHRINKAGE:-0.10}"
CALIBRATION_QUANTILE="${CALIBRATION_QUANTILE:-0.95}"
ATTENTION_TAU="${ATTENTION_TAU:-}"
CALIBRATION_FRACTION="${CALIBRATION_FRACTION:-0.20}"
REFERENCE_SPLIT_SEED="${REFERENCE_SPLIT_SEED:-20260802}"
REFERENCE_SPLIT_FILE_MODE="${REFERENCE_SPLIT_FILE_MODE:-hardlink}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs/feature_audit/$RUN_ID}"

if [[ "$REFERENCE_ASSUMPTION" != "clean-reference" && "$REFERENCE_ASSUMPTION" != "mostly-normal" ]]; then
  echo "REFERENCE_ASSUMPTION must be clean-reference or mostly-normal" >&2
  exit 2
fi
if [[ "$DETECTOR" == "shrinkage-mahalanobis" && "$REFERENCE_ASSUMPTION" != "clean-reference" ]]; then
  echo "shrinkage-mahalanobis requires REFERENCE_ASSUMPTION=clean-reference" >&2
  exit 2
fi
resolve_input_dir() {
  (cd "$1" && pwd -P)
}

TEST_INPUT_DIR="$(resolve_input_dir "$TEST_INPUT_DIR")"
AUTO_MATERIALIZE=0
if [[ -n "$TRAIN_INPUT_DIR" ]]; then
  if [[ -n "$FIT_INPUT_DIR" || -n "$CALIBRATION_INPUT_DIR" ]]; then
    echo "Set TRAIN_INPUT_DIR or FIT_INPUT_DIR/CALIBRATION_INPUT_DIR, not both" >&2
    exit 2
  fi
  TRAIN_INPUT_DIR="$(resolve_input_dir "$TRAIN_INPUT_DIR")"
  if [[ "$TRAIN_INPUT_DIR" == "$TEST_INPUT_DIR" ]]; then
    echo "train and test must be distinct resolved directories" >&2
    exit 2
  fi
  AUTO_MATERIALIZE=1
else
  if [[ -z "$FIT_INPUT_DIR" || -z "$CALIBRATION_INPUT_DIR" ]]; then
    echo "Set TRAIN_INPUT_DIR, or set both FIT_INPUT_DIR and CALIBRATION_INPUT_DIR" >&2
    exit 2
  fi
  FIT_INPUT_DIR="$(resolve_input_dir "$FIT_INPUT_DIR")"
  CALIBRATION_INPUT_DIR="$(resolve_input_dir "$CALIBRATION_INPUT_DIR")"
  if [[ "$FIT_INPUT_DIR" == "$CALIBRATION_INPUT_DIR" || \
        "$FIT_INPUT_DIR" == "$TEST_INPUT_DIR" || \
        "$CALIBRATION_INPUT_DIR" == "$TEST_INPUT_DIR" ]]; then
    echo "fit/calibration/test must be distinct resolved directories" >&2
    exit 2
  fi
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

if [[ -e "$OUTPUT_DIR" ]]; then
  echo "Refusing to overwrite existing OUTPUT_DIR: $OUTPUT_DIR" >&2
  exit 2
fi

if [[ "$AUTO_MATERIALIZE" == "1" ]]; then
  mkdir -p "$(dirname "$OUTPUT_DIR")"
  mkdir "$OUTPUT_DIR"
  FIT_INPUT_DIR="$OUTPUT_DIR/reference_fit"
  CALIBRATION_INPUT_DIR="$OUTPUT_DIR/reference_calibration"
  "$PYTHON_BIN" -m unsupervised_feature_learning materialize-reference-splits \
    --source-dir "$TRAIN_INPUT_DIR" \
    --fit-dir "$FIT_INPUT_DIR" \
    --calibration-dir "$CALIBRATION_INPUT_DIR" \
    --kind "$INPUT_KIND" \
    --calibration-fraction "$CALIBRATION_FRACTION" \
    --seed "$REFERENCE_SPLIT_SEED" \
    --file-mode "$REFERENCE_SPLIT_FILE_MODE" \
    --output "$OUTPUT_DIR/reference_split_materialization.json"
fi

SPLIT_REPORT_TMP="$(mktemp "${TMPDIR:-/tmp}/feature_split_integrity.XXXXXX.json")"
cleanup_split_report() {
  rm -f -- "$SPLIT_REPORT_TMP"
}
trap cleanup_split_report EXIT

"$PYTHON_BIN" -m unsupervised_feature_learning check-splits \
  --fit-dir "$FIT_INPUT_DIR" \
  --calibration-dir "$CALIBRATION_INPUT_DIR" \
  --test-dir "$TEST_INPUT_DIR" \
  --kind "$INPUT_KIND" \
  --output "$SPLIT_REPORT_TMP"

if [[ "$AUTO_MATERIALIZE" != "1" ]]; then
  mkdir -p "$(dirname "$OUTPUT_DIR")"
  mkdir "$OUTPUT_DIR"
fi
mv "$SPLIT_REPORT_TMP" "$OUTPUT_DIR/split_integrity.pre_extraction.json"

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

"$PYTHON_BIN" -m unsupervised_feature_learning verify-split-features \
  --split-report "$OUTPUT_DIR/split_integrity.pre_extraction.json" \
  --fit-features "$OUTPUT_DIR/fit.features.pt" \
  --calibration-features "$OUTPUT_DIR/calibration.features.pt" \
  --test-features "$OUTPUT_DIR/test.features.pt" \
  --output "$OUTPUT_DIR/split_integrity.json"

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
