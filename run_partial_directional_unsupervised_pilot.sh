#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
PILOT_DIR="${PILOT_DIR:?Set PILOT_DIR to a completed partial-cache feature pilot}"
REFERENCE_SPLIT_SEED="${REFERENCE_SPLIT_SEED:-20260803}"
CALIBRATION_FRACTION="${CALIBRATION_FRACTION:-0.20}"
TEST_FRACTION="${TEST_FRACTION:-0.20}"
CALIBRATION_QUANTILE="${CALIBRATION_QUANTILE:-0.95}"
SPLIT_FILE_MODE="${SPLIT_FILE_MODE:-hardlink}"
LABEL_SEMANTICS="${LABEL_SEMANTICS:-hallucination}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"

PILOT_DIR="$(cd "$PILOT_DIR" && pwd -P)"
SNAPSHOT_DIR="$PILOT_DIR/frozen_input"
PARTIAL_FEATURES="$PILOT_DIR/partial.features.pt"
OUTPUT_DIR="${OUTPUT_DIR:-$PILOT_DIR/directional_unsupervised_$RUN_ID}"

[[ -d "$SNAPSHOT_DIR" ]] || {
  printf 'Missing frozen partial-cache snapshot: %s\n' "$SNAPSHOT_DIR" >&2
  exit 2
}
[[ -f "$PARTIAL_FEATURES" ]] || {
  printf 'Missing partial feature artifact: %s\n' "$PARTIAL_FEATURES" >&2
  exit 2
}
[[ ! -e "$OUTPUT_DIR" ]] || {
  printf 'Refusing to overwrite OUTPUT_DIR: %s\n' "$OUTPUT_DIR" >&2
  exit 2
}

read -r FEATURE_SCHEMA ATTENTION_TAU < <(
  "$PYTHON_BIN" - "$PARTIAL_FEATURES" <<'PY'
from pathlib import Path
import sys

from unsupervised_feature_learning.artifacts import load_feature_artifact

artifact = load_feature_artifact(Path(sys.argv[1]))
print(artifact["schema_id"], artifact["config"].get("tau", "missing"))
PY
)
[[ "$FEATURE_SCHEMA" == "cache_enriched_v1" ]] || {
  printf 'Partial pilot must use cache_enriched_v1, got %s\n' "$FEATURE_SCHEMA" >&2
  exit 2
}
[[ "$ATTENTION_TAU" != "missing" ]] || {
  printf 'Partial pilot feature artifact has no attention tau\n' >&2
  exit 2
}

FIT_DIR="$OUTPUT_DIR/reference_fit"
CALIBRATION_DIR="$OUTPUT_DIR/reference_calibration"
TEST_DIR="$OUTPUT_DIR/held_out_test"

printf 'Exploratory directional detector (partial cache only)\n'
printf 'pilot=%s\ntau=%s\noutput=%s\n' \
  "$PILOT_DIR" "$ATTENTION_TAU" "$OUTPUT_DIR"

"$PYTHON_BIN" -m unsupervised_feature_learning materialize-exploratory-splits \
  --source-dir "$SNAPSHOT_DIR" \
  --fit-dir "$FIT_DIR" \
  --calibration-dir "$CALIBRATION_DIR" \
  --test-dir "$TEST_DIR" \
  --calibration-fraction "$CALIBRATION_FRACTION" \
  --test-fraction "$TEST_FRACTION" \
  --seed "$REFERENCE_SPLIT_SEED" \
  --file-mode "$SPLIT_FILE_MODE" \
  --output "$OUTPUT_DIR/exploratory_split.json"

"$PYTHON_BIN" -m unsupervised_feature_learning check-splits \
  --fit-dir "$FIT_DIR" \
  --calibration-dir "$CALIBRATION_DIR" \
  --test-dir "$TEST_DIR" \
  --kind cache \
  --allow-legacy-artifacts \
  --output "$OUTPUT_DIR/split_integrity.pre_extraction.json"

extract_split() {
  local split_name="$1"
  local input_dir="$2"
  "$PYTHON_BIN" -m unsupervised_feature_learning extract \
    --input-dir "$input_dir" \
    --kind cache \
    --schema cache_enriched_v1 \
    --tau "$ATTENTION_TAU" \
    --allow-legacy-artifacts \
    --output "$OUTPUT_DIR/$split_name.features.pt" \
    --index-output "$OUTPUT_DIR/$split_name.features.index.jsonl"
}

extract_split fit "$FIT_DIR"
extract_split calibration "$CALIBRATION_DIR"
extract_split test "$TEST_DIR"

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
  --detector directional-robust-ensemble \
  --directional-recipe ragtruth-attention-pattern-v1 \
  --reference-assumption mostly-normal \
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

"$PYTHON_BIN" -m unsupervised_feature_learning compare-scores \
  --scores "$OUTPUT_DIR/test.scores.jsonl" \
  --features "$OUTPUT_DIR/test.features.pt" \
  --index "$OUTPUT_DIR/test.features.index.jsonl" \
  --input-dir "$TEST_DIR" \
  --label-semantics "$LABEL_SEMANTICS" \
  --output "$OUTPUT_DIR/test.score_comparison.json"

"$PYTHON_BIN" - "$OUTPUT_DIR/test.score_comparison.json" <<'PY'
from pathlib import Path
import json
import sys

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
overall = report["overall"]
print(
    f"test correct={report['negative_count']} "
    f"hallucinated={report['positive_count']}"
)
print(
    f"overall AUROC={overall['auroc']:.4f} "
    f"AUPR={overall['average_precision']:.4f}"
)
for name, metrics in report["components"].items():
    print(
        f"component {name}: AUROC={metrics['auroc']:.4f} "
        f"AUPR={metrics['average_precision']:.4f}"
    )
PY

printf 'Exploratory directional pilot complete: %s\n' "$OUTPUT_DIR"
