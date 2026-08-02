#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
ATTENTION_CACHE_DIR="${ATTENTION_CACHE_DIR:?Set ATTENTION_CACHE_DIR to an in-progress train cache directory}"
ATTENTION_TAU="${ATTENTION_TAU:-}"
TOP_N="${TOP_N:-20}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)_p${BASHPID}}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/outputs/feature_audit/partial_cache_pilot_$RUN_ID}"

fail() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 2
}

resolve_input_dir() {
  (cd "$1" && pwd -P)
}

ATTENTION_CACHE_DIR="$(resolve_input_dir "$ATTENTION_CACHE_DIR")"
MANIFEST_PATH="$ATTENTION_CACHE_DIR/manifest.json"
[[ -f "$MANIFEST_PATH" ]] || fail "missing cache manifest: $MANIFEST_PATH"
[[ ! -e "$OUTPUT_DIR" ]] || fail "refusing to overwrite OUTPUT_DIR: $OUTPUT_DIR"

read -r CACHE_FLOOR SOURCE_STATE < <(
  "$PYTHON_BIN" - "$MANIFEST_PATH" <<'PY'
import json
import math
import sys
from pathlib import Path

path = Path(sys.argv[1])
manifest = json.loads(path.read_text(encoding="utf-8"))
spec = manifest.get("attention_cache_spec")
if not isinstance(spec, dict) or "attention_floor" not in spec:
    raise RuntimeError("manifest has no valid attention_cache_spec.attention_floor")
floor = float(spec["attention_floor"])
if not math.isfinite(floor) or not 0.0 <= floor <= 1.0:
    raise RuntimeError("manifest attention floor must lie in [0, 1]")
state = str(manifest.get("state", "missing"))
print(f"{floor:.17g} {state}")
PY
)

ATTENTION_TAU="${ATTENTION_TAU:-$CACHE_FLOOR}"
"$PYTHON_BIN" - "$CACHE_FLOOR" "$ATTENTION_TAU" <<'PY'
import math
import sys

floor = float(sys.argv[1])
tau = float(sys.argv[2])
if not math.isfinite(tau) or not 0.0 <= tau <= 1.0:
    raise ValueError("ATTENTION_TAU must lie in [0, 1]")
if tau < floor:
    raise ValueError(f"ATTENTION_TAU={tau} is below cache floor={floor}")
PY

mkdir -p "$OUTPUT_DIR"
SNAPSHOT_DIR="$OUTPUT_DIR/frozen_input"
mkdir "$SNAPSHOT_DIR"

printf 'Partial-cache pilot (exploratory only)\n'
printf 'source=%s\nstate=%s\nfloor=%s\ntau=%s\n' \
  "$ATTENTION_CACHE_DIR" "$SOURCE_STATE" "$CACHE_FLOOR" "$ATTENTION_TAU"

# The builder publishes cache tensors with an atomic rename. Taking a sorted
# hard-link snapshot therefore freezes only files that were fully visible at
# this instant, while the original extraction may continue creating new files.
"$PYTHON_BIN" - "$ATTENTION_CACHE_DIR" "$SNAPSHOT_DIR" "$MANIFEST_PATH" <<'PY'
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

source = Path(sys.argv[1]).resolve()
destination = Path(sys.argv[2]).resolve()
manifest_path = Path(sys.argv[3]).resolve()
files = sorted(source.glob("*.pt"), key=lambda path: path.name)
if not files:
    raise RuntimeError(f"no completed .pt cache files found under {source}")

for source_path in files:
    os.link(source_path, destination / source_path.name)

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
metadata = {
    "artifact_type": "incomplete_attention_cache_pilot_snapshot_v1",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "source_directory": str(source),
    "source_manifest_state": manifest.get("state"),
    "source_reported_saved": manifest.get("saved"),
    "source_reported_reused": manifest.get("reused"),
    "attention_cache_fingerprint": manifest.get("attention_cache_fingerprint"),
    "attention_cache_spec": manifest.get("attention_cache_spec"),
    "snapshot_files": len(files),
    "file_names": [path.name for path in files],
    "file_mode": "hardlink",
    "label_use": "evaluation_only_after_feature_extraction",
    "warning": (
        "Exploratory snapshot from a cache whose formal inventory may be "
        "incomplete. Do not report it as a completed-dataset result."
    ),
}
(destination.parent / "snapshot_metadata.json").write_text(
    json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
    + "\n",
    encoding="utf-8",
)
print(f"Frozen {len(files)} completed cache files")
PY

FEATURES_PATH="$OUTPUT_DIR/partial.features.pt"
INDEX_PATH="$OUTPUT_DIR/partial.features.index.jsonl"
COMPARISON_PATH="$OUTPUT_DIR/partial.feature_comparison.json"

"$PYTHON_BIN" -m unsupervised_feature_learning extract \
  --input-dir "$SNAPSHOT_DIR" \
  --kind cache \
  --schema cache_enriched_v1 \
  --tau "$ATTENTION_TAU" \
  --output "$FEATURES_PATH" \
  --index-output "$INDEX_PATH" \
  --allow-legacy-artifacts

# Labels are joined only after the fixed feature artifact has been written.
"$PYTHON_BIN" -m unsupervised_feature_learning compare \
  --features "$FEATURES_PATH" \
  --index "$INDEX_PATH" \
  --input-dir "$SNAPSHOT_DIR" \
  --label-semantics hallucination \
  --output "$COMPARISON_PATH"

"$PYTHON_BIN" - "$COMPARISON_PATH" "$OUTPUT_DIR" "$TOP_N" <<'PY'
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

comparison_path = Path(sys.argv[1])
output_dir = Path(sys.argv[2])
top_n = int(sys.argv[3])
if top_n <= 0:
    raise ValueError("TOP_N must be positive")
report = json.loads(comparison_path.read_text(encoding="utf-8"))


def separation(row: dict[str, object]) -> float:
    auc = float(row["auc_higher_values_predict_label_one"])
    return max(auc, 1.0 - auc)


def direction(row: dict[str, object]) -> str:
    auc = float(row["auc_higher_values_predict_label_one"])
    if auc > 0.5:
        return "higher_in_hallucinated"
    if auc < 0.5:
        return "lower_in_hallucinated"
    return "neutral"


ranked = sorted(report["features"], key=separation, reverse=True)
nonboundary = [
    row for row in ranked if not str(row["name"]).startswith("boundary.")
]
columns = (
    "rank",
    "feature",
    "direction",
    "separability_auc",
    "auc_higher_predicts_hallucinated",
    "correct_mean",
    "hallucinated_mean",
    "hallucinated_minus_correct",
    "standardized_mean_difference",
)


def write_ranking(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        for rank, row in enumerate(rows, 1):
            writer.writerow(
                (
                    rank,
                    row["name"],
                    direction(row),
                    separation(row),
                    row["auc_higher_values_predict_label_one"],
                    row["label_zero_mean"],
                    row["label_one_mean"],
                    row["mean_difference_label_one_minus_zero"],
                    row["standardized_mean_difference"],
                )
            )


write_ranking(output_dir / "ranked_features.tsv", ranked)
write_ranking(output_dir / "ranked_nonboundary_features.tsv", nonboundary)
print(
    f"correct={report['negative_count']} "
    f"hallucinated={report['positive_count']}"
)
print(f"Top {min(top_n, len(nonboundary))} non-boundary attributes:")
for rank, row in enumerate(nonboundary[:top_n], 1):
    print(
        f"{rank:2d}. {row['name']} "
        f"separability_auc={separation(row):.4f} {direction(row)}"
    )
PY

printf 'Partial-cache pilot complete: %s\n' "$OUTPUT_DIR"
