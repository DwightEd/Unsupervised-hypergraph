#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

GIT_REV="$(git rev-parse --short=12 HEAD)"
UTC_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
FRESH_RUN_ID="${GIT_REV}_${UTC_STAMP}_p${BASHPID}"

ATTENTION_CACHE_TAG="fresh_attention_${FRESH_RUN_ID}"
EXTRACTION_TAG="fresh_hypergraphs_${FRESH_RUN_ID}"
RUN_TAG="fresh_unsupervised_${FRESH_RUN_ID}_seed42"

unset ATTENTION_CACHE_ROOT HG_ROOT RUN_ROOT LOG_ROOT METRICS_PATH REPORT_PATH
export ATTENTION_CACHE_TAG EXTRACTION_TAG RUN_TAG
export RESUME_EXTRACTION=0

printf 'Fresh run id:       %s\n' "$FRESH_RUN_ID"
printf 'Attention cache:    %s\n' "$ATTENTION_CACHE_TAG"
printf 'Hypergraph tag:     %s\n' "$EXTRACTION_TAG"
printf 'Training/eval tag:  %s\n' "$RUN_TAG"

exec bash "$SCRIPT_DIR/run_ragtruth_train_test.sh"
