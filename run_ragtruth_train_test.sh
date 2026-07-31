#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

printf 'Stage 1/2: extract and validate RAGTruth hypergraphs.\n'
bash "$SCRIPT_DIR/run_ragtruth_extract_validate.sh"

printf 'Stage 2/2: train the label-free detector and evaluate held-out predictions.\n'
bash "$SCRIPT_DIR/run_ragtruth_train_evaluate.sh"
