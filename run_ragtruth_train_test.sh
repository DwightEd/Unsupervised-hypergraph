#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_ROOT="${DATA_ROOT:-/share/home/tm902089733300000/a903202310/lys/data/RAGTruth/dataset}"
MODEL_PATH="${MODEL_PATH:-/share/home/tm902089733300000/a903202310/lys/models/Meta-Llama-3.1-8B-Instruct}"
HG_ROOT="${HG_ROOT:-/share/home/tm902089733300000/a903202310/lys/data/RAGTruth/hypergraphs_llama31_observer_llama2_7b_layer14_full_context}"
RUN_ROOT="${RUN_ROOT:-/share/home/tm902089733300000/a903202310/lys/outputs/unsupervised_hypergraph/llama2_all_tasks_layer14_full_context}"
LOG_ROOT="${LOG_ROOT:-$SCRIPT_DIR/logs}"
METRICS_PATH="${METRICS_PATH:-$RUN_ROOT/evaluation_metrics.json}"
REPORT_PATH="${REPORT_PATH:-$RUN_ROOT/evaluation_report.txt}"

ATTENTION_LAYER="${ATTENTION_LAYER:-14}"
ATTENTION_TAU="${ATTENTION_TAU:-0.05}"
HYPEREDGE_TOP_K="${HYPEREDGE_TOP_K:-16}"
DTYPE="${DTYPE:-auto}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
RUN_POSTHOC_EVAL="${RUN_POSTHOC_EVAL:-1}"

export CUDA_VISIBLE_DEVICES
export TOKENIZERS_PARALLELISM=false

if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$SCRIPT_DIR/.venv/bin/python}"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="${PYTHON_BIN:-python3}"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

if [[ ! -f "$DATA_ROOT/source_info.jsonl" ]]; then
  printf 'Missing RAGTruth source file: %s\n' "$DATA_ROOT/source_info.jsonl" >&2
  exit 1
fi
if [[ ! -f "$DATA_ROOT/response.jsonl" ]]; then
  printf 'Missing RAGTruth response file: %s\n' "$DATA_ROOT/response.jsonl" >&2
  exit 1
fi
if [[ ! -f "$MODEL_PATH/config.json" ]]; then
  printf 'Missing observer model config: %s\n' "$MODEL_PATH/config.json" >&2
  exit 1
fi

mkdir -p "$HG_ROOT/train" "$HG_ROOT/test" "$RUN_ROOT" "$LOG_ROOT"

"$PYTHON_BIN" - <<'PY'
import accelerate
import torch
import torch_geometric
import transformers

print("torch:", torch.__version__)
print("torch-geometric:", torch_geometric.__version__)
print("transformers:", transformers.__version__)
print("accelerate:", accelerate.__version__)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available")
print("gpu:", torch.cuda.get_device_name(0))
PY

printf 'Building train hypergraphs...\n'
"$PYTHON_BIN" -u get_response_attention.py \
  --dataset-dir "$DATA_ROOT" \
  --model-path "$MODEL_PATH" \
  --output-dir "$HG_ROOT/train" \
  --split train \
  --generator-model llama-2-7b-chat \
  --task-type all \
  --attention-layer "$ATTENTION_LAYER" \
  --tau "$ATTENTION_TAU" \
  --top-k "$HYPEREDGE_TOP_K" \
  --device cuda \
  --attn-implementation eager \
  --dtype "$DTYPE" \
  --fail-fast \
  2>&1 | tee "$LOG_ROOT/build_train_hypergraphs.log"

printf 'Building test hypergraphs...\n'
"$PYTHON_BIN" -u get_response_attention.py \
  --dataset-dir "$DATA_ROOT" \
  --model-path "$MODEL_PATH" \
  --output-dir "$HG_ROOT/test" \
  --split test \
  --generator-model llama-2-7b-chat \
  --task-type all \
  --attention-layer "$ATTENTION_LAYER" \
  --tau "$ATTENTION_TAU" \
  --top-k "$HYPEREDGE_TOP_K" \
  --device cuda \
  --attn-implementation eager \
  --dtype "$DTYPE" \
  --fail-fast \
  2>&1 | tee "$LOG_ROOT/build_test_hypergraphs.log"

printf 'Training the detector and scoring the test split...\n'
"$PYTHON_BIN" -u train_unsupervised_hypergraph.py \
  --train-dir "$HG_ROOT/train" \
  --test-dir "$HG_ROOT/test" \
  --output-dir "$RUN_ROOT" \
  --device cuda \
  --epochs 30 \
  --patience 5 \
  --hidden-dim 128 \
  --num-layers 2 \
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

if [[ "$RUN_POSTHOC_EVAL" == "1" ]]; then
  printf 'Evaluating fixed predictions against held-out test labels...\n'
  "$PYTHON_BIN" -u evaluate_unsupervised_predictions.py \
    --graph-dir "$HG_ROOT/test" \
    --predictions "$RUN_ROOT/predictions.jsonl" \
    --output "$METRICS_PATH" \
    --report-output "$REPORT_PATH" \
    2>&1 | tee "$LOG_ROOT/evaluate_unsupervised.log"
fi

printf 'Finished. Predictions: %s\n' "$RUN_ROOT/predictions.jsonl"
if [[ "$RUN_POSTHOC_EVAL" == "1" ]]; then
  printf 'Finished. Metrics JSON: %s\n' "$METRICS_PATH"
  printf 'Finished. AUROC/AUPR report: %s\n' "$REPORT_PATH"
  printf '\n'
  cat "$REPORT_PATH"
fi
