#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_ROOT="${DATA_ROOT:-/share/home/tm902089733300000/a903202310/lys/data/RAGTruth/dataset}"
MODEL_PATH="${MODEL_PATH:-/share/home/tm902089733300000/a903202310/lys/models/Meta-Llama-3.1-8B-Instruct}"
HG_ROOT="${HG_ROOT:-/share/home/tm902089733300000/a903202310/lys/data/RAGTruth/hypergraphs_llama31_observer_llama2_7b_layer14}"
RUN_ROOT="${RUN_ROOT:-/share/home/tm902089733300000/a903202310/lys/outputs/unsupervised_hypergraph/llama2_all_tasks_layer14}"
LOG_ROOT="${LOG_ROOT:-$SCRIPT_DIR/logs}"

ATTENTION_LAYER="${ATTENTION_LAYER:-14}"
MAX_LENGTH="${MAX_LENGTH:-1024}"
ATTENTION_TAU="${ATTENTION_TAU:-0.05}"
HYPEREDGE_TOP_K="${HYPEREDGE_TOP_K:-16}"
DTYPE="${DTYPE:-auto}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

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
import transformers

print("torch:", torch.__version__)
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
  --max-length "$MAX_LENGTH" \
  --tau "$ATTENTION_TAU" \
  --top-k "$HYPEREDGE_TOP_K" \
  --device cuda \
  --attn-implementation eager \
  --dtype "$DTYPE" \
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
  --max-length "$MAX_LENGTH" \
  --tau "$ATTENTION_TAU" \
  --top-k "$HYPEREDGE_TOP_K" \
  --device cuda \
  --attn-implementation eager \
  --dtype "$DTYPE" \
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
  --node-mask-ratio 0.15 \
  --hyperedge-mask-ratio 0.15 \
  --node-loss-weight 1.0 \
  --hyperedge-loss-weight 0.5 \
  --incidence-loss-weight 1.0 \
  --contrastive-loss-weight 0.2 \
  --response-mode max \
  --min-segment-length 1 \
  2>&1 | tee "$LOG_ROOT/train_unsupervised.log"

printf 'Evaluating fixed predictions against held-out test labels...\n'
"$PYTHON_BIN" -u evaluate_unsupervised_predictions.py \
  --graph-dir "$HG_ROOT/test" \
  --predictions "$RUN_ROOT/predictions.jsonl" \
  --output "$RUN_ROOT/evaluation_metrics.json" \
  2>&1 | tee "$LOG_ROOT/evaluate_unsupervised.log"

printf 'Finished. Predictions: %s\n' "$RUN_ROOT/predictions.jsonl"
printf 'Finished. Metrics: %s\n' "$RUN_ROOT/evaluation_metrics.json"
