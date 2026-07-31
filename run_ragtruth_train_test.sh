#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -n "$(git status --porcelain --untracked-files=normal)" ]]; then
  printf 'Refusing a dirty or untracked code state:\n' >&2
  git status --short >&2
  printf 'Commit/stash intended files and remove unexpected files first.\n' >&2
  exit 1
fi

DATA_ROOT="${DATA_ROOT:-/share/home/tm902089733300000/a903202310/lys/data/RAGTruth/dataset}"
MODEL_PATH="${MODEL_PATH:-/share/home/tm902089733300000/a903202310/lys/models/Meta-Llama-3.1-8B-Instruct}"
GIT_REV="$(git rev-parse --short=12 HEAD)"
EXTRACTION_TAG="${EXTRACTION_TAG:-original_all_layers_all_heads_full_context_v1_${GIT_REV}}"
RUN_TAG="${RUN_TAG:-llama2_all_tasks_unsupervised_${EXTRACTION_TAG}_seed42}"
ATTENTION_CACHE_TAG="${ATTENTION_CACHE_TAG:-llama31_llama2_ragtruth_all_layers_all_heads_full_context_v1}"
ATTENTION_CACHE_ROOT="${ATTENTION_CACHE_ROOT:-$SCRIPT_DIR/outputs/attention_cache/$ATTENTION_CACHE_TAG}"
HG_ROOT="${HG_ROOT:-/share/home/tm902089733300000/a903202310/lys/data/RAGTruth/hypergraphs/${EXTRACTION_TAG}}"
RUN_ROOT="${RUN_ROOT:-/share/home/tm902089733300000/a903202310/lys/outputs/unsupervised_hypergraph/${RUN_TAG}}"
LOG_ROOT="${LOG_ROOT:-$SCRIPT_DIR/logs/$RUN_TAG}"
METRICS_PATH="${METRICS_PATH:-$RUN_ROOT/evaluation_metrics.json}"
REPORT_PATH="${REPORT_PATH:-$RUN_ROOT/evaluation_report.txt}"

ATTENTION_TAU="${ATTENTION_TAU:-0.01}"
DTYPE="${DTYPE:-auto}"
ATTENTION_CACHE_DTYPE="${ATTENTION_CACHE_DTYPE:-float16}"
ATTENTION_CACHE_FLOOR="${ATTENTION_CACHE_FLOOR:-0.01}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
RESUME_EXTRACTION="${RESUME_EXTRACTION:-0}"

export CUDA_VISIBLE_DEVICES
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN=python
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN=python3
  else
    printf 'No Python interpreter was found in PATH.\n' >&2
    exit 1
  fi
fi

for required_file in \
  "$DATA_ROOT/source_info.jsonl" \
  "$DATA_ROOT/response.jsonl" \
  "$MODEL_PATH/config.json"; do
  if [[ ! -f "$required_file" ]]; then
    printf 'Missing required input: %s\n' "$required_file" >&2
    exit 1
  fi
done

if [[ "$RESUME_EXTRACTION" != "0" && "$RESUME_EXTRACTION" != "1" ]]; then
  printf 'RESUME_EXTRACTION must be 0 or 1, got %s\n' "$RESUME_EXTRACTION" >&2
  exit 1
fi

if [[ "$RESUME_EXTRACTION" == "0" ]]; then
  for split_dir in "$HG_ROOT/train" "$HG_ROOT/test"; do
    if [[ -d "$split_dir" ]] && find "$split_dir" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
      printf 'Fresh extraction refused: directory is not empty: %s\n' "$split_dir" >&2
      printf 'Choose a new EXTRACTION_TAG. Do not reuse the old 450-file cache.\n' >&2
      exit 1
    fi
  done
fi

if [[ -d "$RUN_ROOT" ]] && find "$RUN_ROOT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
  printf 'Fresh training refused: run directory is not empty: %s\n' "$RUN_ROOT" >&2
  printf 'Choose a new RUN_TAG so metrics cannot be confused with an old run.\n' >&2
  exit 1
fi

mkdir -p \
  "$ATTENTION_CACHE_ROOT/train" \
  "$ATTENTION_CACHE_ROOT/test" \
  "$HG_ROOT/train" \
  "$HG_ROOT/test" \
  "$RUN_ROOT" \
  "$LOG_ROOT"

printf 'Resolved project: %s\n' "$SCRIPT_DIR"
printf 'Git commit:       %s\n' "$(git rev-parse HEAD)"
printf 'Dataset:          %s\n' "$DATA_ROOT"
printf 'Observer model:   %s\n' "$MODEL_PATH"
printf 'Attention cache:  %s\n' "$ATTENTION_CACHE_ROOT"
printf 'Hypergraphs:      %s\n' "$HG_ROOT"
printf 'Run outputs:      %s\n' "$RUN_ROOT"
printf 'Extraction mode:  all layers, all heads, full context, no truncation\n'

"$PYTHON_BIN" - <<'PY'
import accelerate
import sys
import torch
import transformers
from train_unsupervised_hypergraph import build_original_hypercharm

print("python:", sys.executable)
print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("accelerate:", accelerate.__version__)
model = build_original_hypercharm(
    node_dim=4,
    hyperedge_dim=3,
    hidden_dim=8,
    num_layers=1,
    dropout=0.0,
    residual_mp=True,
)
print("hypercharm:", f"{type(model).__module__}.{type(model).__name__}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available")
print("gpu:", torch.cuda.get_device_name(0))
PY

resume_args=()
if [[ "$RESUME_EXTRACTION" == "1" ]]; then
  resume_args+=(--resume-existing)
fi

build_and_validate_split() {
  local split="$1"
  local graph_dir="$HG_ROOT/$split"

  printf 'Extracting %s hypergraphs into %s ...\n' "$split" "$graph_dir"
  "$PYTHON_BIN" -u get_response_attention.py \
    --dataset-dir "$DATA_ROOT" \
    --model-path "$MODEL_PATH" \
    --output-dir "$graph_dir" \
    --attention-cache-dir "$ATTENTION_CACHE_ROOT/$split" \
    --attention-cache-dtype "$ATTENTION_CACHE_DTYPE" \
    --attention-cache-floor "$ATTENTION_CACHE_FLOOR" \
    --split "$split" \
    --generator-model llama-2-7b-chat \
    --task-type all \
    --tau "$ATTENTION_TAU" \
    --device cuda \
    --attn-implementation eager \
    --dtype "$DTYPE" \
    "${resume_args[@]}" \
    2>&1 | tee "$LOG_ROOT/extract_${split}.log"

  printf 'Fail-closed validation of %s hypergraphs ...\n' "$split"
  "$PYTHON_BIN" -u validate_ragtruth_hypergraphs.py \
    --dataset-dir "$DATA_ROOT" \
    --model-path "$MODEL_PATH" \
    --graph-dir "$graph_dir" \
    --split "$split" \
    --generator-model llama-2-7b-chat \
    --task-type all \
    2>&1 | tee "$LOG_ROOT/validate_${split}.log"
}

build_and_validate_split train
build_and_validate_split test

printf 'Training the label-free detector and scoring the held-out test split ...\n'
"$PYTHON_BIN" -u train_unsupervised_hypergraph.py \
  --train-dir "$HG_ROOT/train" \
  --test-dir "$HG_ROOT/test" \
  --output-dir "$RUN_ROOT" \
  --device cuda \
  --seed 42 \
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

printf 'Computing AUROC/AUPR from the fixed predictions ...\n'
"$PYTHON_BIN" -u evaluate_unsupervised_predictions.py \
  --graph-dir "$HG_ROOT/test" \
  --predictions "$RUN_ROOT/predictions.jsonl" \
  --output "$METRICS_PATH" \
  --report-output "$REPORT_PATH" \
  2>&1 | tee "$LOG_ROOT/evaluate_unsupervised.log"

printf 'Complete hypergraph validation: %s\n' "$HG_ROOT/train/validation_report.json"
printf 'Complete hypergraph validation: %s\n' "$HG_ROOT/test/validation_report.json"
printf 'Predictions:                   %s\n' "$RUN_ROOT/predictions.jsonl"
printf 'Metrics JSON:                  %s\n' "$METRICS_PATH"
printf 'AUROC/AUPR report:             %s\n\n' "$REPORT_PATH"
cat "$REPORT_PATH"
