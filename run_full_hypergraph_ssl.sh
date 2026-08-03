#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
CONFIG_FILE="${CONFIG_FILE:-$PROJECT_ROOT/configs/hypergraph_ssl/full_experiment.env}"
[[ -f "$CONFIG_FILE" ]] || {
  printf 'Missing config: %s\n' "$CONFIG_FILE" >&2
  exit 2
}
# shellcheck source=configs/hypergraph_ssl/full_experiment.env
source "$CONFIG_FILE"

if [[ -z "${CACHE_DIR:-}" ]]; then
  PILOT_DIR="${PILOT_DIR:?Set PILOT_DIR or CACHE_DIR}"
  PILOT_DIR="$(cd "$PILOT_DIR" && pwd -P)"
  CACHE_DIR="$PILOT_DIR/frozen_input"
fi
CACHE_DIR="$(cd "$CACHE_DIR" && pwd -P)"
[[ -d "$CACHE_DIR" ]] || {
  printf 'Missing attention cache: %s\n' "$CACHE_DIR" >&2
  exit 2
}

RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
OUTPUT_PARENT="${OUTPUT_PARENT:-${PILOT_DIR:-$PROJECT_ROOT/outputs/hypergraph_ssl}}"
mkdir -p "$OUTPUT_PARENT"
OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_PARENT/hypergraph_ssl_full_$RUN_ID}"
if [[ -e "$OUTPUT_DIR" && "$RESUME" != "1" ]]; then
  printf 'Refusing existing OUTPUT_DIR without RESUME=1: %s\n' "$OUTPUT_DIR" >&2
  exit 2
fi
mkdir -p "$OUTPUT_DIR/runs"
PREPARED_DIR="$OUTPUT_DIR/prepared"

printf 'Full hierarchical hypergraph SSL experiment\ncache=%s\noutput=%s\n' \
  "$CACHE_DIR" "$OUTPUT_DIR"
printf 'seeds=%s\nvariants=%s\n' "$SEEDS" "$VARIANTS"

if [[ ! -f "$PREPARED_DIR/manifest.json" ]]; then
  [[ ! -e "$PREPARED_DIR" ]] || {
    printf 'Prepared directory exists without manifest: %s\n' "$PREPARED_DIR" >&2
    exit 2
  }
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
  "$PYTHON_BIN" -m hypergraph_ssl prepare "${prepare_args[@]}" \
    2>&1 | tee "$OUTPUT_DIR/prepare.log"
else
  printf 'Reusing prepared store: %s\n' "$PREPARED_DIR"
fi

run_one() {
  local variant="$1"
  local seed="$2"
  local message_steps="$MESSAGE_PASSING_STEPS"
  local local_global="$LOCAL_GLOBAL_WEIGHT"
  local variance="$VARIANCE_WEIGHT"
  local covariance="$COVARIANCE_WEIGHT"
  case "$variant" in
    main) ;;
    no_message_passing) message_steps=0 ;;
    no_local_global) local_global=0 ;;
    no_noncollapse) variance=0; covariance=0 ;;
    *) printf 'Unknown variant: %s\n' "$variant" >&2; return 2 ;;
  esac

  local run_dir="$OUTPUT_DIR/runs/$variant/seed_$seed"
  local checkpoint="$run_dir/encoder.pt"
  local mixture="$run_dir/mixture.json"
  local predictions="$run_dir/test.predictions.jsonl"
  local evaluation="$run_dir/test.evaluation.json"
  mkdir -p "$run_dir"
  if [[ -f "$evaluation" ]]; then
    printf 'Skipping completed run: %s seed=%s\n' "$variant" "$seed"
    return
  fi

  printf 'Running variant=%s seed=%s mp=%s local_global=%s variance=%s covariance=%s\n' \
    "$variant" "$seed" "$message_steps" "$local_global" "$variance" "$covariance"
  if [[ ! -f "$checkpoint" ]]; then
    "$PYTHON_BIN" -m hypergraph_ssl train \
      --prepared-dir "$PREPARED_DIR" \
      --output "$checkpoint" \
      --device "$DEVICE" \
      --seed "$seed" \
      --epochs "$EPOCHS" \
      --patience "$PATIENCE" \
      --batch-size "$BATCH_SIZE" \
      --max-batch-incidences "$MAX_BATCH_INCIDENCES" \
      --learning-rate "$LEARNING_RATE" \
      --weight-decay "$WEIGHT_DECAY" \
      --hidden-dim "$HIDDEN_DIM" \
      --embedding-dim "$EMBEDDING_DIM" \
      --message-passing-steps "$message_steps" \
      --dropout "$DROPOUT" \
      --aggregation-chunk-size "$AGGREGATION_CHUNK_SIZE" \
      --mask-probability "$MASK_PROBABILITY" \
      --consistency-weight "$CONSISTENCY_WEIGHT" \
      --variance-weight "$variance" \
      --covariance-weight "$covariance" \
      --local-global-weight "$local_global" \
      --local-global-temperature "$LOCAL_GLOBAL_TEMPERATURE" \
      --variance-queue-size "$VARIANCE_QUEUE_SIZE" \
      --gradient-clip "$GRADIENT_CLIP" \
      2>&1 | tee "$run_dir/train.log"
  fi
  if [[ ! -f "$mixture" ]]; then
    "$PYTHON_BIN" -m hypergraph_ssl fit-mixture \
      --prepared-dir "$PREPARED_DIR" \
      --checkpoint "$checkpoint" \
      --output "$mixture" \
      --device "$DEVICE" \
      --seed "$seed" \
      --batch-size "$BATCH_SIZE" \
      --max-batch-incidences "$MAX_BATCH_INCIDENCES" \
      --n-init "$GMM_N_INIT" \
      --reg-covar "$GMM_REG_COVAR" \
      --max-fit-tokens "$MAX_FIT_TOKENS" \
      2>&1 | tee "$run_dir/mixture.log"
  fi
  if [[ ! -f "$predictions" ]]; then
    "$PYTHON_BIN" -m hypergraph_ssl score \
      --prepared-dir "$PREPARED_DIR" \
      --checkpoint "$checkpoint" \
      --mixture "$mixture" \
      --partition test \
      --output "$predictions" \
      --device "$DEVICE" \
      --batch-size "$BATCH_SIZE" \
      --max-batch-incidences "$MAX_BATCH_INCIDENCES" \
      --threshold "$CLASSIFICATION_THRESHOLD" \
      2>&1 | tee "$run_dir/score.log"
  fi
  "$PYTHON_BIN" -m hypergraph_ssl evaluate \
    --predictions "$predictions" \
    --evaluation-labels "$PREPARED_DIR/evaluation_labels.jsonl" \
    --output "$evaluation" \
    2>&1 | tee "$run_dir/evaluate.log"
}

read -r -a seed_values <<< "$SEEDS"
read -r -a variant_values <<< "$VARIANTS"
for variant in "${variant_values[@]}"; do
  for seed in "${seed_values[@]}"; do
    run_one "$variant" "$seed"
  done
done

"$PYTHON_BIN" -m hypergraph_ssl summarize \
  --runs-dir "$OUTPUT_DIR/runs" \
  --output "$OUTPUT_DIR/summary.json" \
  2>&1 | tee "$OUTPUT_DIR/summary.log"

printf 'Full hypergraph SSL experiment complete: %s\n' "$OUTPUT_DIR"
