# Remote run: RAGTruth + Meta-Llama-3.1 observer

## Experiment definition

- Raw dataset:
  `/share/home/tm902089733300000/a903202310/lys/data/RAGTruth/dataset`
- Observer model:
  `/share/home/tm902089733300000/a903202310/lys/models/Meta-Llama-3.1-8B-Instruct`
- Included responses: every RAGTruth task whose `model` field matches
  `llama-2-7b-chat`
- Attention meaning:
  `Meta-Llama-3.1(prompt, Llama-2 response)`, not Llama-2 generation-time
  attention

## 1. Clone and prepare the environment

First-time checkout:

```bash
cd /share/home/tm902089733300000/a903202310/lys/research

git clone https://github.com/DwightEd/Unsupervised-hypergraph.git
cd Unsupervised-hypergraph
```

For an existing checkout, update it instead:

```bash
cd /share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph
git pull --ff-only origin main
```

Create the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Skip this line when the server already provides a working CUDA PyTorch 2.1+.
# Otherwise use the install command from pytorch.org for the server's CUDA.
pip install "torch>=2.1"
pip install -r requirements-ragtruth.txt
```

Verify the environment:

```bash
python - <<'PY'
import torch
import torch_geometric
import transformers

print("torch:", torch.__version__)
print("torch-geometric:", torch_geometric.__version__)
print("transformers:", transformers.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY
```

## 2. Define paths

```bash
export DATA_ROOT=/share/home/tm902089733300000/a903202310/lys/data/RAGTruth/dataset
export MODEL_PATH=/share/home/tm902089733300000/a903202310/lys/models/Meta-Llama-3.1-8B-Instruct
export HG_ROOT=/share/home/tm902089733300000/a903202310/lys/data/RAGTruth/hypergraphs_llama31_observer_llama2_7b_layer14_full_context
export RUN_ROOT=/share/home/tm902089733300000/a903202310/lys/outputs/unsupervised_hypergraph/llama2_all_tasks_layer14_full_context

mkdir -p "$HG_ROOT/train" "$HG_ROOT/test" "$RUN_ROOT" logs
```

Confirm the exact RAGTruth generator names:

```bash
python - <<'PY'
import collections
import json
import os

path = os.path.join(os.environ["DATA_ROOT"], "response.jsonl")
counts = collections.Counter()
with open(path, encoding="utf-8") as handle:
    for line in handle:
        counts[json.loads(line)["model"]] += 1
for name, count in sorted(counts.items()):
    print(f"{name}: {count}")
PY
```

The filter is case-insensitive and punctuation-insensitive, so
`Llama-2-7B-chat` and `llama-2-7b-chat` match.

## 3. Run a two-sample smoke test

```bash
CUDA_VISIBLE_DEVICES=0 python -u get_response_attention.py \
  --dataset-dir "$DATA_ROOT" \
  --model-path "$MODEL_PATH" \
  --output-dir "$HG_ROOT/smoke" \
  --split train \
  --generator-model llama-2-7b-chat \
  --task-type all \
  --attention-layer 14 \
  --device cuda \
  --attn-implementation eager \
  --dtype auto \
  --max-samples 2 \
  --fail-fast
```

Verify that compact graphs were produced:

```bash
ls -lh "$HG_ROOT/smoke"
cat "$HG_ROOT/smoke/manifest.json"
```

`--attn-implementation eager` is required here because the pipeline needs the
selected layer to return its attention weights. Some Llama/Transformers
combinations do not return them under SDPA.

The complete RAGTruth prompt and response are used. The builder does not add a
system prompt and has no truncation option. If a complete sample exceeds the
observer's context window, the run stops instead of modifying or skipping it.

## 4. Build all train and test hypergraphs

Train split:

```bash
CUDA_VISIBLE_DEVICES=0 nohup python -u get_response_attention.py \
  --dataset-dir "$DATA_ROOT" \
  --model-path "$MODEL_PATH" \
  --output-dir "$HG_ROOT/train" \
  --split train \
  --generator-model llama-2-7b-chat \
  --task-type all \
  --attention-layer 14 \
  --tau 0.05 \
  --top-k 16 \
  --device cuda \
  --attn-implementation eager \
  --dtype auto \
  --fail-fast \
  > logs/build_train_hypergraphs.log 2>&1 &

echo $!
tail -f logs/build_train_hypergraphs.log
```

After the train split finishes, build the test split:

```bash
CUDA_VISIBLE_DEVICES=0 nohup python -u get_response_attention.py \
  --dataset-dir "$DATA_ROOT" \
  --model-path "$MODEL_PATH" \
  --output-dir "$HG_ROOT/test" \
  --split test \
  --generator-model llama-2-7b-chat \
  --task-type all \
  --attention-layer 14 \
  --tau 0.05 \
  --top-k 16 \
  --device cuda \
  --attn-implementation eager \
  --dtype auto \
  --fail-fast \
  > logs/build_test_hypergraphs.log 2>&1 &

echo $!
tail -f logs/build_test_hypergraphs.log
```

Existing `.pt` files are skipped, so the same command safely resumes an
interrupted build. Use `--overwrite` only when graphs must be regenerated.
The examples use `--fail-fast`, so the first build error stops immediately and
may occur before `failures.jsonl` is written. Remove `--fail-fast` to record and
skip recoverable per-sample errors; attention-capture and full-context-limit
errors always stop because continuing would change the experiment definition.

This command directly writes the compact hypergraphs. Do not run
`processed_hypergraph.py` afterward.

## 5. Train the unsupervised detector

```bash
CUDA_VISIBLE_DEVICES=0 nohup python -u train_unsupervised_hypergraph.py \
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
  > logs/train_unsupervised.log 2>&1 &

echo $!
tail -f logs/train_unsupervised.log
```

## 6. Inspect results

Evaluate an already completed run without rebuilding graphs or retraining:

```bash
python -u evaluate_unsupervised_predictions.py \
  --graph-dir "$HG_ROOT/test" \
  --predictions "$RUN_ROOT/predictions.jsonl" \
  --output "$RUN_ROOT/evaluation_metrics.json" \
  --report-output "$RUN_ROOT/evaluation_report.txt"
```

```bash
ls -lh "$RUN_ROOT"
cat "$RUN_ROOT/config.json"
cat "$RUN_ROOT/evaluation_metrics.json"
cat "$RUN_ROOT/evaluation_report.txt"
head -n 1 "$RUN_ROOT/predictions.jsonl" \
  | python -m json.tool
```

Outputs:

- `model.pt`: original HyperCHARM weights, fixed robust reference,
  fit-only normalization, and label-free loss history
- `config.json`: hyperparameters and independent unlabeled calibration
  quantile thresholds
- `predictions.jsonl`: token, hyperedge, segment, and response anomaly scores
- `evaluation_metrics.json`: overall and per-task response/token AUROC, AUPR,
  precision, recall, F1, accuracy, specificity, balanced accuracy, and
  confusion matrices
- `evaluation_report.txt`: compact tabular response/token AUROC and AUPR
  summary, printed automatically at the end of the one-command script

RAGTruth labels are stored in each graph for evaluation, but the unsupervised
loader physically omits all label and quality fields. They cannot enter global
normalization, the robust one-class reference, training, validation selection,
calibration, or prediction.

For a genuinely unlabeled dataset, omit the evaluator. When using the one-command
script, set `RUN_POSTHOC_EVAL=0`.
