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
cd /share/home/tm902089733300000/a903202310/lys

git clone https://github.com/DwightEd/Unsupervised-hypergraph.git
cd Unsupervised-hypergraph
```

For an existing checkout, update it instead:

```bash
cd /share/home/tm902089733300000/a903202310/lys/Unsupervised-hypergraph
git pull --ff-only origin main
```

Create the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Skip this line when the server already provides a working CUDA PyTorch.
pip install torch
pip install -r requirements-ragtruth.txt
```

Verify the environment:

```bash
python - <<'PY'
import torch
import transformers

print("torch:", torch.__version__)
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
export HG_ROOT=/share/home/tm902089733300000/a903202310/lys/data/RAGTruth/hypergraphs_llama31_observer_llama2_7b
export RUN_ROOT=/share/home/tm902089733300000/a903202310/lys/outputs/unsupervised_hypergraph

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
  --attention-layer 24 \
  --max-length 1024 \
  --device cuda \
  --attn-implementation sdpa \
  --dtype auto \
  --max-samples 2 \
  --fail-fast
```

Verify that compact graphs were produced:

```bash
ls -lh "$HG_ROOT/smoke"
cat "$HG_ROOT/smoke/manifest.json"
```

With `--attn-implementation sdpa`, Transformers 4.46.3 may print one warning
that the selected layer is falling back to manual attention. This is expected:
the other layers remain on SDPA, while only the requested layer materializes
and returns its attention weights.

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
  --attention-layer 24 \
  --max-length 1024 \
  --tau 0.05 \
  --top-k 16 \
  --device cuda \
  --attn-implementation sdpa \
  --dtype auto \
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
  --attention-layer 24 \
  --max-length 1024 \
  --tau 0.05 \
  --top-k 16 \
  --device cuda \
  --attn-implementation sdpa \
  --dtype auto \
  > logs/build_test_hypergraphs.log 2>&1 &

echo $!
tail -f logs/build_test_hypergraphs.log
```

Existing `.pt` files are skipped, so the same command safely resumes an
interrupted build. Use `--overwrite` only when graphs must be regenerated.
Failures are recorded in `failures.jsonl`.

This command directly writes the compact hypergraphs. Do not run
`processed_hypergraph.py` afterward.

## 5. Train the unsupervised detector

```bash
CUDA_VISIBLE_DEVICES=0 nohup python -u train_unsupervised_hypergraph.py \
  --train-dir "$HG_ROOT/train" \
  --test-dir "$HG_ROOT/test" \
  --output-dir "$RUN_ROOT/llama2_all_tasks_layer24" \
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
  > logs/train_unsupervised.log 2>&1 &

echo $!
tail -f logs/train_unsupervised.log
```

## 6. Inspect results

```bash
ls -lh "$RUN_ROOT/llama2_all_tasks_layer24"
cat "$RUN_ROOT/llama2_all_tasks_layer24/config.json"
head -n 1 "$RUN_ROOT/llama2_all_tasks_layer24/predictions.jsonl" \
  | python -m json.tool
```

Outputs:

- `model.pt`: detector weights and self-supervised loss history
- `config.json`: hyperparameters and unlabeled MAD thresholds
- `predictions.jsonl`: token, hyperedge, segment, and response anomaly scores

RAGTruth labels are stored in each graph for evaluation but are not read by the
unsupervised training objective, validation selection, or threshold estimator.
