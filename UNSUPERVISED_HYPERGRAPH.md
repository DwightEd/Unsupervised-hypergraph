# Unsupervised attention-hypergraph anomaly detection

This extension keeps the existing token-attention hypergraph representation and
replaces hallucination-label supervision with label-free reconstruction and
node-context contrast.

## Original supervised objectives

`train_hypergraph.py` predicts one logit \(o_i\) for every token and applies the
loss only to response tokens:

\[
\mathcal L_{\text{token}}
=-\frac{1}{|R|}\sum_{i\in R}
\left[
w_+y_i\log\sigma(o_i)
+(1-y_i)\log(1-\sigma(o_i))
\right].
\]

This is `BCEWithLogitsLoss(pos_weight=w_+)`. The positive weight is the
negative-to-positive response-token ratio, clipped to 10.

`train_hyper_newresponse.py` first constructs a graph label:

\[
y_G=\mathbf 1\left(\sum_i y_i>0\right),
\]

pools response-token representations into a graph representation, and applies
the same binary cross-entropy to the response logit. Both original objectives
therefore use hallucination labels during training and validation.

## New label-free objective

`unsupervised_hypergraph.py` uses the existing fields:

- `x`
- `he_incidence_index`
- `he_attr`
- `he_mark`
- `he_member_counts`
- `response_idx`

It deliberately does not read `y_token`.

The total loss is:

\[
\mathcal L =
\lambda_x\mathcal L_x+
\lambda_e\mathcal L_e+
\lambda_h\mathcal L_h+
\lambda_c\mathcal L_c.
\]

- \(\mathcal L_x\): masked node-feature reconstruction.
- \(\mathcal L_e\): masked hyperedge-attribute reconstruction.
- \(\mathcal L_h\): positive and sampled-negative incidence reconstruction.
- \(\mathcal L_c\): matched node/local-hyperedge-context versus shuffled-context
  contrast.

Validation model selection uses this self-supervised loss. It does not use
AUROC, AUPR, or a label-stratified split.

At inference, reconstruction errors are also computed with fold-wise masking:
the node or hyperedge attribute being scored is hidden from the encoder. This
prevents a high-capacity autoencoder from obtaining an artificially small
anomaly score by copying its target input.

## Supported anomaly outputs

The detector produces four granularities:

1. response-token anomaly scores;
2. hyperedge anomaly scores;
3. contiguous anomalous token segments;
4. one response-level anomaly score and decision.

With `--response-mode max`, the response score represents the strongest
response-token anomaly. `topk_mean` is less sensitive to a single punctuation
or rare-token outlier.

Thresholds are estimated from unlabeled training scores with median absolute
deviation:

\[
\delta=\operatorname{median}(s)+
\kappa\cdot1.4826\operatorname{MAD}(s).
\]

## Usage

For raw RAGTruth data, first build the compact hypergraphs directly through
the project's original attention-extraction entrypoint:

```bash
python get_response_attention.py \
  --dataset-dir /path/to/RAGTruth/dataset \
  --model-path /path/to/Meta-Llama-3.1-8B-Instruct \
  --output-dir /path/to/hypergraphs/train \
  --split train \
  --generator-model llama-2-7b-chat \
  --task-type all \
  --attention-layer 24 \
  --max-length 1024 \
  --device cuda \
  --attn-implementation eager
```

This entrypoint now joins `source_info.jsonl` and `response.jsonl`, aligns the
RAGTruth character spans with response tokens, captures only the requested
observer-model layer, and writes the fields consumed by the unsupervised
trainer. The intermediate all-layer attention dump and
`processed_hypergraph.py` are not part of this path.

Complete commands for the configured remote paths are in
[`REMOTE_RUN_RAGTRUTH.md`](REMOTE_RUN_RAGTRUTH.md).

Then train the label-free detector:

```powershell
python train_unsupervised_hypergraph.py `
  --train-dir hypergraphs_cpu_mp/RAGtruth/Mistral-7B-Instruct-v0.3/train_layer24_QA `
  --test-dir hypergraphs_cpu_mp/RAGtruth/Mistral-7B-Instruct-v0.3/test_layer24_QA `
  --output-dir unsupervised_hypergraph_outputs `
  --response-mode max `
  --min-segment-length 1
```

Outputs:

- `model.pt`: model state, configuration, and label-free loss history;
- `config.json`: dimensions, hyperparameters, and unlabeled thresholds;
- `predictions.jsonl`: token, hyperedge, segment, and response anomaly results.

Hallucination labels may still be used after training to report AUROC/AUPR, but
they must not be used to split data, select checkpoints, tune thresholds, or
choose hyperparameters in a strict unsupervised experiment.
