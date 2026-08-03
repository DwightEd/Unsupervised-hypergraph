# Attribute-Graph Node Pilot

This pilot answers two questions before adding another hypergraph model:

1. Are the registered token-level attention priors sufficient without any graph?
2. Does an ordinary directed attributed graph add signal beyond exactly the same node attributes?

It does not use augmented views, masked reconstruction, graph consistency, a fixed contamination rate, or correctness labels during fitting.

## What is constructed

For each response, the ordinary graph contains response tokens only. Every retained response-history attention incidence becomes a directed parallel edge:

```text
historical response token j  --(weight, layer, head, lag)-->  center token t
```

Different layer/head incidences between the same token pair remain parallel edges. Prompt nodes are not propagated through the response graph; their influence is preserved in the center node's prompt-attention attribute.

Each response node has exactly six registered attributes:

1. mean prompt attention mass;
2. mean historical-response attention mass;
3. active `(layer, head, center)` row fraction;
4. mean retained member count per active row;
5. response-attention-weighted causal lag;
6. mean within-row attention concentration (Herfindahl index).

The prior direction is fixed before evaluation:

```text
prompt mass          lower
response mass        higher
active rows          fewer
members per row      fewer
response lag         shorter
concentration        higher
```

## Fair comparison

`attention_only` standardizes the six attributes using train nodes and fits a free-proportion two-component diagonal GMM.

`attribute_graph` uses the same standardized attributes, appending only:

- attention-weighted attributes of historical response neighbors;
- attention-weighted attributes of future response nodes that attend the current node.

It then fits the same GMM. The behavior prior only resolves the arbitrary component-name permutation; it does not set the mixture weights or read correctness labels.

If `attribute_graph` does not stably improve over `attention_only`, the attention graph is unnecessary for this signal.

## What a later hypergraph would have to use

An attention hyperedge is the complete member set of one `(layer, head, response query)` row. A genuine hypergraph model can preserve:

- which historical tokens co-occur in the same attention row;
- row-level member cardinality and normalized weight distribution;
- node → row-hyperedge → node messages that do not collapse the row into independent pairwise edges;
- overlap of complete member sets across heads and layers.

The ordinary graph deliberately discards that grouping. A hypergraph claim is justified only if a later model using this row-level grouping beats the attributed graph under the same split, attributes, clustering, and evaluation.

## Remote run

```bash
cd /share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph
git pull --ff-only origin main

CACHE_DIR=/share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph/outputs/attention_cache/fresh_attention_c8847872bedf_20260731T074520Z_p876/train \
MAX_SAMPLES=500 \
bash run_attribute_graph_pilot.sh
```

`prepare` streams any available `attention_*.pt` files and does not require a complete cache manifest. Remove `MAX_SAMPLES=500` for all currently available samples.

To reuse the frozen 100-sample snapshot:

```bash
PILOT_DIR=/share/home/tm902089733300000/a903202310/lys/research/Unsupervised-hypergraph/outputs/feature_audit/partial_cache_pilot_ragtruth_partial_cache_20260802T165711Z \
bash run_attribute_graph_pilot.sh
```

The fitting step is real two-component GMM expectation-maximization, but it is CPU-based and should be fast. There are no neural epochs in this baseline.

## Outputs

```text
attribute_graph_<timestamp>/
├── prepared/
│   ├── graphs/*.pt
│   ├── index.jsonl
│   ├── evaluation_labels.jsonl
│   └── manifest.json
├── node_mixtures.json
├── attention_only.test.predictions.jsonl
├── attention_only.test.evaluation.json
├── attribute_graph.test.predictions.jsonl
└── attribute_graph.test.evaluation.json
```

Interpret response and token results separately. The token evaluation uses genuine RAGTruth response-span labels from the physically separate sidecar. Training graphs contain no labels.
