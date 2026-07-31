# Label-free objective on the original HyperCHARM

## 1. Model invariance

The active unsupervised path instantiates:

```python
from train_hypergraph import HyperCHARM
```

The forward equations, parameter names, and state schema of `HyperCharm` and
`HyperCHARM` are preserved. The unused PyG `MessagePassing` base is replaced
with `torch.nn.Module`; node → hyperedge → node propagation remains the
original manual `index_add_` computation. A forward hook on
`model.layers[-1]` observes its token embeddings \(h_i\). The supervised
`pred` head is frozen; it remains in the state dict but is not used to create
anomaly scores.

This is materially different from defining a new autoencoder or replacing the
node → hyperedge → node propagation.

## 2. Strict label-free inputs

The training loader creates a new dictionary from a fixed whitelist:

\[
\{x,\ I,\ a_e,\ m_e,\ n_e,\ r\},
\]

where \(I\) is the incidence index and \(r\) is the first response-token
position. It never copies `y_token`, `response_label`, `quality`, or any other
annotation-related field.

Files are randomly and deterministically split into:

- fit: optimize the one-class objective;
- validation: select the checkpoint by the same label-free objective;
- calibration: estimate fixed score thresholds;
- test: run prediction once.

With enough files, the defaults are approximately 80% / 10% / 10% for
fit / validation / calibration. The splitter always preserves at least one fit
file. On tiny datasets, an empty validation split falls back to fit loss. An
empty calibration split stops the run unless
`--allow-calibration-fallback` is explicitly supplied; that option may use
validation or fit and is intended only for smoke tests. Both selection sources
are recorded in `config.json`.

Global node and hyperedge feature statistics are fitted only on the fit split.
Validation, calibration, and test use those frozen statistics. This avoids
letting each test graph—including its candidate anomaly—define its own
normalization.

## 3. Robust one-class reference

Before optimization, response-token embeddings from the initialized original
backbone define a fixed robust reference:

\[
c_j=\operatorname{median}_i h_{ij},
\qquad
s_j=\max\left(
\begin{cases}
1.4826\operatorname{median}_i|h_{ij}-c_j|,
& \text{if MAD}_j>\epsilon,\\
\operatorname{Std}_i h_{ij},
& \text{otherwise},
\end{cases}
\epsilon
\right).
\]

The node anomaly distance is:

\[
d_i=\frac{1}{D}\sum_{j=1}^{D}
\left(\frac{h_{ij}-c_j}{s_j}\right)^2.
\]

\(c\) and \(s\) are detached and fixed for the entire run. The same \(d_i\) is
used by both the training objective and inference.

## 4. Robust core loss

The training split can contain real hallucinations. Treating every token as a
known normal point would pull those contaminants into the normal region.

For each response, the highest-distance fraction \(\nu\) is excluded from the
one-class compactness term:

\[
\mathcal L_{\mathrm{core}}
=
\frac{1}{|\mathcal C|}
\sum_{i\in\mathcal C} d_i,
\qquad
|\mathcal C|=\left\lceil(1-\nu)N\right\rceil,
\]

where \(\mathcal C\) contains exactly the \(|\mathcal C|\) smallest-distance
response tokens. A fixed-count order statistic is used, so tied boundary
values do not change the assumed contamination count.

The default is \(\nu=0.10\). This is a fixed contamination assumption, not a
quantity selected from hallucination labels.

## 5. Label-free hypergraph corruption

Synthetic corrupted views provide an anti-collapse and anomaly-direction
signal:

1. select response tokens without reading annotations;
2. replace their feature vector with a degree- and position-matched response
   token feature plus small scaled noise;
3. attempt bipartite double-edge swaps between incidences;
4. accept a swap only when node degrees and hyperedge member counts stay
   unchanged, no duplicate incidence is created, neither endpoint lies after
   the original hyperedge center, and the center incidences themselves remain
   fixed.

For corrupted distance \(\widetilde d_i\):

\[
\mathcal L_{\mathrm{rank}}
=
\frac1{|\mathcal A|}
\sum_{i\in\mathcal A}
\operatorname{softplus}
\left(m+\operatorname{stopgrad}(d_i)-\widetilde d_i\right).
\]

Thus corruption is an auxiliary direction regularizer; it does not define the
normal reference.

## 6. Stability terms

Unchanged response nodes should stay stable under the sparse corrupted view:

\[
\mathcal L_{\mathrm{cons}}
=
\frac{1}{|\mathcal U|D}
\sum_{i\in\mathcal U}
\left\|
\widetilde z_i-\operatorname{stopgrad}(z_i)
\right\|_{\mathrm{smooth\ L1}},
\quad
z_i=(h_i-c)/s.
\]

A small variance floor prevents the biased original network from mapping every
clean input to exactly one constant:

\[
\mathcal L_{\mathrm{var}}
=
\frac1D\sum_j
\left[\max(0,\gamma-\operatorname{Std}(z_{\mathcal C,j}))\right]^2.
\]

The complete objective is:

\[
\mathcal L =
\lambda_{\mathrm{core}}\mathcal L_{\mathrm{core}}
+\lambda_{\mathrm{rank}}\mathcal L_{\mathrm{rank}}
+\lambda_{\mathrm{cons}}\mathcal L_{\mathrm{cons}}
+\lambda_{\mathrm{var}}\mathcal L_{\mathrm{var}}.
\]

Defaults:

- \(\lambda_{\mathrm{core}}=1\)
- \(\lambda_{\mathrm{rank}}=1\)
- \(\lambda_{\mathrm{cons}}=0.1\)
- \(\lambda_{\mathrm{var}}=0.1\)
- \(m=1\)
- \(\gamma=0.25\)

## 7. Inference and thresholds

Token score:

\[
s_i=d_i.
\]

Hyperedge score is the mean score of observed member tokens. Response score is
`max`, `mean`, or `topk_mean` over response tokens; `topk_mean` is the default.

The independent unlabeled calibration split fixes:

\[
\delta_{\mathrm{token}}=Q_{0.99}(s_i),
\qquad
\delta_{\mathrm{response}}=Q_{0.95}(s_G).
\]

The response decision is only:

\[
\widehat y_G=\mathbf 1[s_G>\delta_{\mathrm{response}}].
\]

It is not OR-ed with “any token exceeded its threshold,” which would otherwise
make response false-positive rate increase with response length. Token
thresholds remain available for localization and contiguous segment output.

## 8. Post-hoc evaluation

Hallucination labels may be read only after `predictions.jsonl` and all
thresholds are fixed. They must not influence:

- normalization;
- split assignment;
- the one-class reference;
- loss;
- early stopping;
- corruption parameters;
- calibration quantiles;
- hyperparameter selection.

`evaluate_unsupervised_predictions.py` is intentionally a separate process for
this final evaluation.
