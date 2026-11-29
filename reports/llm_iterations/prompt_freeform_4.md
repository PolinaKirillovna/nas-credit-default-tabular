# Prompt to the LLM — free-form iteration 4

Same dataset and contract (raw tabular, ~30,000 clients, 23 mixed features, ~22%
positive, ROC-AUC, CPU, standalone PyTorch file).

Real full-data feedback so far (validation ROC-AUC + per-epoch curve shape):

- Iteration 1 — FT-Transformer: **0.7850**, 29,409 params, 283 s. Best so far, but
  the slowest; peaks ~epoch 12 then mild late overfitting.
- Iteration 2 — Deep & Cross Network v2: **0.7809**, 43,061 params, 12 s. Overfits
  by epoch 4.
- Iteration 3 — Gated Residual Network (GLU blocks): **0.7828**, 277,425 params,
  119 s. Noisy curve, peaks ~epoch 15; did NOT beat the transformer despite ~10×
  the parameters.

Observations. Extra capacity (iteration 3) did not help — validation is firmly
saturated near 0.785. The one thing the best model (iteration 1) did that the
others did not is **tokenize each feature into its own embedding vector and mix
those tokens**; that per-feature token representation looks like the real edge.
But full self-attention is expensive (O(features²)) and the model overfits late.

Propose iteration 4: KEEP the per-feature tokenization, but replace the expensive
attention with a cheaper token-mixing mechanism, and regularize for the late
overfit — aiming to match or beat 0.7850 at a fraction of iteration 1's cost.
Write the complete standalone file.
