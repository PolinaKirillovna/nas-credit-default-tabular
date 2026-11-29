# Prompt to the LLM — free-form iteration 3

Same dataset and contract as before (raw tabular, ~30,000 clients, 23 anonymised
mixed numeric/low-cardinality features, ~22% positive, ranked by ROC-AUC, CPU,
your own complete standalone PyTorch file).

Real full-data feedback from the first two iterations (validation ROC-AUC on the
held-out validation split, with the shape of the per-epoch validation curve):

- Iteration 1 — FT-Transformer (feature tokenizer + transformer encoder):
  **val ROC-AUC 0.7850**, 29,409 params, 283 s to train. Curve: climbs to ~0.783
  by epoch 6, peaks 0.7850 at epoch 12, then drifts/oscillates downward (mild late
  overfitting); early-stopped around epoch 20. Strong, but the slowest by far.
- Iteration 2 — Deep & Cross Network v2 (explicit crossing + deep tower):
  **val ROC-AUC 0.7809**, 43,061 params, 12 s. Curve: peaks 0.7809 at epoch 4 then
  declines sharply (0.78 → 0.76 by epoch 12) — it overfits almost immediately.

Observations. The transformer is the best so far but expensive and overfits late;
the cross network overfits fast. Validation saturates around 0.78–0.785, so
training stability and regularization matter more than raw capacity or exotic
interactions. A model that regularizes feature usage and trains stably should do
at least as well as the transformer, much faster.

Propose iteration 3: a DIFFERENT architecture that is fast AND well-regularized,
aiming to match or beat 0.7850 without the transformer's cost or the DCN's
immediate overfitting. Write the complete standalone file.
