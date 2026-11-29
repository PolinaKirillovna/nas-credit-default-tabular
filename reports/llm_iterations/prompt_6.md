# Prompt to the LLM — iteration 6 (v2 round 1)

You previously designed five architectures for this credit-default MLP. Recap of the
single-validation ROC-AUC history (seed 42, shared split):

| iteration | val ROC-AUC | params | note |
|---|---|---|---|
| 1 | 0.7839 | 56,753 | 256-128, batch norm, dropout 0.25 |
| 2 | 0.7866 | 25,481 | 128-64, batch norm, dropout 0.35, wd 1e-3 |
| 3 | 0.7864 | 27,593 | 128-64-32 funnel |
| 4 | 0.7823 | 25,481 | 128-64, layer norm, lr 3e-4 |
| 5 | 0.7854 | 37,633 | 160-64, emb 16 |

**New feedback.** Since then we ran a cross-validated architecture search. Two summaries
you may use:

- *Learning curves:* plain 2-layer nets peak on validation around epochs 10–15 and then
  drift down ~0.002 — mild late-epoch overfitting.
- *Pareto front (CV ROC-AUC vs parameter count):* the accuracy/size frontier runs from
  compact ~5k-parameter nets at CV ROC-AUC ≈ 0.784 up to ≈ 0.789 for larger configurations;
  the strongest points use **learned numeric-feature embeddings**.

**New building blocks now available to you:** residual MLP blocks (`block_type: residual`),
numeric-feature embeddings (`numeric_embedding: periodic` or `piecewise_linear`,
`numeric_embedding_dim`), and label smoothing (`label_smoothing`).

Propose ONE architecture (YAML). Five iterations remain.
