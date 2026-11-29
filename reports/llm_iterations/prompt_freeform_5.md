# Prompt to the LLM — free-form iteration 5 (final)

Same dataset and contract (raw tabular, ~30,000 clients, 23 mixed features, ~22%
positive, ROC-AUC, CPU, standalone PyTorch file).

Real full-data feedback so far (validation ROC-AUC + curve shape):

- Iteration 1 — FT-Transformer: **0.7850**, 29,409 params, 283 s. Best, but slowest;
  mild late overfit.
- Iteration 2 — Deep & Cross Network v2: **0.7809**, 43,061 params, 12 s. Overfits
  by epoch 4.
- Iteration 3 — Gated Residual Network: **0.7828**, 277,425 params, 119 s. Noisy;
  extra capacity did not help.
- Iteration 4 — Feature-tokenizing MLP-Mixer: **0.7844**, 25,798 params, 121 s.
  Nearly matched the transformer with FEWER params, ~2.3× faster, and a stable curve.

Observations. Per-feature tokenization is clearly the key ingredient. Cheap token-
mixing (iteration 4) recovered almost all of attention's benefit at under half the
cost and more stably. Validation saturates near 0.785; nothing has cleanly passed
0.7850. The obvious synthesis: combine the mixer's efficiency/stability with a
small dose of attention's explicit pairwise feature interaction.

Propose iteration 5 (final): a HYBRID — feature tokenizer, one lightweight
attention block to capture the strongest pairwise feature interactions, then
efficient mixer blocks, pooled to the head, regularized for stability. Aim to
match or slightly beat 0.7850 while staying cheap. Write the complete standalone file.
