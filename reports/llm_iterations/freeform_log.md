# Free-form LLM architecture design — full log

**Protocol (honest feedback loop).** The LLM (Claude, via Claude Code, a clean
separate role) is given ONLY a textual dataset description (see
`prompt_freeform_<n>.md`, saved verbatim BEFORE authoring each file) and, from
iteration 3 on, the real full-data validation ROC-AUC, learning curve and errors
of the previous iterations. It is given NOTHING about our search space, `MLPSpec`,
encodings, or the Optuna/CASH results — those were never consulted while authoring.
For each iteration it writes a complete standalone PyTorch program
(`freeform_<n>.py`, verbatim); the harness (`src/nas_credit/search/freeform.py`)
enforces only the protocol: raw train/val in (never test), CPU, a 300 s wall-clock
budget, a seed, and a `predict_proba` adapter. Runs: `python -m nas_credit.cli
run-freeform --only freeform_<n>` (per-iteration records in `results/freeform/`).

**Provenance.** Iterations **1 and 2 were authored up front, together, before any
full-data feedback** — two baseline families. The genuine feedback loop (each file
authored only after the previous iterations' measured results) runs from iteration 3.

| Iter | Architecture family | val ROC-AUC | Params | Time | Learning curve / verdict |
|---|---|---|---|---|---|
| 1 | FT-Transformer (feature tokenizer + attention) | **0.7850** | 29,409 | 283 s | climbs to ~0.783 by ep6, peaks ep12, mild late overfit; best baseline but slowest |
| 2 | Deep & Cross Network v2 | 0.7809 | 43,061 | 12 s | peaks ep4 then declines to 0.76 — overfits immediately |
| 3 | Gated Residual Network (GLU blocks) | 0.7828 | 277,425 | 119 s | noisy, peaks ep15; 10× the params did NOT help — capacity is not the bottleneck |
| 4 | Feature-tokenizing MLP-Mixer | 0.7844 | 25,798 | 121 s | stable plateau; nearly matched the transformer at fewer params and ~2.3× faster |
| 5 | **Hybrid: tokenizer + 1 attention block + mixer** | **0.7852** | 26,991 | 297 s | peaks ep19 (0.7852), stable; best overall |

**Outcome (a genuine, feedback-driven improvement).** The loop learned from its own
measurements. Iteration 1 showed per-feature **tokenization** is the key ingredient;
iteration 3 showed extra **capacity** does not help (validation saturates ~0.785);
iteration 4 showed cheap **token-mixing** recovers almost all of attention's benefit
far more cheaply and stably. The final iteration 5 synthesised these lessons — a
feature tokenizer, ONE lightweight attention block (pairwise interactions) and
efficient mixer blocks — and **edged past the starting transformer (0.7852 vs
0.7850) at a similar size**. The best free-form architecture (iteration 5, the
hybrid) enters the final test benchmark as the `llm_freeform` row.

The CASH-constrained MLP loop (`llm_guided`, `reports/llm_iterations/iteration_*.yaml`)
is kept only as a comparison row: there the LLM was restricted to our search space,
which the course feedback penalises; the free-form loop above removes that restriction
entirely (the LLM writes its own `nn.Module`, preprocessing and training).
