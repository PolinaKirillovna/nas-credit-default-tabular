# Free-form LLM architecture design — full log

**Protocol (honest feedback loop).** The LLM (Claude, via Claude Code, a clean
separate role) is given ONLY a textual dataset description (see
`prompt_freeform_<n>.md`, saved verbatim) and, from iteration 3 on, the real
full-data validation ROC-AUC, learning curve and any errors of the previous
iterations. It is given NOTHING about our search space, `MLPSpec`, encodings, or
the Optuna/CASH results — those are never consulted while authoring. For each
iteration it writes a complete standalone PyTorch program
(`freeform_<n>.py`, verbatim); our harness (`src/nas_credit/search/freeform.py`)
enforces only the protocol: raw train/val in (never test), CPU, a wall-clock
budget, and a `predict_proba` adapter. Runs use `python -m nas_credit.cli
run-freeform --only freeform_<n>` (per-iteration records in `results/freeform/`).

**Provenance.** Iterations **1 and 2 were authored up front, together, before any
full-data feedback** — two baseline families (FT-Transformer, DCNv2). The genuine
feedback loop starts at iteration 3.

| Iteration | Architecture family | Prompt | val ROC-AUC (full data) | Params | Notes |
|---|---|---|---|---|---|
| 1 | FT-Transformer | prompt_freeform_1.md | _pending run_ | _pending_ | authored pre-feedback |
| 2 | Deep & Cross Network v2 | prompt_freeform_2.md | _pending run_ | _pending_ | authored pre-feedback |
| 3 | _authored from 1–2 feedback_ | prompt_freeform_3.md | — | — | — |
| 4 | _authored from 1–3 feedback_ | prompt_freeform_4.md | — | — | — |
| 5 | _authored from 1–4 feedback_ | prompt_freeform_5.md | — | — | — |

_Val scores, learning-curve summaries and the outcome are filled in after each
run; the best free-form architecture joins the final test benchmark as the
`llm_freeform` row. The CASH-constrained MLP loop (`llm_guided`) is kept only as a
comparison row._
