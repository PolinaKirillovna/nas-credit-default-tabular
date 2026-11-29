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
| 5 | Hybrid: tokenizer + 1 attention block + mixer | 0.7852 | 26,991 | 297 s | peaks ep19 (0.7852), stable; best on validation, but within noise of iters 1 and 4 |

**Outcome (read honestly — validation differences among the top three are noise).**
The loop explored **five architecture families outside the CASH space**. The
**tokenizer-based models were consistently the best on validation** — FT-Transformer
(iter 1, 0.7850), FT-Mixer (iter 4, 0.7844) and the hybrid (iter 5, 0.7852) — while
the Deep & Cross Network (iter 2, 0.7809) and the large gated residual network (iter
3, 0.7828, 277k params) were clearly worse. **Iterations 1, 4 and 5 lie within
~±0.001 of each other, i.e. inside the CPU-nondeterminism noise measured elsewhere
in this project**, so their validation ordering is not meaningful: the +0.0002 of
iteration 5 over iteration 1 is NOT a genuine improvement and must not be reported
as one. The only robust signal is which *family* wins: per-feature **tokenization**
(optionally with cheap token-mixing and a single light attention block) is the right
choice here; extra capacity (iter 3) and explicit feature crossing (iter 2) are not.
The best-on-validation file (iteration 5) enters the test benchmark as the
`llm_freeform` row; the **5-seed test benchmark — not these validation numbers —
decides the final ranking** among all methods.

The CASH-constrained MLP loop (`llm_guided`, `reports/llm_iterations/iteration_*.yaml`)
is kept only as a comparison row: there the LLM was restricted to our search space,
which the course feedback penalises; the free-form loop above removes that restriction
entirely (the LLM writes its own `nn.Module`, preprocessing and training).
