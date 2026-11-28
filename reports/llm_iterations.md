# LLM-guided architecture design — full log

Protocol: the LLM (Claude, via Claude Code, run as a clean separate role) received only
a textual dataset description and, from iteration 2 on, the validation ROC-AUC of its
previous proposal. It never saw the data itself or any test-split results. Every prompt
and response is stored verbatim in `reports/llm_iterations/prompt_N.md` /
`response_N.md`; the machine-readable specs are `iteration_N.yaml`. Training used the
shared split and trainer (`python -m nas_credit.cli train-spec`, seed 42).

Scores during the live loop (one process per training, the numbers quoted in the
prompts) and in the official replay (`python -m nas_credit.cli run-llm`, one process,
recorded in `results/search_llm_guided.json`) differ by ~±0.001 ROC-AUC: on CPU,
multi-threaded reductions are not bitwise deterministic, and tiny differences compound
over epochs. The final benchmark averages over 5 seeds, which absorbs this noise.

| Iteration | Architecture | val ROC-AUC (loop) | val ROC-AUC (replay) | Params | Verdict |
|---|---|---|---|---|---|
| 1 | 256-128, GELU, batch norm, dropout 0.25, AdamW lr 1e-3, wd 1e-4, batch 512, emb 8 | 0.7839 | 0.7839 | 56,753 | baseline |
| 2 | 128-64, GELU, batch norm, dropout 0.35, lr 5e-4, wd 1e-3, batch 512, emb 12 | **0.7866** | 0.7856 | 25,481 | best in loop |
| 3 | 128-64-32 funnel, batch 256 | 0.7848 | **0.7864** | 27,593 | best in replay |
| 4 | 128-64, layer norm, batch 256, lr 3e-4 | 0.7844 | 0.7823 | 25,481 | layer norm no better |
| 5 | 160-64, batch norm, emb 16, lr 5e-4 | 0.7849 | 0.7854 | 37,633 | wider emb no better |

**Outcome.** The loop converged after two moves: the initial guess was slightly
over-parameterised, and shrinking the network while strengthening regularisation
(iteration 2) improved validation score; later departures (layer norm, wider embeddings)
did not help, and iterations 2 and 3 are statistically indistinguishable (Δ ≈ 0.001,
within CPU-nondeterminism noise). The official history selects `llm_iteration_3`
(replay best, val ROC-AUC 0.7864) for the final test benchmark.
