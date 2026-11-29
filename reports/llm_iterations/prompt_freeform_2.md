# Prompt to the LLM — free-form iteration 2

(Authored together with iteration 1, UP FRONT, before either had been run on the
full data — so there is no measured iteration-1 feedback to quote here yet. The
honest feedback loop begins at iteration 3, which is authored only after the real
full-data validation ROC-AUC, learning curve and errors of iterations 1–2.)

Same dataset and contract as prompt_freeform_1. Iteration 1 was an FT-Transformer
(attention over feature tokens), which is relatively heavy for ~25k rows. For
iteration 2, propose a DIFFERENT architecture family that is cheaper and captures
explicit feature interactions. Write the complete standalone file.
