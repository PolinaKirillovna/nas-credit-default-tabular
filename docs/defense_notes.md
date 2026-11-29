# Defense notes — plain-language walkthrough

These notes explain every module and the theory behind it, for the oral defense.

## The task in one paragraph

A bank wants to rank credit-card clients by the probability that they default next
month. We have 30,000 historical clients (OpenML 42477) with demographics, six months
of repayment history and bill/payment amounts. We search for a neural-network
architecture (an MLP over tabular features) in three different ways — Optuna TPE,
a dedicated AutoML library, and an LLM feedback loop — and compare the winners on a
held-out test set against a LightGBM reference and a naive baseline.

## Why ROC-AUC

The business uses the model as a *risk score*: clients are sorted and the cutoff is a
policy decision (capital rules, risk appetite), not a modelling decision. ROC-AUC is
exactly the probability that a random defaulter scores above a random non-defaulter —
i.e. ranking quality — and it does not change when the decision threshold or the class
prior changes. With 22% positives, accuracy would be misleading (78% by always saying
"no default"). PR-AUC is reported too because it focuses on the rare positive class;
log-loss checks that the probabilities themselves are calibrated, not just their order.

## Data pipeline (src/nas_credit/data/)

- `loader.py` — downloads by OpenML id, verifies the id resolves to the expected dataset
  name (guards against silent id/dataset mix-ups), caches parquet in git-ignored
  `data/raw/`.
- `splitter.py` — stratified 70/15/15; the three index arrays are persisted to JSON and
  reused by every method. This is the honesty mechanism: all searches see the same
  train+validation and nobody sees test until the final benchmark.
- `preprocessor.py` — fitted on train only (no leakage): numeric columns are
  standard-scaled; SEX/EDUCATION/MARRIAGE and the PAY_* status codes are integer-encoded
  for embeddings, with index 0 reserved for categories unseen at fit time.

## Architecture as data (src/nas_credit/models/)

`MLPSpec` is a frozen dataclass fully describing one network: a tuple of `LayerSpec`
(width, activation, dropout, normalisation) plus optimiser, learning rate, weight decay,
batch size and embedding dimension. All three search methods *produce the same type*,
so the benchmark cannot accidentally favour one method's output format. `MLPBuilder`
turns a spec into a `TabularMLP`: per-categorical-column `nn.Embedding`, concatenated
with scaled numerics, followed by Linear→Norm→Activation→Dropout blocks and a single
logit output.

## Training (src/nas_credit/training/)

One shared `Trainer`: BCE-with-logits loss with `pos_weight` ≈ 3.5 (ratio of negatives
to positives) so the minority default class is not drowned; early stopping on validation
ROC-AUC with patience 8; the best epoch's weights are restored. Callbacks are a
Protocol — the Optuna pruning callback reports the per-epoch validation score and raises
`TrialPruned` when the MedianPruner says the trial is hopeless.

## The three searches (src/nas_credit/search/)

1. **OptunaSearcher** — TPE over a conditional space: depth 1–4 (per-layer widths only
   sampled for the chosen depth — this is the "conditional per-layer params"
   requirement), width 16–512 (log), activation, normalisation, dropout 0–0.5,
   optimiser, lr 1e-4–1e-1 (log), weight decay 1e-7–1e-2 (log), batch size, embedding
   dim. Objective = validation ROC-AUC. MedianPruner with 5 warm-up epochs.
2. **AutoPyTorchRunner** — Auto-PyTorch supports only Linux + Python 3.8, so it runs in
   a linux/amd64 Docker container; the host exports X/y parquet + the split JSON,
   the container searches on train+validation only (stratified holdout with exactly the
   project's validation share) and returns test metrics of its refit ensemble as JSON.
3. **LLMGuidedSearcher** — replays the YAML specs proposed by the LLM in the logged
   feedback loop (`reports/llm_iterations.md`). The LLM never saw data or test numbers,
   only a dataset description and the previous validation score.

## Benchmark and statistics (src/nas_credit/evaluation/)

Each final spec is retrained from scratch with 5 different seeds; we report mean ± 95%
t-interval: half-width = t_{0.975, n-1} · s/√n (n=5 seeds, so the t quantile, not the
normal one — small-sample correction). Inference latency is the median of 20 repeated
scoring runs of 1,000 rows. The LightGBM reference row answers "would a default
gradient-boosting model beat all this?" and the naive prior baseline anchors the
metrics' floor (ROC-AUC 0.5 by construction).

## Likely defense questions

**Q: Why is test ROC-AUC often slightly below validation?** The search *selects* on the
validation split, so the winner is mildly overfit to it (winner's curse). The test
number is the honest estimate; the gap size is itself evidence the protocol worked.

**Q: Why MLP and not transformers/TabNet?** 30k rows; attention models need far more
data or heavy regularisation, and the assignment is about the *search*, not the maximal
architecture family. The spec/builder design would extend to other blocks.

**Q: Why pos_weight instead of resampling?** It is the cheapest unbiased way to rebalance
the gradient signal; SMOTE/undersampling change the data distribution and interact badly
with early stopping on ranking metrics.

**Q: Why does the Optuna space exclude tanh?** Saturating activations slow training on
standardised inputs and never win in preliminary literature on this dataset family; the
enum still supports tanh so the LLM could propose it.

**Q: What does the pruner actually do?** After each epoch the trial reports its current
validation AUC; the MedianPruner kills the trial if its intermediate value is below the
median of completed trials at the same epoch (after 10 startup trials and 5 warm-up
epochs). This roughly halves total search time on CPU.

**Q: Why are PAY_* embedded rather than numeric?** The codes -2..8 are not equally
spaced in meaning (-2 = no consumption, -1 = paid duly, 0 = revolving credit, k>0 = k
months of delay). An embedding learns the geometry; as a numeric the model would be
forced to treat "no consumption → paid duly" and "7 → 8 months delay" as the same step.
It is a config switch, so the claim is testable.

**Q: Where could leakage hide, and why is there none?** Scaler and category maps are fit
on train only; the split is persisted and shared; searches optimise validation score;
test appears only in `Benchmark` and in the container's final evaluation after its
search finished; the LLM never receives test numbers.

## Headline numbers to remember

- Split 21,000/4,500/4,500; positives 22.1%.
- Optuna: 60 trials, 1,057 s, 31 pruned; best val ROC-AUC 0.7923 (2-layer 25→86 GELU,
  Adam lr 2.8e-3, 5,186 params) → test 0.7758 ± 0.0026.
- LLM loop: 5 iterations, best val 0.7864 → test 0.7681 ± 0.0030.
- Auto-PyTorch: 900 s search + ~102 s refit × 5 seeds → ensemble test 0.7645 ± 0.0134,
  2–3 members, 0.67–2.60 M params; inference ≈6.0 s per 1k rows vs ≈1 ms for the
  Optuna MLP. Best single member (193,186 params, identical in all seeds) retrained
  with our Trainer: 0.7655 ± 0.0045 — on the shared learning-curve figure.
- LightGBM reference: test 0.7788 (deterministic → zero-width CI); naive prior: 0.5.
- Validation→test gap of the Optuna winner (0.792→0.776) = winner's curse over 60
  trials; expected and honest.
