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

1. **OptunaSearcher** — TPE over a conditional CASH space: depth 1–4 with per-layer width
   16–512 (log), activation, normalisation and dropout 0–0.5 (all per-layer, conditional on
   depth); plus block type {plain, residual}, numeric embedding {none, PLE, periodic},
   preprocessing {standard, quantile-normal}, a domain-feature switch, optimiser, lr/weight
   decay (log), batch size, embedding dim, label smoothing. **v2 objective = mean 5-fold CV
   ROC-AUC on train+val** (not a single split — shrinks the winner's curse), with a
   **HyperbandPruner** over epochs as the multi-fidelity resource. A separate NSGA-II study
   (accuracy vs size) and a Caruana ensemble over the top configs extend this — see the code
   walkthrough below.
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

## Categorical vs numerical — the distinction examiners probe

This matters in two separate places.

**In the DATA (features).** Numerical features (LIMIT_BAL, bill/payment amounts, AGE)
have a meaningful order and distance, so we standard-scale them (or quantile-normalise,
a v2 option) and feed them as floats. Categorical features (SEX, EDUCATION, MARRIAGE and
the PAY_* repayment codes, which look ordinal but are not linearly spaced) have no
meaningful arithmetic, so we integer-encode them and learn one `nn.Embedding` per column —
the network learns the geometry (e.g. that "paid duly" and "2 months late" are far apart)
instead of being forced to read a code difference as a distance. v2 additionally offers
*learned numeric-feature embeddings* (piecewise-linear / periodic, Gorishniy 2022) so even
numeric features can get a learned representation.

**In the SEARCH SPACE (hyperparameters).** Same split, and it drives how each is sampled,
mutated and modelled:
- *Numerical hyperparameters* — width, dropout, learning rate, weight decay, batch size,
  embedding dim. Optuna samples them with `suggest_int`/`suggest_float` (log scale for
  lr/wd so the search is uniform across orders of magnitude); a TPE/GP surrogate models
  them as continuous densities; a genetic operator mutates by a small step and crosses
  over by averaging.
- *Categorical hyperparameters* — activation, normalisation, block type, optimiser,
  preprocessing, numeric-embedding kind. Sampled with `suggest_categorical`; no order, so
  mutation = resample a different category and crossover = take one parent's category. The
  builder maps the choice to a concrete `nn.Module` (activation → `nn.GELU`), never a number.

**The one-hot / argmax pitfall (lecture 2).** A surrogate that lives in a numeric vector
space (as in Lab 1's from-scratch BO) cannot read a raw category, so each categorical is
**one-hot encoded** (one coordinate per choice). Two traps: (1) a k-choice categorical
becomes k binary axes that can dominate Euclidean distance — hence Lab 1 excludes one-hot
dims from its 2-D projection and gives every dim its own ARD length scale; (2) decoding a
proposed point back to a category uses **argmax** over the one-hot block, not rounding,
because the block rarely returns as a clean indicator. Optuna's TPE here handles
categoricals natively (per-choice densities), so this NAS repo does not one-hot itself —
but the same space optimised by a GP would need exactly this treatment.

## Conditional (tree-shaped) search space

The space is a tree, not a flat box. The root samples the DEPTH (1–4); only then do the
per-layer leaves exist — `width_l2`, `activation_l2`, `normalization_l2`, `dropout_l2` are
sampled **only if** depth ≥ 3 (v2 makes activation and normalisation per-layer, not shared).
The preprocessing choice and the domain-feature switch gate which encoding — and therefore
which input dimensionality and which PLE bin edges — the layers see. Inactive parameters
are simply absent from the config (Optuna); when a fixed-width vector is needed for a
surrogate they occupy their coordinate with a neutral constant. This is the "conditional
per-layer parameters" the assignment asks for, and the reason the benchmark re-encodes per
spec (`SplitEncodings`) instead of assuming one global encoding.

## Why the test split is never used during search

Three independent guards. (1) The split indices are persisted once and every searcher
receives only train+validation. (2) The Optuna objective is a 5-fold CV **inside**
train+validation; the NSGA-II study and the Caruana ensemble's out-of-fold predictions
likewise; the free-form LLM loop uses `TrainValEncodings`, which fits on train, scores on
validation and never transforms test. (3) The Auto-PyTorch container is handed only
train+val. Test is read in exactly one place — `Benchmark` via `SplitEncodings` — after
every search has finished. If test leaked in, the validation→test gap would vanish and the
numbers would be dishonestly high.

## Code walkthrough — v2 classes and the call path

CLI (`cli.py`) is the entry point; each command builds the data once (`prepare_data`) then
one component:
- `run-optuna` → `OptunaSearcher` → `sample_spec` (tree-shaped CASH space) →
  `CrossValidatedEvaluator` over a `FoldLibrary` (one fold set per preprocessing variant) →
  writes `best_spec_optuna.json` + the trial history.
- `run-multiobjective` → `MultiObjectiveSearcher` (NSGA-II, maximise CV ROC-AUC / minimise
  log-params) → Pareto front + `select_production_point` → `best_spec_production.json`.
- `build-ensemble` → `select_top_specs` from the history → `oof_predictions` per candidate →
  `caruana_selection` → `ensemble_members.json`.
- `run-autopytorch` → `AutoPyTorchRunner` (Docker) → per-seed JSON; `best_member_spec`
  translates the exported layers into an `MLPSpec`.
- `tune-lightgbm` / `flaml_ceiling` (isolated env) → reference rows.
- `run-llm` → `LLMGuidedSearcher` over `TrainValEncodings` (full CASH, train/val only).
- `benchmark` → `Benchmark` retrains every spec under its own `SplitEncoding`, 5 seeds,
  mean ± 95% t-interval; `render_results.py` turns the result files into the report tables.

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

## Headline numbers to remember (v2, 5-seed test ROC-AUC ± 95% CI)

- Split 21,000/4,500/4,500; positives 22.1%.
- **Test ranking:** LightGBM tuned (Optuna, same CV) **0.7844 ± 0.0012** > FLAML ceiling
  0.7830 > **NSGA-II production point 0.7820 ± 0.0012** (6,297 params, 1.6 ms/1k — best NAS
  method, smallest and fastest) > Caruana ensemble 0.7811 > **Optuna TPE 0.7809 ± 0.0015**
  (9,169 params) > LightGBM defaults 0.7788 > **LLM free-form 0.7745 ± 0.0025** (hybrid) >
  Auto-PyTorch ensemble 0.7709 ± 0.0181 > **LLM CASH-constrained 0.7692** (comparison) >
  Auto-PyTorch best member 0.7645 > naive 0.5.
- **Optuna search (v2):** 148 trials, best **CV** ROC-AUC 0.7874 (CV objective, per-layer
  CASH space, Hyperband). The CV selection shrinks v1's winner's-curse gap (v1 single-val
  0.792 → test 0.776).
- **Free-form LLM:** 5 self-written PyTorch families; tokenizer models (FT-Transformer
  0.7850, FT-Mixer 0.7844, hybrid 0.7852) best on *validation* but within ±0.001 (CPU
  noise — NOT a real ordering); on test the hybrid is 0.7745. Single-val selection vs the
  CV-selected Optuna explains the drop. The CASH-restricted loop (0.7692) is weaker — the
  restriction hurts.
- **Key talking points:** (1) a tuned GBM still beats all NAS here — honest; (2) the
  multi-objective production point is the best *and* smallest NAS model; (3) ensembling
  helped CV (OOF 0.7888) but not test; (4) the test benchmark — not validation — sets the
  ranking; (5) Auto-PyTorch stays ~1000× slower at inference.
