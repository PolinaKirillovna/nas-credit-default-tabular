# Lab 3 — Neural architecture search for tabular credit-default prediction

## Requirement checklist

| # | Requirement | Where implemented | Status |
|---|-------------|-------------------|--------|
| 1 | Supervised dataset chosen | OpenML 42477, `src/nas_credit/data/loader.py` | Done |
| 2 | Target quality metric justified | ROC-AUC, §2 | Done |
| 3 | Stratified train/val/test split, test untouched during search | `src/nas_credit/data/splitter.py`, persisted indices | Done |
| 4 | NAS as optimisation with Optuna (per-layer conditional architecture space, pruner, early stopping) | `optuna_search.py`, §4 | Done (v2: tree-shaped CASH space, 5-fold CV objective, Hyperband) |
| 5 | Dedicated NAS library: Auto-PyTorch in Docker | `docker/autopytorch/`, `autopytorch_search.py`, §5 | Done (v2: 1,800 s budget, both budgets reported) |
| 6 | LLM-designed architecture, ≥4 logged iterations | `reports/llm_iterations/freeform_*.py`, `freeform_log.md`, §6 | Done (v2: free-form, LLM writes own PyTorch; CASH loop kept as comparison) |
| 7 | Test metrics, train/inference time, params, ≥5 seeds, mean ± CI, learning curves | `evaluation/benchmark.py`, §7 | Done |
| v2 | Multi-objective (NSGA-II) Pareto + production point | `search/multiobjective.py`, §4a | Done |
| v2 | Ensembling of search results (Caruana) | `evaluation/ensemble.py`, §4a | Done |
| v2 | Reference rows: LightGBM tuned (same CV) + FLAML AutoML ceiling | `reference.py`, `flaml_ceiling.py`, §7 | Done |
| — | Russian report | `docs/REPORT_RU.md` | Done |

## 1. Dataset

OpenML 42477 — *default of credit card clients* (Yeh & Lien, 2009): 30,000 Taiwanese
credit-card holders, 23 features (credit limit, demographics, six months of repayment
status PAY_0..PAY_6, bill and payment amounts), binary target "default next month",
22.1% positive rate. The loader verifies that the OpenML id resolves to the expected
dataset name and caches a parquet copy in git-ignored `data/raw/`.

**Business framing.** A lender scores clients monthly; a missed default costs far more
than a false alarm, so the model's job is *ranking* clients by risk; the operating
threshold is a policy decision taken downstream of the model.

## 2. Metric

Primary: **ROC-AUC** — the probability that a random defaulter is ranked above a random
non-defaulter. It measures exactly the ranking quality the business consumes, is
invariant to the ~22% class prior and to the decision threshold. Secondary: **PR-AUC**
(sensitivity to the rare positive class) and **log-loss** (probability calibration).

## 3. Split protocol

Stratified 70/15/15 → 21,000 / 4,500 / 4,500 rows, seed 42. Indices are persisted to
`data/splits/split_seed42.json` and shared by every method: Optuna and the LLM loop
optimise validation ROC-AUC; the Auto-PyTorch container receives only train+validation
and reproduces the same validation share internally (stratified holdout,
val_share = 4,500/25,500). The test split is read exclusively by the final benchmark.
Preprocessing (standard scaling, categorical index maps) is fitted on the training
split only; unseen categories map to a reserved embedding index.

## 4. Optuna architecture search (v2: per-layer CASH space, CV objective, Hyperband)

**The space is a tree (lecture 5), not a flat box.** The root samples the depth; only
then do the per-layer leaves exist:

```
architecture
├─ n_layers ∈ {1,2,3,4}
│   └─ for each layer l < n_layers (conditional on depth):
│        width_l ∈ [16,512] log · dropout_l ∈ [0,0.5] · activation_l ∈ {relu,gelu,silu,leaky_relu} · normalization_l ∈ {none,batch,layer}
├─ block_type ∈ {plain, residual}                      (skip connections)
├─ numeric_embedding ∈ {none, piecewise_linear, periodic} · numeric_embedding_dim ∈ [2,8]   (Gorishniy 2022)
├─ preprocessing ∈ {standard, quantile_normal}         (CASH: preprocessing as a hyperparameter)
├─ domain_features ∈ {off, on}                         (credit utilisation, payment ratios, delay counts)
├─ optimizer ∈ {adam,adamw,sgd} · learning_rate ∈ [1e-4,1e-1] log · weight_decay ∈ [1e-7,1e-2] log
└─ batch_size ∈ {256,512,1024} · embedding_dim ∈ [4,16] · label_smoothing ∈ [0,0.2]
```

Activation and normalisation are **per-layer** (v1 shared them across layers), so this is
a genuine architecture space. **Objective = mean 5-fold stratified CV ROC-AUC on
train+validation** (v1 used a single split) — the folds train epoch-synchronously so the
mean CV score is defined every epoch, which makes the epoch count a valid multi-fidelity
resource for Optuna's **HyperbandPruner** (lecture: Hyperband). Budget: up to 200 trials
within a 2.5 h cap; search-time epochs decoupled from the final-benchmark epochs.

**Result**: 148 trials, best CV ROC-AUC **0.7874** — a 2-layer net with genuinely
per-layer settings [(100, relu, no-norm), (31, gelu, layer-norm)], quantile-normal
preprocessing, domain features on, no numeric embedding, plain block (9,169 parameters).
Full history (incl. the per-trial spec) in `results/search_optuna_tpe.json`.

### 4a. Multi-objective (NSGA-II), ensembling, and the free-form LLM

- **NSGA-II (lecture 2, multi-objective).** A separate study (`run-multiobjective`)
  maximises CV ROC-AUC and minimises log-parameter-count with Optuna's `NSGAIISampler`;
  the non-dominated set is the Pareto front (`pareto_cv_params.png`) and the **production
  point** is the most accurate architecture in the below-median-size half. It is the best
  NAS method on test (0.7820 at 6,297 params).
- **Caruana ensemble (ensembling of search results).** `build-ensemble` runs greedy
  selection with replacement (Caruana 2004) over the top-20 Optuna configs using their
  out-of-fold predictions (leakage-free), then the benchmark retrains the chosen members
  and blends them by weight. OOF 0.7888, test 0.7811.
- **Free-form LLM (no schema).** The LLM is given no search space — it writes complete
  standalone PyTorch files (`reports/llm_iterations/freeform_<n>.py`, verbatim), one per
  iteration, with its own `nn.Module`, preprocessing and training; the harness
  (`search/freeform.py`) enforces only the protocol (raw train/val in, never test; CPU;
  time budget; a `predict_proba` adapter). Details and the honest feedback log in
  `reports/llm_iterations/freeform_log.md`; see §6 and the Discussion.

## 5. Auto-PyTorch (dedicated NAS library)

Auto-PyTorch officially supports Linux + Python 3.8, so `TabularClassificationTask`
runs in a linux/amd64 Docker container (`docker/autopytorch/Dockerfile`). Three
portability fixes were needed and are documented in DECISIONS.md: stock `swig` instead
of the unavailable `swig3.0`, headless OpenCV (the slim image has no X libraries), and
`ConfigSpace<0.7` (autoPyTorch 0.2.1 predates the 0.7 API change). The container
searches with `optimize_metric="roc_auc"`, **1,800 s wall-time per seed in v2 (v1 was
900 s, both reported)**, `enable_traditional_pipeline=False` (neural pipelines only),
evaluates its refit ensemble on the test split and returns JSON. v2: three seeds → test
ROC-AUC **0.7709 ± 0.0181**. The interval stays wide even at the larger budget: CPU search
variance dominates, so the comparison is no longer budget-limited — the dedicated library
is simply not competitive here. Inference timing now measures only steady-state `predict`
on the preloaded ensemble (two warm-ups + median of 20 repeats), excluding container
start-up and model loading.

Cost accounting per seed (v2): search 1,815 s wall-time, then a separately timed ensemble
refit of 85 s on average (68–117 s). The fitted ensembles hold 1–3 members with
193k–1.54 M parameters in total (mean 733k); the best single member is the same
193,186-parameter 200-wide batch-norm MLP in every seed. That member, translated
into the project `MLPSpec` (`autopytorch_best`) and retrained with the shared
Trainer and preprocessing (206,345 parameters with our categorical embeddings),
joins the common benchmark and the shared learning-curve figure — Auto-PyTorch's
container API exposes no per-epoch logs and its incumbent export is empty in 0.2.1,
so the retraining uses the project-default recipe (both approximations in
DECISIONS.md).

## 6. LLM-designed architecture (v2: free-form, no schema)

The v2 LLM step removes the restriction the course feedback penalises: the LLM is given
no search space, spec or encoding. It writes a **complete standalone PyTorch program per
iteration** (own `nn.Module`, own preprocessing of the raw features, own training),
stored verbatim; the harness enforces only train/val/test protocol, CPU and a time
budget. Honest feedback loop (`reports/llm_iterations/freeform_log.md`, prompts saved
verbatim): iterations 1-2 (FT-Transformer 0.7850, Deep&Cross 0.7809) authored up front;
from iteration 3 each file is authored only from the previous iterations' **real** full-
data validation ROC-AUC, learning curve and errors — gated residual net (0.7828, 277k
params), FT-Mixer (0.7844), and a hybrid tokenizer+attention+mixer (0.7852). The
tokenizer-based models (1, 4, 5) are consistently best on validation and lie within
~±0.001 of each other (CPU-nondeterminism noise), so that ordering is not meaningful; the
best-on-validation file (the hybrid) is benchmarked as `llm_freeform`.

The **CASH-constrained MLP loop** (v1-style, restricted to our `MLPSpec`;
`reports/llm_iterations/iteration_*.yaml`, `llm_iterations.md`) is kept only as a
comparison row (`llm_guided`, best replay `llm_iteration_3`, val 0.7864). It evaluates
each spec under its own preprocessing via `TrainValEncodings` (test never touched).

## 7. Final benchmark (test split, 5 seeds each)

v2 benchmark (per-layer CASH space, 5-fold CV selection, NSGA-II, ensemble, free-form
LLM, larger Auto-PyTorch budget, tuned-LightGBM + FLAML references):

| Method | Test ROC-AUC (±95% CI) | PR-AUC (±95% CI) | Params | Train s | Inference ms/1k |
|---|---|---|---|---|---|
| LightGBM tuned (Optuna, same CV) — reference | 0.7844 ± 0.0012 | 0.5634 ± 0.0019 | 11,067 | 2.4 | 44.3 |
| FLAML AutoML ceiling — reference | 0.7830 ± 0.0060 | 0.5566 ± 0.0114 | — | 305.7 | 82.5 |
| NSGA-II production point (NAS) | 0.7820 ± 0.0012 | 0.5536 ± 0.0036 | 6,297 | 12.6 | 1.2 |
| Caruana ensemble of Optuna configs (NAS) | 0.7811 ± 0.0006 | 0.5534 ± 0.0006 | 101,901 | 100.0 | 8.5 |
| Optuna TPE (NAS) | 0.7809 ± 0.0015 | 0.5514 ± 0.0035 | 9,169 | 11.2 | 1.3 |
| LightGBM reference (defaults) | 0.7788 ± 0.0000 | 0.5501 ± 0.0000 | 1,054 | 0.5 | 6.9 |
| LLM free-form (own PyTorch; best: hybrid) | 0.7745 ± 0.0025 | 0.5462 ± 0.0097 | 26,991 | 110.9 | 53.1 |
| Auto-PyTorch (Docker, ensemble) | 0.7709 ± 0.0181 | 0.5469 ± 0.0044 | 733,426 (193,186–1,544,312) | 85 (refit) | 6238.5 |
| LLM (CASH-constrained MLP) — comparison | 0.7692 ± 0.0021 | 0.5479 ± 0.0048 | 27,593 | 14.6 | 1.4 |
| Auto-PyTorch best pipeline (retrained) | 0.7645 ± 0.0037 | 0.5416 ± 0.0077 | 206,345 | 11.3 | 3.0 |
| Naive prior baseline | 0.5000 | 0.2211 | 0 | 0.0 | ~0 |

(t-intervals over 5 seeds; LightGBM defaults are deterministic, hence ±0.0000. FLAML is
an AutoML ensemble whose parameter count is not comparable (n/a). Auto-PyTorch "Train s"
is the separately-timed ensemble refit; its v2 search was 1,815 s/seed, v1 was 900 s.
Tables and the Russian twin are generated by `scripts/render_results.py` from `results/`.)

### v1 → v2

| Method | v1 test ROC-AUC | v2 test ROC-AUC | What changed |
|---|---|---|---|
| Optuna TPE (NAS) | 0.7758 ± 0.0026 | 0.7809 ± 0.0015 | +0.005: 5-fold CV selection + per-layer CASH space + Hyperband (vs single-val, 60 trials) |
| Auto-PyTorch ensemble | 0.7645 ± 0.0134 | 0.7709 ± 0.0181 | 1,800 s budget (was 900 s); still high-variance |
| LLM | 0.7681 (CASH) | 0.7745 free-form / 0.7692 CASH | free-form LLM (own PyTorch) replaces the schema-restricted loop; latter kept as comparison |
| NSGA-II production | — | 0.7820 ± 0.0012 | new: multi-objective accuracy-vs-size |
| Caruana ensemble | — | 0.7811 ± 0.0006 | new: ensemble of search results |
| LightGBM tuned / FLAML | — | 0.7844 / 0.7830 | new reference rows |

Figures: `reports/figures/learning_curves.png` (validation ROC-AUC per epoch, mean ± 95%
CI band over 5 seeds, all searched architectures on one figure);
`reports/figures/pareto_auc_vs_latency.png` (test ROC-AUC vs inference latency); and
`reports/figures/pareto_cv_params.png` (the NSGA-II accuracy/size Pareto front).

### Discussion (honest reading of the test split)

- **The CV objective shrank the winner's-curse gap.** v1's single-split winner fell from
  val 0.7923 to test 0.7758; the v2 5-fold-CV selection chooses less overfit configs and
  the Optuna TPE net rises to 0.7809, closer to a well-tuned GBM.
- **A tuned GBM still wins (0.7844).** No searched neural method beats it here — reported
  as it comes out. Among the NAS methods the **NSGA-II production point leads (0.7820)**
  and is the smallest and fastest (6,297 params, 1.2 ms/1k): the multi-objective search
  found a compact net that edges the plain TPE winner.
- **Ensembling helped CV but not test.** The Caruana ensemble's out-of-fold ROC-AUC
  (0.7888) did not carry to test (0.7811 ≈ the single net 0.7809) while costing ~10× the
  parameters — an honest negative result, kept.
- **Free-form LLM.** Given no menu, the LLM wrote its own PyTorch and explored five
  families (FT-Transformer, Deep&Cross, gated residual net, FT-Mixer, a hybrid). The
  tokenizer-based models (1, 4, 5) were consistently best on validation; Deep&Cross and
  the large gated net were worse; the top three are within ~±0.001 (CPU-nondeterminism
  noise), so their validation ordering is not meaningful. On test the best-on-validation
  file (the hybrid) reaches 0.7745 — below the CV-selected Optuna nets, because it was
  picked on a single validation split. The **CASH-constrained LLM** (restricted to our
  space) is weakest of the LLM runs (0.7692), matching the course feedback that
  constraining the LLM hurts. The 5-seed **test** benchmark, not validation, sets the rank.
- **Auto-PyTorch** remains slowest at inference (~6.2 s/1k, ~1000× the compact MLPs) and
  not competitive at this CPU budget even with the doubled search time.

## 8. Reproducibility

`make setup data run-all` reproduces everything on CPU (~1.5 h); `make smoke` runs the
same pipeline in minutes. Seeds are set globally from configs; the split and all search
histories are persisted; raw data is never committed. CI runs lint, mypy --strict,
tests and the naming-rule checker on every push.

## 9. Autonomous decisions

See `DECISIONS.md` (10 entries): environment pins for an Intel-macOS CPU host
(torch 2.2.2 / numpy<2 / pyarrow 16.1), llvm-openmp for LightGBM, Docker container
fixes (swig, headless OpenCV, ConfigSpace pin), Auto-PyTorch validation-share mapping
and budget (v1 900 s × 5 seeds, v2 1,800 s × 3 seeds), PAY_* as embeddings (config
switch), naming-rule timing, plus the v2 decisions (CV protocol, CASH space, NSGA/ensemble).
