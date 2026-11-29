# Lab 3 — Neural architecture search for tabular credit-default prediction

## Requirement checklist

| # | Requirement | Where implemented | Status |
|---|-------------|-------------------|--------|
| 1 | Supervised dataset chosen | OpenML 42477, `src/nas_credit/data/loader.py` | Done |
| 2 | Target quality metric justified | ROC-AUC, §2 | Done |
| 3 | Stratified train/val/test split, test untouched during search | `src/nas_credit/data/splitter.py`, persisted indices | Done |
| 4 | NAS as optimisation with Optuna (conditional space, pruner, early stopping) | `src/nas_credit/search/optuna_search.py`, §4 | Done |
| 5 | Dedicated NAS library: Auto-PyTorch in Docker | `docker/autopytorch/`, `src/nas_credit/search/autopytorch_search.py`, §5 | Done |
| 6 | LLM-designed architecture, ≥4 logged iterations | `reports/llm_iterations.md` (5 iterations), §6 | Done |
| 7 | Test metrics, train/inference time, params, ≥5 seeds, mean ± CI, learning curves | `src/nas_credit/evaluation/benchmark.py`, §7 | Done |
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

## 4. Optuna architecture search

Search space (conditional — per-layer parameters exist only for the sampled depth):
layers 1–4; per-layer width 16–512 (log) and dropout 0–0.5; activation
{relu, gelu, silu, leaky_relu}; normalisation {none, batch, layer}; optimiser
{adam, adamw, sgd}; learning rate 1e-4–1e-1 (log); weight decay 1e-7–1e-2 (log);
batch size {128, 256, 512, 1024}; embedding dim 4–16. Objective: validation ROC-AUC.
Pruning: MedianPruner (10 startup trials, 5 warm-up epochs) fed by epoch-level reports
from the training callback; early stopping with patience 8 inside every trial.

**Result**: 60 trials in 1,057 s (31 pruned), best validation ROC-AUC **0.7923** —
a compact 2-layer GELU net (widths 25→86, dropout ≈0.36/0.31, no normalisation,
Adam, lr 2.8e-3, batch 128, embedding dim 8; 5,186 parameters). Full history in
`results/search_optuna_tpe.json`.

## 5. Auto-PyTorch (dedicated NAS library)

Auto-PyTorch officially supports Linux + Python 3.8, so `TabularClassificationTask`
runs in a linux/amd64 Docker container (`docker/autopytorch/Dockerfile`). Three
portability fixes were needed and are documented in DECISIONS.md: stock `swig` instead
of the unavailable `swig3.0`, headless OpenCV (the slim image has no X libraries), and
`ConfigSpace<0.7` (autoPyTorch 0.2.1 predates the 0.7 API change). The container
searches with `optimize_metric="roc_auc"`, 900 s wall-time per seed,
`enable_traditional_pipeline=False` (neural pipelines only), evaluates its refit
ensemble on the test split and returns JSON. Five seeds → test ROC-AUC
**0.7645 ± 0.0134**. The wide interval is a budget effect: 900 s on CPU admits only a
few dozen pipeline evaluations, so search variance dominates (seed 2 found only 0.747).

Cost accounting per seed: search 900 s wall-time, then a separately timed ensemble
refit of 102 s on average (68–112 s). The fitted ensembles hold 2–3 members with
0.67–2.60 M parameters in total (mean 1.73 M); the best single member is the same
193,186-parameter 200-wide batch-norm MLP in every seed. That member, translated
into the project `MLPSpec` (`autopytorch_best`) and retrained with the shared
Trainer and preprocessing (206,345 parameters with our categorical embeddings),
joins the common benchmark and the shared learning-curve figure — Auto-PyTorch's
container API exposes no per-epoch logs and its incumbent export is empty in 0.2.1,
so the retraining uses the project-default recipe (both approximations in
DECISIONS.md).

## 6. LLM-designed architecture

Protocol (verbatim logs in `reports/llm_iterations/`, summary in
`reports/llm_iterations.md`): the LLM (Claude via Claude Code, run as a clean separate
role) received a textual dataset description — never the data, never test results — and
after each iteration only the validation ROC-AUC of its previous proposal. Five
iterations: start 256-128 (0.7839), shrink + regularise 128-64 (best), then three
informative failures (extra depth, layer norm, wider embeddings — each ≈0.002 worse).
Official replay selects `llm_iteration_3` at validation ROC-AUC **0.7864**.

## 7. Final benchmark (test split, 5 seeds each)

| Method | Test ROC-AUC (±95% CI) | PR-AUC (±95% CI) | Params | Train s | Inference ms/1k |
|---|---|---|---|---|---|
| LightGBM reference (defaults) | 0.7788 ± 0.0000 | 0.5501 ± 0.0000 | 1,054 | 0.2 | 5.0 |
| Optuna TPE (NAS) | 0.7758 ± 0.0026 | 0.5505 ± 0.0041 | 5,186 | 30.7 | 1.0 |
| LLM-designed MLP | 0.7681 ± 0.0030 | 0.5476 ± 0.0044 | 27,593 | 21.0 | 1.8 |
| Auto-PyTorch best pipeline (retrained) | 0.7655 ± 0.0045 | 0.5421 ± 0.0075 | 206,345 | 17.5 | 3.9 |
| Auto-PyTorch (Docker, ensemble) | 0.7645 ± 0.0134 | 0.5475 ± 0.0077 | ensemble | 907 (search) | 6024.7 |
| Naive prior baseline | 0.5000 | 0.2211 | 0 | 0.0 | ~0 |

(t-intervals over 5 seeds; LightGBM is deterministic without bagging, hence ±0.0000.
Table and the Russian twin are generated by `scripts/render_results.py` from
`results/benchmark_summary.csv`, `results/autopytorch_results.json`,
`results/naive_baseline.json` — numbers cannot drift between documents.)

Figures: `reports/figures/learning_curves.png` (validation ROC-AUC per epoch, mean ±
95% CI band across the 5 retraining seeds — all searched architectures from §4–§6 on
one figure: the Optuna winner, the LLM design and the retrained Auto-PyTorch best
pipeline) and `reports/figures/pareto_auc_vs_latency.png` (test ROC-AUC vs inference
latency — the view a scoring-API owner cares about).

### Discussion

- **Validation → test gap.** Optuna's winner scored 0.7923 on validation but
  0.7758 ± 0.0026 on test. Both selection overfitting (winner's curse over 60 trials)
  and split-level distribution noise contribute; the honest number is the test one.
- **Who wins.** All three searched MLPs and LightGBM sit in the published 0.77–0.79
  band. The tuned MLP is competitive with the LightGBM reference (ΔROC-AUC ≈ 0.003,
  overlapping PR-AUC intervals) — the stated quality bar is met.
- **Negative/surprising result, kept.** The dedicated AutoML library is the *worst*
  searched method at this budget and its ensemble is ~6,000× slower at inference than
  the tuned MLP: ensembling cannot compensate for having evaluated few pipelines in
  900 CPU-seconds, and it multiplies serving cost. Even its best single pipeline,
  retrained under our protocol, needs 40× the parameters of the Optuna winner for
  −0.010 ROC-AUC. This is the key business insight of the lab, not an embarrassment.
- **LLM loop.** Cheap (5 trainings) and sensible (its 0.7681 is within 0.008 of the
  60-trial Optuna search), but it plateaued after one good move — consistent with the
  view of an LLM as a strong prior over architectures, not an optimiser.

## 8. Reproducibility

`make setup data run-all` reproduces everything on CPU (~1.5 h); `make smoke` runs the
same pipeline in minutes. Seeds are set globally from configs; the split and all search
histories are persisted; raw data is never committed. CI runs lint, mypy --strict,
tests and the naming-rule checker on every push.

## 9. Autonomous decisions

See `DECISIONS.md` (10 entries): environment pins for an Intel-macOS CPU host
(torch 2.2.2 / numpy<2 / pyarrow 16.1), llvm-openmp for LightGBM, Docker container
fixes (swig, headless OpenCV, ConfigSpace pin), Auto-PyTorch validation-share mapping
and 900 s × 5 seeds budget, PAY_* as embeddings (config switch), naming-rule timing.
