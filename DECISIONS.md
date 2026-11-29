# Autonomous decisions log

Decisions taken without user input (user away), with alternatives and reasons.
Date format: YYYY-MM-DD.

## 2026-11-28 — Environment: Python 3.11, torch 2.2.2 CPU, numpy<2
- **Decision**: conda env `nas-lab` (Python 3.11) with `torch==2.2.2` (last macOS x86_64
  build), `numpy==1.26.4`.
- **Alternatives**: Python 3.12 (torch unavailable for macOS x86), numpy 2.x
  (torch 2.2.2 was built against the numpy 1 ABI and fails to initialise).
- **Why**: the laptop is Intel macOS; PyTorch dropped macOS x86_64 wheels after 2.2.2.

## 2026-11-28 — LightGBM needs conda-forge llvm-openmp
- **Decision**: install `llvm-openmp` from conda-forge into the env.
- **Alternatives**: `brew install libomp` (system-wide, version drift between machines).
- **Why**: the PyPI lightgbm wheel dlopens `@rpath/libomp.dylib`; the conda env lib
  directory is on the search path, so the fix stays inside the environment.

## 2026-11-28 — Docker daemon was stopped: started Docker Desktop
- **Decision**: `open -a Docker` (Docker Desktop was installed, daemon stopped).
- **Why**: assignment prefers Auto-PyTorch in Docker; starting an installed daemon is a
  sensible fix, not an installation.

## 2026-11-28 — Auto-PyTorch container: stock `swig` instead of `swig3.0`
- **Decision**: `python:3.8-slim` (bullseye) has no `swig3.0` package; use `swig` (4.0).
- **Alternatives**: pin a buster image (EOL, security), build SWIG 3 from source (slow).
- **Why**: pyrfr compiles fine with SWIG 4 in practice; failure would be caught at build.

## 2026-11-28 — Auto-PyTorch validation split: stratified holdout with matching share
- **Decision**: the container concatenates train+val and passes
  `HoldoutValTypes.stratified_holdout_validation` with `val_share = |val| / |train+val|`.
- **Alternatives**: Auto-PyTorch has no public API to inject explicit validation row
  indices for its internal holdout.
- **Why**: reproduces the project split proportions and stratification exactly; the test
  split never enters the container search.

## 2026-11-28 — Naming/code-standards rules arrived before the first commit
- **Decision**: the no-leading-underscore rule and the extended code standards were
  received while the code was still uncommitted; everything was made compliant before
  the initial commit, so the planned dedicated `refactor:` commit would have been empty.
  Enforcement (checker script + pre-commit + CI) is its own `chore:` commit instead.
- **Why**: honest history; an empty refactor commit would misrepresent the work.

## 2026-11-28 — PAY_* repayment-status columns treated as categorical embeddings
- **Decision**: default `pay_as_categorical: true` (config switch exists).
- **Alternatives**: keep as numeric ordinals.
- **Why**: the codes (-2..8) are not linearly spaced in meaning; embeddings let the MLP
  learn the gap between "paid duly" and "2 months delay". The switch makes the choice
  testable rather than baked in.

## 2026-11-28 — Auto-PyTorch budget: 900 s × 5 seeds
- **Decision**: five container runs (seeds 0–4) with `total_walltime_limit=900` s each
  instead of one long 1500 s run.
- **Alternatives**: one seed with a bigger budget (no confidence intervals), fewer seeds.
- **Why**: the assignment requires ≥5 seeds with mean ± CI for every final method; five
  searches at 900 s fit the CPU budget (~1.5 h) and each still completes dozens of
  Auto-PyTorch evaluations on 25.5k rows.

## 2026-11-28 — Auto-PyTorch container: headless OpenCV
- **Decision**: replace `opencv-python` with `opencv-python-headless` inside the image.
- **Why**: imgaug (pulled in by Auto-PyTorch's image pipeline) imports cv2 at startup,
  and the slim base image has no X11/GL shared libraries (libxcb). Headless OpenCV
  removes the dependency instead of installing a GUI stack into a batch container.

## 2026-11-28 — Auto-PyTorch container: ConfigSpace pinned below 0.7
- **Decision**: `pip install "ConfigSpace>=0.5,<0.7"` as the final image layer.
- **Why**: autoPyTorch 0.2.1 passes `default_value=None` to CategoricalHyperparameter,
  which ConfigSpace ≥0.7 rejects; the contemporary 0.6.x accepts it. Verified with a
  90-second in-container smoke search before relaunching the full runs.

## 2026-11-29 — Enhanced container export: ensemble composition, refit timing, architecture
- **Decision**: the container script additionally reports the fitted ensemble (member
  identifiers, per-member and total parameter counts), a separately timed `api.refit`
  on train+validation, and the exact torch layer structure of the best single member.
- **Alternatives**: parse Auto-PyTorch's SMAC run history on the host (fragile across
  versions), or report search-time metrics only.
- **Why**: the review requires the Auto-PyTorch parameter count, refit time separate
  from search time, and enough architecture detail to retrain the best pipeline with
  the project Trainer.

## 2026-11-29 — Auto-PyTorch best member retrained with the project-default recipe
- **Decision**: `best_member_spec` translates the exported layer list into an
  `MLPSpec` (`autopytorch_best`) and the shared benchmark retrains it for 5 seeds with
  per-epoch validation logging; it appears on the common learning-curve figure.
- **Alternatives**: use Auto-PyTorch's own per-epoch logs (not exposed through the
  0.2.1 container API), or skip the architecture on the shared figure.
- **Why**: the review requires every searched architecture on one learning-curve
  figure. Two approximations, both documented: (a) autoPyTorch 0.2.1 returns an empty
  incumbent dict, so the training recipe is the project default (AdamW 1e-3, batch
  256, our preprocessing with embeddings) rather than Auto-PyTorch's internal one;
  (b) the shaped backbone's final activation-free linear layer maps to a plain ReLU
  layer because `LayerSpec` always applies an activation.

## 2026-11-29 (v2) — Selection protocol: mean 5-fold CV ROC-AUC on train+val
- **Decision**: the Optuna objective is the mean of a stratified 5-fold ROC-AUC on the
  combined train+validation rows, with the fold models trained epoch-synchronously so
  the mean CV score (and the pruner) is defined after every epoch.
- **Alternatives**: keep the single 15% validation split (v1); nested CV (too expensive).
- **Why**: v1 showed a large winner's-curse gap (val 0.792 -> test 0.776). A CV mean is a
  less noisy, less overfit selection signal. Test stays untouched until the final benchmark.

## 2026-11-29 (v2) — CASH-style conditional search space
- **Decision**: add preprocessing {standard, quantile-normal}, numeric embeddings
  {none, piecewise-linear, periodic} (Gorishniy 2022), block type {plain, residual}
  (Gorishniy 2021), credit-domain engineered features, and label smoothing to the space.
  Fold sets are pre-built per (preprocessing, domain-feature) variant (FoldLibrary); PLE
  bin edges are fitted per fold (no leakage).
- **Why**: brief item 2; turns preprocessing/architecture choices into first-class
  CASH hyperparameters tied to the AutoML lectures.

## 2026-11-29 (v2) — Search budget vs trial-count tension on CPU
- **Decision**: 5-fold CV + HyperbandPruner retained; search epoch budget decoupled from
  the benchmark (OptunaConfig.max_epochs=20, patience=4; benchmark still 60). Batch-size
  floor raised to 256 (dropped 128). Internal timeout 9000 s (2.5 h); whichever of 200
  trials / timeout comes first.
- **Alternatives**: 3-fold CV (brief asked 5); fewer epochs still; parallel n_jobs (hurts
  reproducibility via shared torch seed).
- **Why**: the brief asks for >=200 trials AND 5-fold CV AND <=6 h/lab; on this 8-core
  Intel CPU all three do not fit (unpruned early Hyperband trials at batch 128 ran 10+ min
  each). The methodology (CV + multi-fidelity + rich space) is preserved; the achieved
  trial count is capped by the 2.5 h budget and reported honestly.

## 2026-11-29 (v2) — NSGA-II second objective = parameter count
- **Decision**: the multi-objective study minimises log10(parameter count) alongside
  maximising CV ROC-AUC; the production point is the most accurate Pareto member in the
  below-median-size half.
- **Alternatives**: minimise measured inference latency (noisy on a shared CPU, not
  reproducible across runs).
- **Why**: parameter count is a deterministic, reproducible size/latency proxy; the final
  benchmark still reports measured test-time latency for the production point.

## 2026-11-29 (v2) — Caruana ensemble on out-of-fold predictions
- **Decision**: ensemble selection (with replacement, init with the 2 best singles) over
  the top-k completed Optuna trials, using each candidate's out-of-fold predictions
  (aligned by the shared fold assignment) as the selection signal.
- **Why**: OOF predictions give an honest, leakage-free selection metric; the test split
  is only touched when the final benchmark realises the weighted ensemble.

## 2026-11-29 (v2) — LightGBM pinned to one OpenMP thread (segfault fix)
- **Decision**: all LightGBM fits in `reference.py` use `n_jobs=1` (LIGHTGBM_THREADS).
- **Symptom**: `tune-lightgbm` and any LightGBM fit segfaulted (exit 139) once torch's
  OpenMP runtime was active in the same process; reproduced minimally (torch matmul then
  lgb.fit, both multi-threaded). KMP_DUPLICATE_LIB_OK=TRUE did not help; n_jobs=2 still
  crashed; n_jobs=1 is stable even with torch at 4 threads.
- **Why**: torch and lightgbm ship separate libomp copies; exercising both thread pools in
  one process crashes. Pinning only LightGBM to a single thread removes the collision with
  negligible cost (LightGBM is already fast); torch keeps its threads.

## 2026-11-29 (v2) — SplitEncodings fix does NOT affect any v1 number
- **Question**: the benchmark's old single-encoding path was wrong for specs with
  non-default preprocessing / domain features / PLE embeddings. Did it corrupt v1 results?
- **Finding**: No. Every v1 architecture (optuna_best, llm_iteration_*, autopytorch_best)
  is a plain MLP with the v1 defaults — standard scaling, no domain features,
  numeric_embedding=none — because the CASH fields did not exist in v1. For that
  (STANDARD, domain=False) variant the fixed `SplitEncodings` produces byte-identical
  encodings to the old `data.builder` path (verified: train/test X_num, X_cat, cardinalities
  and n_numeric all equal); the new PLE bin edges are computed but never used when
  numeric_embedding=none. So the v1 test numbers stand unchanged and need no recompute.
- **Consequence**: the v1→v2 table keeps the published v1 rows as-is. The fix is strictly
  forward-looking — it only changes how v2 CASH specs (quantile/domain/PLE) are retrained.
