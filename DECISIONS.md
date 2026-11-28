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
