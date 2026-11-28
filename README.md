# Neural architecture search for credit-default scoring

[![CI](https://github.com/PolinaKirillovna/nas-credit-default-tabular/actions/workflows/ci.yml/badge.svg)](https://github.com/PolinaKirillovna/nas-credit-default-tabular/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Searching for the best tabular MLP to rank credit-card clients by default risk
(OpenML 42477, 30,000 clients), three ways: **Optuna TPE**, **Auto-PyTorch** (in
Docker) and an **LLM feedback loop** — benchmarked against a LightGBM reference and a
naive baseline on a never-touched test split.

Подробный отчёт на русском: [docs/REPORT_RU.md](docs/REPORT_RU.md)

## Problem

A lender scores clients monthly; missing a defaulter is far costlier than a false
alarm, so the model is judged on *ranking quality*: **ROC-AUC** (threshold- and
prior-independent), with PR-AUC and log-loss as secondary metrics. Split: stratified
70/15/15, persisted indices, test used exactly once.

## Results

<!-- RESULTS_TABLE -->
*(filled by the benchmark pipeline)*

![Learning curves](reports/figures/learning_curves.png)
![Pareto](reports/figures/pareto_auc_vs_latency.png)

## How to reproduce

```bash
conda env create -f environment.yml && conda activate nas-lab
make setup        # editable install + pre-commit hooks
make data         # download OpenML 42477, create persisted split
make run-all      # Optuna search → LLM replay → final benchmark (CPU, ~1.5 h)
make smoke        # same pipeline, minutes-scale budget
```

Auto-PyTorch step (requires Docker):

```bash
docker build --platform=linux/amd64 -t autopytorch-nas docker/autopytorch
python -m nas_credit.cli run-autopytorch --budget-s 900 --seeds 0,1,2,3,4
```

## Business takeaway

<!-- BUSINESS_TAKEAWAY -->

## Repository map

| Path | What lives here |
|---|---|
| `src/nas_credit/data/` | OpenML loader, persisted stratified split, leak-free preprocessing |
| `src/nas_credit/models/` | `MLPSpec` (architecture as a frozen dataclass) + torch builder |
| `src/nas_credit/training/` | shared trainer, early stopping, Optuna pruning callback |
| `src/nas_credit/search/` | Optuna TPE / Auto-PyTorch-in-Docker / LLM-guided searchers |
| `src/nas_credit/evaluation/` | multi-seed test benchmark, t-intervals, latency timing |
| `reports/llm_iterations*` | verbatim LLM prompts/responses + scores per iteration |
| `REPORT.md`, `docs/` | full lab report, Russian report, defense notes |
