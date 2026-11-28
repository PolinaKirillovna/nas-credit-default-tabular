# Lab 3 — Neural architecture search for tabular credit-default prediction

## Requirement checklist

| # | Requirement | Where implemented | Status |
|---|-------------|-------------------|--------|
| 1 | Supervised dataset chosen | OpenML 42477, `src/nas_credit/data/loader.py` | Done |
| 2 | Target metric justified | ROC-AUC, this report §2 | Done |
| 3 | Stratified train/val/test split, test untouched | `src/nas_credit/data/splitter.py`, persisted indices | Done |
| 4 | NAS as optimisation with Optuna (conditional space, pruner, early stopping) | `src/nas_credit/search/optuna_search.py` | Pending run |
| 5 | Dedicated NAS library (Auto-PyTorch in Docker; AutoKeras fallback) | `docker/autopytorch/`, `src/nas_credit/search/autopytorch_search.py` | Pending run |
| 6 | LLM-designed architecture, ≥4 logged iterations | `reports/llm_iterations.md`, `src/nas_credit/search/llm_search.py` | Pending run |
| 7 | Test metrics, time, params, ≥5 seeds, CI, learning curves | `src/nas_credit/evaluation/benchmark.py` | Pending run |
| — | Russian report | `docs/REPORT_RU.md` | Pending results |

(The "Pending run" rows flip to Done with real numbers below as experiments finish.)

## 1. Dataset

OpenML 42477 — *default of credit card clients* (Yeh & Lien, 2009): 30,000 Taiwanese
credit-card holders, 23 features (credit limit, demographics, 6 months of repayment
status PAY_0..PAY_6, bill and payment amounts), binary target "default next month",
22.1% positive rate.

**Business framing.** A lender scores clients monthly; a missed default costs far more
than a false alarm, so the model's job is *ranking* clients by risk, not hard
classification.

## 2. Metric

Primary: **ROC-AUC** — measures ranking quality of the risk score, is insensitive to the
class prior (~22% positives) and to the decision threshold, which the business sets
separately from the model. Also reported: **PR-AUC** (focuses on the positive/default
class) and **log-loss** (probability calibration).

## 3. Split protocol

Stratified 70/15/15 (21,000 / 4,500 / 4,500) with seed 42, indices persisted to
`data/splits/split_seed42.json` and shared by every method. Searches see only
train+validation; the test split is loaded exclusively by the final benchmark.

*(Sections 4–7 are filled with real numbers by the experiment pipeline; see README for
the headline table.)*
