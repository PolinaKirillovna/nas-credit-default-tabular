"""FLAML "AutoML ceiling" reference, run in an isolated env (brief item 8).

FLAML needs its own NumPy and pulls in LightGBM/XGBoost, so it runs in a
separate conda env (``nas-flaml``) and must never import torch or the
torch-dependent parts of this package. This module therefore depends only on
pandas, NumPy, scikit-learn and (lazily) FLAML. It reads the same persisted
split and dataset, searches with the same 5-fold CV ROC-AUC protocol under a
wall-clock budget, evaluates on the held-out test split and writes
``results/flaml_results.json`` in the row format the benchmark consumes.

Run it (after the torch jobs finish, to avoid CPU contention)::

    /opt/anaconda3/envs/nas-flaml/bin/python -m nas_credit.flaml_ceiling \
        --budget-s 300 --seeds 0,1,2

with ``PYTHONPATH=src`` so the (torch-free) package import resolves.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

logger = logging.getLogger(__name__)

# Categorical columns (SEX, EDUCATION, MARRIAGE, PAY_0..PAY_6); duplicated here so
# this module stays torch-free (the preprocessor module imports torch via the spec).
CATEGORICAL_COLUMNS = ("x2", "x3", "x4", "x6", "x7", "x8", "x9", "x10", "x11")
TARGET_COLUMN = "target"
CV_FOLDS = 5
NODES_PER_TREE_ESTIMATE = 31
INFERENCE_ROWS = 1000
INFERENCE_REPEATS = 20
MILLISECONDS = 1000.0


def load_data(
    data_dir: Path, splits_dir: Path, split_seed: int
) -> tuple[pd.DataFrame, pd.Series, dict[str, list[int]]]:
    """Load the cached parquet dataset and persisted split indices."""
    frame = pd.read_parquet(data_dir / "openml_42477.parquet")
    labels = frame[TARGET_COLUMN].astype(int)
    features = frame.drop(columns=[TARGET_COLUMN])
    for column in CATEGORICAL_COLUMNS:
        if column in features.columns:
            features[column] = features[column].astype("category")
    with (splits_dir / f"split_seed{split_seed}.json").open(encoding="utf-8") as handle:
        split: dict[str, list[int]] = json.load(handle)
    return features, labels, split


def estimate_parameters(model: Any) -> int:
    """Best-effort size proxy for FLAML's best estimator (tree count x nodes)."""
    estimator = getattr(model, "model", model)
    booster = getattr(estimator, "booster_", None)
    if booster is not None and hasattr(booster, "num_trees"):
        return int(booster.num_trees() * NODES_PER_TREE_ESTIMATE)
    try:
        return int(estimator.get_booster().num_boosted_rounds() * NODES_PER_TREE_ESTIMATE)
    except (AttributeError, TypeError):
        return 0


def run_seed(
    features: pd.DataFrame,
    labels: pd.Series,
    split: dict[str, list[int]],
    seed: int,
    budget_s: int,
) -> dict[str, Any]:
    """Search with FLAML under the CV protocol and evaluate on test."""
    from flaml import AutoML  # noqa: PLC0415 - lazy: FLAML lives only in the nas-flaml env

    trainval = np.array(split["train"] + split["val"])
    test = np.array(split["test"])
    x_trainval, y_trainval = features.iloc[trainval], labels.iloc[trainval]
    x_test, y_test = features.iloc[test], labels.iloc[test]

    automl = AutoML()
    start = time.perf_counter()
    automl.fit(
        X_train=x_trainval,
        y_train=y_trainval,
        task="classification",
        metric="roc_auc",
        time_budget=budget_s,
        eval_method="cv",
        n_splits=CV_FOLDS,
        split_type="stratified",
        seed=seed,
        n_jobs=1,
        verbose=0,
    )
    search_seconds = time.perf_counter() - start
    proba = np.asarray(automl.predict_proba(x_test))[:, 1]

    rows = min(INFERENCE_ROWS, len(x_test))
    head = x_test.iloc[:rows]
    for unused_warmup in range(2):
        automl.predict_proba(head)
    timings = []
    for unused_repeat in range(INFERENCE_REPEATS):
        tick = time.perf_counter()
        automl.predict_proba(head)
        timings.append((time.perf_counter() - tick) * MILLISECONDS)

    result = {
        "method": "flaml_ceiling",
        "seed": seed,
        "test_roc_auc": float(roc_auc_score(y_test, proba)),
        "test_pr_auc": float(average_precision_score(y_test, proba)),
        "test_log_loss": float(log_loss(y_test, proba)),
        "val_roc_auc": float(1.0 - automl.best_loss),
        "n_parameters": estimate_parameters(automl),
        "train_seconds": search_seconds,
        "inference_ms_per_1k": float(np.median(timings) * (INFERENCE_ROWS / rows)),
        "epochs_run": 0,
        "best_estimator": str(automl.best_estimator),
    }
    logger.info(
        "FLAML seed=%d: test ROC-AUC %.4f (best %s)",
        seed,
        result["test_roc_auc"],
        result["best_estimator"],
    )
    return result


def main() -> None:
    """Run FLAML for each seed and write the shared-format results file."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="FLAML AutoML ceiling reference")
    parser.add_argument("--budget-s", type=int, default=300)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    features, labels, split = load_data(args.data_dir, args.splits_dir, args.split_seed)
    seeds = [int(part) for part in args.seeds.split(",")]
    results = [run_seed(features, labels, split, seed, args.budget_s) for seed in seeds]
    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.results_dir / "flaml_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Wrote %d FLAML rows to %s", len(results), out_path)


if __name__ == "__main__":
    main()
