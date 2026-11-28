"""Non-NN reference model: default LightGBM.

This is NOT part of the NAS comparison — it anchors the results table so the
reader can judge whether the searched MLPs are competitive with the standard
tabular workhorse.
"""

from __future__ import annotations

import logging
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from nas_credit.arrays import LabelArray
from nas_credit.config import BenchmarkConfig
from nas_credit.data.preprocessor import NOMINAL_COLUMNS, PAY_STATUS_COLUMNS
from nas_credit.data.splitter import SplitIndices

logger = logging.getLogger(__name__)

MAX_BOOSTING_ROUNDS = 500
EARLY_STOPPING_ROUNDS = 50
# Rough proxy for model size: a depth-limited LightGBM tree stores ~31 nodes.
NODES_PER_TREE_ESTIMATE = 31


def run_lightgbm_reference(
    X: pd.DataFrame,
    y: pd.Series,
    indices: SplitIndices,
    config: BenchmarkConfig,
) -> pd.DataFrame:
    """Train default LightGBM (early stopping on val) for every benchmark seed.

    Args:
        X: Raw feature frame (LightGBM handles categoricals natively).
        y: Binary target (y is the standard target symbol).
        indices: The shared train/val/test split.
        config: Seeds and inference-timing protocol.
    """
    cat_cols = [c for c in (*NOMINAL_COLUMNS, *PAY_STATUS_COLUMNS) if c in X.columns]
    X_typed = X.copy()
    for column in cat_cols:
        X_typed[column] = X_typed[column].astype("category")
    X_train, y_train = X_typed.iloc[indices.train], y.iloc[indices.train]
    X_val, y_val = X_typed.iloc[indices.val], y.iloc[indices.val]
    X_test, y_test = X_typed.iloc[indices.test], y.iloc[indices.test]

    rows = []
    for seed in config.seeds:
        model = lgb.LGBMClassifier(random_state=seed, n_estimators=MAX_BOOSTING_ROUNDS, verbose=-1)
        start = time.perf_counter()
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        train_seconds = time.perf_counter() - start
        proba = np.asarray(model.predict_proba(X_test))[:, 1]

        n_rows = min(config.inference_rows, len(X_test))
        timings = []
        for repeat_index in range(config.inference_repeats):  # noqa: B007
            timing_start = time.perf_counter()
            model.predict_proba(X_test.iloc[:n_rows])
            timings.append((time.perf_counter() - timing_start) * 1000.0)

        rows.append(
            {
                "method": "lightgbm_reference",
                "seed": seed,
                "test_roc_auc": float(roc_auc_score(y_test, proba)),
                "test_pr_auc": float(average_precision_score(y_test, proba)),
                "test_log_loss": float(log_loss(y_test, proba)),
                "val_roc_auc": float(model.best_score_["valid_0"]["auc"]),
                "n_parameters": int(model.booster_.num_trees() * NODES_PER_TREE_ESTIMATE),
                "train_seconds": train_seconds,
                "inference_ms_per_1k": float(np.median(timings) * (config.inference_rows / n_rows)),
                "epochs_run": int(model.best_iteration_ or 0),
            }
        )
        logger.info("LightGBM seed=%d test ROC-AUC %.4f", seed, rows[-1]["test_roc_auc"])
    return pd.DataFrame(rows)


def naive_baseline(y_train: LabelArray, y_test: LabelArray) -> dict[str, float]:
    """Majority-class / prior-probability baseline (ROC-AUC is 0.5 by construction)."""
    prior = float(np.mean(y_train))
    proba = np.full(len(y_test), prior)
    return {
        "test_roc_auc": 0.5,
        "test_pr_auc": float(np.mean(y_test)),
        "test_log_loss": float(log_loss(y_test, proba)),
    }
