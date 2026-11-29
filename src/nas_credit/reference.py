"""Non-NN reference model: default LightGBM.

This is NOT part of the NAS comparison — it anchors the results table so the
reader can judge whether the searched MLPs are competitive with the standard
tabular workhorse.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from nas_credit.arrays import LabelArray
from nas_credit.config import BenchmarkConfig
from nas_credit.data.preprocessor import NOMINAL_COLUMNS, PAY_STATUS_COLUMNS
from nas_credit.data.splitter import SplitIndices

logger = logging.getLogger(__name__)

MAX_BOOSTING_ROUNDS = 500
EARLY_STOPPING_ROUNDS = 50
# Rough proxy for model size: a depth-limited LightGBM tree stores ~31 nodes.
NODES_PER_TREE_ESTIMATE = 31
# LightGBM must run single-threaded here: with >1 OpenMP thread it segfaults once
# torch's OpenMP runtime is active in the same process (two libomp copies). Torch
# itself is unaffected; only LightGBM's thread pool is pinned to one.
LIGHTGBM_THREADS = 1


def typed_categoricals(X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return a copy with categorical dtypes set and the categorical column names."""
    cat_cols = [c for c in (*NOMINAL_COLUMNS, *PAY_STATUS_COLUMNS) if c in X.columns]
    typed = X.copy()
    for column in cat_cols:
        typed[column] = typed[column].astype("category")
    return typed, cat_cols


def tune_lightgbm_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int,
    n_folds: int,
    seed: int,
) -> dict[str, Any]:
    """Tune LightGBM by mean k-fold CV ROC-AUC with Optuna (brief item 8).

    Mirrors the MLP search protocol: the objective is the mean of a stratified
    ``n_folds``-fold ROC-AUC on the combined train+validation rows, with
    per-fold early stopping standing in for a fixed ``n_estimators``.

    Returns:
        The best LightGBM parameter dict (excluding ``n_estimators``, which is
        set per fit by early stopping).
    """
    typed, unused_cat_cols = typed_categoricals(X)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    def objective(trial: optuna.trial.Trial) -> float:
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 3e-1, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 1, 7),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
        }
        scores = []
        for train_rows, holdout_rows in splitter.split(typed, y):
            settings: dict[str, Any] = {
                "random_state": seed,
                "n_estimators": MAX_BOOSTING_ROUNDS,
                "verbose": -1,
                "n_jobs": LIGHTGBM_THREADS,
                **params,
            }
            model = lgb.LGBMClassifier(**settings)
            model.fit(
                typed.iloc[train_rows],
                y.iloc[train_rows],
                eval_set=[(typed.iloc[holdout_rows], y.iloc[holdout_rows])],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
            )
            proba = np.asarray(model.predict_proba(typed.iloc[holdout_rows]))[:, 1]
            scores.append(roc_auc_score(y.iloc[holdout_rows], proba))
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    logger.info("LightGBM CV tuning done: best mean CV ROC-AUC %.4f", study.best_value)
    return dict(study.best_params)


def run_lightgbm_reference(
    X: pd.DataFrame,
    y: pd.Series,
    indices: SplitIndices,
    config: BenchmarkConfig,
    params: dict[str, Any] | None = None,
    method: str = "lightgbm_reference",
) -> pd.DataFrame:
    """Train LightGBM (early stopping on val) for every benchmark seed.

    Args:
        X: Raw feature frame (LightGBM handles categoricals natively).
        y: Binary target (y is the standard target symbol).
        indices: The shared train/val/test split.
        config: Seeds and inference-timing protocol.
        params: Extra LightGBM hyperparameters (defaults when ``None``); used to
            pass the Optuna-tuned configuration for the tuned reference row.
        method: Row label in the results table.
    """
    extra = params or {}
    X_typed, unused_cat_cols = typed_categoricals(X)
    X_train, y_train = X_typed.iloc[indices.train], y.iloc[indices.train]
    X_val, y_val = X_typed.iloc[indices.val], y.iloc[indices.val]
    X_test, y_test = X_typed.iloc[indices.test], y.iloc[indices.test]

    rows = []
    for seed in config.seeds:
        settings: dict[str, Any] = {
            "random_state": seed,
            "n_estimators": MAX_BOOSTING_ROUNDS,
            "verbose": -1,
            "n_jobs": LIGHTGBM_THREADS,
            **extra,
        }
        model = lgb.LGBMClassifier(**settings)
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
                "method": method,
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
