"""Run Auto-PyTorch TabularClassificationTask inside the container.

Reads parquet feature/target files and split indices from /data (bind mount),
searches on train+validation only (stratified holdout with val_share equal to
the project split ratio), then evaluates the refit ensemble on the test split
and writes metrics + timing to /data/autopytorch_result.json.

Python 3.8 compatible — do not use 3.9+ syntax here.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-s", type=int, default=1500)
    parser.add_argument("--per-run-s", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from autoPyTorch.api.tabular_classification import TabularClassificationTask
    from autoPyTorch.datasets.resampling_strategy import HoldoutValTypes

    X = pd.read_parquet("/data/X.parquet")
    y = pd.read_parquet("/data/y.parquet")["target"].to_numpy()
    with open("/data/split.json") as fh:
        split = json.load(fh)
    train_idx = np.asarray(split["train"])
    val_idx = np.asarray(split["val"])
    test_idx = np.asarray(split["test"])

    # Search sees train+val only; the holdout share reproduces the project split.
    trainval_idx = np.concatenate([train_idx, val_idx])
    val_share = float(len(val_idx)) / float(len(trainval_idx))
    X_trainval, y_trainval = X.iloc[trainval_idx], y[trainval_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]

    api = TabularClassificationTask(
        seed=args.seed,
        resampling_strategy=HoldoutValTypes.stratified_holdout_validation,
        resampling_strategy_args={"val_share": val_share},
        ensemble_size=10,
    )
    start = time.time()
    api.search(
        X_train=X_trainval,
        y_train=y_trainval,
        optimize_metric="roc_auc",
        total_walltime_limit=args.budget_s,
        func_eval_time_limit_secs=args.per_run_s,
        memory_limit=8192,
        enable_traditional_pipeline=False,
    )
    search_seconds = time.time() - start

    proba = api.predict_proba(X_test)[:, 1]
    n = min(1000, len(X_test))
    timings = []
    for _ in range(10):
        t0 = time.time()
        api.predict_proba(X_test.iloc[:n])
        timings.append((time.time() - t0) * 1000.0)

    result = {
        "seed": args.seed,
        "search_seconds": search_seconds,
        "test_roc_auc": float(roc_auc_score(y_test, proba)),
        "test_pr_auc": float(average_precision_score(y_test, proba)),
        "test_log_loss": float(log_loss(y_test, proba)),
        "inference_ms_per_1k": float(np.median(timings) * (1000.0 / n)),
        "best_config": str(api.get_incumbent_config()) if hasattr(api, "get_incumbent_config") else "",
        "statistics": str(api.sprint_statistics()),
    }
    with open("/data/autopytorch_result_seed{}.json".format(args.seed), "w") as fh:
        json.dump(result, fh, indent=2)
    print("DONE", json.dumps({k: v for k, v in result.items() if k != "statistics"}))


if __name__ == "__main__":
    main()
