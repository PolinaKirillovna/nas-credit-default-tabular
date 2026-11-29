"""Run Auto-PyTorch TabularClassificationTask inside the container.

Reads parquet feature/target files and split indices from /data (bind mount),
searches on train+validation only (stratified holdout with val_share equal to
the project split ratio), then evaluates the refit ensemble on the test split
and writes metrics + timing + ensemble composition to
/data/autopytorch_result_seed<seed>.json.

Python 3.8 compatible — do not use 3.9+ syntax here.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def count_network_parameters(pipeline):
    """Sum torch parameters of a fitted Auto-PyTorch pipeline's network."""
    try:
        network = pipeline.named_steps["network"].network
        return int(sum(p.numel() for p in network.parameters()))
    except Exception:
        return 0


def describe_network(pipeline):
    """Export the exact layer structure of the pipeline's torch network."""
    layers = []
    try:
        network = pipeline.named_steps["network"].network
        for module in network.modules():
            if isinstance(module, torch.nn.Linear):
                layers.append({"type": "linear", "in": module.in_features, "out": module.out_features})
            elif isinstance(module, (torch.nn.ReLU, torch.nn.GELU, torch.nn.SiLU, torch.nn.Tanh, torch.nn.LeakyReLU, torch.nn.Sigmoid)):
                layers.append({"type": "activation", "name": type(module).__name__.lower()})
            elif isinstance(module, torch.nn.Dropout):
                layers.append({"type": "dropout", "p": float(module.p)})
            elif isinstance(module, torch.nn.BatchNorm1d):
                layers.append({"type": "batchnorm"})
            elif isinstance(module, torch.nn.LayerNorm):
                layers.append({"type": "layernorm"})
    except Exception as error:  # noqa: BLE001 - diagnostic export must not crash the run
        layers.append({"type": "error", "message": str(error)})
    return layers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-s", type=int, default=900)
    parser.add_argument("--per-run-s", type=int, default=300)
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

    # Refit the ensemble members on the full train+val data, timed separately.
    refit_start = time.time()
    try:
        api.refit(X_train=X_trainval, y_train=y_trainval)
        refit_seconds = time.time() - refit_start
    except Exception as error:  # noqa: BLE001 - keep the search result even if refit fails
        refit_seconds = -1.0
        print("refit failed:", error)

    proba = api.predict_proba(X_test)[:, 1]
    # Inference timing (brief item 7): measure ONLY repeated predict() on the
    # already-fitted, in-memory ensemble. Search, refit and container start-up
    # have all finished above; two warm-up calls on the exact timed subset force
    # any lazy model loading / preprocessing-pipeline caching to happen before
    # the clock starts, so the reported figure is steady-state serving cost.
    n = min(1000, len(X_test))
    X_timing = X_test.iloc[:n]
    for _ in range(2):
        api.predict_proba(X_timing)
    timings = []
    for _ in range(20):
        t0 = time.time()
        api.predict_proba(X_timing)
        timings.append((time.time() - t0) * 1000.0)

    # Incumbent (best single) configuration.
    incumbent = {}
    try:
        config, run_value = api.get_incumbent_results()
        incumbent = {"config": dict(config), "val_score": 1.0 - float(run_value.cost)}
    except Exception as error:  # noqa: BLE001
        print("incumbent extraction failed:", error)

    # Ensemble composition: weights, per-member parameter counts, best member arch.
    members = []
    best_member = None
    try:
        identifiers = api.ensemble_.get_selected_model_identifiers()
        weights = api.ensemble_.weights_
        fitted = api.models_ if getattr(api, "models_", None) else {}
        for identifier in identifiers:
            pipeline = fitted.get(identifier)
            if pipeline is None:
                continue
            member = {
                "identifier": str(identifier),
                "n_parameters": count_network_parameters(pipeline),
            }
            members.append(member)
        nonzero = [w for w in weights if w > 0]
        if members:
            best_pipeline = fitted.get(identifiers[0])
            best_member = {
                "identifier": str(identifiers[0]),
                "n_parameters": count_network_parameters(best_pipeline),
                "architecture": describe_network(best_pipeline),
            }
        ensemble_info = {
            "n_members": len(members),
            "weights_nonzero": len(nonzero),
            "total_parameters": int(sum(m["n_parameters"] for m in members)),
        }
    except Exception as error:  # noqa: BLE001
        ensemble_info = {"error": str(error)}

    result = {
        "seed": args.seed,
        "search_seconds": search_seconds,
        "refit_seconds": refit_seconds,
        "test_roc_auc": float(roc_auc_score(y_test, proba)),
        "test_pr_auc": float(average_precision_score(y_test, proba)),
        "test_log_loss": float(log_loss(y_test, proba)),
        "inference_ms_per_1k": float(np.median(timings) * (1000.0 / n)),
        "incumbent": incumbent,
        "ensemble": ensemble_info,
        "members": members,
        "best_member": best_member,
        "statistics": str(api.sprint_statistics()),
    }
    with open("/data/autopytorch_result_seed{}.json".format(args.seed), "w") as fh:
        json.dump(result, fh, indent=2, default=str)
    print("DONE", json.dumps({k: result[k] for k in ("seed", "test_roc_auc", "search_seconds", "refit_seconds")}))


if __name__ == "__main__":
    main()
