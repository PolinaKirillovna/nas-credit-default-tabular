"""Unit tests for the cross-validated selection protocol (brief item 1)."""

from __future__ import annotations

import pandas as pd

from nas_credit.evaluation.cross_validation import (
    CrossValidatedEvaluator,
    CVResult,
    build_folds,
)
from nas_credit.models.spec import Activation, LayerSpec, MLPSpec, Normalization


def make_spec() -> MLPSpec:
    return MLPSpec(
        name="cv_test",
        layers=(LayerSpec(width=16, activation=Activation.RELU, normalization=Normalization.NONE),),
        batch_size=64,
        embedding_dim=4,
    )


def test_build_folds_count_and_disjoint_holdouts(
    tiny_frame: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = tiny_frame
    folds = build_folds(X, y, n_folds=4, seed=0, pay_as_categorical=True)

    assert len(folds) == 4
    total_holdout = sum(len(fold.y_holdout) for fold in folds)
    assert total_holdout == len(y)
    for fold in folds:
        assert len(fold.y_train) + len(fold.y_holdout) == len(y)
        assert fold.train.X_num.shape[1] == fold.holdout.X_num.shape[1]


def test_evaluator_returns_mean_over_folds(tiny_frame: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = tiny_frame
    folds = build_folds(X, y, n_folds=3, seed=0, pay_as_categorical=True)
    evaluator = CrossValidatedEvaluator(folds, max_epochs=3, patience=2, device="cpu")

    result = evaluator.evaluate(make_spec(), seed=0)

    assert isinstance(result, CVResult)
    assert len(result.fold_scores) == 3
    assert 0.0 <= result.mean_val_score <= 1.0
    assert result.epochs_run == len(result.mean_curve)
    assert result.epochs_run >= 1
