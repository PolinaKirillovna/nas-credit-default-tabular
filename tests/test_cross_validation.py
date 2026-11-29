"""Unit tests for the cross-validated selection protocol (brief item 1)."""

from __future__ import annotations

import pandas as pd
import pytest

from nas_credit.evaluation.cross_validation import (
    CrossValidatedEvaluator,
    CVResult,
    FoldLibrary,
    build_folds,
)
from nas_credit.models.numeric_embeddings import NumericEmbedding
from nas_credit.models.spec import (
    Activation,
    BlockType,
    LayerSpec,
    MLPSpec,
    Normalization,
    Preprocessing,
)


def make_spec(
    block_type: BlockType = BlockType.PLAIN,
    numeric_embedding: NumericEmbedding = NumericEmbedding.NONE,
    preprocessing: Preprocessing = Preprocessing.STANDARD,
    domain_features: bool = False,
) -> MLPSpec:
    return MLPSpec(
        name="cv_test",
        layers=(
            LayerSpec(width=16, activation=Activation.RELU, normalization=Normalization.LAYER),
            LayerSpec(width=12, activation=Activation.GELU, normalization=Normalization.NONE),
        ),
        batch_size=64,
        embedding_dim=4,
        label_smoothing=0.1,
        block_type=block_type,
        numeric_embedding=numeric_embedding,
        numeric_embedding_dim=4,
        preprocessing=preprocessing,
        domain_features=domain_features,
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
    library = FoldLibrary(X, y, n_folds=3, seed=0, pay_as_categorical=True)
    evaluator = CrossValidatedEvaluator(library, max_epochs=3, patience=2, device="cpu")

    result = evaluator.evaluate(make_spec(), seed=0)

    assert isinstance(result, CVResult)
    assert len(result.fold_scores) == 3
    assert 0.0 <= result.mean_val_score <= 1.0
    assert result.epochs_run == len(result.mean_curve)
    assert result.epochs_run >= 1


@pytest.mark.parametrize("block_type", list(BlockType))
@pytest.mark.parametrize("numeric_embedding", list(NumericEmbedding))
def test_cash_variants_train(
    tiny_frame: tuple[pd.DataFrame, pd.Series],
    block_type: BlockType,
    numeric_embedding: NumericEmbedding,
) -> None:
    X, y = tiny_frame
    library = FoldLibrary(X, y, n_folds=3, seed=0, pay_as_categorical=True)
    evaluator = CrossValidatedEvaluator(library, max_epochs=2, patience=2, device="cpu")

    result = evaluator.evaluate(
        make_spec(
            block_type=block_type,
            numeric_embedding=numeric_embedding,
            preprocessing=Preprocessing.QUANTILE_NORMAL,
            domain_features=True,
        ),
        seed=0,
    )

    assert 0.0 <= result.mean_val_score <= 1.0
