"""Per-variant encodings of the fixed train/val/test split (brief items 2, 10).

Each searched spec carries its own CASH preprocessing choice (standard vs
quantile-normal scaling, domain features on/off). The final benchmark must
retrain every spec under the exact preprocessing it was selected with, so this
module pre-encodes the shared split once per preprocessing variant — mirroring
:func:`nas_credit.evaluation.cross_validation.build_folds`, but on the single
persisted split rather than CV folds. Preprocessors are fitted on the training
rows only; the test split is transformed, never fitted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from nas_credit.arrays import LabelArray
from nas_credit.data.preprocessor import EncodedData, TabularPreprocessor
from nas_credit.data.splitter import SplitIndices
from nas_credit.models.builder import MLPBuilder
from nas_credit.models.numeric_embeddings import quantile_bin_edges
from nas_credit.models.spec import MLPSpec, Preprocessing

logger = logging.getLogger(__name__)

PREPROCESSING_VARIANTS: tuple[Preprocessing, ...] = (
    Preprocessing.STANDARD,
    Preprocessing.QUANTILE_NORMAL,
)
DOMAIN_FEATURE_VARIANTS: tuple[bool, ...] = (False, True)


@dataclass(frozen=True)
class SplitEncoding:
    """One preprocessing variant's encoded train/val/test plus a matching builder."""

    train: EncodedData
    y_train: LabelArray
    val: EncodedData
    y_val: LabelArray
    test: EncodedData
    y_test: LabelArray
    builder: MLPBuilder


def encode_variant(
    features: pd.DataFrame,
    labels: pd.Series,
    indices: SplitIndices,
    pay_as_categorical: bool,
    scaler_kind: Preprocessing,
    domain_features: bool,
) -> SplitEncoding:
    """Fit a preprocessor on the training rows and encode all three splits."""
    preprocessor = TabularPreprocessor(
        pay_as_categorical=pay_as_categorical,
        scaler_kind=scaler_kind,
        domain_features=domain_features,
    )
    preprocessor.fit(features.iloc[indices.train])
    train = preprocessor.transform(features.iloc[indices.train])
    builder = MLPBuilder(
        n_numeric=preprocessor.n_numeric,
        cat_cardinalities=preprocessor.cat_cardinalities,
        num_bin_edges=quantile_bin_edges(train.X_num) if preprocessor.n_numeric else None,
    )
    return SplitEncoding(
        train=train,
        y_train=labels.iloc[indices.train].to_numpy(),
        val=preprocessor.transform(features.iloc[indices.val]),
        y_val=labels.iloc[indices.val].to_numpy(),
        test=preprocessor.transform(features.iloc[indices.test]),
        y_test=labels.iloc[indices.test].to_numpy(),
        builder=builder,
    )


@dataclass(frozen=True)
class TrainValEncoding:
    """One preprocessing variant encoded on train+validation only (no test)."""

    train: EncodedData
    y_train: LabelArray
    val: EncodedData
    y_val: LabelArray
    builder: MLPBuilder


def encode_trainval_variant(
    features: pd.DataFrame,
    labels: pd.Series,
    indices: SplitIndices,
    pay_as_categorical: bool,
    scaler_kind: Preprocessing,
    domain_features: bool,
) -> TrainValEncoding:
    """Fit on train, encode train+validation only — the test split is never touched."""
    preprocessor = TabularPreprocessor(
        pay_as_categorical=pay_as_categorical,
        scaler_kind=scaler_kind,
        domain_features=domain_features,
    )
    preprocessor.fit(features.iloc[indices.train])
    train = preprocessor.transform(features.iloc[indices.train])
    builder = MLPBuilder(
        n_numeric=preprocessor.n_numeric,
        cat_cardinalities=preprocessor.cat_cardinalities,
        num_bin_edges=quantile_bin_edges(train.X_num) if preprocessor.n_numeric else None,
    )
    return TrainValEncoding(
        train=train,
        y_train=labels.iloc[indices.train].to_numpy(),
        val=preprocessor.transform(features.iloc[indices.val]),
        y_val=labels.iloc[indices.val].to_numpy(),
        builder=builder,
    )


class TrainValEncodings:
    """Train/validation encodings per CASH variant (for the free-form LLM loop).

    Lets the LLM-designed loop evaluate ANY architecture over the full CASH space
    (any preprocessing, domain features, piecewise-linear embeddings) under its
    own preprocessing, scored on the validation split — without ever touching the
    test split.
    """

    def __init__(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        indices: SplitIndices,
        pay_as_categorical: bool,
    ) -> None:
        """Encode train+validation once per (preprocessing, domain-feature) variant."""
        self.variants: dict[tuple[Preprocessing, bool], TrainValEncoding] = {
            (scaler_kind, domain): encode_trainval_variant(
                features, labels, indices, pay_as_categorical, scaler_kind, domain
            )
            for scaler_kind in PREPROCESSING_VARIANTS
            for domain in DOMAIN_FEATURE_VARIANTS
        }

    def for_spec(self, spec: MLPSpec) -> TrainValEncoding:
        """Return the train/val encoding matching the spec's preprocessing choice."""
        return self.variants[(spec.preprocessing, spec.domain_features)]


class SplitEncodings:
    """Pre-encoded split for every preprocessing x domain-feature variant."""

    def __init__(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        indices: SplitIndices,
        pay_as_categorical: bool,
    ) -> None:
        """Encode the shared split once per CASH preprocessing variant."""
        self.variants: dict[tuple[Preprocessing, bool], SplitEncoding] = {
            (scaler_kind, domain): encode_variant(
                features, labels, indices, pay_as_categorical, scaler_kind, domain
            )
            for scaler_kind in PREPROCESSING_VARIANTS
            for domain in DOMAIN_FEATURE_VARIANTS
        }
        logger.info("Encoded %d preprocessing variants of the split", len(self.variants))

    def for_spec(self, spec: MLPSpec) -> SplitEncoding:
        """Return the encoding matching the spec's preprocessing choice."""
        return self.variants[(spec.preprocessing, spec.domain_features)]
