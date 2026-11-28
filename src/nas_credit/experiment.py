"""Assemble the shared experiment context: data, splits, preprocessing."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from nas_credit.arrays import LabelArray
from nas_credit.config import ExperimentConfig
from nas_credit.data.loader import OpenMLLoader
from nas_credit.data.preprocessor import EncodedData, TabularPreprocessor
from nas_credit.data.splitter import SplitIndices, StratifiedSplitter
from nas_credit.models.builder import MLPBuilder

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExperimentData:
    """Everything a searcher or benchmark needs, preprocessed consistently.

    The preprocessor is fitted on the training split only; validation and test
    are transformed with the fitted parameters.
    """

    train: EncodedData
    y_train: LabelArray
    val: EncodedData
    y_val: LabelArray
    test: EncodedData
    y_test: LabelArray
    X_raw: pd.DataFrame
    y_raw: pd.Series
    indices: SplitIndices
    preprocessor: TabularPreprocessor

    @property
    def builder(self) -> MLPBuilder:
        """Model factory matching this data's input shape."""
        return MLPBuilder(
            n_numeric=self.preprocessor.n_numeric,
            cat_cardinalities=self.preprocessor.cat_cardinalities,
        )


def prepare_data(config: ExperimentConfig) -> ExperimentData:
    """Load, split and preprocess the dataset according to the config."""
    loader = OpenMLLoader(
        openml_id=config.data.openml_id,
        expected_name=config.data.expected_name,
        raw_dir=config.data.raw_dir,
    )
    X, y = loader.load()
    splitter = StratifiedSplitter(
        train_size=config.data.train_size,
        val_size=config.data.val_size,
        test_size=config.data.test_size,
        seed=config.data.split_seed,
        splits_dir=config.data.splits_dir,
    )
    indices = splitter.split(y)
    preprocessor = TabularPreprocessor(pay_as_categorical=config.data.pay_as_categorical)
    X_train = X.iloc[indices.train]
    preprocessor.fit(X_train)
    return ExperimentData(
        train=preprocessor.transform(X_train),
        y_train=y.iloc[indices.train].to_numpy(),
        val=preprocessor.transform(X.iloc[indices.val]),
        y_val=y.iloc[indices.val].to_numpy(),
        test=preprocessor.transform(X.iloc[indices.test]),
        y_test=y.iloc[indices.test].to_numpy(),
        X_raw=X,
        y_raw=y,
        indices=indices,
        preprocessor=preprocessor,
    )
