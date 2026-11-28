"""Unit tests for the tabular preprocessor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nas_credit.data.preprocessor import TabularPreprocessor
from nas_credit.errors import NotFittedError


def test_transform_before_fit_raises(tiny_frame: tuple[pd.DataFrame, pd.Series]) -> None:
    features, unused_target = tiny_frame
    preprocessor = TabularPreprocessor()
    with pytest.raises(NotFittedError):
        preprocessor.transform(features)


def test_numeric_columns_are_standardised(tiny_frame: tuple[pd.DataFrame, pd.Series]) -> None:
    features, unused_target = tiny_frame
    encoded = TabularPreprocessor(pay_as_categorical=True).fit_transform(features)
    assert np.allclose(encoded.X_num.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(encoded.X_num.std(axis=0), 1.0, atol=1e-2)


def test_unseen_category_maps_to_reserved_index(
    tiny_frame: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, unused_target = tiny_frame
    preprocessor = TabularPreprocessor(pay_as_categorical=True)
    preprocessor.fit(features)
    modified = features.copy()
    modified.loc[modified.index[0], "x2"] = 99.0  # a level never seen during fit
    encoded = preprocessor.transform(modified)
    assert encoded.X_cat[0, 0] == 0


def test_cardinalities_reserve_unseen_bucket(
    tiny_frame: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, unused_target = tiny_frame
    preprocessor = TabularPreprocessor(pay_as_categorical=True)
    preprocessor.fit(features)
    n_levels_x2 = features["x2"].nunique()
    assert preprocessor.cat_cardinalities[0] == n_levels_x2 + 1
