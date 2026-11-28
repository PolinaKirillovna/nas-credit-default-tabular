"""Shared fixtures: a tiny synthetic dataset shaped like the credit data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nas_credit.data.preprocessor import EncodedData, TabularPreprocessor


@pytest.fixture(scope="session")
def tiny_frame() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(
        {
            "x1": rng.normal(50_000, 20_000, n),
            "x2": rng.choice([1.0, 2.0], n),
            "x3": rng.choice([1.0, 2.0, 3.0, 4.0], n),
            "x4": rng.choice([1.0, 2.0, 3.0], n),
            "x5": rng.integers(21, 70, n).astype(float),
            "x6": rng.choice([-1.0, 0.0, 1.0, 2.0], n),
            "x12": rng.normal(10_000, 5_000, n),
        }
    )
    logits = 0.8 * (X["x6"] > 0).astype(float) + 0.2 * rng.normal(size=n)
    y = pd.Series((logits > 0.5).astype(int))
    return X, y


@pytest.fixture(scope="session")
def encoded(tiny_frame: tuple[pd.DataFrame, pd.Series]) -> tuple[EncodedData, np.ndarray]:
    X, y = tiny_frame
    pre = TabularPreprocessor(pay_as_categorical=True)
    return pre.fit_transform(X), y.to_numpy()
