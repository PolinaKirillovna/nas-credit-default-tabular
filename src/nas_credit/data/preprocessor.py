"""Feature preprocessing fitted on the training split only.

The credit-default dataset mixes numeric amounts (LIMIT_BAL, BILL_AMT*,
PAY_AMT*), small ordinal codes (PAY_0..PAY_6 repayment status) and nominal
codes (SEX, EDUCATION, MARRIAGE). The PAY_* columns can be treated either as
numeric ordinals or as categorical indices for embeddings — this is a config
choice (``pay_as_categorical``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from nas_credit.arrays import FloatArray, IntArray
from nas_credit.errors import NotFittedError
from nas_credit.models.spec import Preprocessing

logger = logging.getLogger(__name__)

# OpenML 42477 ships anonymised column names x1..x23 in the original paper order.
NOMINAL_COLUMNS = ("x2", "x3", "x4")  # SEX, EDUCATION, MARRIAGE
PAY_STATUS_COLUMNS = ("x6", "x7", "x8", "x9", "x10", "x11")  # PAY_0..PAY_6
LIMIT_COLUMN = "x1"  # LIMIT_BAL
BILL_COLUMNS = ("x12", "x13", "x14", "x15", "x16", "x17")  # BILL_AMT1..6
PAY_AMOUNT_COLUMNS = ("x18", "x19", "x20", "x21", "x22", "x23")  # PAY_AMT1..6
UNSEEN_CATEGORY_INDEX = 0
RATIO_EPS = 1.0
QUANTILE_MAX_SUBSAMPLE = 100_000


def add_domain_features(features: pd.DataFrame) -> pd.DataFrame:
    """Append credit-domain numeric features when their sources are present.

    Adds credit utilisation (BILL_AMT/LIMIT_BAL), payment ratios
    (PAY_AMT/BILL_AMT) and repayment-delay counts (brief item 2). Each feature
    is only added when the raw columns it needs exist, so the function is safe
    on reduced frames (e.g. the synthetic test fixture).

    Args:
        features: Raw feature frame.

    Returns:
        A copy of ``features`` with the engineered columns appended.
    """
    enriched = features.copy()
    bills = [c for c in BILL_COLUMNS if c in features.columns]
    amounts = [c for c in PAY_AMOUNT_COLUMNS if c in features.columns]
    statuses = [c for c in PAY_STATUS_COLUMNS if c in features.columns]
    if LIMIT_COLUMN in features.columns and bills:
        limit = features[LIMIT_COLUMN].abs() + RATIO_EPS
        enriched["util_mean"] = features[bills].mean(axis=1) / limit
        enriched["util_max"] = features[bills].max(axis=1) / limit
    if bills and amounts:
        bill_sum = features[bills].sum(axis=1).abs() + RATIO_EPS
        enriched["pay_ratio_mean"] = features[amounts].sum(axis=1) / bill_sum
    if statuses:
        status = features[statuses]
        enriched["delayed_count"] = (status > 0).sum(axis=1).astype(float)
        enriched["max_delay"] = status.max(axis=1).astype(float)
    return enriched


READABLE_NAMES = {
    "x1": "LIMIT_BAL",
    "x2": "SEX",
    "x3": "EDUCATION",
    "x4": "MARRIAGE",
    "x5": "AGE",
    "x6": "PAY_0",
    "x7": "PAY_2",
    "x8": "PAY_3",
    "x9": "PAY_4",
    "x10": "PAY_5",
    "x11": "PAY_6",
    "x12": "BILL_AMT1",
    "x13": "BILL_AMT2",
    "x14": "BILL_AMT3",
    "x15": "BILL_AMT4",
    "x16": "BILL_AMT5",
    "x17": "BILL_AMT6",
    "x18": "PAY_AMT1",
    "x19": "PAY_AMT2",
    "x20": "PAY_AMT3",
    "x21": "PAY_AMT4",
    "x22": "PAY_AMT5",
    "x23": "PAY_AMT6",
}


@dataclass(frozen=True)
class EncodedData:
    """Dense numeric matrix plus categorical index columns for embeddings."""

    X_num: FloatArray
    X_cat: IntArray
    cat_cardinalities: tuple[int, ...]


class TabularPreprocessor:
    """Standard-scale numeric columns and integer-encode categorical ones.

    Fit exclusively on the training split; transform is applied to val/test.
    Unseen categorical levels at transform time map to a reserved index 0.
    """

    def __init__(
        self,
        pay_as_categorical: bool = True,
        scaler_kind: Preprocessing = Preprocessing.STANDARD,
        domain_features: bool = False,
    ) -> None:
        """Choose PAY_* encoding, numeric scaler and domain-feature expansion.

        Args:
            pay_as_categorical: Embed PAY_* status codes instead of scaling them.
            scaler_kind: Standard scaling or rank-based quantile-normal scaling.
            domain_features: Append the credit-domain engineered features.
        """
        self.pay_as_categorical = pay_as_categorical
        self.scaler_kind = scaler_kind
        self.domain_features = domain_features
        self.scaler = self.make_scaler(scaler_kind)
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.cat_maps: dict[str, dict[float, int]] = {}
        self.fitted = False

    @staticmethod
    def make_scaler(scaler_kind: Preprocessing) -> StandardScaler | QuantileTransformer:
        """Instantiate the numeric scaler for the chosen preprocessing."""
        if scaler_kind is Preprocessing.QUANTILE_NORMAL:
            return QuantileTransformer(
                output_distribution="normal", subsample=QUANTILE_MAX_SUBSAMPLE, random_state=0
            )
        return StandardScaler()

    def engineer(self, features: pd.DataFrame) -> pd.DataFrame:
        """Apply the optional domain-feature expansion."""
        return add_domain_features(features) if self.domain_features else features

    @property
    def cat_cardinalities(self) -> tuple[int, ...]:
        """Embedding rows per categorical column (incl. the unseen bucket)."""
        self.ensure_fitted()
        return tuple(len(self.cat_maps[column]) + 1 for column in self.cat_cols)

    @property
    def n_numeric(self) -> int:
        """Number of numeric feature columns."""
        self.ensure_fitted()
        return len(self.num_cols)

    def fit(self, X: pd.DataFrame) -> TabularPreprocessor:
        """Learn column roles, category maps and scaling from training rows."""
        X = self.engineer(X)
        self.cat_cols = list(NOMINAL_COLUMNS)
        if self.pay_as_categorical:
            self.cat_cols += [c for c in PAY_STATUS_COLUMNS if c in X.columns]
        self.num_cols = [c for c in X.columns if c not in self.cat_cols]
        for column in self.cat_cols:
            levels = sorted(pd.unique(X[column].astype(float)))
            # Index 0 is reserved for categories unseen during fit.
            self.cat_maps[column] = {level: i + 1 for i, level in enumerate(levels)}
        self.scaler.fit(X[self.num_cols].astype(np.float64))
        self.fitted = True
        logger.info(
            "Preprocessor fitted: %d numeric, %d categorical columns",
            len(self.num_cols),
            len(self.cat_cols),
        )
        return self

    def transform(self, X: pd.DataFrame) -> EncodedData:
        """Encode a frame with the parameters learned in :meth:`fit`."""
        self.ensure_fitted()
        X = self.engineer(X)
        X_num = self.scaler.transform(X[self.num_cols].astype(np.float64)).astype(np.float32)
        cat_arrays = []
        for column in self.cat_cols:
            mapping = self.cat_maps[column]
            encoded = (
                X[column]
                .astype(float)
                .map(lambda value, m=mapping: m.get(value, UNSEEN_CATEGORY_INDEX))
            )
            cat_arrays.append(encoded.to_numpy(np.int64))
        X_cat = (
            np.stack(cat_arrays, axis=1) if cat_arrays else np.zeros((len(X), 0), dtype=np.int64)
        )
        return EncodedData(X_num=X_num, X_cat=X_cat, cat_cardinalities=self.cat_cardinalities)

    def fit_transform(self, X: pd.DataFrame) -> EncodedData:
        """Fit on the frame and immediately transform it (training split only)."""
        return self.fit(X).transform(X)

    def ensure_fitted(self) -> None:
        """Raise :class:`NotFittedError` when used before fitting."""
        if not self.fitted:
            raise NotFittedError("TabularPreprocessor must be fitted before use")
