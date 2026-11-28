"""Stratified train/validation/test splitting with persisted indices.

The split indices are written to disk once and reused by every search method
(Optuna, Auto-PyTorch, LLM-guided), so all methods see exactly the same data.
The test split is never used before the final benchmark.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from nas_credit.arrays import IntArray
from nas_credit.errors import NasCreditError

logger = logging.getLogger(__name__)

SPLIT_SUM_TOLERANCE = 1e-9


@dataclass(frozen=True)
class SplitIndices:
    """Row indices of each split, in the original dataset order."""

    train: IntArray
    val: IntArray
    test: IntArray

    def save(self, path: Path) -> None:
        """Persist the indices as JSON so every method shares the same split."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "train": self.train.tolist(),
            "val": self.val.tolist(),
            "test": self.test.tolist(),
        }
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    @staticmethod
    def load(path: Path) -> SplitIndices:
        """Reload indices previously written by :meth:`save`."""
        with path.open(encoding="utf-8") as handle:
            raw = json.load(handle)
        return SplitIndices(
            train=np.asarray(raw["train"], dtype=np.int64),
            val=np.asarray(raw["val"], dtype=np.int64),
            test=np.asarray(raw["test"], dtype=np.int64),
        )


class StratifiedSplitter:
    """Produce (or reload) a stratified 70/15/15 split with a fixed seed."""

    def __init__(
        self, train_size: float, val_size: float, test_size: float, seed: int, splits_dir: Path
    ) -> None:
        """Validate fractions and compute the persistence path."""
        total = train_size + val_size + test_size
        if abs(total - 1.0) > SPLIT_SUM_TOLERANCE:
            raise NasCreditError(f"Split fractions must sum to 1, got {total}")
        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size
        self.seed = seed
        self.path = splits_dir / f"split_seed{seed}.json"

    def split(self, y: pd.Series) -> SplitIndices:
        """Return persisted indices if present, otherwise create and save them.

        Args:
            y: Binary target series; used for stratification only.
        """
        if self.path.exists():
            logger.info("Reusing persisted split %s", self.path)
            return SplitIndices.load(self.path)
        row_indices = np.arange(len(y))
        trainval_idx, test_idx = train_test_split(
            row_indices, test_size=self.test_size, stratify=y, random_state=self.seed
        )
        relative_val_share = self.val_size / (self.train_size + self.val_size)
        train_idx, val_idx = train_test_split(
            trainval_idx,
            test_size=relative_val_share,
            stratify=y.iloc[trainval_idx],
            random_state=self.seed,
        )
        indices = SplitIndices(
            train=np.sort(train_idx), val=np.sort(val_idx), test=np.sort(test_idx)
        )
        indices.save(self.path)
        logger.info(
            "Created split: train=%d val=%d test=%d (saved to %s)",
            len(indices.train),
            len(indices.val),
            len(indices.test),
            self.path,
        )
        return indices
