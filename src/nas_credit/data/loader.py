"""Download and cache the dataset from OpenML."""

from __future__ import annotations

import logging
from pathlib import Path

import openml
import pandas as pd

from nas_credit.errors import DatasetMismatchError

logger = logging.getLogger(__name__)


class OpenMLLoader:
    """Fetch a dataset by OpenML id, verify its name and cache it as parquet.

    Raw data is never committed: the cache directory is git-ignored.
    """

    def __init__(self, openml_id: int, expected_name: str, raw_dir: Path) -> None:
        """Store the dataset identity and the cache location."""
        self.openml_id = openml_id
        self.expected_name = expected_name
        self.raw_dir = raw_dir

    @property
    def cache_path(self) -> Path:
        """Location of the cached parquet file."""
        return self.raw_dir / f"openml_{self.openml_id}.parquet"

    def load(self) -> tuple[pd.DataFrame, pd.Series]:
        """Return features and binary target, downloading on first use."""
        if self.cache_path.exists():
            logger.info("Loading cached dataset from %s", self.cache_path)
            frame = pd.read_parquet(self.cache_path)
        else:
            frame = self.download()
        target = frame["target"].astype(int)
        features = frame.drop(columns=["target"])
        return features, target

    def download(self) -> pd.DataFrame:
        """Fetch from OpenML, verify the resolved name, cache and return."""
        logger.info("Downloading OpenML dataset %d", self.openml_id)
        dataset = openml.datasets.get_dataset(
            self.openml_id, download_data=True, download_qualities=False
        )
        resolved = dataset.name.lower().replace("_", "-")
        expected = self.expected_name.lower()
        if expected not in resolved and resolved not in expected:
            raise DatasetMismatchError(
                f"OpenML id {self.openml_id} resolved to {dataset.name!r}, "
                f"expected {self.expected_name!r}"
            )
        features, target, unused_mask, unused_names = dataset.get_data(
            target=dataset.default_target_attribute, dataset_format="dataframe"
        )
        if not isinstance(features, pd.DataFrame):
            raise DatasetMismatchError("OpenML did not return a dataframe payload")
        frame = features.copy()
        frame["target"] = pd.Series(target).astype("category").cat.codes
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        # Parquet keeps dtypes; categorical columns survive a round-trip.
        frame.to_parquet(self.cache_path)
        logger.info("Cached %d rows to %s", len(frame), self.cache_path)
        return frame
