"""Tests for the free-form LLM harness contract (brief item 9)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from nas_credit.errors import SearchError
from nas_credit.search.freeform import (
    FreeFormLLMSearcher,
    iteration_files,
    load_fit_predictor,
    score_on_test,
)

CONSTANT_FILE = """
import numpy as np
ARCHITECTURE_NAME = "constant-prior"
class Fitted:
    n_parameters = 1
    def __init__(self, prior): self.prior = prior
    def predict_proba(self, features): return np.full(len(features), self.prior)
def fit_predictor(x_train, y_train, x_val, y_val, seed, time_budget_s):
    return Fitted(float(y_train.mean()))
"""

FEATURE_FILE = """
import numpy as np
ARCHITECTURE_NAME = "single-feature-rule"
class Fitted:
    n_parameters = 2
    def __init__(self, column): self.column = column
    def predict_proba(self, features):
        values = features[self.column].to_numpy(dtype=float)
        return (values - values.min()) / (values.ptp() + 1e-9)
def fit_predictor(x_train, y_train, x_val, y_val, seed, time_budget_s):
    return Fitted("signal")
"""


def write_iterations(directory: Path) -> None:
    (directory / "freeform_1.py").write_text(CONSTANT_FILE, encoding="utf-8")
    (directory / "freeform_2.py").write_text(FEATURE_FILE, encoding="utf-8")


def make_frame() -> tuple[pd.DataFrame, pd.Series]:
    labels = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
    frame = pd.DataFrame({"signal": [0.0, 1.0, 0.1, 0.9, 0.0, 1.0, 0.2, 0.8]})
    return frame, labels


def test_iteration_files_sorted_numerically(tmp_path: Path) -> None:
    for index in (1, 2, 10):
        (tmp_path / f"freeform_{index}.py").write_text(CONSTANT_FILE, encoding="utf-8")
    names = [path.stem for path in iteration_files(tmp_path)]
    assert names == ["freeform_1", "freeform_2", "freeform_10"]


def test_missing_contract_raises(tmp_path: Path) -> None:
    (tmp_path / "freeform_1.py").write_text("ARCHITECTURE_NAME = 'x'\n", encoding="utf-8")
    with pytest.raises(SearchError):
        load_fit_predictor(tmp_path / "freeform_1.py")


def test_searcher_picks_best_by_val_auc(tmp_path: Path) -> None:
    write_iterations(tmp_path)
    frame, labels = make_frame()
    searcher = FreeFormLLMSearcher(
        tmp_path, frame, labels, frame, labels, seed=0, time_budget_s=5.0
    )

    result = searcher.search()

    assert len(result.history) == 2
    assert result.best.name == "freeform_2"  # the feature rule beats the constant prior
    assert result.best.val_roc_auc > 0.9


def test_score_on_test_uses_only_fit_on_trainval(tmp_path: Path) -> None:
    write_iterations(tmp_path)
    frame, labels = make_frame()
    predictor, proba, fit_seconds = score_on_test(
        tmp_path / "freeform_2.py", frame, labels, frame, labels, frame, seed=0, time_budget_s=5.0
    )
    assert len(proba) == len(frame)
    assert predictor.n_parameters == 2
    assert fit_seconds >= 0.0
