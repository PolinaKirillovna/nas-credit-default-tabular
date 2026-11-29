"""Free-form LLM architecture search — no schema, no menu (brief item 9).

The LLM is given NOTHING about our search space, ``MLPSpec`` or encodings. For
each iteration it writes a complete, standalone PyTorch program — its own
``nn.Module``, its own preprocessing of the RAW features, its own training loop
and settings — stored verbatim in ``reports/llm_iterations/freeform_<n>.py``.
The architecture family (plain MLP, ResNet, FT-Transformer, TabTransformer,
Deep&Cross, ...) is entirely the LLM's choice; that freedom is the point. The
CASH-constrained MLP loop (:mod:`nas_credit.search.llm_search`) is kept only as
a comparison row.

Our harness enforces only the protocol, never the architecture:

* it hands the file the RAW train+validation frames (never test);
* a fixed CPU device and a seed;
* a wall-clock ``time_budget_s`` the file is asked to respect;
* and an adapter: the returned object must expose ``predict_proba`` and
  ``n_parameters`` so it drops into the shared benchmark.

Contract — each ``freeform_<n>.py`` MUST define::

    ARCHITECTURE_NAME: str
    def fit_predictor(X_train, y_train, X_val, y_val, seed, time_budget_s) -> Predictor

where ``Predictor`` has ``predict_proba(X) -> np.ndarray`` (P(default) per row)
and an ``n_parameters`` int. The file receives pandas frames with the original
mixed dtypes and may preprocess them however it likes.
"""

from __future__ import annotations

import importlib.util
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd
from sklearn.metrics import roc_auc_score

from nas_credit.arrays import FloatArray
from nas_credit.errors import SearchError

logger = logging.getLogger(__name__)


@runtime_checkable
class Predictor(Protocol):
    """Minimal fitted-model interface the LLM's code must return."""

    def predict_proba(self, features: pd.DataFrame) -> FloatArray:
        """Return P(default) for every row, shape ``(len(features),)``."""
        ...

    @property
    def n_parameters(self) -> int:
        """Trainable parameter count (for the results table)."""
        ...


class FitPredictor(Protocol):
    """The entry point every free-form iteration file must define."""

    def __call__(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
        seed: int,
        time_budget_s: float,
    ) -> Predictor:
        """Train on raw train+val (never test) and return a fitted predictor."""
        ...


@dataclass(frozen=True)
class FreeFormRecord:
    """One free-form iteration: where it came from and how it scored."""

    name: str
    architecture: str
    path: str
    val_roc_auc: float
    n_parameters: int
    fit_seconds: float


@dataclass(frozen=True)
class FreeFormResult:
    """Best free-form iteration plus the full history of the loop."""

    best: FreeFormRecord
    history: list[FreeFormRecord] = field(default_factory=list)


def load_fit_predictor(path: Path) -> tuple[FitPredictor, str]:
    """Import an LLM-authored iteration file and return its ``fit_predictor``.

    Args:
        path: Path to a ``freeform_<n>.py`` file.

    Returns:
        The ``fit_predictor`` callable and the file's ``ARCHITECTURE_NAME``.

    Raises:
        SearchError: If the file cannot be imported or lacks the contract.
    """
    module_spec = importlib.util.spec_from_file_location(path.stem, path)
    if module_spec is None or module_spec.loader is None:
        raise SearchError(f"Cannot import free-form iteration {path}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    if not hasattr(module, "fit_predictor"):
        raise SearchError(f"{path} does not define fit_predictor(...)")
    architecture = str(getattr(module, "ARCHITECTURE_NAME", path.stem))
    return module.fit_predictor, architecture


def iteration_files(iterations_dir: Path) -> list[Path]:
    """Return the ``freeform_<n>.py`` files in numeric order."""
    paths = sorted(
        iterations_dir.glob("freeform_*.py"),
        key=lambda path: int(path.stem.split("_")[-1]),
    )
    if not paths:
        raise SearchError(f"No freeform_*.py iterations in {iterations_dir}")
    return paths


class FreeFormLLMSearcher:
    """Run each LLM-authored PyTorch file on raw train/val; keep the best by val AUC."""

    def __init__(
        self,
        iterations_dir: Path,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
        seed: int,
        time_budget_s: float,
    ) -> None:
        """Store the raw train/val frames (never test) and the per-file budget."""
        self.iterations_dir = iterations_dir
        self.x_train, self.y_train = x_train, y_train
        self.x_val, self.y_val = x_val, y_val
        self.seed = seed
        self.time_budget_s = time_budget_s

    def evaluate_file(self, path: Path) -> FreeFormRecord:
        """Train one iteration file on train, score its validation ROC-AUC."""
        fit_predictor, architecture = load_fit_predictor(path)
        start = time.perf_counter()
        predictor = fit_predictor(
            self.x_train, self.y_train, self.x_val, self.y_val, self.seed, self.time_budget_s
        )
        fit_seconds = time.perf_counter() - start
        proba = predictor.predict_proba(self.x_val)
        val_roc_auc = float(roc_auc_score(self.y_val, proba))
        logger.info(
            "Free-form %s (%s): val ROC-AUC %.4f, %d params, %.0fs",
            path.stem,
            architecture,
            val_roc_auc,
            predictor.n_parameters,
            fit_seconds,
        )
        return FreeFormRecord(
            name=path.stem,
            architecture=architecture,
            path=str(path),
            val_roc_auc=val_roc_auc,
            n_parameters=int(predictor.n_parameters),
            fit_seconds=fit_seconds,
        )

    def search(self) -> FreeFormResult:
        """Evaluate every iteration file and return the best by validation ROC-AUC."""
        history = [self.evaluate_file(path) for path in iteration_files(self.iterations_dir)]
        best = max(history, key=lambda record: record.val_roc_auc)
        logger.info(
            "Free-form best: %s (%s) val %.4f", best.name, best.architecture, best.val_roc_auc
        )
        return FreeFormResult(best=best, history=history)


def score_on_test(
    path: Path,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    x_test: pd.DataFrame,
    seed: int,
    time_budget_s: float,
) -> tuple[FloatArray, int, float]:
    """Fit a free-form file (train/val only) and predict test — the benchmark adapter.

    Returns:
        ``(test P(default), n_parameters, fit_seconds)``. Test is used only for
        prediction here, after fitting on train+val, exactly like the other
        benchmark methods.
    """
    fit_predictor, unused_architecture = load_fit_predictor(path)
    start = time.perf_counter()
    predictor = fit_predictor(x_train, y_train, x_val, y_val, seed, time_budget_s)
    fit_seconds = time.perf_counter() - start
    return predictor.predict_proba(x_test), int(predictor.n_parameters), fit_seconds


def inference_ms_per_1k(predictor: Predictor, features: pd.DataFrame, repeats: int = 10) -> float:
    """Median wall-clock ms to score 1,000 rows with a fitted free-form predictor."""
    rows = min(1000, len(features))
    head = features.iloc[:rows]
    timings: list[float] = []
    for unused_repeat in range(repeats):
        tick = time.perf_counter()
        predictor.predict_proba(head)
        timings.append((time.perf_counter() - tick) * 1000.0)
    timings.sort()
    median = timings[len(timings) // 2]
    return float(median * (1000.0 / rows))
