"""LLM-guided architecture search (free-form, no schema restriction).

The LLM (run as a clean, separate role; see ``reports/llm_iterations.md``)
receives only a textual description of the dataset and the validation score of
its previous proposal — never the data itself and never test results. It may
design ANY architecture over the full CASH space (depth, per-layer width /
activation / dropout / normalization, plain or residual blocks, numeric
embeddings, preprocessing, domain features, optimiser and regularisation): the
``MLPSpec`` is a faithful transcription of its free-form proposal, not a fixed
template. Each proposal is stored in ``reports/llm_iterations/`` and this
searcher trains them in order, evaluating each under ITS OWN preprocessing on
the validation split (test is never touched), mirroring the feedback loop.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from nas_credit.config import TrainingConfig
from nas_credit.data.splitter import SplitIndices
from nas_credit.errors import SearchError
from nas_credit.evaluation.split_encoding import TrainValEncodings
from nas_credit.models.spec import MLPSpec
from nas_credit.search.base import ArchitectureSearcher, SearchResult
from nas_credit.training.trainer import Trainer

logger = logging.getLogger(__name__)


class LLMGuidedSearcher(ArchitectureSearcher):
    """Train the sequence of LLM-proposed specs and keep the best by val score."""

    def __init__(
        self,
        iterations_dir: Path,
        training: TrainingConfig,
        features: pd.DataFrame,
        labels: pd.Series,
        indices: SplitIndices,
        pay_as_categorical: bool,
        seed: int = 42,
    ) -> None:
        """Inject the iteration directory and build per-variant train/val encodings."""
        self.iterations_dir = iterations_dir
        self.training = training
        self.seed = seed
        self.encodings = TrainValEncodings(features, labels, indices, pay_as_categorical)

    @property
    def name(self) -> str:
        """Method name used in result tables."""
        return "llm_guided"

    def load_specs(self) -> list[MLPSpec]:
        """Load iteration YAMLs in numeric order (iteration_1, ..., iteration_10)."""
        paths = sorted(
            self.iterations_dir.glob("iteration_*.yaml"),
            key=lambda path: int(path.stem.split("_")[-1]),
        )
        if not paths:
            raise SearchError(f"No iteration specs found in {self.iterations_dir}")
        specs = []
        for path in paths:
            with path.open(encoding="utf-8") as handle:
                raw: dict[str, Any] = yaml.safe_load(handle)
            raw.setdefault("name", path.stem)
            specs.append(MLPSpec.from_dict(raw))
        return specs

    def search(self) -> SearchResult:
        """Replay every LLM iteration and return the best one."""
        trainer = Trainer(
            max_epochs=self.training.max_epochs,
            patience=self.training.patience,
            eval_batch_size=self.training.eval_batch_size,
            device=self.training.device,
        )
        history: list[dict[str, Any]] = []
        best_spec: MLPSpec | None = None
        best_score = -float(np.inf)
        start = time.perf_counter()
        for iteration, spec in enumerate(self.load_specs(), start=1):
            encoding = self.encodings.for_spec(spec)
            model = encoding.builder.build(spec)
            result = trainer.fit(
                model,
                encoding.train,
                encoding.y_train,
                encoding.val,
                encoding.y_val,
                seed=self.seed,
            )
            logger.info(
                "LLM iteration %d (%s): val ROC-AUC %.4f",
                iteration,
                spec.name,
                result.best_val_score,
            )
            history.append(
                {
                    "number": iteration,
                    "state": "COMPLETE",
                    "value": result.best_val_score,
                    "params": spec.to_dict(),
                    "epochs_run": result.epochs_run,
                    "train_seconds": result.train_seconds,
                }
            )
            if result.best_val_score > best_score:
                best_score = result.best_val_score
                best_spec = spec
        if best_spec is None:
            raise SearchError("LLM-guided search finished without a single result")
        return SearchResult(
            method=self.name,
            best_spec=best_spec,
            best_val_score=float(best_score),
            n_trials=len(history),
            search_seconds=time.perf_counter() - start,
            history=history,
        )
