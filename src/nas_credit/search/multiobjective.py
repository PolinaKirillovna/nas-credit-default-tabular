"""Multi-objective architecture search with NSGA-II (brief item 4).

A second study optimises two competing objectives — maximise mean 5-fold CV
ROC-AUC and minimise model size (parameter count, a deterministic latency
proxy) — with Optuna's ``NSGAIISampler``. The non-dominated set is the Pareto
front; a single "production" point is picked from it as the most accurate
compact architecture. Multi-objective studies do not support pruning, so each
trial runs the full CV evaluation at a reduced epoch budget.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import optuna
import pandas as pd

from nas_credit.config import MultiObjectiveConfig, TrainingConfig
from nas_credit.evaluation.cross_validation import CrossValidatedEvaluator, FoldLibrary
from nas_credit.models.spec import MLPSpec
from nas_credit.search.optuna_search import sample_spec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParetoPoint:
    """One non-dominated architecture: its CV score and parameter count."""

    spec: MLPSpec
    cv_roc_auc: float
    n_parameters: int


@dataclass(frozen=True)
class MultiObjectiveResult:
    """Pareto front, the chosen production point and the full search history."""

    pareto_front: tuple[ParetoPoint, ...]
    production: ParetoPoint
    search_seconds: float
    history: list[dict[str, Any]] = field(default_factory=list)


def select_production_point(front: tuple[ParetoPoint, ...]) -> ParetoPoint:
    """Pick the most accurate architecture among the smaller-than-median half.

    Choosing from the compact half of the front turns the accuracy/size
    trade-off into a deployable default: the best ranking quality that still
    keeps the model small (brief item 4).
    """
    if not front:
        raise ValueError("Cannot pick a production point from an empty Pareto front")
    median_params = float(np.median([point.n_parameters for point in front]))
    compact = [point for point in front if point.n_parameters <= median_params]
    return max(compact, key=lambda point: point.cv_roc_auc)


class MultiObjectiveSearcher:
    """NSGA-II search over the shared CASH space, scoring accuracy and size."""

    def __init__(
        self,
        config: MultiObjectiveConfig,
        training: TrainingConfig,
        features: pd.DataFrame,
        labels: pd.Series,
        pay_as_categorical: bool,
        seed: int = 42,
    ) -> None:
        """Build the CV fold library once and reuse it for every trial."""
        self.config = config
        self.seed = seed
        self.library = FoldLibrary(
            features, labels, config.n_folds, config.sampler_seed, pay_as_categorical
        )
        self.evaluator = CrossValidatedEvaluator(
            self.library, config.max_epochs, config.patience, training.device
        )

    def objective(self, trial: optuna.trial.Trial) -> tuple[float, float]:
        """Return (mean CV ROC-AUC, log10 parameter count) for a sampled spec."""
        spec = sample_spec(trial)
        result = self.evaluator.evaluate(spec, self.seed)
        n_parameters = self.library.for_spec(spec)[0].builder.build(spec).n_parameters
        trial.set_user_attr("spec", spec.to_dict())
        trial.set_user_attr("cv_roc_auc", result.mean_val_score)
        trial.set_user_attr("n_parameters", n_parameters)
        return result.mean_val_score, math.log10(n_parameters)

    def search(self) -> MultiObjectiveResult:
        """Run the NSGA-II study and extract the Pareto front."""
        study = optuna.create_study(
            study_name=self.config.study_name,
            directions=["maximize", "minimize"],
            sampler=optuna.samplers.NSGAIISampler(seed=self.config.sampler_seed),
        )
        start = time.perf_counter()
        study.optimize(
            self.objective,
            n_trials=self.config.n_trials,
            timeout=self.config.timeout_s,
            show_progress_bar=False,
        )
        elapsed = time.perf_counter() - start

        front = tuple(
            ParetoPoint(
                spec=MLPSpec.from_dict(
                    {**trial.user_attrs["spec"], "name": f"nsga_trial{trial.number}"}
                ),
                cv_roc_auc=float(trial.user_attrs["cv_roc_auc"]),
                n_parameters=int(trial.user_attrs["n_parameters"]),
            )
            for trial in sorted(study.best_trials, key=lambda t: t.user_attrs["n_parameters"])
        )
        production = select_production_point(front)
        history = [
            {
                "number": trial.number,
                "state": trial.state.name,
                "cv_roc_auc": trial.user_attrs.get("cv_roc_auc"),
                "n_parameters": trial.user_attrs.get("n_parameters"),
                "params": trial.params,
                "spec": trial.user_attrs.get("spec"),
            }
            for trial in study.trials
        ]
        logger.info(
            "NSGA-II done: %d trials, %d Pareto points, production %d params @ CV %.4f",
            len(study.trials),
            len(front),
            production.n_parameters,
            production.cv_roc_auc,
        )
        return MultiObjectiveResult(
            pareto_front=front,
            production=production,
            search_seconds=elapsed,
            history=history,
        )
