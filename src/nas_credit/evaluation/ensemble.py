"""Caruana ensemble selection over the top Optuna configs (brief item 5).

Greedy forward selection with replacement (Caruana et al. 2004, "Ensemble
Selection from Libraries of Models") builds a weighted ensemble from a library
of candidate architectures. Each candidate contributes its out-of-fold
prediction vector — predictions made only on rows it never trained on — so the
selection metric is an honest estimate and the ensemble weights are fitted
without touching the test split.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from nas_credit.arrays import FloatArray, LabelArray
from nas_credit.errors import NasCreditError
from nas_credit.models.spec import MLPSpec

logger = logging.getLogger(__name__)

DEFAULT_ROUNDS = 25
DEFAULT_INIT_K = 2


@dataclass(frozen=True)
class EnsembleDefinition:
    """A weighted set of member architectures selected by Caruana's method."""

    members: tuple[MLPSpec, ...]
    weights: tuple[float, ...]
    oof_roc_auc: float
    selection_rounds: int
    extra: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe dictionary of the ensemble definition."""
        return {
            "members": [spec.to_dict() for spec in self.members],
            "weights": list(self.weights),
            "oof_roc_auc": self.oof_roc_auc,
            "selection_rounds": self.selection_rounds,
            "extra": self.extra,
        }

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> EnsembleDefinition:
        """Rebuild an ensemble definition previously written by :meth:`to_dict`."""
        return EnsembleDefinition(
            members=tuple(MLPSpec.from_dict(member) for member in raw["members"]),
            weights=tuple(float(weight) for weight in raw["weights"]),
            oof_roc_auc=float(raw["oof_roc_auc"]),
            selection_rounds=int(raw["selection_rounds"]),
        )


def caruana_selection(
    oof_predictions: dict[str, FloatArray],
    y: LabelArray,
    n_rounds: int = DEFAULT_ROUNDS,
    init_k: int = DEFAULT_INIT_K,
) -> dict[str, float]:
    """Greedily select members (with replacement) to maximise OOF ROC-AUC.

    Args:
        oof_predictions: Candidate name -> its out-of-fold probability vector.
        y: Out-of-fold binary labels aligned with every prediction vector.
        n_rounds: Number of greedy additions after the warm start.
        init_k: Warm-start the ensemble with the ``init_k`` best single models.

    Returns:
        Candidate name -> normalised weight (selection count / total picks).

    Raises:
        NasCreditError: If the candidate library is empty.
    """
    if not oof_predictions:
        raise NasCreditError("Caruana selection needs at least one candidate")
    names = list(oof_predictions)
    singles = sorted(names, key=lambda name: roc_auc_score(y, oof_predictions[name]), reverse=True)
    picks: list[str] = singles[: max(1, min(init_k, len(singles)))]
    running = np.sum([oof_predictions[name] for name in picks], axis=0)

    for unused_round in range(n_rounds):
        best_name, best_score = names[0], -np.inf
        for name in names:
            blended = (running + oof_predictions[name]) / (len(picks) + 1)
            score = roc_auc_score(y, blended)
            if score > best_score:
                best_name, best_score = name, score
        picks.append(best_name)
        running = running + oof_predictions[best_name]

    counts = Counter(picks)
    total = sum(counts.values())
    weights = {name: count / total for name, count in counts.items()}
    logger.info(
        "Caruana selected %d distinct members over %d picks (OOF ROC-AUC %.4f)",
        len(weights),
        total,
        roc_auc_score(y, running / len(picks)),
    )
    return weights


def blend_predictions(
    predictions: dict[str, FloatArray], weights: dict[str, float]
) -> FloatArray:
    """Weighted average of member probability vectors."""
    blended: FloatArray = np.zeros_like(next(iter(predictions.values())), dtype=np.float64)
    for name, weight in weights.items():
        blended += weight * predictions[name]
    return blended
