"""Unit tests for NSGA-II production-point selection (brief item 4)."""

from __future__ import annotations

import pytest

from nas_credit.models.spec import LayerSpec, MLPSpec
from nas_credit.search.multiobjective import ParetoPoint, select_production_point


def point(cv_roc_auc: float, n_parameters: int) -> ParetoPoint:
    spec = MLPSpec(name=f"p{n_parameters}", layers=(LayerSpec(width=8),))
    return ParetoPoint(spec=spec, cv_roc_auc=cv_roc_auc, n_parameters=n_parameters)


def test_production_point_prefers_accurate_compact_model() -> None:
    front = (
        point(0.770, 2_000),
        point(0.780, 8_000),
        point(0.785, 200_000),
        point(0.787, 900_000),
    )

    chosen = select_production_point(front)

    # Median params = 104k; among the compact half (2k, 8k) the best CV is 0.780 at 8k.
    assert chosen.n_parameters == 8_000
    assert chosen.cv_roc_auc == pytest.approx(0.780)


def test_production_point_requires_nonempty_front() -> None:
    with pytest.raises(ValueError, match="empty Pareto front"):
        select_production_point(())
