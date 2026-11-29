"""Unit tests for Caruana ensemble selection (brief item 5)."""

from __future__ import annotations

import numpy as np
import pytest

from nas_credit.errors import NasCreditError
from nas_credit.evaluation.ensemble import (
    EnsembleDefinition,
    blend_predictions,
    caruana_selection,
)
from nas_credit.models.spec import BlockType, LayerSpec, MLPSpec


def make_oof() -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    strong = np.clip(y + rng.normal(0, 0.3, size=200), 0, 1)
    weak = np.clip(y + rng.normal(0, 1.2, size=200), 0, 1)
    noise = rng.uniform(0, 1, size=200)
    return {"strong": strong, "weak": weak, "noise": noise}, y


def test_caruana_weights_sum_to_one_and_favour_strong() -> None:
    oof, y = make_oof()

    weights = caruana_selection(oof, y, n_rounds=20, init_k=1)

    assert abs(sum(weights.values()) - 1.0) < 1e-9
    assert all(weight >= 0.0 for weight in weights.values())
    assert weights["strong"] == max(weights.values())


def test_blend_predictions_is_convex_combination() -> None:
    oof, unused_labels = make_oof()
    weights = {"strong": 0.7, "weak": 0.3}

    blended = blend_predictions({k: oof[k] for k in weights}, weights)

    expected = 0.7 * oof["strong"] + 0.3 * oof["weak"]
    assert np.allclose(blended, expected)


def test_caruana_rejects_empty_library() -> None:
    with pytest.raises(NasCreditError):
        caruana_selection({}, np.zeros(3, dtype=int))


def test_ensemble_definition_roundtrips() -> None:
    members = (
        MLPSpec(name="m0", layers=(LayerSpec(width=16),), block_type=BlockType.RESIDUAL),
        MLPSpec(name="m1", layers=(LayerSpec(width=8), LayerSpec(width=4))),
    )
    definition = EnsembleDefinition(
        members=members, weights=(0.6, 0.4), oof_roc_auc=0.78, selection_rounds=2
    )

    restored = EnsembleDefinition.from_dict(definition.to_dict())

    assert [spec.name for spec in restored.members] == ["m0", "m1"]
    assert restored.members[0].block_type is BlockType.RESIDUAL
    assert restored.weights == (0.6, 0.4)
    assert restored.oof_roc_auc == pytest.approx(0.78)
