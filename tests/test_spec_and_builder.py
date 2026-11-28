"""Unit tests for architecture specs and the PyTorch builder."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from nas_credit.errors import SpecValidationError
from nas_credit.models.builder import MLPBuilder
from nas_credit.models.spec import LayerSpec, MLPSpec, OptimizerType


def make_spec(**overrides: Any) -> MLPSpec:
    """Build a small two-layer spec with optional field overrides."""
    base: dict[str, Any] = {
        "name": "test",
        "layers": (LayerSpec(width=16), LayerSpec(width=8, dropout=0.2)),
    }
    base.update(overrides)
    return MLPSpec(**base)


def test_spec_dict_round_trip_preserves_equality() -> None:
    spec = make_spec()
    assert MLPSpec.from_dict(spec.to_dict()) == spec


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"layers": ()},
        {"learning_rate": 0.0},
        {"batch_size": 0},
    ],
)
def test_invalid_spec_raises(bad_kwargs: dict[str, Any]) -> None:
    with pytest.raises(SpecValidationError):
        make_spec(**bad_kwargs)


@pytest.mark.parametrize("bad_layer_kwargs", [{"width": 0}, {"width": 8, "dropout": 1.0}])
def test_invalid_layer_raises(bad_layer_kwargs: dict[str, Any]) -> None:
    with pytest.raises(SpecValidationError):
        LayerSpec(**bad_layer_kwargs)


def test_builder_forward_output_shape_matches_batch() -> None:
    builder = MLPBuilder(n_numeric=3, cat_cardinalities=(5, 7))
    model = builder.build(make_spec())
    output = model(torch.randn(10, 3), torch.randint(0, 5, (10, 2)))
    assert output.shape == (10,)
    assert model.n_parameters > 0


def test_builder_without_embeddings_accepts_categoricals_as_numeric() -> None:
    builder = MLPBuilder(n_numeric=3, cat_cardinalities=(5,))
    model = builder.build(make_spec(use_embeddings=False))
    output = model(torch.randn(4, 3), torch.randint(0, 5, (4, 1)))
    assert output.shape == (4,)


@pytest.mark.parametrize("optimizer_type", list(OptimizerType))
def test_optimizer_factory_builds_every_type(optimizer_type: OptimizerType) -> None:
    builder = MLPBuilder(n_numeric=2, cat_cardinalities=())
    model = builder.build(make_spec())
    optimizer = MLPBuilder.build_optimizer(model, make_spec(optimizer=optimizer_type))
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
