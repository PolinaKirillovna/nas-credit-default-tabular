"""A serialisable, framework-agnostic description of an MLP architecture.

Every search method (Optuna, Auto-PyTorch import, LLM-guided design) produces
an :class:`MLPSpec`, so the final benchmark treats them identically.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from nas_credit.errors import SpecValidationError
from nas_credit.models.numeric_embeddings import NumericEmbedding


class Preprocessing(StrEnum):
    """Numeric preprocessing choice (CASH dimension, brief item 2)."""

    STANDARD = "standard"
    QUANTILE_NORMAL = "quantile_normal"


class BlockType(StrEnum):
    """Hidden-block topology (plain feed-forward vs residual, brief item 2)."""

    PLAIN = "plain"
    RESIDUAL = "residual"


class Activation(StrEnum):
    """Supported hidden-layer activation functions."""

    RELU = "relu"
    GELU = "gelu"
    SILU = "silu"
    TANH = "tanh"
    LEAKY_RELU = "leaky_relu"


class Normalization(StrEnum):
    """Per-layer normalisation choices."""

    NONE = "none"
    BATCH = "batch"
    LAYER = "layer"


class OptimizerType(StrEnum):
    """Supported gradient optimisers."""

    ADAM = "adam"
    ADAMW = "adamw"
    SGD = "sgd"
    RMSPROP = "rmsprop"


@dataclass(frozen=True)
class LayerSpec:
    """One hidden layer: width, activation, dropout and normalisation."""

    width: int
    activation: Activation = Activation.RELU
    dropout: float = 0.0
    normalization: Normalization = Normalization.NONE

    def __post_init__(self) -> None:
        """Validate numeric ranges."""
        if self.width < 1:
            raise SpecValidationError(f"Layer width must be positive, got {self.width}")
        if not 0.0 <= self.dropout < 1.0:
            raise SpecValidationError(f"Dropout must be in [0, 1), got {self.dropout}")

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> LayerSpec:
        """Build a layer spec from plain YAML/JSON values, coercing enums."""
        return LayerSpec(
            width=int(raw["width"]),
            activation=Activation(raw.get("activation", Activation.RELU)),
            dropout=float(raw.get("dropout", 0.0)),
            normalization=Normalization(raw.get("normalization", Normalization.NONE)),
        )


@dataclass(frozen=True)
class MLPSpec:
    """Full architecture plus optimisation recipe for one tabular MLP."""

    name: str
    layers: tuple[LayerSpec, ...]
    optimizer: OptimizerType = OptimizerType.ADAMW
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 256
    embedding_dim: int = 8
    use_embeddings: bool = True
    label_smoothing: float = 0.0
    preprocessing: Preprocessing = Preprocessing.STANDARD
    numeric_embedding: NumericEmbedding = NumericEmbedding.NONE
    numeric_embedding_dim: int = 4
    block_type: BlockType = BlockType.PLAIN
    domain_features: bool = False

    def __post_init__(self) -> None:
        """Validate the architecture as a whole."""
        if not self.layers:
            raise SpecValidationError("MLPSpec needs at least one hidden layer")
        if self.learning_rate <= 0:
            raise SpecValidationError("learning_rate must be positive")
        if self.batch_size < 1:
            raise SpecValidationError("batch_size must be positive")

    @property
    def depth(self) -> int:
        """Number of hidden layers."""
        return len(self.layers)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-safe dictionary (enums become their string values)."""
        return asdict(self)

    def to_json(self, path: Path) -> None:
        """Write the spec to a JSON file, creating parent directories."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> MLPSpec:
        """Build a spec from plain YAML/JSON values, coercing enum fields."""
        return MLPSpec(
            name=str(raw["name"]),
            layers=tuple(LayerSpec.from_dict(layer) for layer in raw["layers"]),
            optimizer=OptimizerType(raw.get("optimizer", OptimizerType.ADAMW)),
            learning_rate=float(raw.get("learning_rate", 1e-3)),
            weight_decay=float(raw.get("weight_decay", 0.0)),
            batch_size=int(raw.get("batch_size", 256)),
            embedding_dim=int(raw.get("embedding_dim", 8)),
            use_embeddings=bool(raw.get("use_embeddings", True)),
            label_smoothing=float(raw.get("label_smoothing", 0.0)),
            preprocessing=Preprocessing(raw.get("preprocessing", Preprocessing.STANDARD)),
            numeric_embedding=NumericEmbedding(
                raw.get("numeric_embedding", NumericEmbedding.NONE)
            ),
            numeric_embedding_dim=int(raw.get("numeric_embedding_dim", 4)),
            block_type=BlockType(raw.get("block_type", BlockType.PLAIN)),
            domain_features=bool(raw.get("domain_features", False)),
        )

    @staticmethod
    def from_json(path: Path) -> MLPSpec:
        """Load a spec previously written by :meth:`to_json`."""
        with path.open(encoding="utf-8") as handle:
            raw: dict[str, Any] = json.load(handle)
        return MLPSpec.from_dict(raw)


@dataclass(frozen=True)
class TrialRecord:
    """One completed search trial: the spec plus its validation score."""

    spec: MLPSpec
    val_roc_auc: float
    train_seconds: float
    epochs_run: int
    extra: dict[str, Any] = field(default_factory=dict)
