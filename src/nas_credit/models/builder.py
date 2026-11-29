"""Build a PyTorch module from an :class:`MLPSpec`.

The body topology is a search dimension (brief item 2): a plain feed-forward
stack or a residual stack (Gorishniy et al. 2021). Numeric features optionally
pass through a learned embedding front-end (:mod:`numeric_embeddings`) before
the body.
"""

from __future__ import annotations

import torch
from torch import nn

from nas_credit.arrays import FloatArray
from nas_credit.models.numeric_embeddings import build_numeric_embedding
from nas_credit.models.spec import (
    Activation,
    BlockType,
    LayerSpec,
    MLPSpec,
    Normalization,
    OptimizerType,
)

ACTIVATION_MODULES: dict[Activation, type[nn.Module]] = {
    Activation.RELU: nn.ReLU,
    Activation.GELU: nn.GELU,
    Activation.SILU: nn.SiLU,
    Activation.TANH: nn.Tanh,
    Activation.LEAKY_RELU: nn.LeakyReLU,
}
SGD_MOMENTUM = 0.9


def norm_module(normalization: Normalization, width: int) -> nn.Module | None:
    """Return the normalisation layer for a width, or ``None`` for no norm."""
    if normalization is Normalization.BATCH:
        return nn.BatchNorm1d(width)
    if normalization is Normalization.LAYER:
        return nn.LayerNorm(width)
    return None


def plain_body(input_dim: int, spec: MLPSpec) -> nn.Sequential:
    """Assemble a plain feed-forward stack ending in a single logit."""
    blocks: list[nn.Module] = []
    width_in = input_dim
    for layer in spec.layers:
        blocks.append(nn.Linear(width_in, layer.width))
        norm = norm_module(layer.normalization, layer.width)
        if norm is not None:
            blocks.append(norm)
        blocks.append(ACTIVATION_MODULES[layer.activation]())
        if layer.dropout > 0:
            blocks.append(nn.Dropout(layer.dropout))
        width_in = layer.width
    blocks.append(nn.Linear(width_in, 1))
    return nn.Sequential(*blocks)


class ResidualBlock(nn.Module):
    """Pre-norm residual block (norm -> linear -> act -> drop -> linear -> drop)."""

    def __init__(self, main_dim: int, layer: LayerSpec) -> None:
        """Build a bottleneck of hidden width ``layer.width`` around ``main_dim``."""
        super().__init__()
        norm = norm_module(layer.normalization, main_dim)
        self.norm: nn.Module = norm if norm is not None else nn.Identity()
        self.up = nn.Linear(main_dim, layer.width)
        self.activation = ACTIVATION_MODULES[layer.activation]()
        self.dropout = nn.Dropout(layer.dropout)
        self.down = nn.Linear(layer.width, main_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the transformed features back to the residual stream."""
        hidden = self.dropout(self.activation(self.up(self.norm(x))))
        updated: torch.Tensor = x + self.dropout(self.down(hidden))
        return updated


class ResidualBody(nn.Module):
    """Linear stem, a stack of residual blocks, then a logit head."""

    def __init__(self, input_dim: int, spec: MLPSpec) -> None:
        """Project to the main width given by the first layer, then stack blocks."""
        super().__init__()
        main_dim = spec.layers[0].width
        self.stem = nn.Linear(input_dim, main_dim)
        self.blocks = nn.ModuleList(ResidualBlock(main_dim, layer) for layer in spec.layers)
        self.head = nn.Linear(main_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the residual stack and return a single logit per row."""
        hidden = self.stem(x)
        for block in self.blocks:
            hidden = block(hidden)
        logit: torch.Tensor = self.head(hidden)
        return logit


def build_body(input_dim: int, spec: MLPSpec) -> nn.Module:
    """Select the body topology demanded by the spec."""
    if spec.block_type is BlockType.RESIDUAL:
        return ResidualBody(input_dim, spec)
    return plain_body(input_dim, spec)


class TabularMLP(nn.Module):
    """MLP over embedded numeric features plus embedded categorical features."""

    def __init__(
        self,
        spec: MLPSpec,
        n_numeric: int,
        cat_cardinalities: tuple[int, ...],
        num_bin_edges: FloatArray | None = None,
    ) -> None:
        """Assemble numeric/categorical front-ends and the body from the spec."""
        super().__init__()
        self.spec = spec
        self.numeric_embedding, numeric_dim = build_numeric_embedding(
            spec.numeric_embedding, n_numeric, num_bin_edges, spec.numeric_embedding_dim
        )
        self.embeddings = nn.ModuleList()
        input_dim = numeric_dim
        if spec.use_embeddings and cat_cardinalities:
            for cardinality in cat_cardinalities:
                self.embeddings.append(nn.Embedding(cardinality, spec.embedding_dim))
            input_dim += spec.embedding_dim * len(cat_cardinalities)
        elif cat_cardinalities:
            # Categorical indices are fed through as raw numeric columns.
            input_dim += len(cat_cardinalities)
        self.body = build_body(input_dim, spec)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """Score a batch; ``x_num`` are scaled floats, ``x_cat`` integer indices."""
        numeric = self.numeric_embedding(x_num) if self.numeric_embedding is not None else x_num
        parts = [numeric]
        if self.spec.use_embeddings and len(self.embeddings) > 0:
            parts += [embedding(x_cat[:, i]) for i, embedding in enumerate(self.embeddings)]
        elif x_cat.shape[1] > 0:
            parts.append(x_cat.float())
        logits: torch.Tensor = self.body(torch.cat(parts, dim=1))
        return logits.squeeze(-1)

    @property
    def n_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(parameter.numel() for parameter in self.parameters())


class MLPBuilder:
    """Factory turning specs into models and optimisers (dependency-injected)."""

    def __init__(
        self,
        n_numeric: int,
        cat_cardinalities: tuple[int, ...],
        num_bin_edges: FloatArray | None = None,
    ) -> None:
        """Remember the input shape (and PLE bin edges) every model must accept."""
        self.n_numeric = n_numeric
        self.cat_cardinalities = cat_cardinalities
        self.num_bin_edges = num_bin_edges

    def build(self, spec: MLPSpec) -> TabularMLP:
        """Instantiate a fresh, randomly initialised model for the spec."""
        return TabularMLP(spec, self.n_numeric, self.cat_cardinalities, self.num_bin_edges)

    @staticmethod
    def build_optimizer(model: nn.Module, spec: MLPSpec) -> torch.optim.Optimizer:
        """Create the optimiser described by the spec for the given model."""
        parameters = model.parameters()
        if spec.optimizer is OptimizerType.ADAM:
            return torch.optim.Adam(
                parameters, lr=spec.learning_rate, weight_decay=spec.weight_decay
            )
        if spec.optimizer is OptimizerType.ADAMW:
            return torch.optim.AdamW(
                parameters, lr=spec.learning_rate, weight_decay=spec.weight_decay
            )
        if spec.optimizer is OptimizerType.SGD:
            return torch.optim.SGD(
                parameters,
                lr=spec.learning_rate,
                momentum=SGD_MOMENTUM,
                weight_decay=spec.weight_decay,
            )
        return torch.optim.RMSprop(
            parameters, lr=spec.learning_rate, weight_decay=spec.weight_decay
        )
