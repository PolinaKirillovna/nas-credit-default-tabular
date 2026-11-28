"""Build a PyTorch module from an :class:`MLPSpec`."""

from __future__ import annotations

import torch
from torch import nn

from nas_credit.models.spec import Activation, MLPSpec, Normalization, OptimizerType

ACTIVATION_MODULES: dict[Activation, type[nn.Module]] = {
    Activation.RELU: nn.ReLU,
    Activation.GELU: nn.GELU,
    Activation.SILU: nn.SiLU,
    Activation.TANH: nn.Tanh,
    Activation.LEAKY_RELU: nn.LeakyReLU,
}
SGD_MOMENTUM = 0.9


class TabularMLP(nn.Module):
    """MLP over scaled numeric features plus embedded categorical features."""

    def __init__(self, spec: MLPSpec, n_numeric: int, cat_cardinalities: tuple[int, ...]) -> None:
        """Assemble embeddings and the sequential body from the spec."""
        super().__init__()
        self.spec = spec
        self.embeddings = nn.ModuleList()
        input_dim = n_numeric
        if spec.use_embeddings and cat_cardinalities:
            for cardinality in cat_cardinalities:
                self.embeddings.append(nn.Embedding(cardinality, spec.embedding_dim))
            input_dim += spec.embedding_dim * len(cat_cardinalities)
        elif cat_cardinalities:
            # Categorical indices are fed through as raw numeric columns.
            input_dim += len(cat_cardinalities)

        blocks: list[nn.Module] = []
        width_in = input_dim
        for layer in spec.layers:
            blocks.append(nn.Linear(width_in, layer.width))
            if layer.normalization is Normalization.BATCH:
                blocks.append(nn.BatchNorm1d(layer.width))
            elif layer.normalization is Normalization.LAYER:
                blocks.append(nn.LayerNorm(layer.width))
            blocks.append(ACTIVATION_MODULES[layer.activation]())
            if layer.dropout > 0:
                blocks.append(nn.Dropout(layer.dropout))
            width_in = layer.width
        blocks.append(nn.Linear(width_in, 1))
        self.body = nn.Sequential(*blocks)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """Score a batch; ``x_num`` are scaled floats, ``x_cat`` integer indices."""
        parts = [x_num]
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

    def __init__(self, n_numeric: int, cat_cardinalities: tuple[int, ...]) -> None:
        """Remember the input shape every built model must accept."""
        self.n_numeric = n_numeric
        self.cat_cardinalities = cat_cardinalities

    def build(self, spec: MLPSpec) -> TabularMLP:
        """Instantiate a fresh, randomly initialised model for the spec."""
        return TabularMLP(spec, self.n_numeric, self.cat_cardinalities)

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
