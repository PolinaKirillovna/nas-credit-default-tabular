"""Embeddings for numeric features (Gorishniy et al. 2022, brief item 2).

Two front-ends turn each raw scaled numeric feature into a learned vector
before the MLP body, following "On Embeddings for Numerical Features in
Tabular Deep Learning":

* :class:`PiecewiseLinearEmbedding` — a monotone "thermometer" encoding over
  quantile bins fitted on the training rows, then a shared linear projection.
* :class:`PeriodicEmbedding` — ``[sin(2*pi*c*x), cos(2*pi*c*x)]`` with learnable
  frequencies ``c``, then a shared linear projection.

The quantile bin edges are a property of the training data, so they are fitted
per fold and injected into the builder — the test split never influences them.
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np
import torch
from torch import nn

from nas_credit.arrays import FloatArray

PERIODIC_FREQUENCIES = 8
PERIODIC_INIT_SIGMA = 1.0
PLE_BINS = 8
EDGE_EPS = 1e-6
TWO_PI = 2.0 * np.pi


class NumericEmbedding(StrEnum):
    """Numeric-feature embedding front-end chosen by the search."""

    NONE = "none"
    PIECEWISE_LINEAR = "piecewise_linear"
    PERIODIC = "periodic"


def quantile_bin_edges(x_num: FloatArray, n_bins: int = PLE_BINS) -> FloatArray:
    """Fit ``n_bins`` quantile bin edges per numeric column from training rows.

    Args:
        x_num: Scaled numeric training matrix, shape ``(rows, features)``.
        n_bins: Number of bins (so ``n_bins + 1`` edges per feature).

    Returns:
        Edge matrix of shape ``(features, n_bins + 1)``; degenerate (constant)
        columns fall back to a unit-spaced grid so bins stay non-empty.
    """
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges: FloatArray = np.quantile(x_num, quantiles, axis=0).T.astype(np.float32)
    for feature in range(edges.shape[0]):
        if edges[feature, -1] - edges[feature, 0] < EDGE_EPS:
            edges[feature] = np.linspace(-1.0, 1.0, n_bins + 1, dtype=np.float32)
    return edges


class PiecewiseLinearEmbedding(nn.Module):
    """Quantile piecewise-linear encoding plus a shared linear projection."""

    def __init__(self, bin_edges: FloatArray, embedding_dim: int) -> None:
        """Register fixed bin edges and the shared projection weights."""
        super().__init__()
        edges = torch.from_numpy(np.ascontiguousarray(bin_edges, dtype=np.float32))
        self.register_buffer("left", edges[:, :-1])
        self.register_buffer("width", (edges[:, 1:] - edges[:, :-1]).clamp_min(EDGE_EPS))
        self.n_features = edges.shape[0]
        self.n_bins = edges.shape[1] - 1
        self.projection = nn.Linear(self.n_bins, embedding_dim)
        self.output_dim = self.n_features * embedding_dim

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        """Encode ``(batch, features)`` into ``(batch, features * embed)``."""
        ratios = (x_num.unsqueeze(-1) - self.left) / self.width
        encoded = ratios.clamp(0.0, 1.0)
        projected: torch.Tensor = self.projection(encoded)
        return projected.flatten(start_dim=1)


class PeriodicEmbedding(nn.Module):
    """Learnable Fourier-feature embedding plus a shared linear projection."""

    def __init__(
        self, n_features: int, embedding_dim: int, n_frequencies: int = PERIODIC_FREQUENCIES
    ) -> None:
        """Initialise per-feature frequencies and the shared projection."""
        super().__init__()
        self.frequencies = nn.Parameter(
            torch.randn(n_features, n_frequencies) * PERIODIC_INIT_SIGMA
        )
        self.projection = nn.Linear(2 * n_frequencies, embedding_dim)
        self.output_dim = n_features * embedding_dim

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        """Encode ``(batch, features)`` into ``(batch, features * embed)``."""
        angles = TWO_PI * x_num.unsqueeze(-1) * self.frequencies
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        projected: torch.Tensor = self.projection(fourier)
        return projected.flatten(start_dim=1)


def build_numeric_embedding(
    kind: NumericEmbedding,
    n_numeric: int,
    bin_edges: FloatArray | None,
    embedding_dim: int,
) -> tuple[nn.Module | None, int]:
    """Create the numeric embedding module and report its output width.

    Args:
        kind: Which front-end to build.
        n_numeric: Number of numeric columns.
        bin_edges: Quantile edges for the piecewise-linear encoding (required
            for that kind, ignored otherwise).
        embedding_dim: Per-feature embedding width.

    Returns:
        A ``(module, output_dim)`` pair; ``module`` is ``None`` and
        ``output_dim`` is ``n_numeric`` when ``kind`` is ``NONE``.
    """
    if kind is NumericEmbedding.NONE or n_numeric == 0:
        return None, n_numeric
    if kind is NumericEmbedding.PIECEWISE_LINEAR:
        if bin_edges is None:
            raise ValueError("Piecewise-linear embedding needs fitted bin edges")
        module = PiecewiseLinearEmbedding(bin_edges, embedding_dim)
        return module, module.output_dim
    periodic = PeriodicEmbedding(n_numeric, embedding_dim)
    return periodic, periodic.output_dim
