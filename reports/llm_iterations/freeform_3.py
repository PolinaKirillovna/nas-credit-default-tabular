"""Free-form LLM iteration 3 — Gated Residual Network (verbatim, LLM-authored).

Role: Claude (via Claude Code), designing freely. Authored AFTER seeing the real
full-data feedback from iterations 1-2 (prompt_freeform_3.md): FT-Transformer
val 0.7850 but slow (283 s) and overfits late; DCNv2 val 0.7809 and overfits by
epoch 4; validation saturates ~0.78-0.785. The lesson I take: capacity is not the
bottleneck — stable, well-regularised training is. So I drop attention and
explicit crossing for a stack of **Gated Residual Network (GRN) blocks** (as in
the Temporal Fusion Transformer, Lim et al. 2021): each block is a gated residual
unit — ELU dense, dropout, a GLU gate that learns how much of the transformed
signal to admit, and a LayerNorm skip connection. Gating gives soft feature/unit
selection and makes training stable; LayerNorm + dropout curb overfitting; it is
far cheaper than attention. I do my own preprocessing (standardize numerics,
embed low-cardinality columns).
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

ARCHITECTURE_NAME = "Gated Residual Network (GRN/GLU blocks, TFT-style)"
logger = logging.getLogger(__name__)

CATEGORICAL_MAX_UNIQUE = 15
EMBED_DIM = 8
HIDDEN = 128
N_BLOCKS = 4
DROPOUT = 0.35
MAX_EPOCHS = 80
PATIENCE = 10
BATCH_SIZE = 256
LR = 1.5e-3
WEIGHT_DECAY = 3e-5


def infer_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric, categorical = [], []
    for column in frame.columns:
        bucket = categorical if frame[column].nunique() <= CATEGORICAL_MAX_UNIQUE else numeric
        bucket.append(column)
    return numeric, categorical


class Encoder:
    """Standardize numerics, integer-index categoricals; fit on train only."""

    def __init__(self, numeric: list[str], categorical: list[str]) -> None:
        self.numeric = numeric
        self.categorical = categorical
        self.mean: dict[str, float] = {}
        self.std: dict[str, float] = {}
        self.maps: dict[str, dict[float, int]] = {}

    def fit(self, frame: pd.DataFrame) -> "Encoder":
        for column in self.numeric:
            values = frame[column].astype(float)
            self.mean[column] = float(values.mean())
            self.std[column] = float(values.std() or 1.0)
        for column in self.categorical:
            self.maps[column] = {
                level: i + 1 for i, level in enumerate(sorted(frame[column].astype(float).unique()))
            }
        return self

    def cardinalities(self) -> list[int]:
        return [len(self.maps[column]) + 1 for column in self.categorical]

    def transform(self, frame: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        if self.numeric:
            num = np.stack(
                [
                    (frame[c].astype(float).to_numpy() - self.mean[c]) / self.std[c]
                    for c in self.numeric
                ],
                axis=1,
            ).astype(np.float32)
        else:
            num = np.zeros((len(frame), 0), np.float32)
        if self.categorical:
            cat = np.stack(
                [
                    frame[c].astype(float).map(lambda v, m=self.maps[c]: m.get(v, 0)).to_numpy()
                    for c in self.categorical
                ],
                axis=1,
            ).astype(np.int64)
        else:
            cat = np.zeros((len(frame), 0), np.int64)
        return torch.from_numpy(num), torch.from_numpy(cat)


class GRN(nn.Module):
    """Gated Residual Network block: ELU dense -> dropout -> GLU gate -> LayerNorm skip."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.dense1 = nn.Linear(dim, dim)
        self.dense2 = nn.Linear(dim, dim)
        self.gate = nn.Linear(dim, dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.dropout(self.dense2(torch.nn.functional.elu(self.dense1(x))))
        gated = nn.functional.glu(self.gate(hidden), dim=-1)
        return self.norm(x + gated)


class GatedResidualNet(nn.Module):
    """Embeddings -> projection -> stack of GRN blocks -> logit head."""

    def __init__(self, n_numeric: int, cardinalities: list[int]) -> None:
        super().__init__()
        self.n_numeric = n_numeric
        self.embeddings = nn.ModuleList(nn.Embedding(c, EMBED_DIM) for c in cardinalities)
        input_dim = n_numeric + EMBED_DIM * len(cardinalities)
        self.project = nn.Sequential(nn.Linear(input_dim, HIDDEN), nn.BatchNorm1d(HIDDEN))
        self.blocks = nn.ModuleList(GRN(HIDDEN, DROPOUT) for _ in range(N_BLOCKS))
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = [x_num] if self.n_numeric else []
        parts += [embedding(x_cat[:, i]) for i, embedding in enumerate(self.embeddings)]
        hidden = self.project(torch.cat(parts, dim=1))
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden).squeeze(-1)


class FittedGRN:
    def __init__(self, model: GatedResidualNet, encoder: Encoder) -> None:
        self.model = model
        self.encoder = encoder

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        self.model.eval()
        num, cat = self.encoder.transform(features)
        return torch.sigmoid(self.model(num, cat)).numpy()


def fit_predictor(x_train, y_train, x_val, y_val, seed, time_budget_s):  # noqa: ANN001, ANN201
    """Train the GRN on raw train, early-stop on raw val, respect the budget."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    numeric, categorical = infer_columns(x_train)
    encoder = Encoder(numeric, categorical).fit(x_train)
    model = GatedResidualNet(len(numeric), encoder.cardinalities())

    num_t, cat_t = encoder.transform(x_train)
    y_t = torch.from_numpy(y_train.to_numpy().astype(np.float32))
    pos = float((y_train == 1).sum())
    neg = float((y_train == 0).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / max(pos, 1.0)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(num_t, cat_t, y_t),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    best_auc, best_state, waited = -1.0, None, 0
    start = time.perf_counter()
    for epoch in range(MAX_EPOCHS):
        model.train()
        for bn, bc, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bn, bc), by)
            loss.backward()
            optimizer.step()
        auc = roc_auc_score(y_val, FittedGRN(model, encoder).predict_proba(x_val))
        logger.info("freeform_3 GRN epoch %d val_auc %.4f", epoch, auc)
        if auc > best_auc:
            best_auc, waited = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        if waited >= PATIENCE or time.perf_counter() - start > time_budget_s:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return FittedGRN(model, encoder)
