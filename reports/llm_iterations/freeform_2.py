"""Free-form LLM iteration 2 — Deep & Cross Network v2 (verbatim, LLM-authored).

PROVENANCE: iterations 1 and 2 were both authored UP FRONT, before any full-data
feedback — two baseline families written together. So this file's design was NOT
informed by a measured iteration-1 score. From iteration 3 on, each file is
authored only after seeing the real full-data validation ROC-AUC, learning curve
and errors of the previous iterations (prompts saved verbatim first).

Role: Claude (via Claude Code), designing freely. A transformer (iteration 1) is
heavy for ~25k rows, so for iteration 2 I try a different inductive bias: a
**Deep & Cross Network v2** (Wang et al. 2021). The cross network learns bounded-
degree explicit feature interactions through x_{l+1} = x0 ⊙ (W_l x_l + b_l) + x_l,
exactly the kind of multiplicative interaction (e.g. utilisation × delay) that
credit risk depends on, while a parallel deep tower captures the rest. I do my own
preprocessing: standardize numerics, embed low-cardinality columns, concatenate.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

ARCHITECTURE_NAME = "Deep & Cross Network v2 (explicit feature crossing + deep tower)"
logger = logging.getLogger(__name__)

CATEGORICAL_MAX_UNIQUE = 15
EMBED_DIM = 8
N_CROSS = 3
DEEP_WIDTHS = (128, 64)
DROPOUT = 0.15
MAX_EPOCHS = 60
PATIENCE = 8
BATCH_SIZE = 256
LR = 2e-3
WEIGHT_DECAY = 1e-5


def infer_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric, categorical = [], []
    for column in frame.columns:
        (categorical if frame[column].nunique() <= CATEGORICAL_MAX_UNIQUE else numeric).append(column)
    return numeric, categorical


class Encoder:
    """Standardize numerics and integer-index categoricals, fit on train only."""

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


class CrossNetwork(nn.Module):
    """DCNv2 cross layers: x_{l+1} = x0 * (W_l x_l + b_l) + x_l."""

    def __init__(self, dim: int, depth: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(depth))

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for layer in self.layers:
            x = x0 * layer(x) + x
        return x


class DCNv2(nn.Module):
    """Embeddings → x0 → parallel cross network and deep tower → logit."""

    def __init__(self, n_numeric: int, cardinalities: list[int]) -> None:
        super().__init__()
        self.n_numeric = n_numeric
        self.embeddings = nn.ModuleList(nn.Embedding(c, EMBED_DIM) for c in cardinalities)
        dim = n_numeric + EMBED_DIM * len(cardinalities)
        self.cross = CrossNetwork(dim, N_CROSS)
        tower: list[nn.Module] = []
        width_in = dim
        for width in DEEP_WIDTHS:
            tower += [nn.Linear(width_in, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(DROPOUT)]
            width_in = width
        self.deep = nn.Sequential(*tower)
        self.head = nn.Linear(dim + width_in, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = [x_num] if self.n_numeric else []
        parts += [embedding(x_cat[:, i]) for i, embedding in enumerate(self.embeddings)]
        x0 = torch.cat(parts, dim=1)
        combined = torch.cat([self.cross(x0), self.deep(x0)], dim=1)
        return self.head(combined).squeeze(-1)


class FittedDCN:
    def __init__(self, model: DCNv2, encoder: Encoder) -> None:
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
    """Train DCNv2 on raw train, early-stop on raw val, respect the budget."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    numeric, categorical = infer_columns(x_train)
    encoder = Encoder(numeric, categorical).fit(x_train)
    model = DCNv2(len(numeric), encoder.cardinalities())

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
        auc = roc_auc_score(y_val, FittedDCN(model, encoder).predict_proba(x_val))
        logger.info("freeform_2 DCNv2 epoch %d val_auc %.4f", epoch, auc)
        if auc > best_auc:
            best_auc, waited = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        if waited >= PATIENCE or time.perf_counter() - start > time_budget_s:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return FittedDCN(model, encoder)
