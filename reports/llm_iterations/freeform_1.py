"""Free-form LLM iteration 1 — FT-Transformer (verbatim, authored by the LLM).

PROVENANCE: iterations 1 and 2 were authored UP FRONT, before any full-data
feedback (two baseline families). From iteration 3 on, each file is authored only
after the previous iterations' real full-data validation ROC-AUC, learning curve
and errors, with the prompt saved verbatim first.

Role: Claude (via Claude Code), designing freely. I was given only a textual
description of a tabular binary-classification dataset (mixed numeric + low-
cardinality categorical columns, ~25k train rows, class-imbalanced, ranked by
ROC-AUC) and a wall-clock budget. I am not given any search space or encoding.

My choice for the first attempt is an **FT-Transformer** (Gorishniy et al. 2021):
tokenize every feature into a d-dim embedding (a learned linear map per numeric
feature, an embedding table per categorical feature), prepend a [CLS] token, run
a small Transformer encoder, and read the class logit off the [CLS] token. This
is deliberately *not* a plain MLP — the whole point is to try a different family.
I do my own preprocessing of the raw frame: columns with few unique values are
treated as categorical (embedded), the rest are standardized numerics.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

ARCHITECTURE_NAME = "FT-Transformer (feature tokenizer + transformer encoder)"
logger = logging.getLogger(__name__)

CATEGORICAL_MAX_UNIQUE = 15
TOKEN_DIM = 32
N_HEADS = 4
N_BLOCKS = 3
FF_FACTOR = 2
DROPOUT = 0.1
MAX_EPOCHS = 60
PATIENCE = 8
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-5


def split_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Low-cardinality columns become categorical; the rest numeric."""
    categorical, numeric = [], []
    for column in frame.columns:
        if frame[column].nunique() <= CATEGORICAL_MAX_UNIQUE:
            categorical.append(column)
        else:
            numeric.append(column)
    return numeric, categorical


class Tokenizer:
    """Fit-on-train preprocessing: standardize numerics, index categoricals."""

    def __init__(self, numeric: list[str], categorical: list[str]) -> None:
        self.numeric = numeric
        self.categorical = categorical
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.vocab: dict[str, dict[float, int]] = {}

    def fit(self, frame: pd.DataFrame) -> "Tokenizer":
        for column in self.numeric:
            values = frame[column].astype(float)
            self.means[column] = float(values.mean())
            self.stds[column] = float(values.std() or 1.0)
        for column in self.categorical:
            levels = sorted(frame[column].astype(float).unique())
            self.vocab[column] = {level: i + 1 for i, level in enumerate(levels)}
        return self

    def cardinalities(self) -> list[int]:
        return [len(self.vocab[column]) + 1 for column in self.categorical]

    def transform(self, frame: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        num = np.stack(
            [
                (frame[column].astype(float).to_numpy() - self.means[column]) / self.stds[column]
                for column in self.numeric
            ],
            axis=1,
        ).astype(np.float32) if self.numeric else np.zeros((len(frame), 0), np.float32)
        cat = np.stack(
            [
                frame[column].astype(float).map(lambda v, c=column: self.vocab[c].get(v, 0)).to_numpy()
                for column in self.categorical
            ],
            axis=1,
        ).astype(np.int64) if self.categorical else np.zeros((len(frame), 0), np.int64)
        return torch.from_numpy(num), torch.from_numpy(cat)


class FTTransformer(nn.Module):
    """Feature tokenizer + [CLS] + Transformer encoder + linear head."""

    def __init__(self, n_numeric: int, cardinalities: list[int], dim: int) -> None:
        super().__init__()
        self.n_numeric = n_numeric
        self.num_weight = nn.Parameter(torch.randn(n_numeric, dim) * 0.02)
        self.num_bias = nn.Parameter(torch.zeros(n_numeric, dim))
        self.cat_embeddings = nn.ModuleList(nn.Embedding(c, dim) for c in cardinalities)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=N_HEADS,
            dim_feedforward=dim * FF_FACTOR,
            dropout=DROPOUT,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=N_BLOCKS)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        tokens = []
        if self.n_numeric:
            tokens.append(x_num.unsqueeze(-1) * self.num_weight + self.num_bias)
        for i, embedding in enumerate(self.cat_embeddings):
            tokens.append(embedding(x_cat[:, i]).unsqueeze(1))
        stacked = torch.cat(tokens, dim=1)
        cls = self.cls.expand(stacked.shape[0], -1, -1)
        encoded = self.encoder(torch.cat([cls, stacked], dim=1))
        return self.head(encoded[:, 0]).squeeze(-1)


class FittedFTTransformer:
    """Predictor adapter: holds the tokenizer + trained net, scores raw frames."""

    def __init__(self, model: FTTransformer, tokenizer: Tokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        self.model.eval()
        x_num, x_cat = self.tokenizer.transform(features)
        logits = self.model(x_num, x_cat)
        return torch.sigmoid(logits).numpy()


def fit_predictor(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    seed: int,
    time_budget_s: float,
) -> FittedFTTransformer:
    """Train the FT-Transformer on raw train, early-stop on raw val, respect budget."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    numeric, categorical = split_columns(x_train)
    tokenizer = Tokenizer(numeric, categorical).fit(x_train)
    model = FTTransformer(len(numeric), tokenizer.cardinalities(), TOKEN_DIM)

    num_t, cat_t = tokenizer.transform(x_train)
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
        fitted = FittedFTTransformer(model, tokenizer)
        auc = roc_auc_score(y_val, fitted.predict_proba(x_val))
        logger.info("freeform_1 FT-Transformer epoch %d val_auc %.4f", epoch, auc)
        if auc > best_auc:
            best_auc, waited = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        if waited >= PATIENCE or time.perf_counter() - start > time_budget_s:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return FittedFTTransformer(model, tokenizer)
