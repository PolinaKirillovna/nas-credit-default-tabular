"""Free-form LLM iteration 4 — Feature-tokenizing MLP-Mixer (verbatim, LLM-authored).

Role: Claude (via Claude Code), designing freely. Authored AFTER the real feedback
from iterations 1-3 (prompt_freeform_4.md): the FT-Transformer (0.7850) beat the
cross network (0.7809) and the big gated MLP (0.7828, 277k params), and the one
thing it did differently was tokenize each feature and MIX the tokens; capacity
did not help (validation saturates ~0.785). My read: keep the per-feature
tokenization, but drop the O(features²) attention for cheap MLP token-mixing.

So iteration 4 is an **MLP-Mixer over feature tokens** (Tolstikhin et al. 2021,
adapted to tabular): tokenize every feature into a d-dim vector, then alternate a
token-mixing MLP (mixes information across features) and a channel-mixing MLP
(mixes across embedding dimensions), each with LayerNorm + residual + dropout, and
mean-pool the tokens into the head. It keeps iteration 1's winning representation
at a fraction of the cost, with dropout/LayerNorm for the late overfit.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

ARCHITECTURE_NAME = "Feature-tokenizing MLP-Mixer (token-mixing + channel-mixing)"
logger = logging.getLogger(__name__)

CATEGORICAL_MAX_UNIQUE = 15
TOKEN_DIM = 32
TOKEN_HIDDEN = 64
CHANNEL_HIDDEN = 64
N_BLOCKS = 3
DROPOUT = 0.25
MAX_EPOCHS = 80
PATIENCE = 10
BATCH_SIZE = 256
LR = 1.5e-3
WEIGHT_DECAY = 2e-5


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


class MixerBlock(nn.Module):
    """Token-mixing MLP (across features) then channel-mixing MLP (across dims)."""

    def __init__(self, n_tokens: int, dim: int) -> None:
        super().__init__()
        self.norm_tokens = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(n_tokens, TOKEN_HIDDEN), nn.GELU(), nn.Dropout(DROPOUT),
            nn.Linear(TOKEN_HIDDEN, n_tokens), nn.Dropout(DROPOUT),
        )
        self.norm_channels = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, CHANNEL_HIDDEN), nn.GELU(), nn.Dropout(DROPOUT),
            nn.Linear(CHANNEL_HIDDEN, dim), nn.Dropout(DROPOUT),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mixed = self.norm_tokens(tokens).transpose(1, 2)
        tokens = tokens + self.token_mlp(mixed).transpose(1, 2)
        return tokens + self.channel_mlp(self.norm_channels(tokens))


class FTMixer(nn.Module):
    """Feature tokenizer -> stack of Mixer blocks -> mean-pool -> logit."""

    def __init__(self, n_numeric: int, cardinalities: list[int], dim: int) -> None:
        super().__init__()
        self.n_numeric = n_numeric
        self.num_weight = nn.Parameter(torch.randn(n_numeric, dim) * 0.02)
        self.num_bias = nn.Parameter(torch.zeros(n_numeric, dim))
        self.embeddings = nn.ModuleList(nn.Embedding(c, dim) for c in cardinalities)
        n_tokens = n_numeric + len(cardinalities)
        self.blocks = nn.ModuleList(MixerBlock(n_tokens, dim) for _ in range(N_BLOCKS))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        tokens = []
        if self.n_numeric:
            tokens.append(x_num.unsqueeze(-1) * self.num_weight + self.num_bias)
        for i, embedding in enumerate(self.embeddings):
            tokens.append(embedding(x_cat[:, i]).unsqueeze(1))
        stacked = torch.cat(tokens, dim=1)
        for block in self.blocks:
            stacked = block(stacked)
        pooled = self.norm(stacked).mean(dim=1)
        return self.head(pooled).squeeze(-1)


class FittedMixer:
    def __init__(self, model: FTMixer, encoder: Encoder) -> None:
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
    """Train the FT-Mixer on raw train, early-stop on raw val, respect the budget."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    numeric, categorical = infer_columns(x_train)
    encoder = Encoder(numeric, categorical).fit(x_train)
    model = FTMixer(len(numeric), encoder.cardinalities(), TOKEN_DIM)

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
        auc = roc_auc_score(y_val, FittedMixer(model, encoder).predict_proba(x_val))
        logger.info("freeform_4 FT-Mixer epoch %d val_auc %.4f", epoch, auc)
        if auc > best_auc:
            best_auc, waited = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        if waited >= PATIENCE or time.perf_counter() - start > time_budget_s:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return FittedMixer(model, encoder)
