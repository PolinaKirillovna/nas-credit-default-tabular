"""Mini-batch trainer with early stopping on validation ROC-AUC."""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nas_credit.arrays import FloatArray, LabelArray
from nas_credit.data.preprocessor import EncodedData
from nas_credit.models.builder import MLPBuilder, TabularMLP
from nas_credit.training.callbacks import Callback

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    """Outcome of one training run."""

    best_val_score: float
    best_epoch: int
    epochs_run: int
    train_seconds: float
    history: dict[str, list[float]] = field(default_factory=dict)


class Trainer:
    """Train a :class:`TabularMLP` with early stopping; restores best weights."""

    def __init__(
        self,
        max_epochs: int,
        patience: int,
        eval_batch_size: int = 4096,
        device: str = "cpu",
        callbacks: tuple[Callback, ...] = (),
    ) -> None:
        """Configure the loop; callbacks receive every epoch's validation score."""
        self.max_epochs = max_epochs
        self.patience = patience
        self.eval_batch_size = eval_batch_size
        self.device = torch.device(device)
        self.callbacks = callbacks

    def fit(
        self,
        model: TabularMLP,
        train: EncodedData,
        y_train: LabelArray,
        val: EncodedData,
        y_val: LabelArray,
        seed: int = 0,
    ) -> TrainingResult:
        """Train until early stopping; returns history and the best val score.

        Args:
            model: Freshly built model (weights are re-seeded here).
            train: Encoded training features.
            y_train: Binary training labels (y is the standard target symbol).
            val: Encoded validation features.
            y_val: Binary validation labels.
            seed: Controls weight init and batch shuffling.
        """
        torch.manual_seed(seed)
        model.to(self.device)
        spec = model.spec
        optimizer = MLPBuilder.build_optimizer(model, spec)
        # pos_weight compensates the ~22% positive rate of the default class.
        pos_weight = torch.tensor((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(train.X_num),
                torch.from_numpy(train.X_cat),
                torch.from_numpy(y_train.astype(np.float32)),
            ),
            batch_size=spec.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )

        history: dict[str, list[float]] = {"train_loss": [], "val_auc": []}
        best_score, best_epoch = -float(np.inf), -1
        best_state: dict[str, torch.Tensor] | None = None
        epochs_without_improvement = 0
        start = time.perf_counter()

        for epoch in range(self.max_epochs):
            train_loss = self.run_epoch(model, loader, optimizer, criterion)
            val_score = float(roc_auc_score(y_val, self.predict_proba(model, val)))
            history["train_loss"].append(train_loss)
            history["val_auc"].append(val_score)

            if val_score > best_score:
                best_score, best_epoch = val_score, epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            for callback in self.callbacks:
                callback.on_epoch_end(epoch, val_score)

            if epochs_without_improvement >= self.patience:
                logger.debug("Early stopping at epoch %d (best %d)", epoch, best_epoch)
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        return TrainingResult(
            best_val_score=best_score,
            best_epoch=best_epoch,
            epochs_run=len(history["val_auc"]),
            train_seconds=time.perf_counter() - start,
            history=history,
        )

    def run_epoch(
        self,
        model: TabularMLP,
        loader: DataLoader[tuple[torch.Tensor, ...]],
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
    ) -> float:
        """Run one training epoch; returns the mean batch loss."""
        model.train()
        smoothing = model.spec.label_smoothing
        epoch_loss, n_batches = 0.0, 0
        for x_num, x_cat, y_batch in loader:
            optimizer.zero_grad()
            logits = model(x_num.to(self.device), x_cat.to(self.device))
            targets = y_batch.to(self.device)
            if smoothing > 0:
                targets = targets * (1.0 - smoothing) + 0.5 * smoothing
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        return epoch_loss / max(n_batches, 1)

    @torch.no_grad()
    def predict_proba(self, model: TabularMLP, data: EncodedData) -> FloatArray:
        """Return P(default) for every row, batched to bound memory."""
        model.eval()
        outputs = []
        for offset in range(0, len(data.X_num), self.eval_batch_size):
            x_num = torch.from_numpy(data.X_num[offset : offset + self.eval_batch_size])
            x_cat = torch.from_numpy(data.X_cat[offset : offset + self.eval_batch_size])
            logits = model(x_num.to(self.device), x_cat.to(self.device))
            outputs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(outputs)
