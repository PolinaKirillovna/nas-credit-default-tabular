"""Callback protocol used by the trainer (strategy pattern)."""

from __future__ import annotations

from typing import Protocol

import optuna


class Callback(Protocol):
    """Hook invoked after every epoch with the current validation score."""

    def on_epoch_end(self, epoch: int, val_score: float) -> None:
        """React to an epoch; may raise to stop training."""
        ...


class OptunaPruningCallback:
    """Report epoch-level validation ROC-AUC to Optuna and honour pruning."""

    def __init__(self, trial: optuna.trial.Trial) -> None:
        """Keep the trial this training run reports to."""
        self.trial = trial

    def on_epoch_end(self, epoch: int, val_score: float) -> None:
        """Report the epoch score; raise ``TrialPruned`` when Optuna says stop."""
        self.trial.report(val_score, step=epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned(f"Pruned at epoch {epoch} (val ROC-AUC={val_score:.4f})")
