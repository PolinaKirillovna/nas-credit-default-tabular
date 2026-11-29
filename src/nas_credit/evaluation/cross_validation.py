"""Cross-validated spec evaluation — the v2 selection protocol (brief item 1).

Single-validation scoring is replaced by the mean of ``n_folds`` stratified
ROC-AUC values on the combined train+validation rows. Averaging over folds
shrinks the winner's-curse gap between the search objective and the held-out
test metric that v1 exhibited (val 0.792 → test 0.776).

The ``n_folds`` fold models are trained epoch-synchronously so the mean CV
score is defined after every epoch. This makes the epoch count a valid
multi-fidelity resource for Optuna's ``HyperbandPruner`` (brief item 3): a
trial can be pruned on its partial mean-CV curve exactly as the single-split
version was pruned on its single-split curve.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nas_credit.arrays import FloatArray, LabelArray
from nas_credit.data.preprocessor import EncodedData, TabularPreprocessor
from nas_credit.models.builder import MLPBuilder, TabularMLP
from nas_credit.models.numeric_embeddings import quantile_bin_edges
from nas_credit.models.spec import MLPSpec, Preprocessing
from nas_credit.training.callbacks import Callback
from nas_credit.training.trainer import Trainer

logger = logging.getLogger(__name__)

MIN_POSITIVES = 1
# The CASH variants over which fold sets are pre-built (preprocessing x domain features).
PREPROCESSING_VARIANTS: tuple[Preprocessing, ...] = (
    Preprocessing.STANDARD,
    Preprocessing.QUANTILE_NORMAL,
)
DOMAIN_FEATURE_VARIANTS: tuple[bool, ...] = (False, True)


@dataclass(frozen=True)
class FoldData:
    """One cross-validation fold: encoded train/holdout plus a matching builder.

    Each fold fits its own preprocessor on its own training rows (no leakage
    across folds) and therefore carries its own :class:`MLPBuilder`, whose
    categorical cardinalities match that fold's encoding.
    """

    train: EncodedData
    y_train: LabelArray
    holdout: EncodedData
    y_holdout: LabelArray
    builder: MLPBuilder


@dataclass(frozen=True)
class CVResult:
    """Outcome of evaluating one spec with cross-validation."""

    mean_val_score: float
    fold_scores: tuple[float, ...]
    best_epoch: int
    epochs_run: int
    train_seconds: float
    mean_curve: list[float] = field(default_factory=list)


def build_folds(
    features: pd.DataFrame,
    labels: pd.Series,
    n_folds: int,
    seed: int,
    pay_as_categorical: bool,
    scaler_kind: Preprocessing = Preprocessing.STANDARD,
    domain_features: bool = False,
) -> list[FoldData]:
    """Build ``n_folds`` stratified folds, each independently preprocessed.

    Each fold fits its own preprocessor and piecewise-linear bin edges on its
    own training rows, so neither scaling statistics nor bin boundaries leak
    across folds.

    Args:
        features: Raw feature frame for the combined train+validation rows.
        labels: Binary target aligned with ``features`` (standard target symbol).
        n_folds: Number of stratified folds.
        seed: Seed for the fold assignment.
        pay_as_categorical: Whether PAY_* columns are embedded (preprocessor flag).
        scaler_kind: Numeric scaler (standard or quantile-normal).
        domain_features: Whether to append the credit-domain engineered features.

    Returns:
        One :class:`FoldData` per fold, in fold order.
    """
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds: list[FoldData] = []
    for train_rows, holdout_rows in splitter.split(features, labels):
        preprocessor = TabularPreprocessor(
            pay_as_categorical=pay_as_categorical,
            scaler_kind=scaler_kind,
            domain_features=domain_features,
        )
        preprocessor.fit(features.iloc[train_rows])
        train = preprocessor.transform(features.iloc[train_rows])
        builder = MLPBuilder(
            n_numeric=preprocessor.n_numeric,
            cat_cardinalities=preprocessor.cat_cardinalities,
            num_bin_edges=quantile_bin_edges(train.X_num) if preprocessor.n_numeric else None,
        )
        folds.append(
            FoldData(
                train=train,
                y_train=labels.iloc[train_rows].to_numpy(),
                holdout=preprocessor.transform(features.iloc[holdout_rows]),
                y_holdout=labels.iloc[holdout_rows].to_numpy(),
                builder=builder,
            )
        )
    logger.info(
        "Built %d CV folds (scaler=%s, domain_features=%s)", n_folds, scaler_kind, domain_features
    )
    return folds


class FoldLibrary:
    """Pre-built fold sets for every preprocessing x domain-feature variant.

    The search picks a preprocessing and a domain-feature switch per trial
    (CASH, brief item 2). Building each variant's folds once and indexing them
    by spec keeps per-trial cost to model construction only.
    """

    def __init__(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        n_folds: int,
        seed: int,
        pay_as_categorical: bool,
    ) -> None:
        """Pre-build fold sets for the Cartesian product of CASH variants."""
        self.sets: dict[tuple[Preprocessing, bool], list[FoldData]] = {
            (scaler_kind, domain): build_folds(
                features, labels, n_folds, seed, pay_as_categorical, scaler_kind, domain
            )
            for scaler_kind in PREPROCESSING_VARIANTS
            for domain in DOMAIN_FEATURE_VARIANTS
        }

    def for_spec(self, spec: MLPSpec) -> list[FoldData]:
        """Return the fold set matching the spec's CASH preprocessing choice."""
        return self.sets[(spec.preprocessing, spec.domain_features)]


class FoldRunner:
    """Per-fold training state advanced one epoch at a time."""

    def __init__(self, spec: MLPSpec, fold: FoldData, seed: int) -> None:
        """Build a fresh model, optimiser, loss and loader for this fold."""
        torch.manual_seed(seed)
        self.fold = fold
        self.model: TabularMLP = fold.builder.build(spec)
        self.optimizer = MLPBuilder.build_optimizer(self.model, spec)
        pos = max(int((fold.y_train == 1).sum()), MIN_POSITIVES)
        neg = int((fold.y_train == 0).sum())
        self.criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos))
        self.loader: DataLoader[tuple[torch.Tensor, ...]] = DataLoader(
            TensorDataset(
                torch.from_numpy(fold.train.X_num),
                torch.from_numpy(fold.train.X_cat),
                torch.from_numpy(fold.y_train.astype(np.float32)),
            ),
            batch_size=spec.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )

    def step(self, trainer: Trainer) -> float:
        """Train one epoch and return this fold's holdout ROC-AUC."""
        trainer.run_epoch(self.model, self.loader, self.optimizer, self.criterion)
        proba = trainer.predict_proba(self.model, self.fold.holdout)
        return float(roc_auc_score(self.fold.y_holdout, proba))


class CrossValidatedEvaluator:
    """Evaluate a spec by mean K-fold ROC-AUC with epoch-synchronous folds.

    The evaluator advances every fold by one epoch, averages their holdout
    ROC-AUC, and reports that mean to the optional callback (the Optuna pruner),
    so a trial lives or dies on its partial mean-CV curve.
    """

    def __init__(
        self, library: FoldLibrary, max_epochs: int, patience: int, device: str
    ) -> None:
        """Store the fold library and the shared epoch loop settings."""
        self.library = library
        self.max_epochs = max_epochs
        self.patience = patience
        self.trainer = Trainer(max_epochs=max_epochs, patience=patience, device=device)

    def evaluate(
        self, spec: MLPSpec, seed: int, callback: Callback | None = None
    ) -> CVResult:
        """Train all folds epoch-synchronously; return the best mean-CV score."""
        runners = [FoldRunner(spec, fold, seed) for fold in self.library.for_spec(spec)]
        mean_curve: list[float] = []
        best_mean, best_epoch = -float(np.inf), -1
        best_fold_scores: tuple[float, ...] = ()
        epochs_without_improvement = 0
        start = time.perf_counter()

        for epoch in range(self.max_epochs):
            fold_scores = tuple(runner.step(self.trainer) for runner in runners)
            mean_score = float(np.mean(fold_scores))
            mean_curve.append(mean_score)
            if mean_score > best_mean:
                best_mean, best_epoch = mean_score, epoch
                best_fold_scores = fold_scores
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if callback is not None:
                callback.on_epoch_end(epoch, mean_score)
            if epochs_without_improvement >= self.patience:
                break

        return CVResult(
            mean_val_score=best_mean,
            fold_scores=best_fold_scores,
            best_epoch=best_epoch,
            epochs_run=len(mean_curve),
            train_seconds=time.perf_counter() - start,
            mean_curve=mean_curve,
        )

    def oof_predictions(self, spec: MLPSpec, seed: int) -> tuple[FloatArray, LabelArray]:
        """Return aligned out-of-fold probabilities and labels for a spec.

        Each fold model is trained with early stopping on its own holdout and
        then predicts that holdout, so every row is scored exactly once by a
        model that never trained on it. The fold order is shared across specs
        (identical stratified assignment), so the returned vectors align across
        candidates and can be stacked for Caruana selection.
        """
        oof_parts: list[FloatArray] = []
        label_parts: list[LabelArray] = []
        for fold in self.library.for_spec(spec):
            model = fold.builder.build(spec)
            self.trainer.fit(model, fold.train, fold.y_train, fold.holdout, fold.y_holdout, seed)
            oof_parts.append(self.trainer.predict_proba(model, fold.holdout))
            label_parts.append(fold.y_holdout)
        return np.concatenate(oof_parts), np.concatenate(label_parts)
