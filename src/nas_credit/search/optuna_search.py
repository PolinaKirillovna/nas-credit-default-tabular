"""Architecture search with Optuna over a conditional MLP space.

The v2 objective is the mean of a stratified ``n_folds``-fold ROC-AUC on the
combined train+validation rows (brief item 1), evaluated epoch-synchronously so
Optuna's ``HyperbandPruner`` can prune on the partial mean-CV curve (item 3).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import optuna
import pandas as pd

from nas_credit.config import OptunaConfig, TrainingConfig
from nas_credit.evaluation.cross_validation import CrossValidatedEvaluator, FoldLibrary
from nas_credit.models.numeric_embeddings import NumericEmbedding
from nas_credit.models.spec import (
    Activation,
    BlockType,
    LayerSpec,
    MLPSpec,
    Normalization,
    OptimizerType,
    Preprocessing,
)
from nas_credit.search.base import ArchitectureSearcher, SearchResult
from nas_credit.training.callbacks import OptunaPruningCallback

logger = logging.getLogger(__name__)

MIN_LAYERS, MAX_LAYERS = 1, 4
MIN_WIDTH, MAX_WIDTH = 16, 512
MAX_DROPOUT = 0.5
LEARNING_RATE_RANGE = (1e-4, 1e-1)
WEIGHT_DECAY_RANGE = (1e-7, 1e-2)
BATCH_SIZE_CHOICES = (256, 512, 1024)
EMBEDDING_DIM_RANGE = (4, 16)
NUMERIC_EMBEDDING_DIM_RANGE = (2, 8)
MAX_LABEL_SMOOTHING = 0.2


def spec_from_params(params: dict[str, Any], number: int) -> MLPSpec:
    """Reconstruct an :class:`MLPSpec` from a completed trial's parameter dict.

    Mirrors :meth:`OptunaSearcher.suggest_spec` so saved search histories (which
    store Optuna parameters, not the spec) can be replayed for ensembling.

    Args:
        params: The ``trial.params`` dict of a completed trial.
        number: The trial number, used only to name the spec.

    Returns:
        The architecture the trial evaluated.
    """
    layers = tuple(
        LayerSpec(
            width=int(params[f"width_l{index}"]),
            activation=Activation(
                params.get(f"activation_l{index}", params.get("activation", "relu"))
            ),
            dropout=float(params[f"dropout_l{index}"]),
            normalization=Normalization(
                params.get(f"normalization_l{index}", params.get("normalization", "none"))
            ),
        )
        for index in range(int(params["n_layers"]))
    )
    return MLPSpec(
        name=f"optuna_trial{number}",
        layers=layers,
        optimizer=OptimizerType(params["optimizer"]),
        learning_rate=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
        batch_size=int(params["batch_size"]),
        embedding_dim=int(params["embedding_dim"]),
        label_smoothing=float(params.get("label_smoothing", 0.0)),
        preprocessing=Preprocessing(params.get("preprocessing", Preprocessing.STANDARD)),
        numeric_embedding=NumericEmbedding(
            params.get("numeric_embedding", NumericEmbedding.NONE)
        ),
        numeric_embedding_dim=int(params.get("numeric_embedding_dim", 4)),
        block_type=BlockType(params.get("block_type", BlockType.PLAIN)),
        domain_features=bool(params.get("domain_features", False)),
    )


def select_top_specs(history: list[dict[str, Any]], top_k: int) -> list[MLPSpec]:
    """Return the ``top_k`` completed trials' specs, best mean-CV score first."""
    completed = [row for row in history if row.get("state") == "COMPLETE" and row.get("value")]
    completed.sort(key=lambda row: float(row["value"]), reverse=True)
    specs: list[MLPSpec] = []
    for row in completed[:top_k]:
        stored = row.get("spec")
        if stored:
            specs.append(MLPSpec.from_dict(stored))
        else:
            specs.append(spec_from_params(row["params"], row["number"]))
    return specs


class OptunaSearcher(ArchitectureSearcher):
    """TPE search over depth, width, activation, dropout, norm and optimiser.

    The objective is validation ROC-AUC; epoch scores are reported to a
    MedianPruner so hopeless trials stop early.
    """

    def __init__(
        self,
        config: OptunaConfig,
        training: TrainingConfig,
        features: pd.DataFrame,
        labels: pd.Series,
        pay_as_categorical: bool,
        seed: int = 42,
    ) -> None:
        """Build the CV folds once, then reuse them for every trial.

        Args:
            config: Optuna budget and pruning settings.
            training: Shared epoch-loop settings.
            features: Raw train+validation feature frame (the search never sees test).
            labels: Binary target aligned with ``features``.
            pay_as_categorical: Preprocessor flag threaded into each fold.
            seed: Seed for model init and fold assignment.
        """
        self.config = config
        self.training = training
        self.seed = seed
        library = FoldLibrary(
            features, labels, config.n_folds, config.sampler_seed, pay_as_categorical
        )
        self.evaluator = CrossValidatedEvaluator(
            library, config.max_epochs, config.patience, training.device
        )

    @property
    def name(self) -> str:
        """Method name used in result tables."""
        return "optuna_tpe"

    def suggest_spec(self, trial: optuna.trial.Trial) -> MLPSpec:
        """Sample one architecture from the shared conditional space."""
        return sample_spec(trial)

    def objective(self, trial: optuna.trial.Trial) -> float:
        """Train one sampled architecture with CV; return its mean fold ROC-AUC."""
        spec = self.suggest_spec(trial)
        result = self.evaluator.evaluate(spec, self.seed, OptunaPruningCallback(trial))
        trial.set_user_attr("spec", spec.to_dict())
        trial.set_user_attr("train_seconds", result.train_seconds)
        trial.set_user_attr("epochs_run", result.epochs_run)
        trial.set_user_attr("fold_scores", list(result.fold_scores))
        return result.mean_val_score

    def build_pruner(self) -> optuna.pruners.BasePruner:
        """Create the configured pruner (median by default, hyperband optional)."""
        if self.config.pruner == "hyperband":
            return optuna.pruners.HyperbandPruner(
                min_resource=self.config.n_warmup_epochs, max_resource=self.config.max_epochs
            )
        return optuna.pruners.MedianPruner(
            n_startup_trials=self.config.n_startup_trials,
            n_warmup_steps=self.config.n_warmup_epochs,
        )

    def search(self) -> SearchResult:
        """Run the TPE study within the trial/time budget."""
        study = optuna.create_study(
            study_name=self.config.study_name,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.config.sampler_seed),
            pruner=self.build_pruner(),
            storage=self.config.storage,
            load_if_exists=self.config.storage is not None,
        )
        start = time.perf_counter()
        study.optimize(
            self.objective,
            n_trials=self.config.n_trials,
            timeout=self.config.timeout_s,
            show_progress_bar=False,
        )
        elapsed = time.perf_counter() - start

        history: list[dict[str, Any]] = [
            {
                "number": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "params": trial.params,
                "epochs_run": trial.user_attrs.get("epochs_run"),
                "train_seconds": trial.user_attrs.get("train_seconds"),
                "fold_scores": trial.user_attrs.get("fold_scores"),
                "spec": trial.user_attrs.get("spec"),
            }
            for trial in study.trials
        ]
        best_spec = MLPSpec.from_dict(
            {**study.best_trial.user_attrs["spec"], "name": "optuna_best"}
        )
        logger.info(
            "Optuna search done: %d trials, best val ROC-AUC %.4f in %.0fs",
            len(study.trials),
            study.best_value,
            elapsed,
        )
        return SearchResult(
            method=self.name,
            best_spec=best_spec,
            best_val_score=float(study.best_value),
            n_trials=len(study.trials),
            search_seconds=elapsed,
            history=history,
        )


def sample_spec(trial: optuna.trial.Trial) -> MLPSpec:
    """Sample one architecture as a tree-shaped, per-layer conditional space.

    This is an architecture space (lecture 5), not just training hyperparameters:
    the depth is sampled first, then every hidden layer gets its OWN width,
    activation, dropout and normalization (all conditional on the sampled depth).
    Block type adds skip connections (residual) and numeric/categorical embeddings
    extend the input representation. Shared by the TPE and NSGA-II studies.
    """
    n_layers = trial.suggest_int("n_layers", MIN_LAYERS, MAX_LAYERS)
    activation_choices = [choice.value for choice in Activation if choice is not Activation.TANH]
    normalization_choices = [norm.value for norm in Normalization]
    layers = []
    for layer_index in range(n_layers):
        width = trial.suggest_int(f"width_l{layer_index}", MIN_WIDTH, MAX_WIDTH, log=True)
        dropout = trial.suggest_float(f"dropout_l{layer_index}", 0.0, MAX_DROPOUT)
        activation = Activation(
            trial.suggest_categorical(f"activation_l{layer_index}", activation_choices)
        )
        normalization = Normalization(
            trial.suggest_categorical(f"normalization_l{layer_index}", normalization_choices)
        )
        layers.append(
            LayerSpec(
                width=width,
                activation=activation,
                dropout=dropout,
                normalization=normalization,
            )
        )
    optimizer_choices = [
        OptimizerType.ADAM.value,
        OptimizerType.ADAMW.value,
        OptimizerType.SGD.value,
    ]
    optimizer = OptimizerType(trial.suggest_categorical("optimizer", optimizer_choices))
    numeric_embedding = NumericEmbedding(
        trial.suggest_categorical("numeric_embedding", [n.value for n in NumericEmbedding])
    )
    return MLPSpec(
        name=f"optuna_trial{trial.number}",
        layers=tuple(layers),
        optimizer=optimizer,
        learning_rate=trial.suggest_float("learning_rate", *LEARNING_RATE_RANGE, log=True),
        weight_decay=trial.suggest_float("weight_decay", *WEIGHT_DECAY_RANGE, log=True),
        batch_size=trial.suggest_categorical("batch_size", list(BATCH_SIZE_CHOICES)),
        embedding_dim=trial.suggest_int("embedding_dim", *EMBEDDING_DIM_RANGE),
        label_smoothing=trial.suggest_float("label_smoothing", 0.0, MAX_LABEL_SMOOTHING),
        preprocessing=Preprocessing(
            trial.suggest_categorical("preprocessing", [p.value for p in Preprocessing])
        ),
        numeric_embedding=numeric_embedding,
        numeric_embedding_dim=trial.suggest_int(
            "numeric_embedding_dim", *NUMERIC_EMBEDDING_DIM_RANGE
        ),
        block_type=BlockType(trial.suggest_categorical("block_type", [b.value for b in BlockType])),
        domain_features=trial.suggest_categorical("domain_features", [False, True]),
    )
