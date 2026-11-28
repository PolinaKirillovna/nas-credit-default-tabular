"""Architecture search with Optuna over a conditional MLP space."""

from __future__ import annotations

import logging
import time
from typing import Any

import optuna

from nas_credit.arrays import LabelArray
from nas_credit.config import OptunaConfig, TrainingConfig
from nas_credit.data.preprocessor import EncodedData
from nas_credit.models.builder import MLPBuilder
from nas_credit.models.spec import Activation, LayerSpec, MLPSpec, Normalization, OptimizerType
from nas_credit.search.base import ArchitectureSearcher, SearchResult
from nas_credit.training.callbacks import OptunaPruningCallback
from nas_credit.training.trainer import Trainer

logger = logging.getLogger(__name__)

MIN_LAYERS, MAX_LAYERS = 1, 4
MIN_WIDTH, MAX_WIDTH = 16, 512
MAX_DROPOUT = 0.5
LEARNING_RATE_RANGE = (1e-4, 1e-1)
WEIGHT_DECAY_RANGE = (1e-7, 1e-2)
BATCH_SIZE_CHOICES = (128, 256, 512, 1024)
EMBEDDING_DIM_RANGE = (4, 16)


class OptunaSearcher(ArchitectureSearcher):
    """TPE search over depth, width, activation, dropout, norm and optimiser.

    The objective is validation ROC-AUC; epoch scores are reported to a
    MedianPruner so hopeless trials stop early.
    """

    def __init__(
        self,
        config: OptunaConfig,
        training: TrainingConfig,
        builder: MLPBuilder,
        train: EncodedData,
        y_train: LabelArray,
        val: EncodedData,
        y_val: LabelArray,
        seed: int = 42,
    ) -> None:
        """Inject the data, the model factory and both budget configs."""
        self.config = config
        self.training = training
        self.builder = builder
        self.train, self.y_train = train, y_train
        self.val, self.y_val = val, y_val
        self.seed = seed

    @property
    def name(self) -> str:
        """Method name used in result tables."""
        return "optuna_tpe"

    def suggest_spec(self, trial: optuna.trial.Trial) -> MLPSpec:
        """Sample one architecture; per-layer params are conditional on depth."""
        n_layers = trial.suggest_int("n_layers", MIN_LAYERS, MAX_LAYERS)
        activation_choices = [
            choice.value for choice in Activation if choice is not Activation.TANH
        ]
        activation = Activation(trial.suggest_categorical("activation", activation_choices))
        normalization = Normalization(
            trial.suggest_categorical("normalization", [n.value for n in Normalization])
        )
        layers = []
        for layer_index in range(n_layers):
            width = trial.suggest_int(f"width_l{layer_index}", MIN_WIDTH, MAX_WIDTH, log=True)
            dropout = trial.suggest_float(f"dropout_l{layer_index}", 0.0, MAX_DROPOUT)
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
        return MLPSpec(
            name=f"optuna_trial{trial.number}",
            layers=tuple(layers),
            optimizer=optimizer,
            learning_rate=trial.suggest_float("learning_rate", *LEARNING_RATE_RANGE, log=True),
            weight_decay=trial.suggest_float("weight_decay", *WEIGHT_DECAY_RANGE, log=True),
            batch_size=trial.suggest_categorical("batch_size", list(BATCH_SIZE_CHOICES)),
            embedding_dim=trial.suggest_int("embedding_dim", *EMBEDDING_DIM_RANGE),
        )

    def objective(self, trial: optuna.trial.Trial) -> float:
        """Train one sampled architecture and return its validation ROC-AUC."""
        spec = self.suggest_spec(trial)
        model = self.builder.build(spec)
        trainer = Trainer(
            max_epochs=self.training.max_epochs,
            patience=self.training.patience,
            eval_batch_size=self.training.eval_batch_size,
            device=self.training.device,
            callbacks=(OptunaPruningCallback(trial),),
        )
        result = trainer.fit(model, self.train, self.y_train, self.val, self.y_val, seed=self.seed)
        trial.set_user_attr("spec", spec.to_dict())
        trial.set_user_attr("train_seconds", result.train_seconds)
        trial.set_user_attr("epochs_run", result.epochs_run)
        return result.best_val_score

    def build_pruner(self) -> optuna.pruners.BasePruner:
        """Create the configured pruner (median by default, hyperband optional)."""
        if self.config.pruner == "hyperband":
            return optuna.pruners.HyperbandPruner(
                min_resource=self.config.n_warmup_epochs, max_resource=self.training.max_epochs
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
