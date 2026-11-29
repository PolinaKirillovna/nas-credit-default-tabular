"""Benchmark final architectures on the held-out test split.

For every (spec, seed) pair the model is retrained on the training split with
early stopping on validation, then evaluated once on test. The test split is
touched only here, after every search has finished.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from nas_credit.arrays import FloatArray
from nas_credit.config import BenchmarkConfig, TrainingConfig
from nas_credit.data.preprocessor import EncodedData
from nas_credit.evaluation.ensemble import EnsembleDefinition, blend_predictions
from nas_credit.evaluation.split_encoding import SplitEncodings
from nas_credit.models.spec import MLPSpec
from nas_credit.training.trainer import Trainer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BenchmarkRow:
    """One (method, seed) evaluation on the test split."""

    method: str
    seed: int
    test_roc_auc: float
    test_pr_auc: float
    test_log_loss: float
    val_roc_auc: float
    n_parameters: int
    train_seconds: float
    inference_ms_per_1k: float
    epochs_run: int


class Benchmark:
    """Retrain specs over multiple seeds and measure quality, size and speed."""

    def __init__(
        self,
        config: BenchmarkConfig,
        training: TrainingConfig,
        encodings: SplitEncodings,
    ) -> None:
        """Inject the evaluation protocol and the per-variant split encodings.

        Each spec is retrained under the exact preprocessing it was selected
        with (``encodings.for_spec``), so quantile scaling, domain features and
        piecewise-linear embeddings are reproduced faithfully on the test split.
        """
        self.config = config
        self.training = training
        self.encodings = encodings
        self.histories = pd.DataFrame()

    def run(self, specs: dict[str, MLPSpec]) -> pd.DataFrame:
        """Evaluate every named spec over all configured seeds; return tidy rows.

        Side effect: fills ``self.histories`` with per-epoch validation curves
        used by the learning-curve figure.
        """
        rows: list[BenchmarkRow] = []
        history_rows: list[dict[str, object]] = []
        for method, spec in specs.items():
            for seed in self.config.seeds:
                row, curves = self.evaluate_once(method, spec, seed)
                rows.append(row)
                history_rows.append({"method": method, "seed": seed, **curves})
                logger.info(
                    "%s seed=%d: test ROC-AUC %.4f (val %.4f)",
                    method,
                    seed,
                    row.test_roc_auc,
                    row.val_roc_auc,
                )
        self.histories = pd.DataFrame(history_rows)
        return pd.DataFrame([asdict(row) for row in rows])

    def evaluate_once(
        self, method: str, spec: MLPSpec, seed: int
    ) -> tuple[BenchmarkRow, dict[str, object]]:
        """Retrain one spec with one seed; measure quality, size and latency."""
        trainer = Trainer(
            max_epochs=self.training.max_epochs,
            patience=self.training.patience,
            eval_batch_size=self.training.eval_batch_size,
            device=self.training.device,
        )
        encoding = self.encodings.for_spec(spec)
        model = encoding.builder.build(spec)
        result = trainer.fit(
            model, encoding.train, encoding.y_train, encoding.val, encoding.y_val, seed=seed
        )
        proba = trainer.predict_proba(model, encoding.test)
        row = BenchmarkRow(
            method=method,
            seed=seed,
            test_roc_auc=float(roc_auc_score(encoding.y_test, proba)),
            test_pr_auc=float(average_precision_score(encoding.y_test, proba)),
            test_log_loss=float(log_loss(encoding.y_test, proba)),
            val_roc_auc=result.best_val_score,
            n_parameters=model.n_parameters,
            train_seconds=result.train_seconds,
            inference_ms_per_1k=self.time_inference(trainer, model, encoding.test),
            epochs_run=result.epochs_run,
        )
        return row, {
            "val_auc_curve": result.history["val_auc"],
            "train_loss_curve": result.history["train_loss"],
        }

    def evaluate_ensemble(
        self, definition: EnsembleDefinition, seed: int
    ) -> BenchmarkRow:
        """Retrain every member, blend test predictions by the Caruana weights.

        Reported size/time are the sums over members (the whole ensemble runs at
        inference); ROC-AUC is measured on the weighted-average probability.
        """
        member_proba: dict[str, FloatArray] = {}
        weights: dict[str, float] = {}
        total_params, total_train_seconds, total_inference = 0, 0.0, 0.0
        y_test = self.encodings.for_spec(definition.members[0]).y_test
        for spec, weight in zip(definition.members, definition.weights, strict=True):
            trainer = Trainer(
                max_epochs=self.training.max_epochs,
                patience=self.training.patience,
                eval_batch_size=self.training.eval_batch_size,
                device=self.training.device,
            )
            encoding = self.encodings.for_spec(spec)
            model = encoding.builder.build(spec)
            result = trainer.fit(
                model, encoding.train, encoding.y_train, encoding.val, encoding.y_val, seed=seed
            )
            member_proba[spec.name] = trainer.predict_proba(model, encoding.test)
            weights[spec.name] = weight
            total_params += model.n_parameters
            total_train_seconds += result.train_seconds
            total_inference += self.time_inference(trainer, model, encoding.test)
        proba = blend_predictions(member_proba, weights)
        return BenchmarkRow(
            method="optuna_ensemble",
            seed=seed,
            test_roc_auc=float(roc_auc_score(y_test, proba)),
            test_pr_auc=float(average_precision_score(y_test, proba)),
            test_log_loss=float(log_loss(y_test, proba)),
            val_roc_auc=definition.oof_roc_auc,
            n_parameters=total_params,
            train_seconds=total_train_seconds,
            inference_ms_per_1k=total_inference,
            epochs_run=0,
        )

    def time_inference(self, trainer: Trainer, model: object, test: EncodedData) -> float:
        """Median wall-clock milliseconds to score ``inference_rows`` rows."""
        n_rows = min(self.config.inference_rows, len(test.X_num))
        subset = EncodedData(
            X_num=test.X_num[:n_rows],
            X_cat=test.X_cat[:n_rows],
            cat_cardinalities=test.cat_cardinalities,
        )
        timings = []
        for repeat_index in range(self.config.inference_repeats):  # noqa: B007
            start = time.perf_counter()
            trainer.predict_proba(model, subset)  # type: ignore[arg-type]
            timings.append((time.perf_counter() - start) * 1000.0)
        scale = self.config.inference_rows / n_rows
        return float(np.median(timings) * scale)
