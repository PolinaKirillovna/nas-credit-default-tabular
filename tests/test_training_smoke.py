"""Fast end-to-end smoke test: split, train, early-stop, predict."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nas_credit.data.preprocessor import EncodedData
from nas_credit.data.splitter import StratifiedSplitter
from nas_credit.models.builder import MLPBuilder
from nas_credit.models.spec import LayerSpec, MLPSpec
from nas_credit.training.trainer import Trainer


def test_splitter_is_stratified_and_persistent(
    tiny_frame: tuple[pd.DataFrame, pd.Series], tmp_path: object
) -> None:
    unused_features, target = tiny_frame
    splitter = StratifiedSplitter(0.7, 0.15, 0.15, seed=0, splits_dir=tmp_path)  # type: ignore[arg-type]
    first = splitter.split(target)
    second = splitter.split(target)  # must reload identical indices
    assert np.array_equal(first.train, second.train)
    assert len(first.train) + len(first.val) + len(first.test) == len(target)
    overall_rate = target.mean()
    test_rate = target.iloc[first.test].mean()
    assert abs(test_rate - overall_rate) < 0.1


def test_trainer_learns_separable_signal(encoded: tuple[EncodedData, np.ndarray]) -> None:
    data, target = encoded
    builder = MLPBuilder(data.X_num.shape[1], data.cat_cardinalities)
    spec = MLPSpec(name="smoke", layers=(LayerSpec(width=16),), learning_rate=1e-2, batch_size=64)
    model = builder.build(spec)
    trainer = Trainer(max_epochs=8, patience=8)
    result = trainer.fit(model, data, target, data, target, seed=0)
    assert result.best_val_score > 0.8  # the synthetic signal is easily separable
    proba = trainer.predict_proba(model, data)
    assert proba.shape == (len(target),)
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_trainer_early_stops(encoded: tuple[EncodedData, np.ndarray]) -> None:
    data, target = encoded
    builder = MLPBuilder(data.X_num.shape[1], data.cat_cardinalities)
    spec = MLPSpec(name="smoke", layers=(LayerSpec(width=4),), learning_rate=1e-3, batch_size=256)
    trainer = Trainer(max_epochs=50, patience=2)
    # Validation labels are shuffled: there is no learnable signal, so the
    # validation score fluctuates and early stopping must trigger.
    rng = np.random.default_rng(0)
    shuffled_target = rng.permutation(target)
    result = trainer.fit(builder.build(spec), data, target, data, shuffled_target, seed=0)
    assert result.epochs_run < 50
