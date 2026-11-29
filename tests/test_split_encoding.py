"""Benchmark a CASH spec under its own preprocessing variant (brief items 2, 10)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nas_credit.config import BenchmarkConfig, TrainingConfig
from nas_credit.data.splitter import SplitIndices
from nas_credit.evaluation.benchmark import Benchmark
from nas_credit.evaluation.split_encoding import SplitEncodings, TrainValEncodings
from nas_credit.models.numeric_embeddings import NumericEmbedding
from nas_credit.models.spec import BlockType, LayerSpec, MLPSpec, Preprocessing


def make_indices(n_rows: int) -> SplitIndices:
    rows = np.arange(n_rows)
    return SplitIndices(
        train=rows[: n_rows * 6 // 10],
        val=rows[n_rows * 6 // 10 : n_rows * 8 // 10],
        test=rows[n_rows * 8 // 10 :],
    )


def test_benchmark_runs_quantile_ple_domain_spec(
    tiny_frame: tuple[pd.DataFrame, pd.Series],
) -> None:
    # This spec is exactly the kind the v2 search selects; before SplitEncodings
    # the benchmark would crash (no PLE bin edges) or use the wrong preprocessing.
    features, labels = tiny_frame
    indices = make_indices(len(labels))
    encodings = SplitEncodings(features, labels, indices, pay_as_categorical=True)
    spec = MLPSpec(
        name="cash_spec",
        layers=(LayerSpec(width=16),),
        batch_size=64,
        preprocessing=Preprocessing.QUANTILE_NORMAL,
        numeric_embedding=NumericEmbedding.PIECEWISE_LINEAR,
        numeric_embedding_dim=4,
        block_type=BlockType.RESIDUAL,
        domain_features=True,
    )
    bench = Benchmark(
        BenchmarkConfig(seeds=(0,), inference_rows=50, inference_repeats=2),
        TrainingConfig(max_epochs=2, patience=2),
        encodings,
    )

    row, curves = bench.evaluate_once("cash", spec, seed=0)

    assert 0.0 <= row.test_roc_auc <= 1.0
    assert row.n_parameters > 0
    assert "val_auc_curve" in curves


def test_trainval_encodings_support_full_cash_spec(
    tiny_frame: tuple[pd.DataFrame, pd.Series],
) -> None:
    # The free-form LLM loop must be able to encode any CASH spec (quantile + PLE +
    # domain) on train/val only, with PLE bin edges, and never touch a test split.
    features, labels = tiny_frame
    indices = make_indices(len(labels))
    encodings = TrainValEncodings(features, labels, indices, pay_as_categorical=True)
    spec = MLPSpec(
        name="cash",
        layers=(LayerSpec(width=12),),
        preprocessing=Preprocessing.QUANTILE_NORMAL,
        numeric_embedding=NumericEmbedding.PIECEWISE_LINEAR,
        numeric_embedding_dim=4,
        domain_features=True,
    )

    encoding = encodings.for_spec(spec)
    model = encoding.builder.build(spec)

    assert encoding.builder.num_bin_edges is not None  # PLE needs fitted edges
    assert model.n_parameters > 0
    assert len(encoding.y_train) == len(indices.train)
    assert len(encoding.y_val) == len(indices.val)


def test_encoding_variant_selection_matches_spec(
    tiny_frame: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, labels = tiny_frame
    indices = make_indices(len(labels))
    encodings = SplitEncodings(features, labels, indices, pay_as_categorical=True)

    plain = MLPSpec(name="p", layers=(LayerSpec(width=8),), domain_features=False)
    domain = MLPSpec(name="d", layers=(LayerSpec(width=8),), domain_features=True)

    # Domain features add numeric columns, so the two variants differ in width.
    domain_width = encodings.for_spec(domain).train.X_num.shape[1]
    plain_width = encodings.for_spec(plain).train.X_num.shape[1]
    assert domain_width > plain_width
