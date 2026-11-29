"""Experiment configuration loaded from YAML files.

Every experiment is fully described by an :class:`ExperimentConfig`; no module
reads paths or hyperparameters from anywhere else.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


@dataclass(frozen=True)
class DataConfig:
    """Dataset identity and split protocol."""

    openml_id: int = 42477
    expected_name: str = "default-of-credit-card-clients"
    target: str = "y"
    train_size: float = 0.70
    val_size: float = 0.15
    test_size: float = 0.15
    split_seed: int = 42
    pay_as_categorical: bool = True
    raw_dir: Path = Path("data/raw")
    splits_dir: Path = Path("data/splits")


@dataclass(frozen=True)
class TrainingConfig:
    """Shared training-loop settings for every architecture."""

    max_epochs: int = 60
    patience: int = 8
    eval_batch_size: int = 4096
    num_workers: int = 0
    device: str = "cpu"
    num_threads: int = 4


@dataclass(frozen=True)
class OptunaConfig:
    """Budget and pruning for the Optuna architecture search."""

    n_trials: int = 200
    timeout_s: int | None = 3600
    pruner: str = "hyperband"
    n_startup_trials: int = 10
    n_warmup_epochs: int = 3
    n_folds: int = 5
    # Search-time epoch budget, kept lower than TrainingConfig.max_epochs so the
    # CV search covers more trials; the final benchmark retrains at full budget.
    max_epochs: int = 30
    patience: int = 6
    sampler_seed: int = 42
    study_name: str = "mlp-nas"
    storage: str | None = None


@dataclass(frozen=True)
class MultiObjectiveConfig:
    """Budget for the NSGA-II accuracy/size study (brief item 4)."""

    n_trials: int = 60
    timeout_s: int | None = 3600
    n_folds: int = 5
    max_epochs: int = 20
    patience: int = 5
    sampler_seed: int = 42
    study_name: str = "mlp-nsga"


@dataclass(frozen=True)
class BenchmarkConfig:
    """Final evaluation protocol (test split, repeated seeds)."""

    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    inference_rows: int = 1000
    inference_repeats: int = 20
    confidence: float = 0.95


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    optuna: OptunaConfig = field(default_factory=OptunaConfig)
    multiobjective: MultiObjectiveConfig = field(default_factory=MultiObjectiveConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    results_dir: Path = Path("results")
    figures_dir: Path = Path("reports/figures")
    seed: int = 42

    @staticmethod
    def from_yaml(path: Path | str) -> ExperimentConfig:
        """Load a configuration from a YAML file, applying defaults for absent keys."""
        with Path(path).open(encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle) or {}
        return ExperimentConfig(
            data=DataConfig(**coerce_paths(raw.get("data", {}), {"raw_dir", "splits_dir"})),
            training=TrainingConfig(**raw.get("training", {})),
            optuna=OptunaConfig(**raw.get("optuna", {})),
            multiobjective=MultiObjectiveConfig(**raw.get("multiobjective", {})),
            benchmark=benchmark_from(raw.get("benchmark", {})),
            results_dir=Path(raw.get("results_dir", "results")),
            figures_dir=Path(raw.get("figures_dir", "reports/figures")),
            seed=int(raw.get("seed", 42)),
        )


def coerce_paths(section: dict[str, Any], path_keys: set[str]) -> dict[str, Any]:
    """Convert configured path strings to :class:`Path` objects."""
    return {key: Path(value) if key in path_keys else value for key, value in section.items()}


def benchmark_from(section: dict[str, Any]) -> BenchmarkConfig:
    """Build a :class:`BenchmarkConfig` from a YAML section with defaults."""
    defaults = BenchmarkConfig()
    return BenchmarkConfig(
        seeds=tuple(section.get("seeds", defaults.seeds)),
        inference_rows=int(section.get("inference_rows", defaults.inference_rows)),
        inference_repeats=int(section.get("inference_repeats", defaults.inference_repeats)),
        confidence=float(section.get("confidence", defaults.confidence)),
    )


def set_global_seed(seed: int) -> None:
    """Seed python, numpy and torch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_torch(training: TrainingConfig) -> None:
    """Bound CPU thread usage so parallel experiments do not oversubscribe."""
    torch.set_num_threads(training.num_threads)
