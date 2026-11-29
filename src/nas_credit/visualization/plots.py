"""Matplotlib figures: learning curves with CI bands and a Pareto plot."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # the Agg backend must be set before this import

from nas_credit.evaluation.statistics import confidence_interval

COLOR_CYCLE: tuple[tuple[float, float, float], ...] = plt.get_cmap("tab10").colors  # type: ignore[attr-defined]
FIGURE_SIZE = (8, 5)
FIGURE_DPI = 150


def plot_learning_curves(histories: pd.DataFrame, out_path: Path, confidence: float = 0.95) -> None:
    """Validation ROC-AUC vs epoch, mean with CI band across seeds, per method."""
    figure, axes = plt.subplots(figsize=FIGURE_SIZE)
    for color, (method, group) in zip(COLOR_CYCLE, histories.groupby("method"), strict=False):
        curves = list(group["val_auc_curve"])
        max_len = max(len(curve) for curve in curves)
        # Pad shorter runs (early-stopped) with their last value so means stay defined.
        padded = np.array([list(curve) + [curve[-1]] * (max_len - len(curve)) for curve in curves])
        epochs = np.arange(1, max_len + 1)
        mean = padded.mean(axis=0)
        half_widths = np.array(
            [confidence_interval(padded[:, epoch], confidence)[1] for epoch in range(max_len)]
        )
        axes.plot(epochs, mean, label=method, color=color)
        axes.fill_between(epochs, mean - half_widths, mean + half_widths, alpha=0.2, color=color)
    axes.set_xlabel("Epoch")
    axes.set_ylabel("Validation ROC-AUC")
    axes.set_title("Learning curves (mean ± 95% CI across seeds)")
    axes.legend(loc="lower right")
    axes.grid(alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(figure)


def plot_pareto_front(
    front: list[tuple[float, int]],
    all_trials: list[tuple[float, int]],
    production: tuple[float, int],
    out_path: Path,
) -> None:
    """NSGA-II accuracy/size trade-off: Pareto front over all evaluated trials.

    Args:
        front: ``(cv_roc_auc, n_parameters)`` for each non-dominated point.
        all_trials: ``(cv_roc_auc, n_parameters)`` for every completed trial.
        production: The chosen production point ``(cv_roc_auc, n_parameters)``.
        out_path: Destination PNG path.
    """
    figure, axes = plt.subplots(figsize=FIGURE_SIZE)
    if all_trials:
        trial_params = [params for unused_auc, params in all_trials]
        trial_auc = [auc for auc, unused_params in all_trials]
        axes.scatter(trial_params, trial_auc, s=18, color="0.75", label="all trials")
    ordered = sorted(front, key=lambda point: point[1])
    front_params = [params for unused_auc, params in ordered]
    front_auc = [auc for auc, unused_params in ordered]
    axes.plot(front_params, front_auc, "o-", color="C0", markersize=7, label="Pareto front")
    axes.scatter(
        [production[1]],
        [production[0]],
        marker="*",
        s=260,
        color="C3",
        zorder=5,
        label="production",
    )
    axes.set_xscale("log")
    axes.set_xlabel("Parameter count (log scale)")
    axes.set_ylabel("Mean 5-fold CV ROC-AUC")
    axes.set_title("NSGA-II Pareto front: accuracy vs model size")
    axes.legend(loc="lower right")
    axes.grid(alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(figure)


def plot_pareto(summary: pd.DataFrame, out_path: Path) -> None:
    """Test ROC-AUC vs inference latency — the business trade-off view."""
    figure, axes = plt.subplots(figsize=FIGURE_SIZE)
    for color, (unused_index, row) in zip(COLOR_CYCLE, summary.iterrows(), strict=False):
        axes.errorbar(
            row["inference_ms_per_1k"],
            row["test_roc_auc_mean"],
            yerr=row["test_roc_auc_ci"],
            fmt="o",
            markersize=9,
            capsize=4,
            color=color,
            label=row["method"],
        )
        axes.annotate(
            f"{row['n_parameters']:,.0f} params",
            (row["inference_ms_per_1k"], row["test_roc_auc_mean"]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8,
        )
    axes.set_xlabel("Inference time per 1,000 rows (ms, median)")
    axes.set_ylabel("Test ROC-AUC (mean ± 95% CI)")
    axes.set_title("Quality vs latency trade-off")
    axes.legend(loc="lower right")
    axes.grid(alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(figure)
