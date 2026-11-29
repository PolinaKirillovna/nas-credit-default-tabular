"""Render result tables for README/REPORT/REPORT_RU from the results files.

Reads results/benchmark_summary.csv, results/benchmark_raw.csv,
results/naive_baseline.json and (if present) results/autopytorch_results.json,
and prints ready-to-paste Markdown in English and Russian. The numbers in every
document therefore come from one source and cannot drift apart.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

METHOD_LABELS = {
    "optuna_tpe": ("Optuna TPE (NAS)", "Optuna TPE (поиск архитектуры)"),
    "nsga_production": (
        "NSGA-II production point (NAS)",
        "NSGA-II, производственная точка (поиск)",
    ),
    "optuna_ensemble": (
        "Caruana ensemble of Optuna configs (NAS)",
        "Ансамбль Каруаны из конфигураций Optuna (поиск)",
    ),
    "llm_freeform": (
        "LLM free-form (own PyTorch; best: hybrid)",
        "LLM, свободная форма (свой PyTorch; лучшая: гибрид)",
    ),
    "llm_guided": (
        "LLM (CASH-constrained MLP) — comparison",
        "LLM (MLP в рамках CASH) — для сравнения",
    ),
    "autopytorch": ("Auto-PyTorch (Docker, ensemble)", "Auto-PyTorch (Docker, ансамбль)"),
    "autopytorch_best": (
        "Auto-PyTorch best pipeline (retrained)",
        "Лучший конвейер Auto-PyTorch (переобучен)",
    ),
    "lightgbm_reference": (
        "LightGBM reference (defaults)",
        "LightGBM (эталон, параметры по умолчанию)",
    ),
    "lightgbm_tuned": (
        "LightGBM tuned (Optuna, same CV) — reference",
        "LightGBM с настройкой (Optuna, тот же CV) — эталон",
    ),
    "flaml_ceiling": (
        "FLAML AutoML ceiling — reference",
        "FLAML (AutoML-потолок) — эталон",
    ),
    "naive_prior": ("Naive prior baseline", "Наивный базовый уровень (априорная вероятность)"),
}


def fmt_ci(mean: float, half: float) -> str:
    """Format mean ± half-width with 4 decimals."""
    return f"{mean:.4f} ± {half:.4f}"


def load_rows() -> list[dict[str, str]]:
    """Assemble one display row per method from the result files."""
    summary = pd.read_csv(RESULTS_DIR / "benchmark_summary.csv")
    rows: list[dict[str, str]] = []
    for record in summary.to_dict("records"):
        rows.append(
            {
                "method": str(record["method"]),
                "roc_auc": fmt_ci(record["test_roc_auc_mean"], record["test_roc_auc_ci"]),
                "pr_auc": fmt_ci(record["test_pr_auc_mean"], record["test_pr_auc_ci"]),
                # FLAML is an AutoML ensemble whose param count is not comparable (reported n/a).
                "params": "—"
                if int(record["n_parameters"]) == 0
                else f"{int(record['n_parameters']):,}",
                "train_s": f"{record['train_seconds']:.1f}",
                "infer_ms": f"{record['inference_ms_per_1k']:.1f}",
            }
        )
    autopytorch_path = RESULTS_DIR / "autopytorch_results.json"
    if autopytorch_path.exists():
        with autopytorch_path.open(encoding="utf-8") as handle:
            results = json.load(handle)
        frame = pd.DataFrame(results)
        from nas_credit.evaluation.statistics import confidence_interval

        auc_mean, auc_ci = confidence_interval(frame["test_roc_auc"])
        pr_mean, pr_ci = confidence_interval(frame["test_pr_auc"])
        # Item 7: ensemble parameter count (mean, min-max) instead of "ensemble";
        # refit time as the train column, search time reported separately below.
        ensemble_params = [int(record["ensemble"]["total_parameters"]) for record in results]
        params_mean = int(sum(ensemble_params) / len(ensemble_params))
        rows.append(
            {
                "method": "autopytorch",
                "roc_auc": fmt_ci(auc_mean, auc_ci),
                "pr_auc": fmt_ci(pr_mean, pr_ci),
                "params": f"{params_mean:,} ({min(ensemble_params):,}–{max(ensemble_params):,})",
                "train_s": f"{frame['refit_seconds'].mean():.0f} (refit)",
                "infer_ms": f"{frame['inference_ms_per_1k'].median():.1f}",
            }
        )
    with (RESULTS_DIR / "naive_baseline.json").open(encoding="utf-8") as handle:
        naive = json.load(handle)
    rows.append(
        {
            "method": "naive_prior",
            "roc_auc": f"{naive['test_roc_auc']:.4f}",
            "pr_auc": f"{naive['test_pr_auc']:.4f}",
            "params": "0",
            "train_s": "0.0",
            "infer_ms": "~0",
        }
    )
    rows.sort(key=lambda row: row["roc_auc"], reverse=True)
    return rows


def render(rows: list[dict[str, str]], lang: int, headers: list[str]) -> str:
    """Render one Markdown table; ``lang`` picks the method label column."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        label = METHOD_LABELS.get(row["method"], (row["method"], row["method"]))[lang]
        lines.append(
            f"| {label} | {row['roc_auc']} | {row['pr_auc']} | {row['params']} "
            f"| {row['train_s']} | {row['infer_ms']} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Print the English and Russian tables."""
    rows = load_rows()
    print("### English\n")
    print(
        render(
            rows,
            0,
            [
                "Method",
                "Test ROC-AUC (±95% CI)",
                "PR-AUC (±95% CI)",
                "Params",
                "Train s",
                "Inference ms/1k",
            ],
        )
    )
    print("\n### Russian\n")
    print(
        render(
            rows,
            1,
            [
                "Метод",
                "ROC-AUC на тесте (±95% ДИ)",
                "PR-AUC (±95% ДИ)",
                "Параметры",
                "Обучение, с",
                "Инференс, мс/1k",
            ],
        )
    )
    print("\n" + autopytorch_timing_note())


def autopytorch_timing_note() -> str:
    """One-line note on Auto-PyTorch search time, kept separate from refit (item 7)."""
    autopytorch_path = RESULTS_DIR / "autopytorch_results.json"
    if not autopytorch_path.exists():
        return ""
    with autopytorch_path.open(encoding="utf-8") as handle:
        results = json.load(handle)
    search_mean = sum(record["search_seconds"] for record in results) / len(results)
    return (
        f"Auto-PyTorch: search {search_mean:.0f} s/seed (v2 budget; the Train column is the "
        "separately-timed ensemble refit). v1 budget was 900 s/seed — both are reported in REPORT."
    )


if __name__ == "__main__":
    main()
