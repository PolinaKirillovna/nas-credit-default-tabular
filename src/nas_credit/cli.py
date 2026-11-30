"""Command-line entry points for every experiment stage."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import typer
import yaml
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from nas_credit.arrays import FloatArray, LabelArray
from nas_credit.config import ExperimentConfig, configure_torch, set_global_seed
from nas_credit.data.splitter import SplitIndices
from nas_credit.errors import SearchError
from nas_credit.evaluation.benchmark import Benchmark
from nas_credit.evaluation.cross_validation import CrossValidatedEvaluator, FoldLibrary
from nas_credit.evaluation.ensemble import (
    EnsembleDefinition,
    blend_predictions,
    caruana_selection,
)
from nas_credit.evaluation.split_encoding import SplitEncodings
from nas_credit.evaluation.statistics import confidence_interval
from nas_credit.experiment import ExperimentData, prepare_data
from nas_credit.models.spec import MLPSpec
from nas_credit.reference import naive_baseline, run_lightgbm_reference, tune_lightgbm_cv
from nas_credit.search.autopytorch_search import AutoPyTorchRunner, best_member_spec
from nas_credit.search.base import SearchResult
from nas_credit.search.freeform import (
    FreeFormLLMSearcher,
    inference_ms_per_1k,
    score_on_test,
)
from nas_credit.search.freeform import iteration_files as freeform_iteration_files
from nas_credit.search.llm_search import LLMGuidedSearcher
from nas_credit.search.multiobjective import MultiObjectiveSearcher
from nas_credit.search.optuna_search import OptunaSearcher, select_top_specs
from nas_credit.training.trainer import Trainer
from nas_credit.visualization.plots import (
    plot_learning_curves,
    plot_pareto,
    plot_pareto_front,
)

app = typer.Typer(add_completion=False, help="NAS for credit default prediction")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CONFIG_OPTION = typer.Option("configs/experiment.yaml", "--config", "-c")
DEFAULT_SEED_OPTION = typer.Option(42, "--seed")
LLM_ITERATIONS_DIR = Path("reports/llm_iterations")


def save_search_result(result_dir: Path, method: str, result: SearchResult) -> None:
    """Persist a search result (history included) as JSON."""
    result_dir.mkdir(parents=True, exist_ok=True)
    with (result_dir / f"search_{method}.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(result), handle, indent=2, default=str)


@app.command()
def download_data(config: str = CONFIG_OPTION) -> None:
    """Fetch the dataset from OpenML, cache it and persist the split."""
    experiment_config = ExperimentConfig.from_yaml(config)
    set_global_seed(experiment_config.seed)
    configure_torch(experiment_config.training)
    data = prepare_data(experiment_config)
    typer.echo(
        f"train={len(data.y_train)} val={len(data.y_val)} test={len(data.y_test)} "
        f"positives={data.y_raw.mean():.3f}"
    )


@app.command()
def run_optuna(config: str = CONFIG_OPTION) -> None:
    """Optuna TPE architecture search on train/validation."""
    experiment_config = ExperimentConfig.from_yaml(config)
    set_global_seed(experiment_config.seed)
    configure_torch(experiment_config.training)
    data = prepare_data(experiment_config)
    trainval_rows = np.concatenate([data.indices.train, data.indices.val])
    searcher = OptunaSearcher(
        experiment_config.optuna,
        experiment_config.training,
        data.X_raw.iloc[trainval_rows],
        data.y_raw.iloc[trainval_rows],
        pay_as_categorical=experiment_config.data.pay_as_categorical,
        seed=experiment_config.seed,
    )
    result = searcher.search()
    save_search_result(experiment_config.results_dir, searcher.name, result)
    result.best_spec.to_json(experiment_config.results_dir / "best_spec_optuna.json")
    typer.echo(f"Best val ROC-AUC: {result.best_val_score:.4f} ({result.n_trials} trials)")


@app.command()
def tune_lightgbm(
    config: str = CONFIG_OPTION,
    n_trials: int = typer.Option(100, "--n-trials"),
) -> None:
    """Tune the LightGBM reference with Optuna under the CV protocol (brief item 8)."""
    experiment_config = ExperimentConfig.from_yaml(config)
    set_global_seed(experiment_config.seed)
    data = prepare_data(experiment_config)
    trainval_rows = np.concatenate([data.indices.train, data.indices.val])
    params = tune_lightgbm_cv(
        data.X_raw.iloc[trainval_rows],
        data.y_raw.iloc[trainval_rows],
        n_trials=n_trials,
        n_folds=experiment_config.optuna.n_folds,
        seed=experiment_config.seed,
    )
    out_path = experiment_config.results_dir / "lightgbm_tuned_params.json"
    experiment_config.results_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(params, indent=2), encoding="utf-8")
    typer.echo(f"Tuned LightGBM params -> {out_path}")


@app.command()
def run_multiobjective(config: str = CONFIG_OPTION) -> None:
    """NSGA-II accuracy/size search; writes the Pareto front and production spec."""
    experiment_config = ExperimentConfig.from_yaml(config)
    set_global_seed(experiment_config.seed)
    configure_torch(experiment_config.training)
    data = prepare_data(experiment_config)
    trainval_rows = np.concatenate([data.indices.train, data.indices.val])
    searcher = MultiObjectiveSearcher(
        experiment_config.multiobjective,
        experiment_config.training,
        data.X_raw.iloc[trainval_rows],
        data.y_raw.iloc[trainval_rows],
        pay_as_categorical=experiment_config.data.pay_as_categorical,
        seed=experiment_config.seed,
    )
    result = searcher.search()

    experiment_config.results_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "pareto_front": [
            {"cv_roc_auc": point.cv_roc_auc, "n_parameters": point.n_parameters}
            for point in result.pareto_front
        ],
        "production": {
            "cv_roc_auc": result.production.cv_roc_auc,
            "n_parameters": result.production.n_parameters,
        },
        "search_seconds": result.search_seconds,
        "history": result.history,
    }
    (experiment_config.results_dir / "search_nsga.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    result.production.spec.to_json(experiment_config.results_dir / "best_spec_production.json")
    completed = [
        (float(row["cv_roc_auc"]), int(row["n_parameters"]))
        for row in result.history
        if row.get("state") == "COMPLETE" and row.get("cv_roc_auc")
    ]
    plot_pareto_front(
        [(point.cv_roc_auc, point.n_parameters) for point in result.pareto_front],
        completed,
        (result.production.cv_roc_auc, result.production.n_parameters),
        experiment_config.figures_dir / "pareto_cv_params.png",
    )
    production = result.production
    typer.echo(
        f"Pareto points: {len(result.pareto_front)}; "
        f"production {production.n_parameters} params @ CV {production.cv_roc_auc:.4f}"
    )


@app.command()
def build_ensemble(
    config: str = CONFIG_OPTION,
    top_k: int = typer.Option(20, "--top-k", help="candidate pool from the Optuna history"),
) -> None:
    """Caruana ensemble selection over the top-k Optuna configs (brief item 5).

    Re-evaluates each candidate under the shared CV protocol to obtain honest
    out-of-fold predictions, selects a weighted ensemble maximising OOF ROC-AUC
    and writes its definition for the final benchmark.
    """
    experiment_config = ExperimentConfig.from_yaml(config)
    set_global_seed(experiment_config.seed)
    configure_torch(experiment_config.training)
    data = prepare_data(experiment_config)
    history_path = experiment_config.results_dir / "search_optuna_tpe.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))["history"]
    specs = select_top_specs(history, top_k)
    if not specs:
        raise SearchError(f"No completed trials in {history_path}; run the Optuna search first")

    trainval_rows = np.concatenate([data.indices.train, data.indices.val])
    library = FoldLibrary(
        data.X_raw.iloc[trainval_rows],
        data.y_raw.iloc[trainval_rows],
        experiment_config.optuna.n_folds,
        experiment_config.optuna.sampler_seed,
        experiment_config.data.pay_as_categorical,
    )
    evaluator = CrossValidatedEvaluator(
        library,
        experiment_config.optuna.max_epochs,
        experiment_config.optuna.patience,
        experiment_config.training.device,
    )
    oof_predictions: dict[str, FloatArray] = {}
    oof_labels: LabelArray | None = None
    for spec in specs:
        preds, labels = evaluator.oof_predictions(spec, experiment_config.seed)
        oof_predictions[spec.name] = preds
        if oof_labels is None:
            oof_labels = labels
        elif not np.array_equal(oof_labels, labels):
            raise SearchError("Out-of-fold label orderings diverged across candidates")
        logger.info("OOF computed for %s", spec.name)
    if oof_labels is None:
        raise SearchError("No out-of-fold predictions were produced")

    weights = caruana_selection(oof_predictions, oof_labels)
    members = tuple(spec for spec in specs if spec.name in weights)
    member_weights = tuple(weights[spec.name] for spec in members)
    blended = blend_predictions(
        {spec.name: oof_predictions[spec.name] for spec in members},
        {spec.name: weights[spec.name] for spec in members},
    )
    definition = EnsembleDefinition(
        members=members,
        weights=member_weights,
        oof_roc_auc=float(roc_auc_score(oof_labels, blended)),
        selection_rounds=len(members),
    )
    out_path = experiment_config.results_dir / "ensemble_members.json"
    out_path.write_text(json.dumps(definition.to_dict(), indent=2), encoding="utf-8")
    typer.echo(
        f"Ensemble: {len(members)} members, OOF ROC-AUC {definition.oof_roc_auc:.4f} -> {out_path}"
    )


@app.command()
def train_spec(
    spec_path: str,
    config: str = CONFIG_OPTION,
    seed: int = DEFAULT_SEED_OPTION,
) -> None:
    """Train a single architecture YAML/JSON and report its VALIDATION score.

    Used inside the LLM feedback loop — prints no test metrics.
    """
    experiment_config = ExperimentConfig.from_yaml(config)
    set_global_seed(seed)
    configure_torch(experiment_config.training)
    data = prepare_data(experiment_config)
    raw = yaml.safe_load(Path(spec_path).read_text(encoding="utf-8"))
    raw.setdefault("name", Path(spec_path).stem)
    spec = MLPSpec.from_dict(raw)
    trainer = Trainer(
        max_epochs=experiment_config.training.max_epochs,
        patience=experiment_config.training.patience,
        eval_batch_size=experiment_config.training.eval_batch_size,
        device=experiment_config.training.device,
    )
    model = data.builder.build(spec)
    result = trainer.fit(model, data.train, data.y_train, data.val, data.y_val, seed=seed)
    typer.echo(
        json.dumps(
            {
                "spec": spec.name,
                "val_roc_auc": round(result.best_val_score, 4),
                "epochs_run": result.epochs_run,
                "n_parameters": model.n_parameters,
                "train_seconds": round(result.train_seconds, 1),
            }
        )
    )


@app.command()
def run_freeform(
    config: str = CONFIG_OPTION,
    time_budget_s: int = typer.Option(300, "--budget-s", help="wall-clock budget per iteration"),
    only: str = typer.Option("", "--only", help="run a single iteration, e.g. freeform_3"),
) -> None:
    """Run the free-form LLM loop (standalone PyTorch files) on raw train/val (item 9).

    Each iteration's record is written to ``results/freeform/<name>.json`` so the
    honest loop can be run incrementally (``--only freeform_3`` after authoring it
    from the previous iterations' real feedback); the best across all per-iteration
    records is aggregated into ``results/freeform_best.json`` for the benchmark.
    """
    experiment_config = ExperimentConfig.from_yaml(config)
    set_global_seed(experiment_config.seed)
    configure_torch(experiment_config.training)
    data = prepare_data(experiment_config)
    searcher = FreeFormLLMSearcher(
        LLM_ITERATIONS_DIR,
        data.X_raw.iloc[data.indices.train].reset_index(drop=True),
        data.y_raw.iloc[data.indices.train].reset_index(drop=True),
        data.X_raw.iloc[data.indices.val].reset_index(drop=True),
        data.y_raw.iloc[data.indices.val].reset_index(drop=True),
        seed=experiment_config.seed,
        time_budget_s=float(time_budget_s),
    )
    freeform_dir = experiment_config.results_dir / "freeform"
    freeform_dir.mkdir(parents=True, exist_ok=True)
    paths = (
        [LLM_ITERATIONS_DIR / f"{only}.py"]
        if only
        else freeform_iteration_files(LLM_ITERATIONS_DIR)
    )
    for path in paths:
        record = searcher.evaluate_file(path)
        (freeform_dir / f"{record.name}.json").write_text(
            json.dumps(asdict(record), indent=2), encoding="utf-8"
        )
    records = [
        json.loads(result_path.read_text(encoding="utf-8"))
        for result_path in sorted(freeform_dir.glob("freeform_*.json"))
    ]
    best = max(records, key=lambda record: record["val_roc_auc"])
    (experiment_config.results_dir / "freeform_best.json").write_text(
        json.dumps({"best": best, "history": records}, indent=2), encoding="utf-8"
    )
    typer.echo(
        f"Free-form best: {best['name']} ({best['architecture']}) val {best['val_roc_auc']:.4f}"
    )


def benchmark_freeform(
    data: ExperimentData, experiment_config: ExperimentConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Benchmark the best free-form predictor on test across seeds, if present.

    Returns ``(test-metric rows, per-seed learning curves)``; the curves feed the
    shared learning-curve figure so llm_freeform appears alongside the MLP methods.
    """
    path = experiment_config.results_dir / "freeform_best.json"
    if not path.exists():
        logger.warning("No free-form result (%s) — run run-freeform first", path)
        return pd.DataFrame(), pd.DataFrame()
    best = json.loads(path.read_text(encoding="utf-8"))["best"]
    indices = data.indices
    x_raw = data.X_raw
    y_raw = data.y_raw
    x_train = x_raw.iloc[indices.train].reset_index(drop=True)
    y_train = y_raw.iloc[indices.train].reset_index(drop=True)
    x_val = x_raw.iloc[indices.val].reset_index(drop=True)
    y_val = y_raw.iloc[indices.val].reset_index(drop=True)
    x_test = x_raw.iloc[indices.test].reset_index(drop=True)
    y_test = y_raw.iloc[indices.test].to_numpy()
    budget = float(best.get("fit_seconds", 300.0) * 2)
    rows = []
    curves = []
    for seed in experiment_config.benchmark.seeds:
        predictor, proba, fit_seconds = score_on_test(
            Path(best["path"]), x_train, y_train, x_val, y_val, x_test, seed, budget
        )
        rows.append(
            {
                "method": "llm_freeform",
                "seed": seed,
                "test_roc_auc": float(roc_auc_score(y_test, proba)),
                "test_pr_auc": float(average_precision_score(y_test, proba)),
                "test_log_loss": float(log_loss(y_test, proba)),
                "val_roc_auc": float(best["val_roc_auc"]),
                "n_parameters": predictor.n_parameters,
                "train_seconds": fit_seconds,
                "inference_ms_per_1k": inference_ms_per_1k(predictor, x_test),
                "epochs_run": 0,
            }
        )
        # Its logged per-epoch validation ROC-AUC feeds the shared learning-curve figure.
        curve = list(getattr(predictor, "val_curve", []))
        curves.append({"method": "llm_freeform", "seed": seed, "val_auc_curve": curve})
        logger.info("llm_freeform seed=%d test ROC-AUC %.4f", seed, rows[-1]["test_roc_auc"])
    return pd.DataFrame(rows), pd.DataFrame(curves)


def local_trainval_indices(n_train: int, n_val: int) -> SplitIndices:
    """Build positional train/val indices over a concatenated train+val frame."""
    return SplitIndices(
        train=np.arange(n_train),
        val=np.arange(n_train, n_train + n_val),
        test=np.arange(0),
    )


@app.command()
def run_llm(config: str = CONFIG_OPTION) -> None:
    """Replay all LLM-proposed architectures and record the search history."""
    experiment_config = ExperimentConfig.from_yaml(config)
    set_global_seed(experiment_config.seed)
    configure_torch(experiment_config.training)
    data = prepare_data(experiment_config)
    trainval_rows = np.concatenate([data.indices.train, data.indices.val])
    searcher = LLMGuidedSearcher(
        LLM_ITERATIONS_DIR,
        experiment_config.training,
        data.X_raw.iloc[trainval_rows].reset_index(drop=True),
        data.y_raw.iloc[trainval_rows].reset_index(drop=True),
        local_trainval_indices(len(data.indices.train), len(data.indices.val)),
        pay_as_categorical=experiment_config.data.pay_as_categorical,
        seed=experiment_config.seed,
    )
    result = searcher.search()
    save_search_result(experiment_config.results_dir, searcher.name, result)
    result.best_spec.to_json(experiment_config.results_dir / "best_spec_llm.json")
    typer.echo(f"Best LLM iteration val ROC-AUC: {result.best_val_score:.4f}")


@app.command()
def run_autopytorch(
    config: str = CONFIG_OPTION,
    budget_s: int = typer.Option(1500, "--budget-s"),
    seeds: str = typer.Option("42", "--seeds", help="comma-separated"),
) -> None:
    """Run the Auto-PyTorch search in Docker (one container per seed)."""
    experiment_config = ExperimentConfig.from_yaml(config)
    data = prepare_data(experiment_config)
    runner = AutoPyTorchRunner(
        experiment_config.results_dir / "autopytorch_scratch", budget_s=budget_s
    )
    runner.export_data(data.X_raw, data.y_raw, data.indices)
    results = []
    for seed in [int(part) for part in seeds.split(",")]:
        results.append(runner.run_seed(seed))
        typer.echo(json.dumps({k: v for k, v in results[-1].items() if k != "statistics"}))
    with (experiment_config.results_dir / "autopytorch_results.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(results, handle, indent=2)


@app.command()
def benchmark(config: str = CONFIG_OPTION) -> None:
    """Final test-split benchmark of all best specs + references (5 seeds, CIs)."""
    experiment_config = ExperimentConfig.from_yaml(config)
    set_global_seed(experiment_config.seed)
    configure_torch(experiment_config.training)
    data = prepare_data(experiment_config)

    specs: dict[str, MLPSpec] = {}
    spec_paths = {
        "optuna_tpe": experiment_config.results_dir / "best_spec_optuna.json",
        "nsga_production": experiment_config.results_dir / "best_spec_production.json",
        "llm_guided": experiment_config.results_dir / "best_spec_llm.json",
    }
    for method, path in spec_paths.items():
        if path.exists():
            specs[method] = MLPSpec.from_json(path)
        else:
            logger.warning("Missing %s — run the %s search first", path, method)
    try:
        specs["autopytorch_best"] = best_member_spec(
            experiment_config.results_dir / "autopytorch_scratch"
        )
    except SearchError as error:
        logger.warning("Auto-PyTorch best member not benchmarked: %s", error)

    encodings = SplitEncodings(
        data.X_raw,
        data.y_raw,
        data.indices,
        experiment_config.data.pay_as_categorical,
    )
    bench = Benchmark(
        experiment_config.benchmark,
        experiment_config.training,
        encodings,
    )
    results_frame = bench.run(specs)
    results_frame = pd.concat(
        [results_frame, benchmark_ensemble(bench, experiment_config)], ignore_index=True
    )
    freeform_rows, freeform_curves = benchmark_freeform(data, experiment_config)
    results_frame = pd.concat([results_frame, freeform_rows], ignore_index=True)
    if not freeform_curves.empty:
        bench.histories = pd.concat([bench.histories, freeform_curves], ignore_index=True)
    lgbm_frame = run_lightgbm_reference(
        data.X_raw, data.y_raw, data.indices, experiment_config.benchmark
    )
    results_frame = pd.concat([results_frame, lgbm_frame], ignore_index=True)
    tuned_params_path = experiment_config.results_dir / "lightgbm_tuned_params.json"
    if tuned_params_path.exists():
        tuned_params = json.loads(tuned_params_path.read_text(encoding="utf-8"))
        tuned_frame = run_lightgbm_reference(
            data.X_raw,
            data.y_raw,
            data.indices,
            experiment_config.benchmark,
            params=tuned_params,
            method="lightgbm_tuned",
        )
        results_frame = pd.concat([results_frame, tuned_frame], ignore_index=True)
    else:
        logger.warning("No tuned LightGBM params (%s) — run tune-lightgbm first", tuned_params_path)
    flaml_path = experiment_config.results_dir / "flaml_results.json"
    if flaml_path.exists():
        flaml_rows = json.loads(flaml_path.read_text(encoding="utf-8"))
        results_frame = pd.concat([results_frame, pd.DataFrame(flaml_rows)], ignore_index=True)
    else:
        logger.warning("No FLAML results (%s) — run the nas-flaml ceiling first", flaml_path)

    experiment_config.results_dir.mkdir(parents=True, exist_ok=True)
    results_frame.to_csv(experiment_config.results_dir / "benchmark_raw.csv", index=False)

    summary = summarise(results_frame, experiment_config.benchmark.confidence)
    summary.to_csv(experiment_config.results_dir / "benchmark_summary.csv", index=False)
    baseline = naive_baseline(data.y_train, data.y_test)
    with (experiment_config.results_dir / "naive_baseline.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(baseline, handle, indent=2)

    # Persist the per-epoch curves so the learning-curve figure is reproducible from results/.
    bench.histories.to_json(
        experiment_config.results_dir / "learning_curves.json", orient="records"
    )
    plot_learning_curves(bench.histories, experiment_config.figures_dir / "learning_curves.png")
    plot_pareto(summary, experiment_config.figures_dir / "pareto_auc_vs_latency.png")
    typer.echo(summary.to_string(index=False))


def benchmark_ensemble(bench: Benchmark, experiment_config: ExperimentConfig) -> pd.DataFrame:
    """Evaluate the Caruana ensemble per seed, if its definition exists."""
    path = experiment_config.results_dir / "ensemble_members.json"
    if not path.exists():
        logger.warning("No ensemble definition at %s — run build-ensemble first", path)
        return pd.DataFrame()
    definition = EnsembleDefinition.from_dict(json.loads(path.read_text(encoding="utf-8")))
    rows = [
        asdict(bench.evaluate_ensemble(definition, seed))
        for seed in experiment_config.benchmark.seeds
    ]
    for row in rows:
        logger.info("optuna_ensemble seed=%d test ROC-AUC %.4f", row["seed"], row["test_roc_auc"])
    return pd.DataFrame(rows)


def summarise(results_frame: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Aggregate per-seed rows into mean ± CI per method."""
    summary_rows = []
    for method, group in results_frame.groupby("method"):
        auc_mean, auc_ci = confidence_interval(group["test_roc_auc"], confidence)
        pr_mean, pr_ci = confidence_interval(group["test_pr_auc"], confidence)
        summary_rows.append(
            {
                "method": method,
                "test_roc_auc_mean": auc_mean,
                "test_roc_auc_ci": auc_ci,
                "test_pr_auc_mean": pr_mean,
                "test_pr_auc_ci": pr_ci,
                "n_parameters": group["n_parameters"].median(),
                "train_seconds": group["train_seconds"].mean(),
                "inference_ms_per_1k": group["inference_ms_per_1k"].median(),
            }
        )
    return pd.DataFrame(summary_rows).sort_values("test_roc_auc_mean", ascending=False)


if __name__ == "__main__":
    app()
