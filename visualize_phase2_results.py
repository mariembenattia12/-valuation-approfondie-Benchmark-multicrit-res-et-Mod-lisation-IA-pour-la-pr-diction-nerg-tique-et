"""Generate visual summaries for the Phase 2 benchmark artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "resultats_phase2"


def load_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    metrics = pd.read_csv(RESULTS / "benchmark_metrics_all_models.csv")
    predictions = pd.read_csv(
        RESULTS / "benchmark_predictions_all_models.csv",
        parse_dates=["target_timestamp"],
    )
    resources = pd.read_csv(RESULTS / "benchmark_resource_usage.csv")
    configuration = json.loads(
        (RESULTS / "benchmark_configuration.json").read_text(encoding="utf-8")
    )
    return metrics, predictions, resources, configuration


def save_metric_bars(test_metrics: pd.DataFrame, metric: str, filename: str) -> None:
    targets = ["AEa", "AEr", "Pmax", "Smax"]
    figure, axes = plt.subplots(2, 2, figsize=(18, 12), constrained_layout=True)
    axes = axes.ravel()
    for axis, target in zip(axes, targets):
        data = test_metrics.loc[test_metrics["target"] == target].sort_values(metric)
        axis.barh(data["model"], data[metric], color="#1769aa")
        axis.set_title(f"{metric.upper()} — {target}")
        axis.set_xlabel(metric.upper())
        axis.grid(axis="x", alpha=0.25)
        axis.invert_yaxis()
    figure.suptitle(f"Phase 2 — comparaison des modèles sur le test ({metric.upper()})")
    figure.savefig(RESULTS / filename, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_resource_chart(resources: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(18, 8), constrained_layout=True)

    training = resources.sort_values("training_time_seconds")
    axes[0].barh(training["model"], training["training_time_seconds"], color="#ef6c00")
    axes[0].set_title("Temps d’entraînement")
    axes[0].set_xlabel("Secondes")
    axes[0].grid(axis="x", alpha=0.25)

    parameter_data = resources.dropna(subset=["parameter_count"]).sort_values(
        "parameter_count"
    )
    axes[1].barh(parameter_data["model"], parameter_data["parameter_count"], color="#2e7d32")
    axes[1].set_title("Nombre de paramètres — modèles TensorFlow")
    axes[1].set_xlabel("Paramètres")
    axes[1].grid(axis="x", alpha=0.25)

    figure.suptitle("Phase 2 — ressources consommées")
    figure.savefig(
        RESULTS / "phase2_training_resources.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def save_best_predictions(
    test_metrics: pd.DataFrame, predictions: pd.DataFrame
) -> dict[str, str]:
    best_models = (
        test_metrics.sort_values(["target", "rmse"])
        .groupby("target", as_index=False)
        .first()
        .set_index("target")["model"]
        .to_dict()
    )
    targets = ["AEa", "AEr", "Pmax", "Smax"]
    figure, axes = plt.subplots(4, 1, figsize=(18, 14), sharex=True, constrained_layout=True)
    for axis, target in zip(axes, targets):
        model = best_models[target]
        data = predictions.loc[
            (predictions["split"] == "test") & (predictions["model"] == model)
        ].sort_values("target_timestamp")
        axis.plot(data["target_timestamp"], data[f"real_{target}"], label="Réel", linewidth=2)
        axis.plot(
            data["target_timestamp"],
            data[f"pred_{target}"],
            label=f"Prédit — {model}",
            linewidth=1.5,
        )
        axis.set_ylabel(target)
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right")
    axes[-1].set_xlabel("Date cible")
    figure.suptitle("Phase 2 — réel vs prédit des meilleurs modèles sur le test")
    figure.savefig(
        RESULTS / "phase2_best_models_real_vs_predicted.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)
    return best_models


def main() -> None:
    metrics, predictions, resources, configuration = load_results()
    test_metrics = metrics.loc[metrics["split"] == "test"].copy()
    save_metric_bars(test_metrics, "rmse", "phase2_metric_ranking_rmse.png")
    save_metric_bars(test_metrics, "r2", "phase2_metric_ranking_r2.png")
    save_resource_chart(resources)
    best_models = save_best_predictions(test_metrics, predictions)
    print("Visualisations générées dans :", RESULTS)
    print("Meilleurs modèles par cible :", best_models)
    print("Configuration :", configuration)


if __name__ == "__main__":
    main()
