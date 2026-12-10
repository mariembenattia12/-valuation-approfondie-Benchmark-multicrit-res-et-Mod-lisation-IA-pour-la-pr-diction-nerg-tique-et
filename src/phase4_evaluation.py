"""Évaluation multi-critères des modèles de la phase 2.

Les métriques sont calculées sur le split ``test`` de Phase 2. La MAPE exclut
les valeurs réelles nulles afin d'éviter une division artificielle par zéro.
La facture provient du résumé de Phase 3. Les ressources de calcul sont
rapportées seulement lorsqu'elles ont été exportées par Phase 2 ; aucune durée
d'entraînement n'est reconstruite à partir de la date des fichiers.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from .phase3_billing import _phase2_results_dir, _select_phase2_predictions
except ImportError:  # pragma: no cover
    from phase3_billing import _phase2_results_dir, _select_phase2_predictions


TARGETS = ["AEa", "AEr", "Pmax", "Smax"]


def _mape_without_zero(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, int]:
    mask = np.abs(y_true) > 1e-6
    if not np.any(mask):
        return float("nan"), 0
    value = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return float(value), int(mask.sum())


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    if denominator <= 1e-12:
        return float("nan")
    return float(1 - np.sum((y_true - y_pred) ** 2) / denominator)


def _parameter_estimates() -> pd.DataFrame:
    """Retourne les paramètres calculables depuis l'architecture Phase 2.

    Ces valeurs sont des estimations déterministes de ``model.count_params()``
    pour les architectures du notebook. Les modèles classiques restent NA car
    leurs objets entraînés n'ont pas été exportés.
    """

    features = 11
    hidden = 64
    dense_head = hidden * hidden + hidden
    output_head = hidden * 4 + 4
    estimates = {
        "LSTM": 4 * (features + hidden + 1) * hidden + dense_head + output_head,
        "BiLSTM": 2 * (4 * (features + 32 + 1) * 32) + dense_head + output_head,
        "GRU": 3 * (features + hidden + 1) * hidden + dense_head + output_head,
        "CNN1D": (7 * features * hidden + hidden) + (5 * hidden * hidden + hidden) + dense_head + output_head,
        "ResNet1D_TCN": (
            features * hidden + hidden
            + 4 * (2 * (3 * hidden * hidden + hidden) + 4 * hidden)
            + dense_head
            + output_head
        ),
        "Transformer": (
            features * hidden + hidden
            + 4 * (hidden * hidden + hidden)
            + 4 * hidden
            + (hidden * 128 + 128)
            + (128 * hidden + hidden)
            + dense_head
            + output_head
        ),
        "CNN_LSTM": (5 * features * hidden + hidden) + 4 * (hidden + hidden + 1) * hidden + dense_head + output_head,
    }
    return pd.DataFrame(
        [
            {
                "model": model,
                "parameter_count": count,
                "parameter_source": "architecture_estimate",
            }
            for model, count in estimates.items()
        ]
    )


def _load_resources(phase2_dir: Path) -> pd.DataFrame:
    candidates = sorted(
        phase2_dir.glob("benchmark_resource_usage*.csv"),
        key=lambda path: (path.stat().st_mtime, path.name),
        reverse=True,
    )
    if candidates:
        resources = pd.read_csv(candidates[0])
        if "model" in resources.columns:
            if "parameter_source" not in resources:
                resources["parameter_source"] = "phase2_export"
            return resources

    resources = _parameter_estimates()
    resources["training_time_seconds"] = np.nan
    resources["training_time_source"] = "not_exported_by_phase2"
    resources["resource_status"] = "partial_parameters_only"
    return resources


def _prepare_resource_criteria(resources: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, bool], dict[str, str]]:
    """Prepare resource columns for a fair, auditable ranking.

    Phase 2 exports exact training times for every model, but some classical
    estimators do not expose a neural-network-style ``count_params`` value.
    Missing parameter counts are therefore replaced by the median of the
    available values and explicitly flagged, rather than silently dropping
    the criterion or inventing architecture parameters.
    """
    prepared = resources.copy()
    criteria: dict[str, bool] = {}
    imputations: dict[str, str] = {}

    for column in ("parameter_count", "training_time_seconds"):
        if column not in prepared.columns:
            continue
        values = pd.to_numeric(prepared[column], errors="coerce")
        finite = values.replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty:
            continue
        prepared[column] = values
        missing = ~np.isfinite(values.to_numpy(dtype=float))
        if missing.any():
            median = float(finite.median())
            prepared.loc[missing, column] = median
            prepared[f"{column}_imputed"] = missing
            imputations[column] = (
                f"{int(missing.sum())} valeur(s) manquante(s) remplacée(s) par la médiane "
                "des valeurs exportées; interpréter ce critère avec prudence."
            )
        else:
            prepared[f"{column}_imputed"] = False
        criteria[column] = False

    return prepared, criteria, imputations


def _normalise(values: pd.Series, *, higher_is_better: bool) -> pd.Series:
    minimum = values.min()
    maximum = values.max()
    if not np.isfinite(minimum) or not np.isfinite(maximum) or maximum == minimum:
        return pd.Series(1.0, index=values.index)
    if higher_is_better:
        return (values - minimum) / (maximum - minimum)
    return (maximum - values) / (maximum - minimum)


def run_phase4(project_root: str | Path = ".") -> dict[str, pd.DataFrame]:
    root = Path(project_root).resolve()
    phase2_dir = _phase2_results_dir(root)
    phase3_dir = root / "results" / "resultats_phase3"
    output_dir = root / "results" / "resultats_phase4"
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = _select_phase2_predictions(phase2_dir)
    predictions = pd.read_csv(predictions_path, parse_dates=["target_timestamp"])
    test = predictions.loc[predictions["split"].eq("test")].copy()
    if test.empty:
        raise ValueError("Le fichier Phase 2 ne contient aucune prédiction de test.")

    detail_rows: list[dict[str, object]] = []
    for model, group in test.groupby("model", sort=True):
        for target in TARGETS:
            y_true = pd.to_numeric(group[f"real_{target}"], errors="coerce").to_numpy(dtype=float)
            y_pred = pd.to_numeric(group[f"pred_{target}"], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(y_true) & np.isfinite(y_pred)
            y_true = y_true[valid]
            y_pred = y_pred[valid]
            mape, mape_count = _mape_without_zero(y_true, y_pred)
            detail_rows.append(
                {
                    "model": model,
                    "target": target,
                    "n_test": len(y_true),
                    "mape_pct": mape,
                    "mape_nonzero_count": mape_count,
                    "mae": float(np.mean(np.abs(y_true - y_pred))),
                    "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
                    "r2": _r2(y_true, y_pred),
                    "real_peak": float(np.max(y_true)),
                    "predicted_peak": float(np.max(y_pred)),
                }
            )

    detail = pd.DataFrame(detail_rows)
    aggregate = (
        detail.groupby("model", as_index=False)
        .agg(
            mape_pct=("mape_pct", "mean"),
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            r2=("r2", "mean"),
            test_points=("n_test", "min"),
        )
    )

    peak = detail.loc[detail["target"].isin(["Pmax", "Smax"])].copy()
    peak["pde_pct"] = (
        (peak["predicted_peak"] - peak["real_peak"]).abs()
        / peak["real_peak"].abs().clip(lower=1e-12)
        * 100
    )
    peak_wide = peak.pivot(index="model", columns="target", values="pde_pct").reset_index()
    peak_wide = peak_wide.rename(columns={"Pmax": "pde_pmax_pct", "Smax": "pde_smax_pct"})
    peak_wide["pde_pct"] = peak_wide[["pde_pmax_pct", "pde_smax_pct"]].mean(axis=1)
    aggregate = aggregate.merge(peak_wide, on="model", how="left")

    billing_path = phase3_dir / "phase3_facturation_resume.csv"
    billing = pd.read_csv(billing_path)
    billing = billing.rename(
        columns={
            "absolute_error_tnd": "afacture_abs_tnd",
            "relative_error_pct": "afacture_pct",
        }
    )
    aggregate = aggregate.merge(
        billing[["model", "afacture_abs_tnd", "afacture_pct", "billing_scope"]],
        on="model",
        how="left",
    )

    resources = _load_resources(phase2_dir)
    resources, resource_criteria, resource_imputations = _prepare_resource_criteria(resources)
    resources.to_csv(output_dir / "phase4_ressources.csv", index=False)
    aggregate = aggregate.merge(resources, on="model", how="left")

    criteria = {
        "mape_pct": False,
        "pde_pct": False,
        "afacture_pct": False,
        "rmse": False,
        "mae": False,
        "r2": True,
    }
    criteria.update(resource_criteria)
    for column, higher_is_better in criteria.items():
        aggregate[f"score_{column}"] = _normalise(
            aggregate[column], higher_is_better=higher_is_better
        )
    score_columns = [f"score_{column}" for column in criteria]
    aggregate["multi_criteria_score"] = aggregate[score_columns].mean(axis=1)
    aggregate["rank"] = aggregate["multi_criteria_score"].rank(
        method="min", ascending=False
    ).astype(int)
    ranking = aggregate.sort_values(["rank", "model"]).reset_index(drop=True)

    detail.to_csv(output_dir / "phase4_metriques_detail.csv", index=False)
    ranking.to_csv(output_dir / "phase4_classement.csv", index=False)

    figure, axis = plt.subplots(figsize=(13, 7))
    ordered = ranking.sort_values("multi_criteria_score", ascending=True)
    axis.barh(ordered["model"], ordered["multi_criteria_score"], color="#2563eb")
    axis.set_xlabel("Score multi-critères normalisé (plus haut = meilleur)")
    axis.set_title("Phase 4 — Classement multi-critères")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "phase4_classement.png", dpi=160)
    plt.close(figure)

    matrix = ranking.set_index("model")[score_columns].rename(
        columns={column: column.replace("score_", "") for column in score_columns}
    )
    figure, axis = plt.subplots(figsize=(11, 8))
    image = axis.imshow(matrix.to_numpy(), aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    axis.set_yticks(np.arange(len(matrix)), matrix.index)
    axis.set_xticks(np.arange(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
    axis.set_title("Phase 4 — Scores normalisés par critère")
    figure.colorbar(image, ax=axis, label="Score")
    figure.tight_layout()
    figure.savefig(output_dir / "phase4_scores_normalises.png", dpi=160)
    plt.close(figure)

    configuration = {
        "source_predictions": str(predictions_path),
        "source_billing": str(billing_path),
        "split": "test",
        "models": sorted(test["model"].unique().tolist()),
        "criteria_used_for_ranking": list(criteria),
        "resource_criteria_excluded": [
            column for column in ("parameter_count", "training_time_seconds")
            if column not in resource_criteria
        ],
        "resource_criteria_imputations": resource_imputations,
        "resource_note": (
            "Les critères de ressources sont intégrés au score lorsque les exports les rendent disponibles. "
            "Les paramètres manquants de certains modèles classiques sont imputés par la médiane et signalés "
            "dans phase4_ressources.csv; aucune durée d'entraînement n'est reconstruite."
        ),
    }
    (output_dir / "phase4_configuration.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"detail": detail, "ranking": ranking, "resources": resources}


if __name__ == "__main__":  # pragma: no cover
    results = run_phase4(Path(__file__).resolve().parents[1])
    print(results["ranking"][["rank", "model", "multi_criteria_score"]].to_string(index=False))
