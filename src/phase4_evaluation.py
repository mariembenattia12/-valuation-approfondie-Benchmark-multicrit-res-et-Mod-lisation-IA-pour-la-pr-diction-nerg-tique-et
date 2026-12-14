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


def _prepare_resource_criteria(
    resources: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, bool], dict[str, str]]:
    """Prepare resource columns for a fair, auditable ranking.

    Incomplete resource criteria remain visible as missing and are excluded
    from the shared ranking rather than filled with invented estimates.
    """
    prepared = resources.copy()
    criteria: dict[str, bool] = {}
    notes: dict[str, str] = {}

    for column in ("parameter_count", "training_time_seconds"):
        if column not in prepared.columns:
            notes[column] = "Colonne absente de l'export Phase 2; critère exclu du classement."
            continue
        values = pd.to_numeric(prepared[column], errors="coerce")
        values = values.replace([np.inf, -np.inf], np.nan)
        prepared[column] = values
        missing = values.isna()
        prepared[f"{column}_missing"] = missing
        if missing.any():
            notes[column] = (
                f"{int(missing.sum())} valeur(s) manquante(s); critère exclu du score commun "
                "pour ne pas imputer une frugalité inconnue."
            )
            continue
        criteria[column] = False

    return prepared, criteria, notes


def _normalise(values: pd.Series, *, higher_is_better: bool) -> pd.Series:
    minimum = values.min()
    maximum = values.max()
    if not np.isfinite(minimum) or not np.isfinite(maximum) or maximum == minimum:
        return pd.Series(1.0, index=values.index)
    if higher_is_better:
        return (values - minimum) / (maximum - minimum)
    return (maximum - values) / (maximum - minimum)


def _select_predictions_for_models(
    phase2_dir: Path,
    expected_models: set[str],
) -> Path:
    latest = _select_phase2_predictions(phase2_dir)
    candidates = [latest] + [
        path
        for path in sorted(
            phase2_dir.glob("benchmark_predictions_all_models*.csv"),
            key=lambda path: (path.stat().st_mtime, path.name),
            reverse=True,
        )
        if path != latest
    ]
    for candidate in candidates:
        models = set(
            pd.read_csv(candidate, usecols=["model"])["model"]
            .dropna()
            .astype(str)
            .unique()
        )
        if models == expected_models:
            return candidate
    raise ValueError(
        "Aucun export Phase 2 ne correspond aux modèles présents dans le résumé Phase 3."
    )


def run_phase4(project_root: str | Path = ".") -> dict[str, pd.DataFrame]:
    root = Path(project_root).resolve()
    phase2_dir = _phase2_results_dir(root)
    phase3_dir = root / "results" / "resultats_phase3"
    output_dir = root / "results" / "resultats_phase4"
    output_dir.mkdir(parents=True, exist_ok=True)

    billing_path = phase3_dir / "phase3_facturation_resume.csv"
    billing = pd.read_csv(billing_path)
    if "model" not in billing.columns or billing["model"].isna().any():
        raise ValueError("Le résumé Phase 3 doit contenir une colonne model valide.")
    if billing["model"].duplicated().any():
        raise ValueError("Le résumé Phase 3 doit contenir une ligne unique par modèle.")
    billing_models = set(billing["model"].astype(str))

    predictions_path = _select_predictions_for_models(phase2_dir, billing_models)
    predictions = pd.read_csv(predictions_path, parse_dates=["target_timestamp"])
    required = {
        "model",
        "split",
        "target_timestamp",
        *(f"{kind}_{target}" for kind in ("real", "pred") for target in TARGETS),
    }
    missing_columns = sorted(required.difference(predictions.columns))
    if missing_columns:
        raise KeyError(f"Colonnes manquantes dans Phase 2 : {missing_columns}")
    test = predictions.loc[predictions["split"].eq("test")].copy()
    if test.empty:
        raise ValueError("Le fichier Phase 2 ne contient aucune prédiction de test.")
    if test["target_timestamp"].isna().any():
        raise ValueError("Le fichier Phase 2 contient des timestamps de test invalides.")
    if test.duplicated(["model", "target_timestamp"]).any():
        raise ValueError("Des timestamps de test sont dupliqués pour un modèle.")

    model_names = set(test["model"].unique())
    benchmark_configuration_path = phase2_dir / "benchmark_configuration_15min.json"
    native_configuration_applied = False
    expected_points = None
    if benchmark_configuration_path.exists():
        benchmark_configuration = json.loads(
            benchmark_configuration_path.read_text(encoding="utf-8")
        )
        expected_models = set(
            benchmark_configuration.get(
                "completed_models", benchmark_configuration.get("models", [])
            )
        )
        native_configuration_applied = bool(
            expected_models and model_names == expected_models
        )
        if native_configuration_applied:
            expected_points = benchmark_configuration.get("test_timestamp_count")

    reference_timestamps: pd.Series | None = None
    for model, group in test.groupby("model", sort=True):
        timestamps = group["target_timestamp"].sort_values().reset_index(drop=True)
        if expected_points is not None and len(timestamps) != int(expected_points):
            raise ValueError(
                f"{model} contient {len(timestamps)} points test, attendu : {expected_points}."
            )
        if reference_timestamps is None:
            reference_timestamps = timestamps
        elif not timestamps.equals(reference_timestamps):
            raise ValueError(
                f"Les timestamps de test de {model} ne correspondent pas aux autres modèles."
            )

    detail_rows: list[dict[str, object]] = []
    for model, group in test.groupby("model", sort=True):
        for target in TARGETS:
            y_true = pd.to_numeric(group[f"real_{target}"], errors="coerce").to_numpy(dtype=float)
            y_pred = pd.to_numeric(group[f"pred_{target}"], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
                raise ValueError(
                    f"Valeurs réelles/prédites non finies pour {model} / {target}."
                )
            mape, mape_count = _mape_without_zero(y_true, y_pred)
            unit = {
                "AEa": "kWh/15 min",
                "AEr": "kvarh/15 min",
                "Pmax": "kW",
                "Smax": "kVA",
            }[target]
            detail_rows.append(
                {
                    "model": model,
                    "target": target,
                    "unit": unit,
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
    metric_directions = {
        "mape_pct": False,
        "mae": False,
        "rmse": False,
        "r2": True,
    }
    for column, higher_is_better in metric_directions.items():
        detail[f"score_{column}"] = detail.groupby("target")[column].transform(
            lambda values: _normalise(values, higher_is_better=higher_is_better)
        )

    aggregate = detail.groupby("model", as_index=False).agg(
        mape_pct=("mape_pct", "mean"),
        mae=("mae", "mean"),
        rmse=("rmse", "mean"),
        r2=("r2", "mean"),
        test_points=("n_test", "min"),
        mape_nonzero_count=("mape_nonzero_count", "sum"),
    )
    target_scores = (
        detail.groupby("model", as_index=False)[
            [f"score_{column}" for column in metric_directions]
        ]
        .mean()
    )
    aggregate = aggregate.merge(target_scores, on="model", how="left")

    peak = detail.loc[detail["target"].isin(["Pmax", "Smax"])].copy()
    peak["pde_pct"] = (
        (peak["predicted_peak"] - peak["real_peak"]).abs()
        / peak["real_peak"].abs().clip(lower=1e-12)
        * 100
    )
    peak["score_pde_pct"] = peak.groupby("target")["pde_pct"].transform(
        lambda values: _normalise(values, higher_is_better=False)
    )
    peak_wide = peak.pivot(index="model", columns="target", values="pde_pct").reset_index()
    peak_wide = peak_wide.rename(columns={"Pmax": "pde_pmax_pct", "Smax": "pde_smax_pct"})
    peak_wide["pde_pct"] = peak_wide[["pde_pmax_pct", "pde_smax_pct"]].mean(axis=1)
    peak_scores = peak.groupby("model", as_index=False)["score_pde_pct"].mean()
    detail = detail.merge(
        peak[["model", "target", "pde_pct", "score_pde_pct"]],
        on=["model", "target"],
        how="left",
    )
    aggregate = aggregate.merge(peak_wide, on="model", how="left")
    aggregate = aggregate.merge(peak_scores, on="model", how="left")

    if set(billing["model"]) != model_names or billing["model"].duplicated().any():
        raise ValueError(
            "Le résumé Phase 3 doit contenir une ligne unique pour chaque modèle exporté en Phase 2."
        )
    billing = billing.rename(
        columns={
            "absolute_error_tnd": "afacture_abs_tnd",
            "relative_error_pct": "afacture_pct",
        }
    )
    billing_columns = [
        "model",
        "afacture_abs_tnd",
        "afacture_pct",
        "billing_scope",
        "billing_points",
        "estimated_15min_coverage_ratio",
        "real_15min_coverage_ratio",
        "complete_15min_real_grid",
        "complete_15min_model_predictions",
    ]
    aggregate = aggregate.merge(
        billing[billing_columns],
        on="model",
        how="left",
    )

    resources = _load_resources(phase2_dir)
    resources, resource_criteria, resource_notes = _prepare_resource_criteria(resources)
    if "model" not in resources or resources["model"].duplicated().any():
        raise ValueError("L'export des ressources Phase 2 doit avoir une ligne unique par modèle.")
    missing_resource_models = model_names - set(resources["model"])
    if missing_resource_models:
        missing_rows = pd.DataFrame(
            {
                "model": sorted(missing_resource_models),
                "parameter_count": np.nan,
                "parameter_source": "not_exported_by_phase2",
                "training_time_seconds": np.nan,
                "training_time_source": "not_exported_by_phase2",
            }
        )
        resources = pd.concat([resources, missing_rows], ignore_index=True)
        resources, resource_criteria, resource_notes = _prepare_resource_criteria(resources)
    resources = resources.loc[resources["model"].isin(model_names)].copy()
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
    aggregate["score_afacture_pct"] = _normalise(
        aggregate["afacture_pct"], higher_is_better=False
    )
    for column, higher_is_better in resource_criteria.items():
        aggregate[f"score_{column}"] = _normalise(
            aggregate[column], higher_is_better=higher_is_better
        )
    score_columns = [f"score_{column}" for column in criteria]
    if not np.isfinite(aggregate[score_columns].to_numpy(dtype=float)).all():
        raise ValueError("Des critères du classement global sont manquants ou non finis.")
    score_weights = {column: 1 / len(criteria) for column in criteria}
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
    matrix = matrix.rename(
        columns={
            "mape_pct": "MAPE",
            "pde_pct": "PDE",
            "afacture_pct": "Facture",
            "rmse": "RMSE",
            "mae": "MAE",
            "r2": "R2",
            "training_time_seconds": "Temps",
        }
    )
    figure, axis = plt.subplots(figsize=(12, 8))
    image = axis.imshow(matrix.to_numpy(), aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    axis.set_yticks(np.arange(len(matrix)), matrix.index)
    axis.set_xticks(
        np.arange(len(matrix.columns)),
        matrix.columns,
        rotation=35,
        ha="right",
        rotation_mode="anchor",
    )
    axis.set_title("Phase 4 — Heatmap des scores normalises")
    axis.set_xlabel("Critere (score eleve = meilleur)")
    for row_index in range(len(matrix)):
        for column_index in range(len(matrix.columns)):
            value = matrix.iat[row_index, column_index]
            axis.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value >= 0.55 else "#172554",
                fontsize=8,
            )
    figure.colorbar(image, ax=axis, label="Score")
    figure.tight_layout()
    figure.savefig(output_dir / "phase4_scores_normalises.png", dpi=160)
    plt.close(figure)

    configuration = {
        "source_predictions": str(predictions_path),
        "source_billing": str(billing_path),
        "split": "test",
        "models": sorted(test["model"].unique().tolist()),
        "model_count": len(model_names),
        "complete_native_14_model_set": native_configuration_applied
        and len(model_names) == 14,
        "native_benchmark_configuration_applied": native_configuration_applied,
        "criteria_used_for_ranking": list(criteria),
        "resource_criteria_excluded": [
            column for column in ("parameter_count", "training_time_seconds")
            if column not in resource_criteria
        ],
        "criteria_weights": score_weights,
        "metric_aggregation": {
            "mape": "moyenne macro des MAPE par cible; les valeurs réelles nulles sont exclues",
            "pde": "moyenne des erreurs relatives des pics Pmax et Smax",
            "afacture": "score fondé sur l'écart relatif; l'écart absolu en TND est aussi exporté",
            "mae_rmse_r2": (
                "métriques détaillées par cible; les scores sont normalisés par cible avant "
                "leur moyenne pour éviter le biais d'échelle entre kWh, kvarh, kW et kVA"
            ),
            "global_score": (
                "moyenne arithmétique des critères normalisés entre 0 et 1; tous les critères "
                "inclus ont le même poids"
            ),
        },
        "resource_criteria_notes": resource_notes,
        "resource_note": (
            "Les durées d'entraînement exportées sont intégrées au score. Le nombre de paramètres est "
            "rapporté sans imputation; comme il manque pour certains modèles classiques, ce critère est "
            "exclu du score commun. Les valeurs sont signalées dans phase4_ressources.csv."
        ),
        "billing_test_grid_is_complete": bool(
            aggregate["complete_15min_real_grid"].all()
            and aggregate["complete_15min_model_predictions"].all()
        ),
        "prediction_timestamp_coverage_ratio": float(
            aggregate["estimated_15min_coverage_ratio"].min()
        ),
        "real_data_coverage_ratio": float(
            aggregate["real_15min_coverage_ratio"].min()
        ),
        "billing_scope": sorted(aggregate["billing_scope"].dropna().unique().tolist()),
    }
    (output_dir / "phase4_configuration.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"detail": detail, "ranking": ranking, "resources": resources}


if __name__ == "__main__":  # pragma: no cover
    results = run_phase4(Path(__file__).resolve().parents[1])
    print(results["ranking"][["rank", "model", "multi_criteria_score"]].to_string(index=False))
