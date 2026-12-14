"""Exécution reproductible de la phase 3 : facturation STEG MT.

Le module compare les montants calculés sur les valeurs réelles et sur les
prédictions de chaque modèle. La couverture temporelle et toute interpolation
des timestamps absents sont consignées dans les résultats.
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
    from .tariff import (
        TariffConfig,
        calculate_interval_costs,
        calculate_monthly_bill,
    )
except ImportError:  # pragma: no cover - permet l'exécution directe du fichier
    from tariff import TariffConfig, calculate_interval_costs, calculate_monthly_bill


TARGET_COLUMNS = ["AEa", "AEr", "Pmax", "Smax"]
RAW_ACTIVE_ENERGY = "EM_VIRTUAL kWh (kWh) [ABS]"
RAW_REACTIVE_ENERGY = "EM_VIRTUAL kvarh (kvarh) [ABS]"
RAW_ACTIVE_POWER = "EM_VIRTUAL kW dmd (kW) [MAX]"
RAW_APPARENT_POWER = "EM_VIRTUAL kVA dmd (kVA) [MAX]"


def _timestamp_grid_coverage(timestamps: pd.Series) -> tuple[float, bool]:
    values = pd.Series(pd.to_datetime(timestamps, errors="coerce"))
    values = values.dropna().drop_duplicates().sort_values().reset_index(drop=True)
    if values.empty:
        return float("nan"), False

    actual = pd.DatetimeIndex(values)
    expected = pd.date_range(
        actual.min().floor("15min"),
        actual.max().ceil("15min"),
        freq="15min",
    )
    on_grid = actual[actual == actual.floor("15min")]
    coverage = len(on_grid) / len(expected)
    return float(coverage), actual.equals(expected)


def _prediction_coverage_metadata(
    median_step_minutes: float,
    is_complete_15min: bool,
) -> tuple[str, str]:
    if is_complete_15min:
        return (
            "phase2_test_predictions_complete_15min",
            "native_15min_predictions",
        )
    if np.isfinite(median_step_minutes) and np.isclose(median_step_minutes, 15.0):
        return (
            "phase2_test_predictions_15min_with_gaps_interpolated_to_real_grid",
            "linear_interpolation_for_missing_15min_timestamps",
        )
    return (
        "phase2_sparse_predictions_interpolated_to_15min",
        "linear_interpolation_between_sparse_predictions",
    )


def _phase2_results_dir(project_root: Path) -> Path:
    """Prefer the benchmark result directory when exports are present."""

    native_dir = project_root / "phase2_benchmark_results"
    if native_dir.is_dir() and any(
        native_dir.glob("benchmark_predictions_all_models*.csv")
    ):
        return native_dir
    return project_root / "results" / "resultats_phase2"


def _select_phase2_predictions(phase2_dir: Path) -> Path:
    """Sélectionne l'export courant à 11 modèles, sinon le dernier export valide.

    Les téléchargements depuis Kaggle peuvent créer des noms comme
    ``benchmark_predictions_all_models (1).csv``.  Le fichier canonique peut
    alors être plus ancien que ce téléchargement ; on choisit donc le dernier
    fichier dont l'en-tête contient toutes les colonnes nécessaires, sauf si
    l'export Kaggle courant à 11 modèles est disponible.
    """

    required = {
        "model",
        "split",
        "target_timestamp",
        *(f"{kind}_{target}" for kind in ("real", "pred") for target in TARGET_COLUMNS),
    }
    preferred = phase2_dir / "benchmark_predictions_all_models_kaggle_11.csv"
    if preferred.is_file():
        columns = set(pd.read_csv(preferred, nrows=0).columns)
        if required.issubset(columns):
            return preferred
    candidates = sorted(
        phase2_dir.glob("benchmark_predictions_all_models*.csv"),
        key=lambda path: (path.stat().st_mtime, path.name),
        reverse=True,
    )
    for candidate in candidates:
        columns = set(pd.read_csv(candidate, nrows=0).columns)
        if required.issubset(columns):
            return candidate
    expected = phase2_dir / "benchmark_predictions_all_models.csv"
    raise FileNotFoundError(
        f"Aucun fichier de prédictions Phase 2 valide dans {phase2_dir}. "
        f"Fichier attendu notamment : {expected}"
    )


def _load_official_tariff(config_path: Path) -> tuple[TariffConfig, float]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    prices = config["energy_prices_tnd_per_kwh"]
    tariff = TariffConfig(
        peak_price=prices["peak_morning"],
        full_price=prices["full"],
        offpeak_price=prices["offpeak"],
        evening_peak_price=prices["peak_evening"],
        subscribed_power_price=(
            config["power_charge_tnd_per_kva_month"]
            if config["tariff_mode"] == "uniforme_facture"
            else config["power_charge_tnd_per_kw_month"]
        ),
        vat_rate=config["vat_rate"],
        municipal_surcharge=config["municipal_surcharge_tnd_per_kwh"],
        fixed_monthly_charge=config.get("fixed_monthly_charge_tnd", 0.0),
        rit_charge=config.get("rit_charge_tnd", 0.0),
        excess_reduction_rate=config.get("excess_reduction_rate", 0.10),
        tariff_mode=config["tariff_mode"],
    )
    subscribed_power_key = (
        "subscribed_power_kva"
        if config["tariff_mode"] == "uniforme_facture"
        else "subscribed_power_kw"
    )
    return tariff, float(config[subscribed_power_key])


def _invoice_tariff() -> TariffConfig:
    """Configuration observée sur la facture de septembre 2026."""

    return TariffConfig(
        peak_price=0.291,
        full_price=0.291,
        offpeak_price=0.291,
        evening_peak_price=0.291,
        subscribed_power_price=5.0,
        vat_rate=0.19,
        municipal_surcharge=0.010,
        rit_charge=3.500,
        tariff_mode="uniforme_facture",
    )


def _series_frame(group: pd.DataFrame, prefix: str) -> pd.DataFrame:
    columns = {
        "target_timestamp": "target_timestamp",
        f"{prefix}_AEa": "AEa",
        f"{prefix}_AEr": "AEr",
        f"{prefix}_Pmax": "Pmax",
        f"{prefix}_Smax": "Smax",
    }
    return group[list(columns)].rename(columns=columns).reset_index(drop=True)


def _load_complete_real_grid(
    project_root: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Charge les observations réelles disponibles sur la période de test."""

    processed_path = project_root / "data" / "processed" / "sinert_features.csv"
    columns = [
        "timestamp",
        RAW_ACTIVE_ENERGY,
        RAW_REACTIVE_ENERGY,
        RAW_ACTIVE_POWER,
        RAW_APPARENT_POWER,
    ]
    frame = pd.read_csv(processed_path, usecols=columns)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = (
        frame.dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )
    frame["AEa"] = pd.to_numeric(frame[RAW_ACTIVE_ENERGY], errors="coerce").diff()
    frame["AEr"] = pd.to_numeric(frame[RAW_REACTIVE_ENERGY], errors="coerce").diff()
    frame["AEa"] = frame["AEa"].where(frame["timestamp"].diff().eq(pd.Timedelta(minutes=15)))
    frame["AEr"] = frame["AEr"].where(frame["timestamp"].diff().eq(pd.Timedelta(minutes=15)))
    frame["AEa"] = frame["AEa"].clip(lower=0)
    frame["AEr"] = frame["AEr"].clip(lower=0)
    frame["Pmax"] = pd.to_numeric(frame[RAW_ACTIVE_POWER], errors="coerce").clip(lower=0)
    frame["Smax"] = pd.to_numeric(frame[RAW_APPARENT_POWER], errors="coerce").clip(lower=0)
    frame = frame.loc[frame["timestamp"].between(start, end)].copy()
    if frame.empty:
        raise ValueError("Aucune donnée réelle disponible sur la période de facturation.")
    return frame[["timestamp", "AEa", "AEr", "Pmax", "Smax"]].rename(
        columns={"timestamp": "target_timestamp"}
    )


def _interpolate_predictions(
    group: pd.DataFrame,
    target_timestamps: pd.Series,
) -> pd.DataFrame:
    """Projette les prédictions clairsemées sur une grille de 15 minutes.

    Les valeurs sont bornées à zéro pour les énergies et puissances. La
    fonction ne fabrique pas de points avant la première ou après la dernière
    prédiction disponible.
    """

    sparse = group.sort_values("target_timestamp").drop_duplicates("target_timestamp")
    sparse_times = pd.to_datetime(sparse["target_timestamp"]).astype("int64").to_numpy()
    target_times = pd.to_datetime(target_timestamps).astype("int64").to_numpy()
    if len(sparse_times) == 0:
        raise ValueError("Aucune prédiction disponible pour l'interpolation.")

    output = pd.DataFrame({"target_timestamp": pd.to_datetime(target_timestamps)})
    for target in TARGET_COLUMNS:
        values = pd.to_numeric(sparse[f"pred_{target}"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(values) & np.isfinite(sparse_times)
        if not valid.any():
            output[target] = 0.0
            continue
        if valid.sum() == 1:
            expanded = np.full(len(target_times), values[valid][0], dtype=float)
        else:
            expanded = np.interp(
                target_times,
                sparse_times[valid],
                values[valid],
            )
        output[target] = np.maximum(expanded, 0.0)
    return output


def _bill_pair(
    real: pd.DataFrame,
    predicted: pd.DataFrame,
    tariff: TariffConfig,
    subscribed_power_kw: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    demand_column = "Smax" if tariff.tariff_mode == "uniforme_facture" else "Pmax"
    demand_unit = "kva" if demand_column == "Smax" else "kw"
    real_costs = calculate_interval_costs(real, tariff)
    predicted_costs = calculate_interval_costs(predicted, tariff)
    real_bill = calculate_monthly_bill(
        real_costs,
        tariff,
        active_power_column=demand_column,
        subscribed_power_kw=subscribed_power_kw,
        subscribed_power_unit=demand_unit,
    )
    predicted_bill = calculate_monthly_bill(
        predicted_costs,
        tariff,
        active_power_column=demand_column,
        subscribed_power_kw=subscribed_power_kw,
        subscribed_power_unit=demand_unit,
    )
    return real_bill, predicted_bill


def _save_invoice_reconciliation(output_dir: Path) -> pd.DataFrame:
    tariff = _invoice_tariff()
    invoice_row = pd.DataFrame(
        {
            "target_timestamp": [pd.Timestamp("2026-09-15 12:00")],
            "AEa": [101065.0],
            "AEr": [38162.0],
            "Pmax": [358.0],
            "Smax": [np.nan],
            "invoice_pf": [0.94],
        }
    )
    costs = calculate_interval_costs(
        invoice_row,
        tariff,
        power_factor_column="invoice_pf",
    )
    bill = calculate_monthly_bill(
        costs,
        tariff,
        # Invoice gives active demand in kW, but not apparent demand in kVA.
        # Do not compare it to the 600 kVA subscription for an overrun fee.
        active_power_column=None,
        subscribed_power_kw=600.0,
        subscribed_power_unit="kva",
    )
    expected = 38881.993
    output = bill.assign(
        invoice_number="61096187",
        invoice_recorded_maximum_demand_kw=358.0,
        observed_net_to_pay_tnd=expected,
    )
    output["reconciliation_error_tnd"] = output["total_bill_tnd"] - expected
    output.to_csv(output_dir / "phase3_facture_steg_reconciliation.csv", index=False)
    return output


def run_phase3(project_root: str | Path = ".") -> dict[str, pd.DataFrame]:
    """Exécute le calcul réel/prédit et écrit les livrables de la phase 3."""

    root = Path(project_root).resolve()
    output_dir = root / "results" / "resultats_phase3"
    output_dir.mkdir(parents=True, exist_ok=True)
    phase2_dir = _phase2_results_dir(root)
    tariff_path = root / "config" / "tariff_steg_mt_2026.json"
    phase2_path = _select_phase2_predictions(phase2_dir)

    predictions = pd.read_csv(phase2_path)
    required = {
        "model",
        "split",
        "target_timestamp",
        *(f"{kind}_{target}" for kind in ("real", "pred") for target in TARGET_COLUMNS),
    }
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise KeyError(f"Colonnes manquantes dans les prédictions : {missing}")

    test = predictions.loc[predictions["split"].eq("test")].copy()
    test["target_timestamp"] = pd.to_datetime(test["target_timestamp"], errors="coerce")
    test = test.dropna(subset=["target_timestamp"])
    prediction_start = test["target_timestamp"].min()
    prediction_end = test["target_timestamp"].max()
    complete_real_grid = _load_complete_real_grid(
        root,
        prediction_start,
        prediction_end,
    )
    official_tariff, subscribed_power_kw = _load_official_tariff(tariff_path)
    tariff_metadata = json.loads(tariff_path.read_text(encoding="utf-8"))
    expected_invoice_month = tariff_metadata["invoice_reference"]["month"]
    available_prediction_months = set(test["target_timestamp"].dt.to_period("M").astype(str))
    invoice_period_available = expected_invoice_month in available_prediction_months

    timestamp_steps = (
        test[["model", "target_timestamp"]]
        .drop_duplicates()
        .sort_values(["model", "target_timestamp"])
        .groupby("model")["target_timestamp"]
        .diff()
        .dt.total_seconds()
        .div(60)
        .dropna()
    )
    median_step_minutes = float(timestamp_steps.median()) if not timestamp_steps.empty else np.nan
    prediction_coverages = [
        _timestamp_grid_coverage(group["target_timestamp"])
        for _, group in test.groupby("model", sort=True)
    ]
    coverage_ratio = min(
        (coverage for coverage, _ in prediction_coverages),
        default=float("nan"),
    )
    is_complete_15min = bool(
        prediction_coverages and all(complete for _, complete in prediction_coverages)
    )
    _, real_timestamps_complete = _timestamp_grid_coverage(
        complete_real_grid["target_timestamp"]
    )
    real_timestamps = pd.to_datetime(complete_real_grid["target_timestamp"])
    expected_real_points = len(
        pd.date_range(
            real_timestamps.min().floor("15min"),
            real_timestamps.max().ceil("15min"),
            freq="15min",
        )
    )
    real_on_grid = real_timestamps.eq(real_timestamps.dt.floor("15min"))
    real_values_valid = np.isfinite(
        complete_real_grid[TARGET_COLUMNS].to_numpy(dtype=float)
    ).all(axis=1)
    real_coverage_ratio = float(
        (real_on_grid.to_numpy() & real_values_valid).sum() / expected_real_points
    )
    real_values_complete = bool(real_values_valid.all())
    is_complete_real_grid = real_timestamps_complete and real_values_complete
    billing_scope, prediction_expansion_method = _prediction_coverage_metadata(
        median_step_minutes,
        is_complete_15min,
    )

    summary_rows = []
    monthly_rows = []
    detail_rows = []
    for model_name, group in test.groupby("model", sort=True):
        group = group.sort_values("target_timestamp").reset_index(drop=True)
        real = complete_real_grid.copy()
        predicted = _interpolate_predictions(
            group,
            complete_real_grid["target_timestamp"],
        )
        real_bill, predicted_bill = _bill_pair(
            real,
            predicted,
            official_tariff,
            subscribed_power_kw,
        )
        real_total = float(real_bill["total_bill_tnd"].sum())
        predicted_total = float(predicted_bill["total_bill_tnd"].sum())
        absolute_error = abs(predicted_total - real_total)
        relative_error = 100 * absolute_error / max(abs(real_total), 1e-12)
        summary_rows.append(
            {
                "model": model_name,
                "tariff_mode": official_tariff.tariff_mode,
                "real_bill_tnd": real_total,
                "predicted_bill_tnd": predicted_total,
                "absolute_error_tnd": absolute_error,
                "relative_error_pct": relative_error,
                "test_points": len(group),
                "billing_points": len(real),
                "billing_frequency_minutes": 15.0,
                "median_step_minutes": median_step_minutes,
                "estimated_15min_coverage_ratio": coverage_ratio,
                "real_15min_coverage_ratio": real_coverage_ratio,
                "complete_15min_real_grid": is_complete_real_grid,
                "complete_15min_model_predictions": is_complete_15min,
                "billing_scope": billing_scope,
                "prediction_expansion_method": prediction_expansion_method,
            }
        )
        for kind, bill in (("real", real_bill), ("predicted", predicted_bill)):
            monthly_rows.append(bill.assign(model=model_name, series=kind))
        for kind, frame in (("real", real), ("predicted", predicted)):
            costs = calculate_interval_costs(frame, official_tariff)
            detail_rows.append(costs.assign(model=model_name, series=kind))

    summary = pd.DataFrame(summary_rows).sort_values("relative_error_pct")
    monthly = pd.concat(monthly_rows, ignore_index=True)
    detail = pd.concat(detail_rows, ignore_index=True)
    summary.to_csv(output_dir / "phase3_facturation_resume.csv", index=False)
    monthly.to_csv(output_dir / "phase3_facturation_mensuelle.csv", index=False)
    detail.to_csv(output_dir / "phase3_facturation_detail.csv", index=False)

    figure, axis = plt.subplots(figsize=(14, 7))
    positions = np.arange(len(summary))
    width = 0.38
    axis.bar(positions - width / 2, summary["real_bill_tnd"], width, label="Réel")
    axis.bar(positions + width / 2, summary["predicted_bill_tnd"], width, label="Prédit")
    axis.set_xticks(positions, summary["model"], rotation=45, ha="right")
    axis.set_ylabel("Facture estimée (TND)")
    axis.set_title("Phase 3 — Facturation réelle vs prédite")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "phase3_facturation_reel_vs_predit.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 6))
    axis.bar(summary["model"], summary["relative_error_pct"], color="#d97706")
    axis.set_ylabel("Écart financier relatif (%)")
    axis.set_title("Phase 3 — Écart financier par modèle")
    axis.tick_params(axis="x", rotation=45)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "phase3_ecart_financier_pct.png", dpi=160)
    plt.close(figure)

    reconciliation = _save_invoice_reconciliation(output_dir)
    configuration = {
        "tariff_config": str(tariff_path),
        "source_predictions": str(phase2_path),
        "official_tariff_mode": official_tariff.tariff_mode,
        "subscribed_power": subscribed_power_kw,
        "subscribed_power_unit": (
            "kva" if official_tariff.tariff_mode == "uniforme_facture" else "kw"
        ),
        "test_models": sorted(test["model"].unique().tolist()),
        "test_points_per_model": int(test.groupby("model").size().min()),
        "billing_points": int(len(complete_real_grid)),
        "billing_frequency_minutes": 15.0,
        "median_step_minutes": median_step_minutes,
        "estimated_15min_coverage_ratio": coverage_ratio,
        "real_15min_coverage_ratio": real_coverage_ratio,
        "complete_15min_real_grid": is_complete_real_grid,
        "complete_15min_model_predictions": is_complete_15min,
        "prediction_expansion_method": prediction_expansion_method,
        "billing_scope": billing_scope,
        "expected_invoice_month": expected_invoice_month,
        "invoice_period_available_in_predictions": invoice_period_available,
        "prediction_date_min": str(test["target_timestamp"].min()),
        "prediction_date_max": str(test["target_timestamp"].max()),
        "warning": (
            "Les prédictions sont espacées d'environ 15 minutes, mais certains "
            "timestamps manquent et ont été interpolés pour l'estimation. "
            f"La couverture réelle est de {real_coverage_ratio:.2%} et la "
            f"couverture prédite de {coverage_ratio:.2%}; les grilles ne sont "
            "donc pas complètes. Le mois de facture de référence n'est pas "
            "couvert par cette période de test."
            if not is_complete_15min or not is_complete_real_grid
            else ""
        ),
        "invoice_reconciliation_error_tnd": float(reconciliation["reconciliation_error_tnd"].iloc[0]),
    }
    (output_dir / "phase3_facturation_configuration.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "summary": summary,
        "monthly": monthly,
        "detail": detail,
        "invoice_reconciliation": reconciliation,
    }


if __name__ == "__main__":  # pragma: no cover
    result = run_phase3(Path(__file__).resolve().parents[1])
    print(result["summary"].to_string(index=False))
    print(result["invoice_reconciliation"].to_string(index=False))
