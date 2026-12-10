"""Facturation Phase 3 directement sur les prédictions natives à 15 minutes."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from .phase3_billing import (
        _bill_pair,
        _load_complete_real_grid,
        _load_official_tariff,
        _save_invoice_reconciliation,
        _select_phase2_predictions,
        _series_frame,
    )
    from .tariff import calculate_interval_costs
except ImportError:  # pragma: no cover
    from phase3_billing import (
        _bill_pair,
        _load_complete_real_grid,
        _load_official_tariff,
        _save_invoice_reconciliation,
        _select_phase2_predictions,
        _series_frame,
    )
    from tariff import calculate_interval_costs


TARGETS = ["AEa", "AEr", "Pmax", "Smax"]


def _expected_quarter_hour_grid(month: str) -> pd.DatetimeIndex:
    """Return every 15-minute timestamp in the configured invoice month."""
    period = pd.Period(month, freq="M")
    return pd.date_range(
        period.start_time,
        period.end_time.floor("15min"),
        freq="15min",
    )


def _invoice_month_coverage(
    timestamps: pd.Series, expected_month: str
) -> tuple[int, int, bool]:
    """Check that every quarter-hour of the invoice month is predicted."""
    expected = _expected_quarter_hour_grid(expected_month)
    actual = pd.DatetimeIndex(
        timestamps.loc[timestamps.dt.to_period("M").astype(str).eq(expected_month)]
    ).drop_duplicates().sort_values()
    return len(actual), len(expected), actual.equals(expected)


def run_phase3_native(project_root: str | Path = ".") -> dict[str, pd.DataFrame]:
    """Calculate bills only when the invoice month is complete at 15 minutes."""
    root = Path(project_root).resolve()
    output_dir = root / "results" / "resultats_phase3"
    output_dir.mkdir(parents=True, exist_ok=True)
    phase2_dir = root / "results" / "resultats_phase2"
    tariff_path = root / "config" / "tariff_steg_mt_2026.json"
    phase2_path = _select_phase2_predictions(phase2_dir)
    predictions = pd.read_csv(phase2_path)
    test = predictions.loc[predictions["split"].eq("test")].copy()
    test["target_timestamp"] = pd.to_datetime(test["target_timestamp"], errors="coerce")
    test = test.dropna(subset=["target_timestamp"])
    if test.empty:
        raise ValueError("Le fichier natif ne contient aucune prédiction de test.")

    prediction_start = test["target_timestamp"].min()
    prediction_end = test["target_timestamp"].max()
    complete_real_grid = _load_complete_real_grid(root, prediction_start, prediction_end)
    official_tariff, subscribed_power_kw = _load_official_tariff(tariff_path)
    tariff_metadata = json.loads(tariff_path.read_text(encoding="utf-8"))
    expected_invoice_month = tariff_metadata["invoice_reference"]["month"]
    available_prediction_months = set(test["target_timestamp"].dt.to_period("M").astype(str))
    invoice_coverage = {
        model_name: _invoice_month_coverage(
            group["target_timestamp"], expected_invoice_month
        )
        for model_name, group in test.groupby("model", sort=True)
    }
    incomplete_invoice_models = {
        model_name: coverage
        for model_name, coverage in invoice_coverage.items()
        if not coverage[2]
    }
    if incomplete_invoice_models:
        details = ", ".join(
            f"{model}={actual}/{expected} points"
            for model, (actual, expected, _) in incomplete_invoice_models.items()
        )
        raise ValueError(
            "Facture mensuelle refusée : le mois de référence "
            f"{expected_invoice_month} n'est pas couvert à chaque pas de 15 minutes "
            f"({details}). Relancer la Phase 2 avec stride=1."
        )

    summary_rows: list[dict[str, object]] = []
    monthly_rows: list[pd.DataFrame] = []
    detail_rows: list[pd.DataFrame] = []

    for model_name, group in test.groupby("model", sort=True):
        predicted = _series_frame(group.sort_values("target_timestamp"), "pred")
        predicted = predicted.drop_duplicates("target_timestamp").sort_values("target_timestamp")
        steps = predicted["target_timestamp"].diff().dt.total_seconds().div(60).dropna()
        aligned_to_quarter_hour = predicted["target_timestamp"].dt.minute.mod(15).eq(0).all()
        has_only_quarter_hour_steps = bool(not steps.empty and (steps > 0).all() and (steps.mod(15) == 0).all())
        if not aligned_to_quarter_hour or not has_only_quarter_hour_steps:
            raise ValueError(f"Le modèle {model_name} n'est pas entièrement natif à 15 minutes.")
        real = complete_real_grid.loc[
            complete_real_grid["target_timestamp"].isin(predicted["target_timestamp"])
        ].copy()
        real = real.sort_values("target_timestamp").reset_index(drop=True)
        predicted = predicted.reset_index(drop=True)
        if len(real) != len(predicted):
            raise ValueError(f"Des mesures réelles manquent pour les prédictions de {model_name}.")

        real_bill, predicted_bill = _bill_pair(real, predicted, official_tariff, subscribed_power_kw)
        real_total = float(real_bill["total_bill_tnd"].sum())
        predicted_total = float(predicted_bill["total_bill_tnd"].sum())
        absolute_error = abs(predicted_total - real_total)
        relative_error = 100 * absolute_error / max(abs(real_total), 1e-12)
        coverage = len(real) / max(len(complete_real_grid), 1)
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
                "median_step_minutes": 15.0,
                "estimated_15min_coverage_ratio": coverage,
                "complete_15min_real_grid": bool(len(real) == len(complete_real_grid)),
                "complete_15min_model_predictions": True,
                "billing_scope": "phase2_native_15min_predictions",
                "prediction_expansion_method": "native_15min_predictions",
            }
        )
        for kind, bill in (("real", real_bill), ("predicted", predicted_bill)):
            monthly_rows.append(bill.assign(model=model_name, series=kind))
        for kind, frame in (("real", real), ("predicted", predicted)):
            detail_rows.append(calculate_interval_costs(frame, official_tariff).assign(model=model_name, series=kind))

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
    axis.bar(positions + width / 2, summary["predicted_bill_tnd"], width, label="Prédit natif")
    axis.set_xticks(positions, summary["model"], rotation=45, ha="right")
    axis.set_ylabel("Facture estimée (TND)")
    axis.set_title("Phase 3 — Facturation native à 15 minutes")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "phase3_facturation_reel_vs_predit.png", dpi=160)
    plt.close(figure)

    reconciliation = _save_invoice_reconciliation(output_dir)
    configuration = {
        "tariff_config": str(tariff_path),
        "source_predictions": str(phase2_path),
        "official_tariff_mode": official_tariff.tariff_mode,
        "test_models": sorted(test["model"].unique().tolist()),
        "billing_points_full_real_grid": int(len(complete_real_grid)),
        "billing_points_per_model": int(summary["billing_points"].min()),
        "billing_frequency_minutes": 15.0,
        "complete_15min_real_grid": bool(summary["complete_15min_real_grid"].all()),
        "complete_15min_model_predictions": bool(summary["complete_15min_model_predictions"].all()),
        "prediction_expansion_method": "native_15min_predictions",
        "expected_invoice_month": expected_invoice_month,
        "invoice_period_available_in_predictions": expected_invoice_month in available_prediction_months,
        "invoice_month_expected_points": int(next(iter(invoice_coverage.values()))[1]),
        "invoice_month_points_by_model": {
            model: int(coverage[0]) for model, coverage in invoice_coverage.items()
        },
        "invoice_month_complete_by_model": {
            model: bool(coverage[2]) for model, coverage in invoice_coverage.items()
        },
        "invoice_month_complete": bool(all(coverage[2] for coverage in invoice_coverage.values())),
        "prediction_date_min": str(test["target_timestamp"].min()),
        "prediction_date_max": str(test["target_timestamp"].max()),
        "warning": (
            "Les prédictions sont natives à 15 minutes, mais la couverture réelle est inférieure à 100 % "
            "car la période source contient des trous temporels."
            if not bool(summary["complete_15min_real_grid"].all())
            else ""
        ),
        "invoice_reconciliation_error_tnd": float(reconciliation["reconciliation_error_tnd"].iloc[0]),
    }
    (output_dir / "phase3_facturation_configuration.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"summary": summary, "monthly": monthly, "detail": detail, "invoice_reconciliation": reconciliation}


if __name__ == "__main__":  # pragma: no cover
    print(run_phase3_native(Path(__file__).resolve().parents[1])["summary"].to_string(index=False))
