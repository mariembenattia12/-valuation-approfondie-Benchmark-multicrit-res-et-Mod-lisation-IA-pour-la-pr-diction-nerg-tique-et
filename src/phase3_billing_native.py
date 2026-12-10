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
        _phase2_results_dir,
        _save_invoice_reconciliation,
        _select_phase2_predictions,
        _series_frame,
    )
    from .benchmark_native_all_models import MODEL_NAMES
    from .tariff import (
        calculate_interval_costs,
        power_factor_adjustment_rate,
        power_factor_from_energy,
    )
except ImportError:  # pragma: no cover
    from phase3_billing import (
        _bill_pair,
        _load_complete_real_grid,
        _load_official_tariff,
        _phase2_results_dir,
        _save_invoice_reconciliation,
        _select_phase2_predictions,
        _series_frame,
    )
    from benchmark_native_all_models import MODEL_NAMES
    from tariff import (
        calculate_interval_costs,
        power_factor_adjustment_rate,
        power_factor_from_energy,
    )


TARGETS = ["AEa", "AEr", "Pmax", "Smax"]


def run_phase3_native(project_root: str | Path = ".") -> dict[str, pd.DataFrame]:
    """Calculate bills without interpolation from native 15-minute outputs."""
    root = Path(project_root).resolve()
    output_dir = root / "results" / "resultats_phase3"
    output_dir.mkdir(parents=True, exist_ok=True)
    phase2_dir = _phase2_results_dir(root)
    tariff_path = root / "config" / "tariff_steg_mt_2026.json"
    phase2_path = _select_phase2_predictions(phase2_dir)
    predictions = pd.read_csv(phase2_path)
    test = predictions.loc[predictions["split"].eq("test")].copy()
    test["target_timestamp"] = pd.to_datetime(test["target_timestamp"], errors="coerce")
    if test["target_timestamp"].isna().any():
        raise ValueError("Le fichier Phase 2 contient des timestamps de test invalides.")
    if test.empty:
        raise ValueError("Le fichier natif ne contient aucune prédiction de test.")
    if test.duplicated(["model", "target_timestamp"]).any():
        raise ValueError("Des timestamps de test dupliqués existent pour un modèle.")
    actual_models = set(test["model"].unique())
    if actual_models != set(MODEL_NAMES):
        raise ValueError(
            "La Phase 3 exige exactement les 14 modèles natifs; "
            f"modèles détectés : {sorted(actual_models)}"
        )

    prediction_start = test["target_timestamp"].min()
    prediction_end = test["target_timestamp"].max()
    complete_real_grid = _load_complete_real_grid(root, prediction_start, prediction_end)
    official_tariff, subscribed_power = _load_official_tariff(tariff_path)
    subscribed_power_unit = (
        "kva" if official_tariff.tariff_mode == "uniforme_facture" else "kw"
    )
    tariff_metadata = json.loads(tariff_path.read_text(encoding="utf-8"))
    expected_invoice_month = tariff_metadata["invoice_reference"]["month"]
    available_prediction_months = set(test["target_timestamp"].dt.to_period("M").astype(str))

    summary_rows: list[dict[str, object]] = []
    monthly_rows: list[pd.DataFrame] = []
    detail_rows: list[pd.DataFrame] = []

    for model_name, group in test.groupby("model", sort=True):
        predicted = _series_frame(group.sort_values("target_timestamp"), "pred")
        predicted = predicted.sort_values("target_timestamp")
        predicted_values = predicted[["AEa", "AEr", "Pmax", "Smax"]].to_numpy(dtype=float)
        if not np.isfinite(predicted_values).all() or (predicted_values < 0).any():
            raise ValueError(f"Prédictions manquantes ou négatives pour {model_name}.")
        steps = predicted["target_timestamp"].diff().dt.total_seconds().div(60).dropna()
        aligned_to_quarter_hour = predicted["target_timestamp"].eq(
            predicted["target_timestamp"].dt.floor("15min")
        ).all()
        has_quarter_hour_grid_steps = bool(
            not steps.empty and (steps > 0).all() and (steps.mod(15) == 0).all()
        )
        if not aligned_to_quarter_hour or not has_quarter_hour_grid_steps:
            raise ValueError(f"Le modèle {model_name} n'est pas entièrement natif à 15 minutes.")
        real = complete_real_grid.loc[
            complete_real_grid["target_timestamp"].isin(predicted["target_timestamp"])
        ].copy()
        real = real.sort_values("target_timestamp").reset_index(drop=True)
        predicted = predicted.reset_index(drop=True)
        if len(real) != len(predicted):
            raise ValueError(f"Des mesures réelles manquent pour les prédictions de {model_name}.")
        real_values = real[["AEa", "AEr", "Pmax", "Smax"]].to_numpy(dtype=float)
        phase2_real = _series_frame(
            group.sort_values("target_timestamp"), "real"
        )[["AEa", "AEr", "Pmax", "Smax"]].to_numpy(dtype=float)
        if not np.isfinite(real_values).all():
            raise ValueError(f"Mesures réelles manquantes pour {model_name}.")
        if not np.allclose(real_values, phase2_real, rtol=0.0, atol=1e-6):
            raise ValueError(f"Les mesures réelles Phase 1/Phase 2 divergent pour {model_name}.")

        real_bill, predicted_bill = _bill_pair(
            real, predicted, official_tariff, subscribed_power
        )
        real_total = float(real_bill["total_bill_tnd"].sum())
        predicted_total = float(predicted_bill["total_bill_tnd"].sum())
        absolute_error = abs(predicted_total - real_total)
        relative_error = 100 * absolute_error / max(abs(real_total), 1e-12)
        coverage = len(real) / max(len(complete_real_grid), 1)
        real_pf = power_factor_from_energy(
            real_bill["active_energy_kwh"], real_bill["reactive_energy_kvarh"]
        )
        predicted_pf = power_factor_from_energy(
            predicted_bill["active_energy_kwh"], predicted_bill["reactive_energy_kvarh"]
        )
        quarter_hour_steps = bool((steps == 15).all())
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
                "median_step_minutes": float(steps.median()),
                "maximum_step_minutes": float(steps.max()),
                "estimated_15min_coverage_ratio": coverage,
                "complete_15min_real_grid": bool(len(real) == len(complete_real_grid)),
                "subscribed_power": subscribed_power,
                "subscribed_power_unit": subscribed_power_unit,
                "predictions_are_native_15min": True,
                "complete_15min_model_predictions": quarter_hour_steps,
                "real_months_pf_below_0_90": int((real_pf < 0.90).sum()),
                "predicted_months_pf_below_0_90": int((predicted_pf < 0.90).sum()),
                "real_months_with_contractual_pf_penalty": int(
                    (power_factor_adjustment_rate(real_pf) > 0).sum()
                ),
                "predicted_months_with_contractual_pf_penalty": int(
                    (power_factor_adjustment_rate(predicted_pf) > 0).sum()
                ),
                "billing_scope": "phase2_native_15min_predictions_shared_timestamps",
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
        "tariff_note": tariff_metadata.get("tariff_note", ""),
        "energy_prices_tnd_per_kwh": tariff_metadata["energy_prices_tnd_per_kwh"],
        "subscribed_power": subscribed_power,
        "subscribed_power_unit": subscribed_power_unit,
        "test_models": sorted(test["model"].unique().tolist()),
        "billing_points_full_real_grid": int(len(complete_real_grid)),
        "billing_points_per_model": int(summary["billing_points"].min()),
        "billing_frequency_minutes": 15.0,
        "complete_15min_real_grid": bool(summary["complete_15min_real_grid"].all()),
        "predictions_are_native_15min": bool(summary["predictions_are_native_15min"].all()),
        "complete_15min_model_predictions": bool(
            summary["complete_15min_model_predictions"].all()
        ),
        "prediction_expansion_method": "native_15min_predictions",
        "expected_invoice_month": expected_invoice_month,
        "invoice_period_available_in_predictions": expected_invoice_month in available_prediction_months,
        "prediction_date_min": str(test["target_timestamp"].min()),
        "prediction_date_max": str(test["target_timestamp"].max()),
        "billing_is_full_calendar_coverage": bool(
            summary["complete_15min_real_grid"].all()
            and summary["complete_15min_model_predictions"].all()
        ),
        "warning": (
            "Les prédictions sont natives à 15 minutes, mais la couverture réelle est inférieure à 100 % "
            "car la période source contient des trous temporels. Les montants mensuels sont calculés "
            "sur les timestamps partagés, et ne représentent pas une facture continue complète."
            if not bool(summary["complete_15min_real_grid"].all())
            else ""
        ),
        "power_factor_rule": (
            "Le facteur de puissance est calculé mensuellement à partir des énergies active et réactive. "
            "La clause STEG est appliquée : pénalités sous 0,80, zone neutre de 0,80 à 0,90, "
            "bonification au-dessus de 0,90. PF<0,90 est aussi signalé sans inventer de pénalité."
        ),
        "invoice_reconciliation_error_tnd": float(reconciliation["reconciliation_error_tnd"].iloc[0]),
    }
    (output_dir / "phase3_facturation_configuration.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"summary": summary, "monthly": monthly, "detail": detail, "invoice_reconciliation": reconciliation}


if __name__ == "__main__":  # pragma: no cover
    print(run_phase3_native(Path(__file__).resolve().parents[1])["summary"].to_string(index=False))
