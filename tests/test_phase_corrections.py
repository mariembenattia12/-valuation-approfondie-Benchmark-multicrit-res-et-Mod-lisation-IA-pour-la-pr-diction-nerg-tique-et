import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase3_billing import (
    RAW_ACTIVE_ENERGY,
    RAW_ACTIVE_POWER,
    RAW_APPARENT_POWER,
    RAW_REACTIVE_ENERGY,
    _interpolate_predictions,
    _load_complete_real_grid,
    _prediction_coverage_metadata,
    _select_phase2_predictions,
    _timestamp_grid_coverage,
)
from src.phase4_evaluation import (
    _mape_without_zero,
    _prepare_resource_criteria,
    run_phase4,
)
from src.phase3_billing_native import _invoice_month_coverage
from src.benchmark_native_15min import FEATURES, _make_windows
from src.benchmark_native_all_models import MODEL_NAMES


class PhaseCorrectionTests(unittest.TestCase):
    def test_mape_excludes_zero_actuals_and_reports_the_count(self):
        mape, count = _mape_without_zero(
            np.array([0.0, 2.0, 4.0]),
            np.array([100.0, 1.0, 6.0]),
        )

        self.assertEqual(count, 2)
        self.assertAlmostEqual(mape, 50.0)

    def test_native_benchmark_declares_all_fourteen_models(self):
        self.assertEqual(len(MODEL_NAMES), 14)
        self.assertIn("GRU", MODEL_NAMES)
        self.assertIn("Transformer", MODEL_NAMES)
        self.assertIn("XGBoost", MODEL_NAMES)

    def test_native_windows_have_96_direct_quarter_hour_targets(self):
        periods = 672 + 96
        frame = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=periods, freq="15min")})
        for index, column in enumerate(FEATURES):
            frame[column] = np.arange(periods, dtype=float) + index

        x, y, target_times = _make_windows(frame, window_size=672, horizon=96, stride=96)

        self.assertEqual(x.shape, (1, 672, len(FEATURES)))
        self.assertEqual(y.shape, (1, 96, 4))
        self.assertEqual(target_times.shape, (1, 96))
        self.assertEqual(pd.Timestamp(target_times[0, 0]), pd.Timestamp("2026-01-08 00:00"))
        self.assertEqual(pd.Timestamp(target_times[0, -1]), pd.Timestamp("2026-01-08 23:45"))

    def test_native_windows_exclude_source_gaps(self):
        window_size = 672
        horizon = 96
        periods = 2 * (window_size + horizon)
        timestamps = pd.date_range("2026-01-01", periods=periods, freq="15min")
        timestamps = timestamps.to_numpy().copy()
        timestamps[window_size + horizon :] += np.timedelta64(15, "m")
        frame = pd.DataFrame({"timestamp": timestamps})
        for index, column in enumerate(FEATURES):
            frame[column] = np.arange(periods, dtype=float) + index

        x, y, target_times = _make_windows(
            frame,
            window_size=window_size,
            horizon=horizon,
            stride=window_size + horizon,
        )

        self.assertEqual(x.shape, (2, window_size, len(FEATURES)))
        self.assertEqual(y.shape, (2, horizon, 4))
        self.assertTrue(
            np.all(np.diff(target_times, axis=1) == np.timedelta64(15, "m"))
        )

    def test_sparse_predictions_are_interpolated_on_target_grid(self):
        sparse = pd.DataFrame(
            {
                "target_timestamp": pd.to_datetime(
                    ["2026-09-01 00:00", "2026-09-01 00:30"]
                ),
                "pred_AEa": [0.0, 2.0],
                "pred_AEr": [4.0, 2.0],
                "pred_Pmax": [100.0, 120.0],
                "pred_Smax": [110.0, 130.0],
            }
        )
        grid = pd.date_range("2026-09-01 00:00", periods=3, freq="15min")

        result = _interpolate_predictions(sparse, grid)

        self.assertEqual(len(result), 3)
        np.testing.assert_allclose(result["AEa"], [0.0, 1.0, 2.0])
        np.testing.assert_allclose(result["Pmax"], [100.0, 110.0, 120.0])
        self.assertTrue((result[["AEa", "AEr"]] >= 0).all().all())

    def test_timestamp_grid_coverage_detects_missing_quarter_hour(self):
        complete = pd.Series(
            pd.date_range("2026-01-01", periods=4, freq="15min")
        )
        coverage, is_complete = _timestamp_grid_coverage(complete.drop(index=2))

        self.assertAlmostEqual(coverage, 0.75)
        self.assertFalse(is_complete)

    def test_billing_metadata_distinguishes_quarter_hour_gaps_from_sparse_data(self):
        quarter_hourly = _prediction_coverage_metadata(15.0, False)
        sparse = _prediction_coverage_metadata(1440.0, False)
        complete = _prediction_coverage_metadata(15.0, True)

        self.assertEqual(
            quarter_hourly,
            (
                "phase2_test_predictions_15min_with_gaps_interpolated_to_real_grid",
                "linear_interpolation_for_missing_15min_timestamps",
            ),
        )
        self.assertEqual(
            sparse,
            (
                "phase2_sparse_predictions_interpolated_to_15min",
                "linear_interpolation_between_sparse_predictions",
            ),
        )
        self.assertEqual(
            complete,
            (
                "phase2_test_predictions_complete_15min",
                "native_15min_predictions",
            ),
        )

    def test_phase3_prefers_the_current_kaggle_11_model_export(self):
        required_columns = [
            "model",
            "split",
            "target_timestamp",
            *(
                f"{kind}_{target}"
                for kind in ("real", "pred")
                for target in ("AEa", "AEr", "Pmax", "Smax")
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            phase2_dir = Path(temporary_directory)
            canonical = phase2_dir / "benchmark_predictions_all_models_kaggle_11.csv"
            newer_historical = phase2_dir / "benchmark_predictions_all_models_15min.csv"
            pd.DataFrame(columns=required_columns).to_csv(canonical, index=False)
            pd.DataFrame(columns=required_columns).to_csv(newer_historical, index=False)
            os.utime(canonical, (1_700_000_000, 1_700_000_000))
            os.utime(newer_historical, (1_800_000_000, 1_800_000_000))

            selected = _select_phase2_predictions(phase2_dir)

        self.assertEqual(selected, canonical)

    def test_real_grid_uses_previous_counter_reading_at_range_start(self):
        timestamps = pd.date_range("2026-01-01", periods=3, freq="15min")
        source = pd.DataFrame(
            {
                "timestamp": timestamps,
                RAW_ACTIVE_ENERGY: [10.0, 12.0, 16.0],
                RAW_REACTIVE_ENERGY: [2.0, 3.0, 5.0],
                RAW_ACTIVE_POWER: [50.0, 55.0, 60.0],
                RAW_APPARENT_POWER: [55.0, 61.0, 66.0],
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            processed = project_root / "data" / "processed"
            processed.mkdir(parents=True)
            source.to_csv(processed / "sinert_features.csv", index=False)

            result = _load_complete_real_grid(
                project_root,
                timestamps[1],
                timestamps[2],
            )

        np.testing.assert_allclose(result["AEa"], [2.0, 4.0])
        np.testing.assert_allclose(result["AEr"], [1.0, 2.0])

    def test_missing_resource_values_are_not_imputed_into_the_score(self):
        resources = pd.DataFrame(
            {
                "model": ["classic", "deep"],
                "parameter_count": [np.nan, 1000],
                "training_time_seconds": [2.0, 4.0],
            }
        )

        prepared, criteria, resource_notes = _prepare_resource_criteria(resources)

        self.assertEqual(criteria, {"training_time_seconds": False})
        self.assertTrue(pd.isna(prepared.loc[0, "parameter_count"]))
        self.assertFalse(bool(prepared.loc[1, "parameter_count_missing"]))
        self.assertIn("parameter_count", resource_notes)

    def test_phase4_uses_phase3_model_set_instead_of_stale_native_export(self):
        models = [
            "BiLSTM",
            "CNN-1D",
            "GRU",
            "LSTM",
            "Naive_J-1",
            "Naive_S-1",
            "Random_Forest",
            "SVR",
            "TCN",
            "Transformer",
            "XGBoost",
        ]
        native_models = models + ["CNN_LSTM", "LightGBM", "SARIMAX"]
        timestamps = pd.date_range("2026-01-01", periods=4, freq="15min")
        real_values = {
            "AEa": np.array([1.0, 2.0, 3.0, 4.0]),
            "AEr": np.array([2.0, 3.0, 4.0, 5.0]),
            "Pmax": np.array([10.0, 12.0, 14.0, 16.0]),
            "Smax": np.array([11.0, 13.0, 15.0, 17.0]),
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            phase2_dir = root / "phase2_benchmark_results"
            phase2_dir.mkdir()
            phase3_dir = root / "results" / "resultats_phase3"
            phase3_dir.mkdir(parents=True)

            prediction_rows = []
            for model_index, model in enumerate(models):
                for row_index, timestamp in enumerate(timestamps):
                    row = {
                        "model": model,
                        "split": "test",
                        "target_timestamp": timestamp,
                    }
                    for target, values in real_values.items():
                        row[f"real_{target}"] = values[row_index]
                        row[f"pred_{target}"] = values[row_index] + 0.1 * (model_index + 1)
                    prediction_rows.append(row)
            kaggle_export = (
                phase2_dir / "benchmark_predictions_all_models_kaggle_11_15min.csv"
            )
            pd.DataFrame(prediction_rows).to_csv(kaggle_export, index=False)

            native_rows = []
            for model in native_models:
                for row_index, timestamp in enumerate(timestamps):
                    row = {
                        "model": model,
                        "split": "test",
                        "target_timestamp": timestamp,
                    }
                    for target, values in real_values.items():
                        row[f"real_{target}"] = values[row_index]
                        row[f"pred_{target}"] = values[row_index] + 0.2
                    native_rows.append(row)
            native_export = phase2_dir / "benchmark_predictions_all_models_15min.csv"
            pd.DataFrame(native_rows).to_csv(native_export, index=False)
            future_time = time.time() + 10
            os.utime(native_export, (future_time, future_time))
            (phase2_dir / "benchmark_configuration_15min.json").write_text(
                json.dumps(
                    {"completed_models": native_models, "test_timestamp_count": 4}
                ),
                encoding="utf-8",
            )

            billing_rows = [
                {
                    "model": model,
                    "absolute_error_tnd": model_index + 1.0,
                    "relative_error_pct": model_index + 1.0,
                    "billing_scope": "shared_test_sample",
                    "billing_points": len(timestamps),
                    "estimated_15min_coverage_ratio": 1.0,
                    "real_15min_coverage_ratio": 1.0,
                    "complete_15min_real_grid": True,
                    "complete_15min_model_predictions": True,
                }
                for model_index, model in enumerate(models)
            ]
            pd.DataFrame(billing_rows).to_csv(
                phase3_dir / "phase3_facturation_resume.csv", index=False
            )
            pd.DataFrame(
                {
                    "model": models,
                    "parameter_count": [1000.0] * len(models),
                    "training_time_seconds": np.arange(1, len(models) + 1, dtype=float),
                }
            ).to_csv(
                phase2_dir / "benchmark_resource_usage_kaggle_11.csv",
                index=False,
            )

            outputs = run_phase4(root)
            configuration = json.loads(
                (root / "results" / "resultats_phase4" / "phase4_configuration.json")
                .read_text(encoding="utf-8")
            )

        self.assertEqual(set(outputs["ranking"]["model"]), set(models))
        self.assertEqual(configuration["model_count"], 11)
        self.assertFalse(configuration["complete_native_14_model_set"])
        self.assertFalse(configuration["native_benchmark_configuration_applied"])
        self.assertTrue(configuration["source_predictions"].endswith(kaggle_export.name))

    def test_invoice_month_requires_every_quarter_hour(self):
        complete = pd.Series(
            pd.date_range("2026-09-01", periods=30 * 96, freq="15min")
        )
        self.assertEqual(_invoice_month_coverage(complete, "2026-09"), (2880, 2880, True))

        incomplete = complete.drop(index=100).reset_index(drop=True)
        self.assertEqual(_invoice_month_coverage(incomplete, "2026-09"), (2879, 2880, False))


if __name__ == "__main__":
    unittest.main()
