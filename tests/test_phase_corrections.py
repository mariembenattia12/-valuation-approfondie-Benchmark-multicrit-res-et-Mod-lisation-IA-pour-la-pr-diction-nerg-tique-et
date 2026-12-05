import unittest

import numpy as np
import pandas as pd

from src.phase3_billing import _interpolate_predictions
from src.phase4_evaluation import _prepare_resource_criteria
from src.benchmark_native_15min import FEATURES, _make_windows
from src.benchmark_native_all_models import MODEL_NAMES


class PhaseCorrectionTests(unittest.TestCase):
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

    def test_resource_criteria_are_available_and_missing_params_are_flagged(self):
        resources = pd.DataFrame(
            {
                "model": ["classic", "deep"],
                "parameter_count": [np.nan, 1000],
                "training_time_seconds": [2.0, 4.0],
            }
        )

        prepared, criteria, imputations = _prepare_resource_criteria(resources)

        self.assertEqual(criteria, {"parameter_count": False, "training_time_seconds": False})
        self.assertEqual(prepared.loc[0, "parameter_count"], 1000)
        self.assertTrue(bool(prepared.loc[0, "parameter_count_imputed"]))
        self.assertFalse(bool(prepared.loc[1, "training_time_seconds_imputed"]))
        self.assertIn("parameter_count", imputations)


if __name__ == "__main__":
    unittest.main()
