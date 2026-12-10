"""Benchmark natif à 15 minutes pour les 14 modèles du projet.

Chaque modèle produit directement 96 intervalles futurs x 4 sorties
(``AEa``, ``AEr``, ``Pmax``, ``Smax``). Le module est conçu pour être lancé
localement ou dans Kaggle avec un GPU TensorFlow lorsque celui-ci est activé.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .benchmark_native_15min import (
    FEATURES,
    TARGETS,
    _build_gru,
    _load_interval_frame,
    _make_windows,
    _metrics,
    _scale_train_only,
)


MODEL_NAMES = [
    "BiLSTM",
    "CNN1D",
    "CNN_LSTM",
    "GRU",
    "LSTM",
    "LightGBM",
    "Naive_t672",
    "Naive_t96",
    "Random_Forest",
    "ResNet1D_TCN",
    "SARIMAX",
    "SVR",
    "Transformer",
    "XGBoost",
]


def _build_deep_model(name: str, window_size: int, n_features: int, horizon: int, n_targets: int):
    import tensorflow as tf

    inputs = tf.keras.Input((window_size, n_features))
    if name == "LSTM":
        encoded = tf.keras.layers.LSTM(64)(inputs)
    elif name == "BiLSTM":
        encoded = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32))(inputs)
    elif name == "GRU":
        encoded = tf.keras.layers.GRU(64)(inputs)
    elif name == "CNN1D":
        encoded = tf.keras.layers.Conv1D(64, 7, padding="same", activation="relu")(inputs)
        encoded = tf.keras.layers.Conv1D(64, 5, padding="same", activation="relu")(encoded)
        encoded = tf.keras.layers.GlobalAveragePooling1D()(encoded)
    elif name == "CNN_LSTM":
        encoded = tf.keras.layers.Conv1D(64, 5, padding="same", activation="relu")(inputs)
        encoded = tf.keras.layers.LSTM(64)(encoded)
    elif name == "ResNet1D_TCN":
        encoded = tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu")(inputs)
        for _ in range(3):
            residual = encoded
            encoded = tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu", dilation_rate=2)(encoded)
            encoded = tf.keras.layers.Conv1D(64, 3, padding="same")(encoded)
            encoded = tf.keras.layers.Add()([encoded, residual])
            encoded = tf.keras.layers.Activation("relu")(encoded)
        encoded = tf.keras.layers.GlobalAveragePooling1D()(encoded)
    elif name == "Transformer":
        encoded = tf.keras.layers.Dense(64)(inputs)
        attention = tf.keras.layers.MultiHeadAttention(num_heads=4, key_dim=16)(encoded, encoded)
        encoded = tf.keras.layers.LayerNormalization()(encoded + attention)
        feed_forward = tf.keras.layers.Dense(128, activation="relu")(encoded)
        feed_forward = tf.keras.layers.Dense(64)(feed_forward)
        encoded = tf.keras.layers.LayerNormalization()(encoded + feed_forward)
        encoded = tf.keras.layers.GlobalAveragePooling1D()(encoded)
    else:
        raise ValueError(f"Architecture profonde inconnue : {name}")
    encoded = tf.keras.layers.Dense(256, activation="relu")(encoded)
    outputs = tf.keras.layers.Dense(horizon * n_targets)(encoded)
    outputs = tf.keras.layers.Reshape((horizon, n_targets))(outputs)
    model = tf.keras.Model(inputs, outputs, name=f"{name}_native_15min")
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def _train_sklearn(model_name: str, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.svm import SVR

    y_flat = y_train.reshape(len(y_train), -1)
    if model_name == "Random_Forest":
        estimator = RandomForestRegressor(
            n_estimators=80, max_depth=18, min_samples_leaf=2, n_jobs=-1, random_state=42
        )
    elif model_name == "SVR":
        estimator = SVR(C=10.0, epsilon=0.05, cache_size=2048)
    else:
        raise ValueError(model_name)
    model = MultiOutputRegressor(estimator, n_jobs=-1)
    model.fit(x_train, y_flat)
    return model.predict(x_test).reshape(len(x_test), y_train.shape[1], y_train.shape[2])


def _train_boosting(model_name: str, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    from sklearn.multioutput import MultiOutputRegressor

    y_flat = y_train.reshape(len(y_train), -1)
    if model_name == "LightGBM":
        from lightgbm import LGBMRegressor

        estimator = LGBMRegressor(
            n_estimators=80,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            verbosity=-1,
            random_state=42,
        )
    elif model_name == "XGBoost":
        from xgboost import XGBRegressor

        estimator = XGBRegressor(
            n_estimators=80,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=-1,
            objective="reg:squarederror",
            random_state=42,
        )
    else:
        raise ValueError(model_name)
    model = MultiOutputRegressor(estimator, n_jobs=-1)
    model.fit(x_train, y_flat)
    return model.predict(x_test).reshape(len(x_test), y_train.shape[1], y_train.shape[2])


def _train_sarimax(y_train: np.ndarray, y_test: np.ndarray) -> np.ndarray:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    forecast = []
    horizon = y_test.shape[1]
    for target_index in range(y_train.shape[2]):
        series = y_train[:, :, target_index].reshape(-1)
        model = SARIMAX(
            series,
            order=(1, 0, 1),
            seasonal_order=(0, 0, 0, 0),
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        values = model.forecast(steps=len(y_test) * horizon)
        forecast.append(np.asarray(values, dtype=float).reshape(len(y_test), horizon))
    return np.stack(forecast, axis=-1)


def _append_predictions(
    rows: list[pd.DataFrame],
    model_name: str,
    prediction: np.ndarray,
    real: np.ndarray,
    timestamps: np.ndarray,
) -> None:
    for row_index in range(len(prediction)):
        pred = pd.DataFrame(prediction[row_index], columns=[f"pred_{target}" for target in TARGETS])
        true = pd.DataFrame(real[row_index], columns=[f"real_{target}" for target in TARGETS])
        rows.append(
            pd.concat([true, pred], axis=1).assign(
                model=model_name,
                split="test",
                target_timestamp=pd.to_datetime(timestamps[row_index]),
                forecast_origin=pd.to_datetime(timestamps[row_index, 0]),
            )
        )


def run_native_all_models(
    project_root: str | Path = ".",
    *,
    window_size: int = 672,
    horizon: int = 96,
    stride: int = 1,
    train_stride: int = 96,
    epochs: int = 12,
    models: list[str] | None = None,
) -> dict[str, object]:
    """Train/export native models with one forecast origin per 15 minutes by default.

    ``stride=1`` is required for monthly invoicing. Larger strides are allowed
    only for explicitly requested smoke benchmarks.
    """
    root = Path(project_root).resolve()
    output_dir = root / "results" / "resultats_phase2"
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = models or MODEL_NAMES
    if stride < 1 or train_stride < 1:
        raise ValueError("stride and train_stride must be positive 15-minute steps")
    unknown = sorted(set(selected).difference(MODEL_NAMES))
    if unknown:
        raise ValueError(f"Modèles inconnus : {unknown}")

    frame = _load_interval_frame(root)
    x, y, target_times = _make_windows(
        frame, window_size, horizon, train_stride
    )
    n_samples = len(x)
    train_end = int(n_samples * 0.70)
    validation_end = int(n_samples * 0.85)
    x_train, x_val = x[:train_end], x[train_end:validation_end]
    y_train, y_val = y[:train_end], y[train_end:validation_end]
    prediction_start = target_times[validation_end, 0]
    prediction_end = target_times[-1, -1]
    x_test, y_test, test_times = _make_windows(
        frame,
        window_size,
        horizon,
        stride,
        target_start=prediction_start,
        target_end=prediction_end,
    )
    scaled_x, scaled_y, y_mean, y_std = _scale_train_only(
        x_train, [x_val, x_test], y_train, [y_val, y_test]
    )
    x_train_s, x_val_s, x_test_s = scaled_x
    y_train_s, y_val_s, y_test_s = scaled_y
    # Classical estimators operate on the most recent day to keep the native
    # multi-output problem tractable on Kaggle and local machines.
    classical_train = x_train_s[:, -horizon:, :].reshape(len(x_train_s), -1)
    classical_test = x_test_s[:, -horizon:, :].reshape(len(x_test_s), -1)

    prediction_rows: list[pd.DataFrame] = []
    metrics_rows: list[dict[str, object]] = []
    resource_rows: list[dict[str, object]] = []
    for model_name in selected:
        started = time.perf_counter()
        if model_name == "Naive_t96":
            prediction = np.maximum(x_test[:, -horizon:, :4], 0.0)
            parameter_count = 0
            parameter_source = "deterministic_baseline"
        elif model_name == "Naive_t672":
            prediction = np.maximum(x_test[:, :horizon, :4], 0.0)
            parameter_count = 0
            parameter_source = "deterministic_baseline"
        elif model_name in {"Random_Forest", "SVR"}:
            prediction = _train_sklearn(model_name, classical_train, y_train_s, classical_test)
            prediction = prediction * y_std + y_mean
            parameter_count = 0
            parameter_source = "not_defined_for_classical_estimator"
        elif model_name in {"LightGBM", "XGBoost"}:
            prediction = _train_boosting(model_name, classical_train, y_train_s, classical_test)
            prediction = prediction * y_std + y_mean
            parameter_count = 0
            parameter_source = "not_defined_for_classical_estimator"
        elif model_name == "SARIMAX":
            prediction = _train_sarimax(y_train, y_test)
            parameter_count = 0
            parameter_source = "statsmodels_fitted_parameters_not_counted"
        else:
            import tensorflow as tf

            tf.keras.backend.clear_session()
            model = _build_deep_model(model_name, window_size, len(FEATURES), horizon, len(TARGETS))
            callbacks = [
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
            ]
            model.fit(
                x_train_s,
                y_train_s,
                validation_data=(x_val_s, y_val_s),
                epochs=epochs,
                batch_size=16,
                verbose=0,
                callbacks=callbacks,
            )
            prediction = model.predict(x_test_s, verbose=0) * y_std + y_mean
            parameter_count = int(model.count_params())
            parameter_source = "tensorflow_model_count_params"
            model.save(output_dir / f"{model_name}_native_15min.keras")
        prediction = np.maximum(np.asarray(prediction, dtype=float), 0.0)
        elapsed = time.perf_counter() - started
        scores = _metrics(y_test, prediction)
        metrics_rows.append(
            {"model": model_name, "split": "test", "n_points": int(prediction.size // len(TARGETS)), **scores}
        )
        resource_rows.append(
            {
                "model": model_name,
                "training_time_seconds": float(elapsed),
                "parameter_count": parameter_count,
                "parameter_source": parameter_source,
            }
        )
        _append_predictions(prediction_rows, model_name, prediction, y_test, test_times)

    prediction_frame = pd.concat(prediction_rows, ignore_index=True)
    prediction_frame = prediction_frame[
        [
            "model",
            "split",
            "target_timestamp",
            "forecast_origin",
            *[f"real_{target}" for target in TARGETS],
            *[f"pred_{target}" for target in TARGETS],
        ]
    ].sort_values(["model", "target_timestamp", "forecast_origin"])
    prediction_frame = prediction_frame.drop_duplicates(
        ["model", "target_timestamp"], keep="first"
    )
    prediction_frame = prediction_frame.drop(columns=["forecast_origin"])
    prediction_frame.to_csv(output_dir / "benchmark_predictions_all_models_15min.csv", index=False)
    pd.DataFrame(metrics_rows).sort_values("mape_pct").to_csv(
        output_dir / "benchmark_metrics_all_models_15min.csv", index=False
    )
    pd.DataFrame(resource_rows).to_csv(output_dir / "benchmark_resource_usage_15min.csv", index=False)
    configuration = {
        "native_15min_predictions": True,
        "all_14_models_requested": len(selected) == len(MODEL_NAMES),
        "window_size_steps": window_size,
        "horizon_steps": horizon,
        "stride_steps": stride,
        "training_stride_steps": train_stride,
        "continuous_15min_predictions": stride == 1,
        "frequency_minutes": 15,
        "models": selected,
        "features": FEATURES,
        "targets": TARGETS,
        "split_sizes": {
            "train": train_end,
            "validation": validation_end - train_end,
            "test": int(len(test_times)),
        },
        "prediction_rows_per_model": int(
            prediction_frame.groupby("model").size().min()
        ),
        "interpolation_used": False,
    }
    (output_dir / "benchmark_configuration_15min.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "predictions": prediction_frame,
        "metrics": pd.DataFrame(metrics_rows),
        "resources": pd.DataFrame(resource_rows),
        "configuration": configuration,
    }


if __name__ == "__main__":  # pragma: no cover
    result = run_native_all_models(Path(__file__).resolve().parents[1])
    print(result["metrics"].sort_values("mape_pct").to_string(index=False))
