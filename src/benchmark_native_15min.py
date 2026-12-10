"""Benchmark de prévision native à 15 minutes.

La phase 2 historique produisait une sortie par jour. Ce module conserve
les mesures préparées à 15 minutes, construit une cible de 96 intervalles
pour les 24 prochaines heures et exporte une ligne par quart d'heure.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


RAW_ACTIVE_ENERGY = "EM_VIRTUAL kWh (kWh) [ABS]"
RAW_REACTIVE_ENERGY = "EM_VIRTUAL kvarh (kvarh) [ABS]"
RAW_ACTIVE_POWER = "EM_VIRTUAL kW dmd (kW) [MAX]"
RAW_APPARENT_POWER = "EM_VIRTUAL kVA dmd (kVA) [MAX]"
RAW_ACTIVE_SYSTEM = "EM_VIRTUAL kW sys (kW) [AVG]"
RAW_APPARENT_SYSTEM = "EM_VIRTUAL kVA sys (kVA) [AVG]"
PF = "power_factor_estimated"
TARGETS = ["AEa", "AEr", "Pmax", "Smax"]
FEATURES = [
    *TARGETS,
    RAW_ACTIVE_SYSTEM,
    RAW_APPARENT_SYSTEM,
    PF,
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
]


def _load_interval_frame(project_root: Path) -> pd.DataFrame:
    path = project_root / "data" / "processed" / "sinert_features.csv"
    columns = [
        "timestamp",
        RAW_ACTIVE_ENERGY,
        RAW_REACTIVE_ENERGY,
        RAW_ACTIVE_POWER,
        RAW_APPARENT_POWER,
        RAW_ACTIVE_SYSTEM,
        RAW_APPARENT_SYSTEM,
        PF,
        "hour_sin",
        "hour_cos",
        "day_of_week_sin",
        "day_of_week_cos",
    ]
    frame = pd.read_csv(path, usecols=columns)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = (
        frame.dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )
    step_ok = frame["timestamp"].diff().eq(pd.Timedelta(minutes=15))
    frame["AEa"] = pd.to_numeric(frame[RAW_ACTIVE_ENERGY], errors="coerce").diff().where(step_ok)
    frame["AEr"] = pd.to_numeric(frame[RAW_REACTIVE_ENERGY], errors="coerce").diff().where(step_ok)
    frame["AEa"] = frame["AEa"].clip(lower=0)
    frame["AEr"] = frame["AEr"].clip(lower=0)
    frame["Pmax"] = pd.to_numeric(frame[RAW_ACTIVE_POWER], errors="coerce").clip(lower=0)
    frame["Smax"] = pd.to_numeric(frame[RAW_APPARENT_POWER], errors="coerce").clip(lower=0)
    frame[RAW_ACTIVE_SYSTEM] = pd.to_numeric(frame[RAW_ACTIVE_SYSTEM], errors="coerce")
    frame[RAW_APPARENT_SYSTEM] = pd.to_numeric(frame[RAW_APPARENT_SYSTEM], errors="coerce")
    frame[PF] = pd.to_numeric(frame[PF], errors="coerce")
    frame = frame.dropna(subset=FEATURES).reset_index(drop=True)
    return frame[["timestamp", *FEATURES]]


def _make_windows(
    frame: pd.DataFrame,
    window_size: int,
    horizon: int,
    stride: int,
    target_start: object | None = None,
    target_end: object | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = frame[FEATURES].to_numpy(dtype=np.float32)
    targets = frame[TARGETS].to_numpy(dtype=np.float32)
    timestamps = frame["timestamp"].to_numpy()
    timestamp_steps = np.diff(timestamps)
    expected_step = np.timedelta64(15, "m")
    minimum_target = (
        np.datetime64(pd.Timestamp(target_start)) if target_start is not None else None
    )
    maximum_target = (
        np.datetime64(pd.Timestamp(target_end)) if target_end is not None else None
    )
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    target_times: list[np.ndarray] = []
    for start in range(0, len(frame) - window_size - horizon + 1, stride):
        input_end = start + window_size
        target_stop = input_end + horizon
        first_target = timestamps[input_end]
        last_target = timestamps[target_stop - 1]
        if minimum_target is not None and first_target < minimum_target:
            continue
        if maximum_target is not None and last_target > maximum_target:
            continue
        if not np.all(timestamp_steps[start : target_stop - 1] == expected_step):
            continue
        x_rows.append(features[start:input_end])
        y_rows.append(targets[input_end:target_stop])
        target_times.append(timestamps[input_end:target_stop])
    if not x_rows:
        raise ValueError("La série est trop courte pour construire les fenêtres natives.")
    return np.stack(x_rows), np.stack(y_rows), np.stack(target_times)


def _scale_train_only(
    x_train: np.ndarray,
    x_other: list[np.ndarray],
    y_train: np.ndarray,
    y_other: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    x_mean = x_train.reshape(-1, x_train.shape[-1]).mean(axis=0)
    x_std = x_train.reshape(-1, x_train.shape[-1]).std(axis=0)
    x_std = np.where(x_std < 1e-6, 1.0, x_std)
    y_mean = y_train.reshape(-1, y_train.shape[-1]).mean(axis=0)
    y_std = y_train.reshape(-1, y_train.shape[-1]).std(axis=0)
    y_std = np.where(y_std < 1e-6, 1.0, y_std)
    x_scaled = [(x - x_mean) / x_std for x in [x_train, *x_other]]
    y_scaled = [(y - y_mean) / y_std for y in [y_train, *y_other]]
    return x_scaled, y_scaled, y_mean, y_std


def _build_gru(window_size: int, n_features: int, horizon: int, n_targets: int):
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input((window_size, n_features)),
            tf.keras.layers.GRU(64),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dense(horizon * n_targets),
            tf.keras.layers.Reshape((horizon, n_targets)),
        ],
        name="GRU_native_15min",
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    true = y_true.reshape(-1, y_true.shape[-1])
    pred = y_pred.reshape(-1, y_pred.shape[-1])
    mask = np.abs(true) > 1e-6
    mape = np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100
    rmse = np.sqrt(np.mean((true - pred) ** 2))
    mae = np.mean(np.abs(true - pred))
    denominator = np.sum((true - true.mean(axis=0)) ** 2)
    r2 = 1 - np.sum((true - pred) ** 2) / max(denominator, 1e-12)
    return {"mape_pct": float(mape), "rmse": float(rmse), "mae": float(mae), "r2": float(r2)}


def run_native_benchmark(
    project_root: str | Path = ".",
    *,
    window_size: int = 672,
    horizon: int = 96,
    stride: int = 1,
    train_stride: int = 96,
    epochs: int = 12,
) -> dict[str, object]:
    """Train native 15-minute baselines and a direct multi-horizon GRU."""
    root = Path(project_root).resolve()
    output_dir = root / "results" / "resultats_phase2"
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = _load_interval_frame(root)
    if stride < 1 or train_stride < 1:
        raise ValueError("stride and train_stride must be positive 15-minute steps")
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
    x_test, y_test, times_test = _make_windows(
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

    predictions: list[pd.DataFrame] = []
    metrics_rows: list[dict[str, object]] = []
    resource_rows: list[dict[str, object]] = []

    baselines = {
        "Native_Naive_Daily": x_test[:, -horizon:, :4],
        "Native_Naive_Weekly": x_test[:, :horizon, :4],
    }
    for model_name, prediction in baselines.items():
        prediction = np.maximum(prediction, 0.0)
        scores = _metrics(y_test, prediction)
        metrics_rows.append({"model": model_name, "split": "test", "n_points": int(prediction.size // 4), **scores})
        resource_rows.append(
            {
                "model": model_name,
                "training_time_seconds": 0.0,
                "parameter_count": 0,
                "parameter_source": "deterministic_baseline",
            }
        )
        for row_index in range(len(prediction)):
            block = pd.DataFrame(prediction[row_index], columns=[f"pred_{target}" for target in TARGETS])
            real = pd.DataFrame(y_test[row_index], columns=[f"real_{target}" for target in TARGETS])
            predictions.append(
                pd.concat([block, real], axis=1).assign(
                    model=model_name,
                    split="test",
                    target_timestamp=pd.to_datetime(times_test[row_index]),
                    forecast_origin=pd.to_datetime(times_test[row_index, 0]),
                )
            )

    start = time.perf_counter()
    gru = _build_gru(window_size, len(FEATURES), horizon, len(TARGETS))
    import tensorflow as tf

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ]
    gru.fit(
        x_train_s,
        y_train_s,
        validation_data=(x_val_s, y_val_s),
        epochs=epochs,
        batch_size=16,
        verbose=0,
        callbacks=callbacks,
    )
    elapsed = time.perf_counter() - start
    gru_prediction = gru.predict(x_test_s, verbose=0) * y_std + y_mean
    gru_prediction = np.maximum(gru_prediction, 0.0)
    scores = _metrics(y_test, gru_prediction)
    metrics_rows.append({"model": "GRU_native_15min", "split": "test", "n_points": int(gru_prediction.size // 4), **scores})
    resource_rows.append(
        {
            "model": "GRU_native_15min",
            "training_time_seconds": float(elapsed),
            "parameter_count": int(gru.count_params()),
            "parameter_source": "tensorflow_model_count_params",
        }
    )
    gru.save(output_dir / "GRU_native_15min.keras")
    for row_index in range(len(gru_prediction)):
        block = pd.DataFrame(gru_prediction[row_index], columns=[f"pred_{target}" for target in TARGETS])
        real = pd.DataFrame(y_test[row_index], columns=[f"real_{target}" for target in TARGETS])
        predictions.append(
            pd.concat([block, real], axis=1).assign(
                model="GRU_native_15min",
                split="test",
                target_timestamp=pd.to_datetime(times_test[row_index]),
                forecast_origin=pd.to_datetime(times_test[row_index, 0]),
            )
        )

    prediction_frame = pd.concat(predictions, ignore_index=True)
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
    ).drop(columns=["forecast_origin"])
    prediction_path = output_dir / "benchmark_predictions_all_models_15min.csv"
    metrics_path = output_dir / "benchmark_metrics_all_models_15min.csv"
    resource_path = output_dir / "benchmark_resource_usage_15min.csv"
    config_path = output_dir / "benchmark_configuration_15min.json"
    prediction_frame.to_csv(prediction_path, index=False)
    pd.DataFrame(metrics_rows).sort_values("mape_pct").to_csv(metrics_path, index=False)
    pd.DataFrame(resource_rows).to_csv(resource_path, index=False)
    config = {
        "native_15min_predictions": True,
        "window_size_steps": window_size,
        "horizon_steps": horizon,
        "stride_steps": stride,
        "training_stride_steps": train_stride,
        "continuous_15min_predictions": stride == 1,
        "frequency_minutes": 15,
        "models": ["Native_Naive_Daily", "Native_Naive_Weekly", "GRU_native_15min"],
        "features": FEATURES,
        "targets": TARGETS,
        "split_sizes": {"train": train_end, "validation": validation_end - train_end, "test": n_samples - validation_end},
        "prediction_rows_per_model": int(prediction_frame.groupby("model").size().min()),
        "prediction_timestamp_min": str(pd.to_datetime(times_test.min())),
        "prediction_timestamp_max": str(pd.to_datetime(times_test.max())),
        "interpolation_used": False,
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "frame": frame,
        "predictions": prediction_frame,
        "metrics": pd.DataFrame(metrics_rows),
        "resources": pd.DataFrame(resource_rows),
        "configuration": config,
    }


if __name__ == "__main__":
    result = run_native_benchmark(Path(__file__).resolve().parents[1])
    print(result["metrics"].to_string(index=False))
