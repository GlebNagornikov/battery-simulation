import hashlib
import json
import os
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data import DATA_REVISION, DATA_SHA256, PROJECT_DIR, SERIES, STEP
from src.features import (
    LOAD_LAGS, SPLITS, TARGET_COLUMNS, TARGET_OFFSETS, VALIDATION_END, WEEK,
    FeatureBuilder, InputWindows, split_origins,
)

MODEL_DIR = PROJECT_DIR / "artifacts" / "models"
WIDTHS = (16, 32, 64)
SEED = 42
ATOL_KW = 1e-9
FEATURE_ORDER = (*LOAD_LAGS, "hour_utc", "weekday_utc")


def weekly_forecast(builder: FeatureBuilder, origins: pd.DatetimeIndex) -> InputWindows:
    """Take each target's value at the same UTC time seven days earlier, as known at t."""
    inputs = builder.available_inputs(origins, TARGET_OFFSETS - WEEK, TARGET_COLUMNS)
    return InputWindows(inputs.values.where(inputs.ready, axis=0), inputs.issues)


def mean_absolute_errors(predicted: pd.DataFrame, actual: pd.DataFrame) -> dict:
    if not predicted.index.equals(actual.index) or not predicted.columns.equals(actual.columns):
        raise ValueError("Для оценки прогноз и факт должны иметь одинаковые моменты и горизонты.")
    errors = (predicted - actual).abs().dropna()
    if errors.empty:
        raise ValueError("Для оценки нет ни одной полной пары прогноз/факт.")
    return {
        "scored_origins": len(errors),
        "scored_pairs": errors.size,
        "mae_kw": float(errors.to_numpy().mean()),
        "mae_by_horizon_kw": errors.mean().to_dict(),
    }


@dataclass
class LoadModel:
    network: MLPRegressor
    inputs: StandardScaler
    targets: StandardScaler

    def predict_kw(self, features: pd.DataFrame) -> pd.DataFrame:
        if tuple(features.columns) != FEATURE_ORDER:
            raise ValueError("Неверный состав или порядок признаков MLP.")
        scaled = self.network.predict(self.inputs.transform(features))
        kw = self.targets.inverse_transform(scaled)
        if not np.isfinite(kw).all():
            raise ValueError("MLP вернула некорректную мощность.")
        return pd.DataFrame(kw, index=features.index, columns=TARGET_COLUMNS)


def mlp_forecast(builder: FeatureBuilder, origins: pd.DatetimeIndex, model: LoadModel) -> InputWindows:
    """Never request targets at inference time. Keep the reason for every skipped origin."""
    features = builder.features(origins)
    result = pd.DataFrame(np.nan, index=features.values.index, columns=TARGET_COLUMNS)
    ready = features.ready
    if ready.any():
        result.loc[ready] = model.predict_kw(features.values.loc[ready])
    return InputWindows(result, features.issues)


def _machine() -> dict:
    cpu = platform.processor()
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return {"os": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count(), "blas_threads": 1}


def _contract() -> dict:
    packages = ("scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl", "pyarrow")
    return {
        "format_version": 1,
        "series": SERIES, "revision": DATA_REVISION, "data_sha256": DATA_SHA256,
        "feature_order": list(FEATURE_ORDER), "target_order": list(TARGET_COLUMNS),
        "target_unit": "kW", "target_start_minutes": [int(t.total_seconds() / 60) for t in TARGET_OFFSETS],
        "step_minutes": int(STEP.total_seconds() / 60),
        "versions": {"python": platform.python_version(), **{p: version(p) for p in packages}},
    }


def train_mlp(load: pd.DataFrame) -> tuple[LoadModel, dict]:
    """Fit only on train. Rank MLPs on common validation pairs, keeping weekly as a reference."""
    builder = FeatureBuilder(load.loc[load["timestamp"] < VALIDATION_END])
    x_train, y_train = builder.examples("train")
    x_val, y_val = builder.examples("validation")
    weekly = weekly_forecast(builder, x_val.index)
    common = weekly.ready
    x_val, y_val = x_val.loc[common], y_val.loc[common]
    if x_train.empty or x_val.empty:
        raise ValueError("Недостаточно полных примеров для обучения или сравнения.")
    report = {
        **_contract(), "machine": _machine(),
        "splits_utc": {
            name: {"start": start.isoformat(), "end_exclusive": end.isoformat()}
            for name, (start, end) in SPLITS.items()
        },
        "train_examples": len(x_train), "validation_origins": len(split_origins("validation")),
        "weekly": mean_absolute_errors(weekly.values.loc[common], y_val), "candidates": [],
    }
    best_mae = np.inf
    with threadpool_limits(limits=1, user_api="blas"):
        inputs, targets = StandardScaler(), StandardScaler()
        x, y = inputs.fit_transform(x_train), targets.fit_transform(y_train)
        for width in WIDTHS:
            network = MLPRegressor(
                hidden_layer_sizes=(width,), activation="relu", solver="adam",
                random_state=SEED, max_iter=300, early_stopping=False,
            )
            start = perf_counter()
            network.fit(x, y)
            elapsed = perf_counter() - start
            model = LoadModel(network, inputs, targets)
            scores = mean_absolute_errors(model.predict_kw(x_val), y_val)
            report["candidates"].append({
                "width": width, "fit_seconds": elapsed, "iterations": network.n_iter_,
                "parameters": network.get_params(), **scores,
            })
            if scores["mae_kw"] < best_mae:
                best, best_mae = model, scores["mae_kw"]
                report["selected_width"] = width
        report["reference"] = {
            "origin_utc": x_val.index[0].isoformat(),
            "forecast_kw": best.predict_kw(x_val.iloc[:1]).iloc[0].tolist(),
        }
    return best, report


def save_model(model: LoadModel, report: dict, directory: Path = MODEL_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "mlp.joblib"
    joblib.dump(model, path, compress=3)
    report["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "manifest.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


def load_model(directory: Path = MODEL_DIR) -> tuple[LoadModel, dict]:
    """Only load locally trained, trusted files. The digest detects accidental changes."""
    path = directory / "mlp.joblib"
    try:
        report = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(report, dict) or any(report.get(k) != v for k, v in _contract().items()):
            raise ValueError("Несовместимая версия модели, данных, признаков или библиотек. Повторите train.")
        reference = report.get("reference")
        if (not isinstance(reference, dict) or not isinstance(reference.get("origin_utc"), str)
                or not isinstance(reference.get("forecast_kw"), list)
                or len(reference["forecast_kw"]) != len(TARGET_COLUMNS)
                or not all(isinstance(v, (float, int)) for v in reference["forecast_kw"])):
            raise ValueError("Неверный контрольный пример в манифесте. Повторите train.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != report.get("model_sha256"):
            raise ValueError("Контрольная сумма модели не совпадает. Повторите train.")
        model = joblib.load(path)
    except FileNotFoundError as exc:
        raise ValueError("Нет модели или манифеста. Выполните python cli.py train.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError("Повреждён манифест модели. Повторите train.") from exc
    if (not isinstance(model, LoadModel) or tuple(model.inputs.feature_names_in_) != FEATURE_ORDER
            or tuple(model.targets.feature_names_in_) != TARGET_COLUMNS
            or model.network.hidden_layer_sizes != (report.get("selected_width"),)):
        raise ValueError("Состав модели не совпадает с манифестом. Повторите train.")
    return model, report
