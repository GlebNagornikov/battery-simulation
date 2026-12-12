import argparse
import platform
import sqlite3
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path


def check_environment() -> int:
    print(f"Python {platform.python_version()} ({platform.machine()})")
    print(f"SQLite {sqlite3.sqlite_version}")

    if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        print("Требуется 64-разрядный Python 3.12.", file=sys.stderr)
        return 1

    dependencies = {
        "scikit-learn": "sklearn",
        "pandas": "pandas",
        "pyarrow": "pyarrow.parquet",
        "streamlit": "streamlit",
        "pytest": "pytest",
        "vl-convert-python": "vl_convert",
    }
    for package, module in dependencies.items():
        try:
            import_module(module)
            print(f"{package} {version(package)}")
        except (ImportError, OSError) as error:
            print(f"Ошибка загрузки {package}: {error}", file=sys.stderr)
            return 1

    print("Проверка окружения пройдена.")
    return 0


def fetch_data(args: argparse.Namespace) -> int:
    from src.data import DATA_SHA256, fetch_load_file

    path = fetch_load_file(from_file=args.from_file)
    print(f"Проверенный файл: {path}\nSHA-256: {DATA_SHA256}")
    return 0


def check_data(_args: argparse.Namespace) -> int:
    import json

    from src.data import describe_calibration, describe_load, read_load

    load = read_load()
    report = describe_load(load)
    report["calibration"] = describe_calibration(load)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def plot_load(_args: argparse.Namespace) -> int:
    from src.data import read_load
    from src.reporting import save_load_chart

    print(f"График: {save_load_chart(read_load())}")
    return 0


def check_features(_args: argparse.Namespace) -> int:
    import json

    from src.data import read_load
    from src.reporting import describe_validation

    print(json.dumps(describe_validation(read_load()), indent=2, allow_nan=False))
    return 0


def train(_args: argparse.Namespace) -> int:
    import json

    from src.data import read_load
    from src.forecast import save_model, train_mlp

    model, report = train_mlp(read_load())
    save_model(model, report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def predict(args: argparse.Namespace) -> int:
    import json

    import numpy as np
    import pandas as pd

    from src.data import read_load
    from src.features import TARGET_OFFSETS, FeatureBuilder
    from src.forecast import ATOL_KW, load_model, mlp_forecast

    model, report = load_model()
    reference = report["reference"]
    try:
        origin = pd.Timestamp(args.at if args.at is not None else reference["origin_utc"])
    except ValueError as exc:
        raise ValueError("Не удалось прочитать время прогноза. Пример ввода 2024-09-01T00:00:00Z.") from exc
    if origin.tz is None:
        raise ValueError("Укажите дату и время с часовым поясом, например 2024-09-01T00:00:00Z.")
    origin = origin.tz_convert("UTC")
    forecast = mlp_forecast(FeatureBuilder(read_load()), pd.DatetimeIndex([origin]), model)
    if not forecast.ready.iloc[0]:
        issues = forecast.issues.iloc[0]
        reasons = ", ".join(f"{name}={issue}" for name, issue in issues.items() if issue)
        raise ValueError(f"Прогноз пропущен. Недоступны обязательные измерения ({reasons}).")
    values = forecast.values.iloc[0].to_numpy()
    result = {
        "origin_utc": origin.isoformat(), "model_sha256": report["model_sha256"],
        "interval_starts_utc": [t.isoformat() for t in origin + TARGET_OFFSETS],
        "forecast_kw": values.tolist(),
    }
    if origin == pd.Timestamp(reference["origin_utc"]):
        expected = np.asarray(reference["forecast_kw"])
        if expected.shape != values.shape or not np.allclose(values, expected, rtol=0, atol=ATOL_KW):
            raise ValueError("Прогноз после загрузки не совпал с контрольным.")
        result["max_abs_difference_kw"] = float(np.max(np.abs(values - expected)))
        result["tolerance_kw"] = ATOL_KW
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Прототип управления аккумуляторным накопителем")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-env", help="Проверить Python и импорты зависимостей")
    check.set_defaults(handler=lambda _args: check_environment())
    fetch = commands.add_parser("fetch-data", help="Получить и проверить закреплённый файл OS Edam")
    fetch.add_argument("--from-file", type=Path, help="Скопировать ранее скачанный Parquet")
    fetch.set_defaults(handler=fetch_data)
    check_series = commands.add_parser("check-data", help="Проверить схему, мощность и время ряда")
    check_series.set_defaults(handler=check_data)
    plot = commands.add_parser("plot-load", help="Построить PNG-график нагрузки")
    plot.set_defaults(handler=plot_load)
    features = commands.add_parser("check-features", help="Показать пример и проверить недельный прогноз на валидации")
    features.set_defaults(handler=check_features)
    training = commands.add_parser("train", help="Обучить MLP и сохранить лучшую по валидации сеть")
    training.set_defaults(handler=train)
    prediction = commands.add_parser("predict", help="Загрузить MLP и получить 16 значений в кВт")
    prediction.add_argument("--at", help="Начало прогноза с часовым поясом. По умолчанию проверяется контрольный пример")
    prediction.set_defaults(handler=predict)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
