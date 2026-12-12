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


def parse_origin(value: str):
    import pandas as pd

    try:
        origin = pd.Timestamp(value)
    except ValueError as exc:
        raise ValueError("Не удалось прочитать время прогноза. Пример ввода 2024-09-01T00:00:00Z.") from exc
    if origin.tz is None:
        raise ValueError("Укажите дату и время с часовым поясом, например 2024-09-01T00:00:00Z.")
    return origin.tz_convert("UTC")


def forecast_values(forecast):
    if not forecast.ready.iloc[0]:
        issues = forecast.issues.iloc[0]
        if issues.eq("warmup").all():
            raise ValueError("Прогноз пропущен. В начале архива ещё нет необходимой истории нагрузки.")
        reasons = ", ".join(f"{name}={issue}" for name, issue in issues.items() if issue)
        raise ValueError(f"Прогноз пропущен. Недоступны обязательные измерения ({reasons}).")
    return forecast.values.iloc[0].to_numpy()


def predict(args: argparse.Namespace) -> int:
    import json

    import numpy as np
    import pandas as pd

    from src.data import read_load
    from src.features import TARGET_OFFSETS, FeatureBuilder
    from src.forecast import ATOL_KW, load_model, mlp_forecast

    model, report = load_model()
    reference = report["reference"]
    origin = parse_origin(args.at if args.at is not None else reference["origin_utc"])
    forecast = mlp_forecast(FeatureBuilder(read_load()), pd.DatetimeIndex([origin]), model)
    values = forecast_values(forecast)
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


def show_plans(at: str) -> int:
    import pandas as pd

    from src.battery import Battery, plan
    from src.data import read_load, read_scenario
    from src.features import TARGET_OFFSETS, FeatureBuilder
    from src.forecast import load_model, mlp_forecast, weekly_forecast

    origin = parse_origin(at)
    origins = pd.DatetimeIndex([origin])
    load = read_load()
    builder = FeatureBuilder(load.loc[load.timestamp < origin])
    model, _ = load_model()
    scenario = read_scenario()
    params = scenario["battery"].copy()
    name = params.pop("name")
    initial_soc = params.pop("soc_initial_percent")
    battery = Battery(**params)
    energy = battery.initial_energy(initial_soc)
    limit = scenario["grid_import_target_kw"]
    print(f"{name}. Начальный запас {energy:g} кВт·ч, предел {limit:g} кВт.")
    print("Показан план. К исполнению предлагается только первая строка каждого варианта.")
    available = False
    for method, forecast in (("Недельный", weekly_forecast(builder, origins)),
                             ("MLP", mlp_forecast(builder, origins, model))):
        print(f"\n{method}")
        try:
            values = forecast_values(forecast)
        except ValueError as error:
            print(error)
            continue
        schedule = plan(battery, energy, values, limit)
        available = True
        print("Начало UTC        Прогноз   Заряд  Разряд     Сеть  Остаток   Сверх предела  Причина")
        print("                      кВт     кВт     кВт      кВт    кВт·ч             кВт")
        for time, row in zip(origin + TARGET_OFFSETS, schedule.steps):
            s = row.step
            print(f"{time:%Y-%m-%d %H:%M}  {row.forecast_kw:7.2f}  {s.charge_kw:6.2f}  {s.discharge_kw:6.2f}"
                  f"  {row.expected_grid_kw:7.2f}  {s.after_kwh:7.2f}  {row.uncovered_kw:14.2f}  {row.reason}")
        print(f"На первые 15 минут выбрано действие «{schedule.steps[0].step.action}». "
              f"Максимальное непокрытое превышение за четыре часа {schedule.max_uncovered_kw:.2f} кВт.")
    return 0 if available else 1


def check_battery(args: argparse.Namespace) -> int:
    if args.at is not None:
        return show_plans(args.at)

    from src.reporting import battery_example, save_battery_chart

    rows = battery_example()
    print("Условный пример. Шаг 15 минут, прогноз точный. Все мощности в кВт, запас в кВт·ч.")
    print(" Мин  Нагрузка  Действие   Заряд  Разряд   Сеть  Запас после  Превышение  Причина")
    for r in rows.itertuples():
        print(f"{r.minute:4}  {r.load_kw:8.2f}  {r.action:8}  {r.charge_kw:6.2f}  {r.discharge_kw:6.2f}"
              f"  {r.grid_kw:6.2f}  {r.after_kwh:11.2f}  {r.uncovered_kw:10.2f}  {r.reason}")
    print(f"Потери за четыре часа {rows.loss_kwh.sum():.3f} кВт·ч.")
    print(f"График: {save_battery_chart(rows)}")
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
    battery = commands.add_parser("check-battery", help="Показать условный пример с графиком или план по прогнозам")
    battery.add_argument("--at", help="Построить планы OS Edam на указанное время с часовым поясом")
    battery.set_defaults(handler=check_battery)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
