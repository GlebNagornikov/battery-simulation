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


def cards(args: argparse.Namespace) -> int:
    from dataclasses import fields, replace

    from src.battery import Battery
    from src.data import read_scenario
    from src.storage import Storage

    store = Storage(args.db) if args.db else Storage()
    changes = {f.name: value for f in fields(Battery) if (value := getattr(args, f.name)) is not None}
    if args.create is not None:
        if args.name is not None or args.location is None:
            raise ValueError("Укажите имя после --create и место после --location.")
        params = read_scenario()["battery"].copy()
        params.pop("name")
        params.pop("soc_initial_percent")
        store.create_card(args.create, args.location, Battery(**(params | changes)))
    elif args.edit is not None:
        old = store.get_card(args.edit)
        store.update_card(replace(old, name=args.name if args.name is not None else old.name,
                                  location=args.location if args.location is not None else old.location,
                                  battery=replace(old.battery, **changes)))
    elif changes or args.name is not None or args.location is not None:
        raise ValueError("Для изменения полей укажите --create или --edit.")
    for card in store.list_cards():
        b = card.battery
        print(f"№{card.id} {card.name} ({card.location}). Ёмкость {b.capacity_kwh:g} кВт·ч, "
              f"заряд {b.max_charge_kw:g} кВт, разряд {b.max_discharge_kw:g} кВт, "
              f"границы {b.soc_min_percent:g}–{b.soc_max_percent:g} %, "
              f"КПД заряда {b.charge_efficiency:g}, КПД разряда {b.discharge_efficiency:g}.")
    return 0


def save_example(store, card_id: int, soc: float | None) -> int:
    import pandas as pd

    from src.battery import execute_first, plan
    from src.data import STEP, read_load, read_scenario
    from src.features import FeatureBuilder
    from src.forecast import load_model, mlp_forecast, weekly_forecast
    from src.storage import Conditions, JournalStep

    scenario = read_scenario()
    card = store.get_card(card_id)
    if soc is None:
        soc = scenario["battery"]["soc_initial_percent"]
    initial = card.battery.initial_energy(soc)
    times = pd.date_range("2024-09-27T16:30Z", periods=3, freq=STEP)
    model, report = load_model()
    c = Conditions(card, times[0], times[-1] + STEP, "archive",
                   {"mlp": report["model_sha256"], "weekly": "weekly-utc-7d-v1"},
                   scenario["grid_import_target_kw"], soc)
    load = read_load()
    builder = FeatureBuilder(load)
    forecasts = {"mlp": mlp_forecast(builder, times, model), "weekly": weekly_forecast(builder, times)}
    energy = dict.fromkeys(forecasts, initial)
    rows = []
    for time in times:
        for method, forecast in forecasts.items():
            if not forecast.ready.loc[time]:
                raise ValueError(f"Недоступен прогноз {method} на {time}.")
            schedule = plan(card.battery, energy[method], forecast.values.loc[time], c.limit_kw)
            result = execute_first(schedule, builder.measurements(pd.DatetimeIndex([time])).load_kw.iloc[0])
            rows.append(JournalStep(time, method, schedule, result))
            energy[method] = result.step.after_kwh
    return store.save_run(c, rows)


def history(args: argparse.Namespace) -> int:
    from src.storage import Storage, replay

    store = Storage(args.db) if args.db else Storage()
    run_id = args.show if args.verify is None else args.verify
    if args.demo is not None:
        run_id = save_example(store, args.demo, args.soc)
        print(f"Сохранён расчёт №{run_id}.")
    elif args.soc is not None:
        raise ValueError("Для начального заряда укажите --demo.")
    if run_id is None:
        runs = store.list_runs()
        if not runs:
            print("Сохранённых расчётов пока нет.")
        for number, c in runs:
            print(f"№{number} {c.series}, {c.start_utc} ... {c.end_utc}, {c.mode}, {c.card.name}")
        return 0
    c, rows = store.get_run(run_id)
    if args.verify is not None:
        if list(replay(c, rows)) != rows:
            raise ValueError("При повторе план или исполнение отличается от журнала.")
        print(f"Совпали все планы и результаты. Строк в журнале {len(rows)}.")
    print(f"№{run_id} {c.series}, {c.start_utc} ... {c.end_utc}. {c.card.name}. "
          f"Ёмкость {c.card.battery.capacity_kwh:g} кВт·ч, начальный заряд {c.initial_soc_percent:g} %, "
          f"предел {c.limit_kw:g} кВт.")
    print("Время UTC  Метод     Прогноз   Действие      кВт     Факт     Сеть    Запас")
    for row in rows:
        first = row.schedule.steps[0]
        s, e = first.step, row.execution
        actual = f"{e.actual_load_kw:8.2f} {e.grid_kw:8.2f}" if e else "       .        ."
        print(f"{row.origin_utc:%H:%M}      {row.method:7} {first.forecast_kw:9.2f}   {s.action:8} "
              f"{s.charge_kw+s.discharge_kw:8.2f} {actual} {s.after_kwh:8.2f}")
    print("Приведена первая команда каждого плана. Мощности в кВт, запас после команды в кВт·ч.")
    return 0


def add_storage_commands(commands):
    registry = commands.add_parser("cards", help="Просмотреть реестр, создать или изменить карточку")
    action = registry.add_mutually_exclusive_group()
    action.add_argument("--create", metavar="ИМЯ", help="Создать по образцу OS Edam, укажите --location")
    action.add_argument("--edit", type=int, metavar="ID", help="Изменить карточку")
    registry.add_argument("--name", help="Новое имя при изменении")
    registry.add_argument("--location", help="Место установки")
    for option in ("capacity-kwh", "max-charge-kw", "max-discharge-kw", "soc-min-percent",
                   "soc-max-percent", "charge-efficiency", "discharge-efficiency"):
        registry.add_argument("--" + option, type=float)
    registry.set_defaults(handler=cards)
    journal = commands.add_parser("history", help="Посмотреть журнал или сохранить короткий пример OS Edam")
    action = journal.add_mutually_exclusive_group()
    action.add_argument("--demo", type=int, metavar="ID", help="Рассчитать пример для указанной карточки")
    action.add_argument("--show", type=int, metavar="ID", help="Открыть сохранённый запуск")
    action.add_argument("--verify", type=int, metavar="ID", help="Повторить расчёт по снимку и прогнозам")
    journal.add_argument("--soc", type=float, help="Начальный заряд в процентах для --demo")
    journal.set_defaults(handler=history)
    for command in (registry, journal):
        command.add_argument("--db", type=Path, help="Путь к отдельной базе SQLite")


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
    add_storage_commands(commands)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
