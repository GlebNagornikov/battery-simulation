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
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
