import argparse
import platform
import sqlite3
import sys
from importlib import import_module
from importlib.metadata import version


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Прототип управления аккумуляторным накопителем")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-env", help="Проверить Python и импорты зависимостей")
    check.set_defaults(handler=check_environment)
    args = parser.parse_args()
    return args.handler()


if __name__ == "__main__":
    raise SystemExit(main())
