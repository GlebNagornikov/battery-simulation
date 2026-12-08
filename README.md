# battery-simulation

Дипломный проект по прогнозированию электрической нагрузки на сеть с участием батареи.

Локальный прототип для прогноза нагрузки и планирования работы стационарного аккумулятора на участке распределительной сети. Стартовая страница показывает состояние запуска приложения.

## Первый запуск в Windows PowerShell

Используйте 64-разрядный [Python 3.12.10](https://www.python.org/downloads/release/python-31210/). Откройте PowerShell в `program/` проекта или в корне клона `battery-simulation`. Выполните команды из одной директории.

```powershell
python3.12.exe --version
python3.12.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe cli.py check-env
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Если установщик зарегистрировал только `py.exe`, замените `python3.12.exe` в первых двух строках на `py -3.12`. Для установки пакетов нужен доступ к PyPI. Команды запускают Python из `.venv` по явному пути, поэтому активировать окружение не требуется.

Откройте [http://127.0.0.1:8501](http://127.0.0.1:8501). На экране появятся заголовок «Аккумуляторный накопитель» и сообщение «Приложение запущено.». Чтобы остановить сервер, нажмите `Ctrl+C` в том же PowerShell.

`pip check` проверяет совместимость установленных зависимостей. `cli.py check-env` показывает версию Python, SQLite и основных библиотек, пробует импортировать их и возвращает ненулевой код при ошибке. Тесты выполняют код стартовой страницы и проверяют, что pandas с PyArrow записывает и читает Parquet.

## Источник измерений

Кандидат для анализа на ПО-02: `load_measurements/mv_feeder/OS Edam.parquet` из [OpenSTEF / Liander 2024](https://huggingface.co/datasets/OpenSTEF/liander2024-energy-forecasting-benchmark). Ревизия набора `dce7fe9bbae0d62288986fa97fa1ee7e9d3b7044` указана в [истории Hugging Face](https://huggingface.co/datasets/OpenSTEF/liander2024-energy-forecasting-benchmark/commits/main). Стартовая страница и тесты запускаются без файла.

Ручная загрузка указанной ревизии из PowerShell в `program/`:

```powershell
New-Item -ItemType Directory -Force -Path .\data\raw | Out-Null
$dataset = 'https://huggingface.co/datasets/OpenSTEF/liander2024-energy-forecasting-benchmark'
$revision = 'dce7fe9bbae0d62288986fa97fa1ee7e9d3b7044'
$remoteFile = 'load_measurements/mv_feeder/OS%20Edam.parquet'
Invoke-WebRequest -Uri "$dataset/resolve/$revision/$remoteFile" -OutFile '.\data\raw\OS Edam.parquet'
```

Папка `data/` исключена из Git. Проверка содержимого, условий использования и контрольной суммы ряда предусмотрена на ПО-02.

Условия распространения программы приведены в файле [LICENSE](LICENSE).
