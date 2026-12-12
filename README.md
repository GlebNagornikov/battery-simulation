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

Для прогноза выбран ряд OS Edam из архива измерений Liander за 2024 г. Атрибуция исходных измерений: Liander 2025. Подготовленный набор опубликован OpenSTEF. Команды из `program/`:

```powershell
.\.venv\Scripts\python.exe cli.py fetch-data
.\.venv\Scripts\python.exe cli.py check-data
.\.venv\Scripts\python.exe cli.py plot-load
```

`fetch-data` скачивает один Parquet указанной ревизии в `data/raw/` и проверяет SHA-256. При повторном запуске проверяет уже имеющуюся копию. Если терминал не имеет доступа к Hugging Face, скачайте файл по ссылке **Download** на странице закреплённой ревизии и передайте его тому же загрузчику. Локальный файл проходит ту же проверку SHA-256. [OS Edam.parquet на Hugging Face](https://huggingface.co/datasets/OpenSTEF/liander2024-energy-forecasting-benchmark/blob/dce7fe9bbae0d62288986fa97fa1ee7e9d3b7044/load_measurements/mv_feeder/OS%20Edam.parquet)

```powershell
.\.venv\Scripts\python.exe cli.py fetch-data --from-file 'C:\путь\к\скачанному\OS%20Edam.parquet'
```

`check-data` выводит статистику и пример перевода в кВт. `plot-load` сохраняет [график PNG](artifacts/data/os-edam-load.png). [Паспорт ряда](docs/data-passport.md) описывает доступность измерений, а [конфигурация](config/os-edam.json) фиксирует параметры демонстрационного накопителя. Папка `data/` исключена из Git. Стартовая страница и автоматические тесты запускаются без скачивания файла.

## Признаки и недельный прогноз

После получения OS Edam запустите из `program/`:

```powershell
.\.venv\Scripts\python.exe cli.py check-features
.\.venv\Scripts\python.exe -m pytest -q tests/test_features.py
```

Команда `check-features` выводит границы выборок, порядок признаков, один пример с датами лагов и всех целей, среднюю абсолютную ошибку недельного прогноза и ошибку для каждого из 16 горизонтов на валидации. [Протокол ПО-03](docs/forecast-validation.md) содержит пример и результаты расчёта.

## Обучение и прогноз MLP

После получения ряда запустите из `program/` или корня клона команды в отдельных процессах Python.

```powershell
.\.venv\Scripts\python.exe cli.py train
.\.venv\Scripts\python.exe cli.py predict
.\.venv\Scripts\python.exe cli.py predict --at 2024-09-01T00:00:00Z
.\.venv\Scripts\python.exe -m pytest -q tests/test_mlp.py
```

`train` заново обучает три сети на CPU, выбирает лучшую по средней абсолютной ошибке на валидации и заменяет локальные файлы `artifacts/models/mlp.joblib` и `artifacts/models/manifest.json`. Если они уже есть, для просмотра прогноза достаточно `predict`. Команда не меняет веса. В выводе `interval_starts_utc` и `forecast_kw` содержат 16 начал интервалов и соответствующие им мощности в кВт. Без `--at` программа проверяет сохранённый контрольный пример и выводит `max_abs_difference_kw`. Допуск составляет 10⁻⁹ кВт.

Для другого момента укажите дату и время на сетке 15 минут с часовым поясом. Буква Z означает UTC. При пропуске обязательного измерения команда сообщает, какого входа не хватает, и завершается с кодом 1. Для примеров используйте сентябрь и октябрь 2024 года. [Протокол ПО-04](docs/mlp-validation.md) содержит результаты, время обучения и разбор прогноза.

Файлы модели исключены из Git. Загружайте только доверенную локальную модель. Проверка SHA-256 выявляет случайное повреждение файла. При несовместимости версий восстановите окружение по `requirements.txt` и повторите обучение.

## План работы батареи

Для проверки без модели и архива выполните в PowerShell из корня репозитория

```powershell
.\.venv\Scripts\python.exe cli.py check-battery
.\.venv\Scripts\python.exe -m pytest -q -s tests/test_battery.py
```

Первая команда печатает 16 исполненных шагов условного сценария и сохраняет [график](artifacts/battery/peak.png). Каждые 15 минут программа строит новый четырёхчасовой план и применяет только первую команду. [Расчёт для приложения к ВКР](docs/battery-example.md) объясняет потери энергии и оставшееся превышение 15 кВт.

При наличии OS Edam и сохранённой MLP сравните два плана на один момент валидации

```powershell
.\.venv\Scripts\python.exe cli.py check-battery --at 2024-09-27T16:30:00Z
```

С параметром `--at` выводятся два предварительных плана по 16 строк каждый. Оба используют [одни параметры](config/os-edam.json). В столбце «Сеть» приведена ожидаемая мощность. «Остаток» показывает расчётный запас к концу интервала. Если для одного метода не хватает данных, программа укажет причину и покажет доступный план. При отсутствии обоих прогнозов команда возвращает код 1.

## Карточки и сохранённые расчёты

В PowerShell из корня репозитория откройте реестр и историю. При первом обращении программа создаёт локальную базу `data/battery.sqlite3` и карточку №1 из конфигурации OS Edam.

```powershell
.\.venv\Scripts\python.exe cli.py cards
.\.venv\Scripts\python.exe cli.py history
```

Для пробы создайте вторую карточку в отдельной учебной базе. Неуказанные параметры берутся из конфигурации. Для изменения укажите номер из вывода первой команды. В новой базе у второй карточки номер 2.

```powershell
.\.venv\Scripts\python.exe cli.py cards --db data/practice.sqlite3 --create "Вторая батарея" --location "Узел 2"
.\.venv\Scripts\python.exe cli.py cards --db data/practice.sqlite3 --edit 2 --capacity-kwh 1200
.\.venv\Scripts\python.exe cli.py cards --help
```

При наличии ряда и модели команда с `--demo` сохраняет новый расчёт для указанной карточки. Здесь начальный заряд выбран равным 10 % для показа предварительного заряда. Без `--soc` используется 50 %. Для просмотра и повтора укажите номер **расчёта**, который вывела первая команда. Если запись уже есть, начните с `history --show`.

```powershell
.\.venv\Scripts\python.exe cli.py history --demo 1 --soc 10
.\.venv\Scripts\python.exe cli.py history --show 1
.\.venv\Scripts\python.exe cli.py history --verify 1
.\.venv\Scripts\python.exe -m pytest -q tests/test_storage.py
```

Команда `--verify` повторяет планирование и симуляцию по сохранённым условиям, прогнозам и измерениям. Открытие и проверка не создают копий запуска. [Схема базы и числовой пример для главы 3](docs/storage.md) объясняют, как восстановить один шаг.

Условия распространения программы приведены в файле [LICENSE](LICENSE).
