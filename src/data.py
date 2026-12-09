import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
SERIES = "OS Edam"
DATA_REPO = "https://huggingface.co/datasets/OpenSTEF/liander2024-energy-forecasting-benchmark"
DATA_REVISION = "dce7fe9bbae0d62288986fa97fa1ee7e9d3b7044"
DATA_REMOTE_PATH = f"load_measurements/mv_feeder/{SERIES}.parquet"
DATA_URL = f"{DATA_REPO}/resolve/{DATA_REVISION}/{quote(DATA_REMOTE_PATH)}?download=true"
DATA_SHA256 = "8aa3c4c6c04ba5513e4cc4c703e7730535c931bcf9fbdf7a2b4f8d0cc54316e0"
DATA_FILE = PROJECT_DIR / "data" / "raw" / f"{SERIES}.parquet"
SCENARIO_FILE = PROJECT_DIR / "config" / "os-edam.json"
STEP = pd.Timedelta(minutes=15)
YEAR_START = pd.Timestamp("2024-01-01", tz="UTC")
YEAR_END = pd.Timestamp("2025-01-01", tz="UTC")


def verify_sha256(path: Path) -> None:
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != DATA_SHA256:
        raise ValueError(f"SHA-256 файла {path.name} не совпадает: {digest}. Ожидается {DATA_SHA256}.")


def fetch_load_file(destination: Path = DATA_FILE, *, from_file: Path | None = None) -> Path:
    if from_file is None and destination.exists():
        verify_sha256(destination)
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            source = from_file.open("rb") if from_file is not None else urlopen(DATA_URL, timeout=30)
            with source:
                shutil.copyfileobj(source, temporary)
            temporary.close()
            verify_sha256(temporary_path)
            temporary_path.replace(destination)
        finally:
            temporary.close()
            temporary_path.unlink(missing_ok=True)
    return destination


def prepare_load(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate the source schema and keep both its availability and the model's usable time."""
    if set(raw.columns) != {"timestamp", "load", "available_at"} or raw.columns.has_duplicates:
        raise ValueError("Ожидаются три столбца: timestamp, load, available_at.")
    if raw.empty:
        raise ValueError("В ряду нет измерений.")
    for column in ("timestamp", "available_at"):
        times = raw[column]
        if not isinstance(times.dtype, pd.DatetimeTZDtype) or str(times.dt.tz) != "UTC":
            raise ValueError(f"Столбец {column} должен содержать даты с часовым поясом UTC.")
        if times.isna().any():
            raise ValueError(f"В столбце {column} есть пустые метки времени.")
    timestamp = raw["timestamp"]
    published = raw["available_at"]
    if timestamp.duplicated().any() or not timestamp.is_monotonic_increasing:
        raise ValueError("Метки timestamp должны идти строго по возрастанию без дублей.")
    if not timestamp.eq(timestamp.dt.floor(STEP)).all():
        raise ValueError("Метки timestamp должны лежать на 15-минутной сетке.")
    if timestamp.iloc[0] < YEAR_START or timestamp.iloc[-1] >= YEAR_END:
        raise ValueError("Метки timestamp выходят за пределы 2024 года UTC.")
    if published.lt(timestamp).any():
        raise ValueError("Метка available_at раньше timestamp.")
    if raw["load"].dtype != np.dtype("float64") or np.isinf(raw["load"]).any():
        raise ValueError("Столбец load должен иметь тип float64 и не содержать бесконечностей.")

    # The archive does not document which edge is labelled. Use the start
    # convention and wait for the whole interval even when available_at == timestamp.
    interval_end = timestamp + STEP
    return pd.DataFrame({
        "timestamp": timestamp,
        "available_at": published,
        "usable_at": published.where(published >= interval_end, interval_end),
        "load_kw": raw["load"] / 1000.0,
    })


def read_load(path: Path = DATA_FILE) -> pd.DataFrame:
    """Read the pinned OS Edam file and return UTC times and signed load in kW."""
    verify_sha256(path)
    return prepare_load(pd.read_parquet(path, engine="pyarrow"))


def read_scenario() -> dict:
    with SCENARIO_FILE.open(encoding="utf-8") as source:
        return json.load(source)


def describe_load(load: pd.DataFrame) -> dict:
    timestamp = load["timestamp"]
    power = load["load_kw"]
    published_delay = (load["available_at"] - timestamp).dt.total_seconds()
    model_delay = (load["usable_at"] - timestamp).dt.total_seconds()
    expected_grid = pd.date_range(YEAR_START, YEAR_END, freq=STEP, inclusive="left")
    missing_timestamps = expected_grid.difference(timestamp)
    sample = load.iloc[0]
    return {
        "series": SERIES,
        "revision": DATA_REVISION,
        "sha256": DATA_SHA256,
        "source_unit": "W",
        "internal_unit": "kW",
        "timezone": "UTC",
        "step_minutes": int(STEP.total_seconds() / 60),
        "rows": len(load),
        "first_timestamp_utc": timestamp.iloc[0].isoformat(),
        "last_timestamp_utc": timestamp.iloc[-1].isoformat(),
        "missing_timestamps": len(missing_timestamps),
        "missing_load": int(power.isna().sum()),
        "missing_load_at_utc": [time.isoformat() for time in timestamp[power.isna()]],
        "duplicate_timestamps": int(timestamp.duplicated().sum()),
        "positive_values": int(power.gt(0).sum()),
        "negative_values": int(power.lt(0).sum()),
        "zeros": int(power.eq(0).sum()),
        "min_kw": float(power.min()),
        "max_kw": float(power.max()),
        "available_at_minus_timestamp_min_seconds": int(published_delay.min()),
        "available_at_minus_timestamp_max_seconds": int(published_delay.max()),
        "usable_at_minus_timestamp_min_seconds": int(model_delay.min()),
        "usable_at_minus_timestamp_max_seconds": int(model_delay.max()),
        "first_row": {
            "timestamp_utc": sample.timestamp.isoformat(),
            "available_at_utc": sample.available_at.isoformat(),
            "usable_at_utc": sample.usable_at.isoformat(),
            "load_kw": float(sample.load_kw),
        },
    }


def describe_calibration(load: pd.DataFrame) -> dict:
    scenario = read_scenario()
    time = load["timestamp"]
    start = pd.Timestamp(scenario["calibration_start_utc"])
    end = pd.Timestamp(scenario["calibration_end_exclusive_utc"])
    training = load.loc[time.ge(start) & time.lt(end), "load_kw"]
    excess = (training - scenario["grid_import_target_kw"]).clip(lower=0)
    positive_excess = excess[excess.gt(0)]
    return {
        "start_utc": start.isoformat(),
        "end_exclusive_utc": end.isoformat(),
        "rows": len(training),
        "missing_load": int(training.isna().sum()),
        "load_p98_kw": float(training.quantile(0.98)),
        "load_max_kw": float(training.max()),
        "limit_kw": scenario["grid_import_target_kw"],
        "above_limit": len(positive_excess),
        "positive_excess_p90_kw": float(positive_excess.quantile(0.90)),
        "above_limit_plus_battery_power": int(excess.gt(scenario["battery"]["max_discharge_kw"]).sum()),
        "max_four_hour_excess_kwh": float(excess.rolling(16).sum().max() * (STEP / pd.Timedelta(hours=1))),
    }
