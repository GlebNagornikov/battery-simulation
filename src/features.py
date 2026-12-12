from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data import STEP, YEAR_END, YEAR_START


WEEK = pd.Timedelta(days=7)
TARGET_OFFSETS = pd.timedelta_range(start=pd.Timedelta(0), periods=16, freq=STEP)
TARGET_COLUMNS = tuple(f"h{step:02}" for step in range(1, len(TARGET_OFFSETS) + 1))
HORIZON = TARGET_OFFSETS[-1] + STEP
LOAD_LAGS = {
    **{f"load_lag_{minutes:03}m_kw": pd.Timedelta(minutes=minutes) for minutes in range(15, 121, 15)},
    "load_lag_24h_kw": pd.Timedelta(days=1),
    "load_lag_168h_kw": WEEK,
}
TRAIN_END = pd.Timestamp("2024-09-01", tz="UTC")
VALIDATION_END = pd.Timestamp("2024-11-01", tz="UTC")
SPLITS = {
    "train": (YEAR_START, TRAIN_END),
    "validation": (TRAIN_END, VALIDATION_END),
    "test": (VALIDATION_END, YEAR_END),
}


def split_origins(split: str) -> pd.DatetimeIndex:
    """Return forecast origins whose entire four-hour target window fits in the split."""
    start, end = SPLITS[split]
    return pd.date_range(start, end - HORIZON, freq=STEP, name="origin_utc")


def _utc_origins(origins: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if origins.tz is None or origins.hasnans:
        raise ValueError("Моменты прогноза должны быть заполнены и иметь часовой пояс.")
    utc = origins.tz_convert("UTC").rename("origin_utc")
    if not utc.equals(utc.floor(STEP)):
        raise ValueError("Моменты прогноза должны лежать на 15-минутной сетке.")
    return utc


@dataclass(frozen=True)
class InputWindows:
    values: pd.DataFrame
    issues: pd.DataFrame  # One code per required measurement. An empty string means usable.

    @property
    def ready(self) -> pd.Series:
        return self.issues.eq("").all(axis=1)


class FeatureBuilder:
    """Use the same timestamp lookups for a single forecast and for batches of examples."""

    def __init__(self, load: pd.DataFrame):
        self._load = load.set_index("timestamp")

    def measurements(self, times: pd.DatetimeIndex) -> pd.DataFrame:
        """Look up exact interval starts, retaining missing rows and publication times."""
        return self._load.reindex(times)

    def available_inputs(
        self, origins: pd.DatetimeIndex, offsets: pd.TimedeltaIndex, columns: tuple[str, ...]
    ) -> InputWindows:
        origins = _utc_origins(origins)
        repeated_origins = origins.repeat(len(offsets))
        times = repeated_origins + pd.TimedeltaIndex(np.tile(offsets, len(origins)))
        measurements = self.measurements(times)
        warmup = np.ones(len(times), dtype=bool) if self._load.empty else times < self._load.index[0]
        codes = np.select(
            [
                times + STEP > repeated_origins,
                warmup,
                measurements["usable_at"].isna(),
                measurements["usable_at"].array > repeated_origins,
                measurements["load_kw"].isna(),
            ],
            ["unfinished_interval", "warmup", "missing_timestamp", "pending_publication", "missing_load"],
            default="",
        )
        issues = pd.DataFrame(codes.reshape(len(origins), len(columns)), index=origins, columns=columns)
        values = pd.DataFrame(
            measurements["load_kw"].to_numpy().reshape(len(origins), len(columns)),
            index=origins,
            columns=columns,
        )
        return InputWindows(values.where(issues.eq("")), issues)

    def features(self, origins: pd.DatetimeIndex) -> InputWindows:
        lags = self.available_inputs(origins, -pd.TimedeltaIndex(list(LOAD_LAGS.values())), tuple(LOAD_LAGS))
        utc = lags.values.index
        values = lags.values.assign(hour_utc=utc.hour + utc.minute / 60, weekday_utc=utc.day_of_week)
        return InputWindows(values, lags.issues)

    def targets(self, origins: pd.DatetimeIndex) -> pd.DataFrame:
        """Return the measured future values for retrospective training and scoring."""
        origins = _utc_origins(origins)
        times = origins.repeat(len(TARGET_OFFSETS)) + pd.TimedeltaIndex(np.tile(TARGET_OFFSETS, len(origins)))
        measured = self.measurements(times)["load_kw"].to_numpy()
        return pd.DataFrame(measured.reshape(len(origins), len(TARGET_COLUMNS)), index=origins, columns=TARGET_COLUMNS)

    def examples(self, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        origins = split_origins(split)
        features = self.features(origins)
        targets = self.targets(origins)
        complete = features.ready & targets.notna().all(axis=1)
        return features.values.loc[complete], targets.loc[complete]
