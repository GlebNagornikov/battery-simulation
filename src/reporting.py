from pathlib import Path

import altair as alt
import pandas as pd

from src.data import DATA_REVISION, DATA_SHA256, PROJECT_DIR, SERIES, STEP, read_scenario
from src.features import LOAD_LAGS, SPLITS, TARGET_COLUMNS, TARGET_OFFSETS, WEEK, FeatureBuilder, split_origins
from src.forecast import mean_absolute_errors, weekly_forecast


CHART_FILE = PROJECT_DIR / "artifacts" / "data" / "os-edam-load.png"


def _forecast_example(builder: FeatureBuilder, origins: pd.DatetimeIndex) -> dict:
    origin = origins[0]
    features = builder.features(origins).values.iloc[0]
    lag_times = origin - pd.TimedeltaIndex(list(LOAD_LAGS.values()))
    lag_rows = builder.measurements(lag_times)
    target_times = origin + TARGET_OFFSETS
    weekly_rows = builder.measurements(target_times - WEEK)
    actual = builder.targets(origins).iloc[0]
    weekly = weekly_forecast(builder, origins).values.iloc[0]
    return {
        "origin_utc": origin.isoformat(),
        "hour_utc": float(features["hour_utc"]),
        "weekday_utc": int(features["weekday_utc"]),
        "lags": [
            {
                "feature": name,
                "timestamp_utc": row.Index.isoformat(),
                "available_at_utc": row.available_at.isoformat(),
                "usable_at_utc": row.usable_at.isoformat(),
                "load_kw": float(features[name]),
            }
            for name, row in zip(LOAD_LAGS, lag_rows.itertuples())
        ],
        "targets": [
            {
                "horizon": name,
                "target_start_utc": target.isoformat(),
                "target_end_utc": (target + STEP).isoformat(),
                "actual_kw": float(actual[name]),
                "weekly_source_start_utc": row.Index.isoformat(),
                "weekly_available_at_utc": row.available_at.isoformat(),
                "weekly_usable_at_utc": row.usable_at.isoformat(),
                "weekly_kw": float(weekly[name]),
            }
            for name, target, row in zip(TARGET_COLUMNS, target_times, weekly_rows.itertuples())
        ],
    }


def describe_validation(load: pd.DataFrame) -> dict:
    builder = FeatureBuilder(load)
    train_inputs, _ = builder.examples("train")
    origins = split_origins("validation")
    features = builder.features(origins)
    actual = builder.targets(origins)
    weekly = weekly_forecast(builder, origins)
    complete_targets = actual.notna().all(axis=1)
    common = features.ready & weekly.ready & complete_targets
    return {
        "series": SERIES,
        "revision": DATA_REVISION,
        "sha256": DATA_SHA256,
        "splits": {
            name: {"start_utc": start.isoformat(), "end_exclusive_utc": end.isoformat()}
            for name, (start, end) in SPLITS.items()
        },
        "feature_order": list(train_inputs.columns),
        "train": {
            "candidate_origins": len(split_origins("train")),
            "complete_examples": len(train_inputs),
        },
        "validation": {
            "candidate_origins": len(origins),
            "origins_with_complete_targets": int(complete_targets.sum()),
            "origins_with_weekly_forecast": int(weekly.ready.sum()),
            "origins_with_features": int(features.ready.sum()),
            "weekly_on_all_scorable_origins": mean_absolute_errors(weekly.values, actual),
            "weekly_on_common_origins": mean_absolute_errors(weekly.values.loc[common], actual.loc[common]),
        },
        "example": _forecast_example(builder, origins[:1]),
    }


def save_load_chart(load: pd.DataFrame, destination: Path = CHART_FILE) -> Path:
    limit_kw = read_scenario()["grid_import_target_kw"]
    daily = load.set_index("timestamp")["load_kw"].resample("D").agg(["min", "max", "mean"]).reset_index()
    week_start = pd.Timestamp("2024-01-08", tz="UTC")
    week_end = week_start + pd.Timedelta(days=7)
    week = load.loc[load["timestamp"].ge(week_start) & load["timestamp"].lt(week_end)]
    limit = alt.Chart(alt.Data(values=[{"limit_kw": limit_kw}])).mark_rule(
        color="#ae4b27", strokeDash=[7, 4], strokeWidth=1.5,
    ).encode(y="limit_kw:Q")
    y_axis = {
        "title": "Активная мощность, кВт",
        "scale": alt.Scale(zero=True),
        "axis": alt.Axis(format="d"),
    }

    overview = alt.Chart(daily).encode(
        x=alt.X("timestamp:T", title="Дата (UTC)", scale=alt.Scale(type="utc"),
                axis=alt.Axis(format="%d.%m", tickCount=12)),
    )
    band = overview.mark_area(color="#a6c9d9", opacity=0.65).encode(
        y=alt.Y("min:Q", **y_axis), y2="max:Q",
    )
    average = overview.mark_line(color="#164965", strokeWidth=1.4).encode(
        y=alt.Y("mean:Q", **y_axis),
    )
    year_view = (band + average + limit).properties(
        width=880,
        height=245,
        title=alt.TitleParams(
            "2024 год",
            subtitle=["Полоса показывает суточные минимум и максимум. Синяя линия показывает суточное среднее."],
        ),
    )

    detailed = alt.Chart(week).mark_line(color="#164965", strokeWidth=1.6, invalid="break-paths-show-domains").encode(
        x=alt.X("timestamp:T", title="Дата (UTC)", scale=alt.Scale(type="utc"),
                axis=alt.Axis(format="%d.%m", tickCount="day")),
        y=alt.Y("load_kw:Q", **y_axis),
    )
    week_view = (detailed + limit).properties(
        width=880,
        height=205,
        title=alt.TitleParams(
            "8–14 января 2024 г.",
            subtitle=[f"Четвертьчасовые значения. Пунктир показывает сценарный предел импорта {limit_kw} кВт."],
        ),
    )
    chart = alt.vconcat(year_view, week_view, spacing=24).properties(
        title=alt.TitleParams(
            f"Нагрузка линии {SERIES}",
            subtitle=["Измерения Liander 2025. Подготовка ряда OpenSTEF, 2025."],
            anchor="start",
        ),
    ).configure_axis(labelFont="Arial", labelFontSize=12, titleFont="Arial", titleFontSize=13).configure_title(
        font="Arial", fontSize=18, anchor="start", subtitleFont="Arial", subtitleFontSize=13, subtitlePadding=6,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    chart.save(destination, scale_factor=1.6)
    return destination
