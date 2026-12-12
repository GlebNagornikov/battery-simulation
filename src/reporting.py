from pathlib import Path

import altair as alt
import pandas as pd

from src.battery import Battery, rolling_steps
from src.data import DATA_REVISION, DATA_SHA256, PROJECT_DIR, SERIES, STEP, read_scenario
from src.features import LOAD_LAGS, SPLITS, TARGET_COLUMNS, TARGET_OFFSETS, WEEK, FeatureBuilder, split_origins
from src.forecast import mean_absolute_errors, weekly_forecast


CHART_FILE = PROJECT_DIR / "artifacts" / "data" / "os-edam-load.png"
BATTERY_CHART = PROJECT_DIR / "artifacts" / "battery" / "peak.png"


def battery_example() -> pd.DataFrame:
    """Synthetic, perfectly predicted load. Recompute after every executed step."""
    battery = Battery(100, 30, 30, 10, 90, 0.9, 0.9)
    load = [200, 200, 210, 200, 240, 265] + [200] * 10
    forecasts = [(load[i:] + [200] * i) for i in range(len(load))]
    runs = rolling_steps(battery, battery.min_kwh, 220, forecasts, load)
    rows = []
    for i, (schedule, result) in enumerate(runs):
        step = result.step
        first = schedule.steps[0]
        rows.append({
            "minute": i * 15, "load_kw": result.actual_load_kw, "limit_kw": schedule.limit_kw,
            "action": step.action, "charge_kw": step.charge_kw, "discharge_kw": step.discharge_kw,
            "grid_kw": result.grid_kw, "before_kwh": step.before_kwh, "after_kwh": step.after_kwh,
            "loss_kwh": step.loss_kwh, "uncovered_kw": first.uncovered_kw, "reason": first.reason,
        })
    return pd.DataFrame(rows)


def save_battery_chart(rows: pd.DataFrame, destination: Path = BATTERY_CHART) -> Path:
    # Power holds throughout an interval. Energy is sampled at its boundaries.
    limit = rows.limit_kw.iloc[0]
    power = pd.concat([rows, rows.tail(1).assign(minute=240)], ignore_index=True)
    energy = power[["minute", "before_kwh"]].copy()
    energy.loc[energy.index[-1], "before_kwh"] = rows.after_kwh.iloc[-1]
    labels = {"load_kw": "Без батареи", "grid_kw": "С батареей"}
    curves = power.rename(columns=labels).melt(
        id_vars="minute", value_vars=list(labels.values()), var_name="Режим", value_name="kw",
    )
    axis = alt.Axis(values=list(range(0, 241, 15)), labelAngle=0)
    x = alt.X("minute:Q", axis=axis, scale=alt.Scale(domain=[0, 240]), title=None)
    lines = alt.Chart(curves).mark_line(interpolate="step-after", strokeWidth=3).encode(
        x=x, y=alt.Y("kw:Q", title="Мощность, кВт", scale=alt.Scale(zero=False, padding=12)),
        color=alt.Color("Режим:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(labels.values()), range=["#b84b25", "#155485"])),
    )
    rule = alt.Chart(pd.DataFrame({"limit": [limit]})).mark_rule(
        color="#242d35", strokeDash=[6, 5], strokeWidth=1.5,
    ).encode(y="limit:Q")
    upper = (lines + rule).properties(width=760, height=190)
    lower = alt.Chart(energy).mark_line(color="#047764", point=True, strokeWidth=2.6).encode(
        x=alt.X("minute:Q", axis=axis, title="Минуты от начала расчёта"),
        y=alt.Y("before_kwh:Q", scale=alt.Scale(zero=False, padding=12), title="Запас, кВт·ч"),
    ).properties(width=760, height=140)
    chart = alt.vconcat(upper, lower, spacing=22).properties(
        title=alt.TitleParams("Заряд перед пиком и разряд во время пика", anchor="start",
                              subtitle=f"Условный пример с точным прогнозом. Пунктир показывает предел {limit} кВт."),
    ).configure_axis(labelFont="Arial", titleFont="Arial", labelFontSize=12, titleFontSize=13,
                     titlePadding=10, gridColor="#e5eaef").configure_legend(
        labelFont="Arial", labelFontSize=13,
    ).configure_title(font="Arial", fontSize=19, subtitleFont="Arial", subtitleFontSize=14, subtitlePadding=7)
    destination.parent.mkdir(parents=True, exist_ok=True)
    chart.save(destination, scale_factor=1.5)
    return destination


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
