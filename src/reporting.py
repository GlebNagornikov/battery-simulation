from pathlib import Path

import altair as alt
import pandas as pd

from src.labels import AFTER, BEFORE, GRID, NEED
from src.battery import EPS, Battery, rolling_steps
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
                              subtitle=f"Условный пример с точным прогнозом. Пунктир показывает целевой предел импорта {limit} кВт."),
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
            subtitle=[f"Четвертьчасовые значения. Пунктир показывает целевой предел импорта {limit_kw} кВт."],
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


def number(value):
    return f"{value:,.2f}".replace(",", " ").replace(".", ",")


def explain(row, battery):
    """Use unrounded quantities from the same plan as the table."""
    schedule = row.schedule
    start = row.origin_utc
    first = schedule.steps[0]
    s = first.step
    peak_idx, peak = max(enumerate(schedule.steps), key=lambda pair: pair[1].forecast_kw)
    t = start + peak_idx * STEP
    free = s.before_kwh - battery.min_kwh
    text = [
        f"С {start:%d.%m %H:%M} до {start + 16 * STEP:%d.%m %H:%M} UTC ожидается максимум "
        f"{number(peak.forecast_kw)} кВт в интервале {t:%H:%M}–{t + STEP:%H:%M}. "
        f"Целевой предел импорта составляет {number(schedule.limit_kw)} кВт.",
        f"В {start:%H:%M} запас составляет {number(s.before_kwh)} кВт·ч "
        f"({number(100 * s.before_kwh / battery.capacity_kwh)} % от {number(battery.capacity_kwh)} кВт·ч). "
        f"В батарее нужно оставить {number(battery.min_kwh)} кВт·ч ({battery.soc_min_percent:g} %). "
        f"До нижней границы можно израсходовать {number(free)} кВт·ч. "
        f"С учётом потерь это даст на стороне сети до {number(free * battery.discharge_efficiency)} кВт·ч.",
    ]
    if peak.forecast_kw <= schedule.limit_kw:
        text.append("Превышений нет. На все четыре часа запланировано «Ожидание». Батарея не заряжается "
                    "и не отдаёт энергию, поэтому её запас останется прежним.")
    else:
        command = (f"«{s.action}» мощностью {number(s.charge_kw + s.discharge_kw)} кВт"
                   if s.charge_kw or s.discharge_kw else "«Ожидание» без заряда и разряда")
        text.append(f"На {start:%H:%M}–{start + STEP:%H:%M} рекомендовано {command}. "
                    f"{first.reason} К концу интервала в батарее останется {number(s.after_kwh)} кВт·ч.")
        if first.future_need_kwh:
            text.append(f"Для покрытия превышений после первой четверти часа потребуется "
                        f"{number(first.future_need_kwh)} кВт·ч с учётом КПД и предела мощности.")
        if schedule.max_uncovered_kw:
            reasons = []
            if peak.forecast_kw - schedule.limit_kw > battery.max_discharge_kw + EPS:
                reasons.append("не хватает мощности разряда")
            if any(p.step.discharge_kw + EPS < min(p.forecast_kw - schedule.limit_kw, battery.max_discharge_kw)
                   for p in schedule.steps):
                reasons.append("не хватает доступной энергии")
            text.append(f"После действий батареи останется превышение до {number(schedule.max_uncovered_kw)} кВт"
                        f", поскольку {' и '.join(reasons)}.")
        else:
            text.append("По прогнозу батарея сможет удержать мощность сети в пределах цели.")
    return "\n\n".join(text)


def plan_table(row):
    return pd.DataFrame([{
        "Начало, UTC": (row.origin_utc + i * STEP).strftime("%Y-%m-%d %H:%M"),
        "Прогноз, кВт": p.forecast_kw, "Действие": p.step.action,
        "Мощность батареи, кВт": p.step.charge_kw + p.step.discharge_kw, GRID: p.expected_grid_kw,
        BEFORE: p.step.before_kwh, AFTER: p.step.after_kwh, "Заряд в конце, %": p.step.soc_percent,
        "Превышение целевого предела импорта, кВт": p.uncovered_kw,
        NEED: p.future_need_kwh, "Потери, кВт·ч": p.step.loss_kwh,
        "Причина": p.reason,
    } for i, p in enumerate(row.schedule.steps)])


def forecast_series(row, history):
    start = row.origin_utc
    result = pd.DataFrame({
        "Прогноз нагрузки": [p.forecast_kw for p in row.schedule.steps],
        "Сеть с батареей по плану": [p.expected_grid_kw for p in row.schedule.steps],
    }, index=start + TARGET_OFFSETS)
    if history:
        past = pd.DataFrame({"Измерения до прогноза": history},
                            index=pd.date_range(end=start - STEP, periods=len(history), freq=STEP))
        result = pd.concat([past, result])
    return result


COLORS = {"Измерения до прогноза": "#54677e", "Прогноз нагрузки": "#1466cc",
          "Сеть с батареей по плану": "#00816f", "Без батареи": "#54677e",
          "Недельный": "#b05d0c", "MLP": "#007e70"}


def curves(frame, *, limit=None, show_limit=True):
    """Encode the horizontal axis explicitly in UTC even on a non-UTC browser."""
    data = frame.rename_axis("time").reset_index()
    data["label"] = data.time.dt.strftime("%d.%m %H:%M")
    data["time"] = data.time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    chart = alt.Chart(alt.Data(values=data.astype(object).where(data.notna(), None).to_dict("records"))).transform_fold(
        list(frame.columns), as_=["series", "value"]
    ).mark_line(invalid="break-paths-show-domains",
        strokeWidth=2.5, point=len(frame) <= 32, interpolate="step-after" if limit is not None else "linear"
    ).encode(
        x=alt.X("time:T", title="Время (UTC)", scale=alt.Scale(type="utc"),
                axis=alt.Axis(format="%d.%m %H:%M" if len(frame) > 96 else "%H:%M", tickCount=7)),
        y=alt.Y("value:Q", title="Мощность (кВт)" if limit is not None else "Запас энергии (кВт·ч)",
                scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", title=None, legend=None,
                        scale=alt.Scale(domain=list(frame.columns), range=[COLORS[k] for k in frame])),
        strokeDash=alt.StrokeDash("series:N", legend=None,
                                  scale=alt.Scale(domain=list(frame.columns),
                                                  range=[[6, 4] if key in ("Прогноз нагрузки", "Недельный") else [1, 0] for key in frame])),
        tooltip=[alt.Tooltip("label:N", title="UTC"), alt.Tooltip("series:N", title="Ряд"),
                 alt.Tooltip("value:Q", title="кВт" if limit is not None else "кВт·ч", format=".2f")],
    )
    if limit is not None and show_limit:
        rule = alt.Chart(alt.Data(values=[{"limit": limit}])).mark_rule(
            color="#bb4045", strokeDash=[3, 4]
        ).encode(y="limit:Q")
        chart = chart + rule
    return chart.properties(height=265).configure_view(stroke=None)
