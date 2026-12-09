from pathlib import Path

import altair as alt
import pandas as pd

from src.data import PROJECT_DIR, SERIES, read_scenario


CHART_FILE = PROJECT_DIR / "artifacts" / "data" / "os-edam-load.png"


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
