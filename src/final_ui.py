"""Read-only view of the CLI experiment. Never use the editable battery card here."""
import json

import altair as alt
import pandas as pd
import streamlit as st

from src.final import ROOT, SEG, TIME, digest
from src.labels import FINAL_SUMMARY_HINTS
from src.reporting import COLORS, number
from src.ui import chart_controls, grid, line_selection


def mae_chart(horizons, methods):
    """Compare the same forecast position across all common origins."""
    common = horizons.loc[horizons[SEG] == "Все"].sort_values("Начало интервала через, мин")
    points = []
    for i, (_, row) in enumerate(common.iterrows(), 1):
        minute = int(row["Начало интервала через, мин"])
        point = {"step": i, "window": f"{minute}–{minute + 15} мин"}
        for method in methods:
            point[method] = row[f"{method}, кВт"]
            point[method + "_label"] = number(point[method]) + " кВт"
        points.append(point)
    return alt.Chart(alt.Data(values=points)).transform_fold(methods, as_=["method", "mae"]).mark_line(
        strokeWidth=2.5, point=alt.OverlayMarkDef(filled=True, size=60)
    ).encode(
        x=alt.X("step:O", title="Номер 15-минутного интервала после выдачи прогноза",
                axis=alt.Axis(labelAngle=0, labelOverlap=False)),
        y=alt.Y("mae:Q", title="Средняя абсолютная ошибка, кВт", scale=alt.Scale(zero=True)),
        color=alt.Color("method:N", legend=None,
                        scale=alt.Scale(domain=methods, range=[COLORS[k] for k in methods])),
        strokeDash=alt.StrokeDash("method:N", legend=None, scale=alt.Scale(
            domain=methods, range=[[6, 4] if k == "Недельный" else [1, 0] for k in methods])),
        tooltip=[alt.Tooltip("step:O", title="Интервал"), alt.Tooltip("window:N", title="От выдачи прогноза"),
                 *[alt.Tooltip(k + "_label:N", title=k) for k in methods]],
    ).properties(height=265).configure_view(stroke=None)


def show_errors(result, horizons):
    def count(n):
        return f"{n:,}".replace(",", " ")

    weekly, mlp = [result["scores"][key]["mae_kw"] for key in ("weekly", "mlp")]
    with st.container(width=1100):
        st.markdown("**Ошибка прогноза за ноябрь и декабрь 2024 года**")
        st.write("Недельный метод использует нагрузку семью днями ранее. Из-за трёх пропусков 27 октября "
                 f"пришлось исключить {result['origins'] - result['common']} моментов выдачи прогноза подряд. "
                 "Поэтому тест разделили на два отрезка (UTC).")
        for i, segment in enumerate(result["segments"], 1):
            start = pd.Timestamp(segment["start"])
            end = pd.Timestamp(segment["end_exclusive"])
            st.markdown(f"**Сценарий {i}** · с {start:%d.%m.%Y %H:%M} до {end:%d.%m.%Y %H:%M} "
                        f"· {count(segment['count'])} прогнозов на каждый метод")
        st.write(f"Средняя абсолютная ошибка (MAE) по всем прогнозам за оба отрезка составляет "
                 f"**{number(weekly)} кВт** у недельного метода и **{number(mlp)} кВт** у MLP.")
        st.caption(f"Оба метода дали прогноз в {count(result['common'])} из {count(result['origins'])} "
                   f"случаев ({number(result['coverage_percent'])} %). "
                   f"Каждый прогноз охватывает 4 часа, то есть 16 интервалов по 15 минут. "
                   f"Всего на метод приходится {count(result['common'])} × 16 = "
                   f"{count(result['pairs_per_method'])} сравнений с измерениями.")
        st.markdown("**Как меняется ошибка от первого интервала к шестнадцатому**")
        st.write(f"Каждая точка показывает среднюю абсолютную ошибку {count(result['common'])} прогнозов "
                 "на одном и том же шаге. Первый шаг охватывает 0–15 минут с момента выдачи прогноза, "
                 "последний охватывает 225–240 минут.")
        selected, _ = line_selection(["Недельный", "MLP"], "final-mae")
        if selected:
            st.altair_chart(mae_chart(horizons, selected), theme=None, width="stretch", key="final-mae")
            st.caption("Наведите курсор на точку, чтобы увидеть время от выдачи прогноза и значение MAE.")


def show_results():
    if not (ROOT / "protocol.json").exists():
        st.info("Для просмотра результатов выполните python cli.py final в папке program.")
        return
    record = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    result = record["results"]
    scenario = record["config"]["scenario"]

    def checked(name):
        path = ROOT / name
        if not path.exists() or digest(path) != record["sha256"].get(name):
            raise ValueError(f"Проверьте файл {name}. Повторите python cli.py final.")
        return path

    def data(name):
        return pd.read_csv(checked(name+".csv"), sep=";", decimal=",")

    summary = data("summary")
    primary = result["primary"]
    main = summary[summary[SEG] == primary]
    metrics = main.set_index("Режим")
    peak = "Пик, кВт"
    with st.sidebar:
        st.subheader("Условия теста")
        b = scenario["battery"]
        st.metric("Ёмкость", f'{b["capacity_kwh"]} кВт·ч')
        st.write(f'Начальный заряд **{b["soc_initial_percent"]} %**  \n'
                 f'Границы **{b["soc_min_percent"]}–{b["soc_max_percent"]} %**  \n'
                 f'Заряд и разряд до **{b["max_discharge_kw"]} кВт**  \n'
                 f'КПД в обе стороны **{number(100*b["charge_efficiency"])} %**')
        st.metric("Целевой предел импорта", f'{scenario["grid_import_target_kw"]} кВт')
        st.caption("Сохранённый эксперимент. Изменения карточек в реестре на него не влияют.")
    st.subheader("Пики импорта на отложенных данных")
    first = main.iloc[0]
    start, end = (pd.Timestamp(first[k]) for k in (TIME, "Конец без включения, UTC"))
    st.caption(f"OS Edam   ·   Сценарий {primary}   ·   {start:%d.%m.%Y %H:%M} – {end:%d.%m.%Y %H:%M} UTC"
               f"   ·   {first['Интервалов']} интервалов по 15 минут")
    for col, (label, row) in zip(st.columns(3), metrics.iterrows()):
        with col.container(border=True, gap="small"):
            st.caption(label)
            st.markdown(f"#### {number(row[peak])} кВт")
            st.caption("Измеренная нагрузка" if label == "Без батареи" else
                       f"Снижение на {number(row['Снижение, кВт'])} кВт ({number(row['Снижение, %'])} %)")
    diff = metrics.at["Недельный", peak] - metrics.at["MLP", peak]
    st.info(f"Разность пиков (недельный метод минус MLP) составляет **{number(diff)} кВт**. "
            f"В конце осталось {number(metrics.at['Недельный', 'Конец, кВт·ч'])} кВт·ч при недельном прогнозе "
            f"и {number(metrics.at['MLP', 'Конец, кВт·ч'])} кВт·ч при MLP.")
    view = st.radio("Детали эксперимента", ["День максимума", "Проигрыш MLP", "Ошибки прогноза", "Все итоги"],
                    horizontal=True)
    if view == "Ошибки прогноза":
        show_errors(result, data("horizons"))
    elif view == "Все итоги":
        st.write("Пропуски во входных данных разделили тест на независимые отрезки. "
                 "Каждый начинается с одинакового заряда. Ошибки и пики ниже даны отдельно для каждого отрезка.")
        grid(summary, hints=FINAL_SUMMARY_HINTS)
        for name in ("summary", "journal", "horizons", "coverage"):
            st.download_button(f"Скачать {name}.csv", checked(name+".csv").read_bytes(),
                               name+".csv", on_click="ignore")
    else:
        daily = data("daily")
        days = daily[(daily[SEG] == primary) & (daily["Интервалов"] == 96)]
        day = (pd.Timestamp(first["Время пика, UTC"]).normalize() if view == "День максимума"
               else pd.Timestamp(days.loc[days.iloc[:, -1].idxmax(), "Дата UTC"], tz="UTC"))
        st.markdown(f"**{day:%d.%m.%Y}   ·   Мощность сети и запас энергии**")
        st.caption("Состояние батареи переносится с предыдущих суток. На графиках показан один день симуляции.")
        for name in ("power", "energy"):
            frame = data(name)
            frame.index = pd.to_datetime(frame.pop(TIME), utc=True)
            stop = day + pd.Timedelta(days=1)
            part = frame[frame[SEG] == primary].drop(columns=SEG).loc[day:stop]
            if name == "power":
                part = part.loc[part.index < stop]
            chart_controls(part, "final-"+name, scenario["grid_import_target_kw"] if name == "power" else None)
        j = data("journal")
        st.markdown("**Журнал исполнения за сутки**")
        grid(j[j[TIME].str.startswith(str(day.date()))].drop(columns=SEG), height=420)
