"""Read-only view of the CLI experiment. Never use the editable battery card here."""
import json

import pandas as pd
import streamlit as st

from src.final import ROOT, SEG, TIME, digest
from src.reporting import number
from src.ui import chart_controls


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
        weekly, mlp = [result["scores"][key]["mae_kw"] for key in ("weekly", "mlp")]
        st.write(f"Средняя абсолютная ошибка по обоим отрезкам составляет **{number(weekly)} кВт** "
                 f"у недельного метода и **{number(mlp)} кВт** у MLP. "
                 f"Общих прогнозов {result['common']} из {result['origins']} ({number(result['coverage_percent'])} %). "
                 f"На каждый метод приходится {result['pairs_per_method']} пар прогноза и измерения.")
        st.image(str(checked("mae.png")), width="stretch")
    elif view == "Все итоги":
        st.write("Пропуски во входных данных разделили тест на независимые отрезки. "
                 "Каждый начинается с одинакового заряда. Ошибки и пики ниже даны отдельно для каждого отрезка.")
        st.dataframe(summary, hide_index=True)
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
        st.dataframe(j[j[TIME].str.startswith(str(day.date()))].drop(columns=SEG), hide_index=True)
